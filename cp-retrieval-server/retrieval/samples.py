"""Sample (input/output) extraction and search.

Extraction is rule based. Results are cached per problems.jsonl content in
``SAMPLE_CACHE_DIR`` (default ``.runtime/samples``) as JSONL, so published bundles stay immutable.

Search has two tiers:
* exact: whitespace-insensitive, case-sensitive equality (plus a values-only key for
  LeetCode-style ``name = value`` samples);
* fuzzy: unigram + token 3-gram overlap with an adaptive cut-off that keeps at most
  ``FUZZY_LIMIT`` problems above ``FUZZY_FLOOR``.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import tempfile
import threading
import time
from array import array
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

EXTRACTOR_VERSION = 1
MAX_SAMPLE_CHARS = 20_000
MAX_QUERY_CHARS = 20_000
MAX_INDEX_TOKENS = 4_096
FUZZY_FLOOR = 0.3
FUZZY_LIMIT = 1_000
EXACT_LIMIT = 1_000
MIN_FUZZY_TOKENS = 3
FOLD_MIN_CHARS = 15

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
_SPECIAL_SPACE = re.compile("[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000\t\r\f\v]")
_ZERO_WIDTH = re.compile("[\u200b-\u200d\u2060\ufeff]")
_VAR_ASSIGN = re.compile(r"(?<![\w.])[A-Za-z_]\w*\s*=(?!=)")
_FUZZY_TOKEN = re.compile(r"[^\s\[\](){},;=]+")


def clean_block(text: str) -> str:
    """Display form: special spaces unified, lines trimmed, inner runs collapsed, blank lines dropped."""
    text = _ZERO_WIDTH.sub("", _SPECIAL_SPACE.sub(" ", text))
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def exact_key(text: str) -> str:
    """Whitespace-insensitive (incl. newlines), case-sensitive key."""
    return " ".join(_ZERO_WIDTH.sub("", text).split())


def values_key(text: str) -> str:
    """LeetCode-style key: drop ``name =`` and bracket/comma punctuation."""
    return " ".join(_FUZZY_TOKEN.findall(_VAR_ASSIGN.sub(" ", _ZERO_WIDTH.sub("", text))))


def fuzzy_tokens(text: str, limit: int | None = None) -> list[str]:
    tokens = _FUZZY_TOKEN.findall(_VAR_ASSIGN.sub(" ", _ZERO_WIDTH.sub("", text)))
    return tokens[:limit] if limit else tokens


def unigram_hashes(tokens: list[str]) -> set[int]:
    return {hash((1, t)) for t in tokens}


def gram_hashes(tokens: list[str]) -> set[int]:
    grams = unigram_hashes(tokens)
    grams.update(hash((3, tokens[k], tokens[k + 1], tokens[k + 2])) for k in range(len(tokens) - 2))
    return grams


_QUERY_LABEL = re.compile(
    r"^\s*(?:#+\s*)?(?:\*\*)?(?:sample\s*|example\s*)?(?:input|output|输入|输出|入力|出力|"
    r"样例输入|样例输出|输入样例|输出样例|入力例|出力例)\s*(?:#?\s*[0-9０-９]+)?(?:\*\*)?\s*[:：]?\s*(?:\*\*)?\s*$",
    re.I)
_COPY_WORDS = {"copy", "复制", "コピー", "copied", "已复制"}


def clean_query(text: str) -> str:
    """Remove paste noise from a user query: labels, copy buttons, code fences, special spaces."""
    text = _ZERO_WIDTH.sub("", _SPECIAL_SPACE.sub(" ", (text or "")[:MAX_QUERY_CHARS]))
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.lower() in _COPY_WORDS or _QUERY_LABEL.match(stripped):
            continue
        lines.append(line)
    return clean_block("\n".join(lines))


# ---------------------------------------------------------------------------
# Extraction rules
# ---------------------------------------------------------------------------
_STD = re.compile(
    r"^(?:\*\*)?(?:Sample|样例|サンプル)\s*\d*(?:\*\*)?\s*[:：]?\s*\n"
    r"(?:Input|输入|入力)\s*[:：]\s*\n(?P<i>.*?)\n(?:Output|输出|出力)\s*[:：]\s*\n(?P<o>.*?)"
    r"(?=\n(?:\*\*)?(?:Sample|样例|サンプル)\s*\d*(?:\*\*)?\s*[:：]?\s*\n(?:Input|输入|入力)|\n#|\n样例解释|\Z)",
    re.S | re.M)
_IOFENCE = re.compile(r"```input(\d+)\n(?P<i>.*?)```\s*```output\1\n(?P<o>.*?)```", re.S)
_LEET = re.compile(
    r"^[ \t]*(?:\*\*)?Input:(?:\*\*)?[ \t]*(?P<i>\S.*?)[ \t]*\n(?:[ \t]*\n)?"
    r"[ \t]*(?:\*\*)?Output:(?:\*\*)?[ \t]*(?P<o>\S.*?)$",
    re.M)
# LeetCode design problems: ```\nInput\n["Cls", "op"]\n[[...], []]\nOutput\n[null, 1]
_LEET_DESIGN = re.compile(
    r"^[ \t]*Input[ \t]*\n(?P<i>(?:[ \t]*\[.*\n){1,4})[ \t]*Output[ \t]*\n(?P<o>[ \t]*\[.*)$", re.M)

_IN_SAMPLE = {"sample input", "sample inputs", "example input", "input example", "sample input data",
              "入力例", "样例输入", "输入样例", "输入示例", "样例输入数据", "пример входных данных"}
_OUT_SAMPLE = {"sample output", "sample outputs", "example output", "output example", "sample output data",
               "output for the sample input", "出力例", "样例输出", "输出样例", "输出示例", "样例输出数据",
               "пример выходных данных"}
_IN_PLAIN = {"input", "输入", "入力", "входные данные"}
_OUT_PLAIN = {"output", "输出", "出力", "выходные данные"}
_LABEL_TAIL = re.compile(r"\s*(?:#?\s*[0-9０-９]+|[一二三四五六七八九十]+)$")
_UNDERLINE = re.compile(r"^\s*[-=]{2,}\s*$")


def _label(line: str):
    s = line.strip()
    if not s or len(s) > 60 or s[0] in "|`":
        return None
    s = re.sub(r"^[#>*\s]+", "", s)
    s = s.strip("*_ 【】[]（）()").rstrip(":：").strip()
    s = _LABEL_TAIL.sub("", s).rstrip(":：").strip().lower()
    s = " ".join(s.split())
    if s in _IN_SAMPLE:
        return "in", True
    if s in _OUT_SAMPLE:
        return "out", True
    if s in _IN_PLAIN:
        return "in", False
    if s in _OUT_PLAIN:
        return "out", False
    return None


def _block_after(lines: list[str], start: int, sample_ish: bool):
    j = start
    while j < len(lines) and (not lines[j].strip() or _UNDERLINE.match(lines[j])):
        j += 1
    if j >= len(lines):
        return None, j
    if lines[j].lstrip().startswith("```"):
        body = []
        j += 1
        while j < len(lines) and not lines[j].lstrip().startswith("```"):
            body.append(lines[j])
            j += 1
        return "\n".join(body), j + 1
    if not sample_ish:
        return None, start
    indented = lines[j][:1] in ("\t", " ")
    body = []
    while j < len(lines) and len(body) < 300:
        line = lines[j]
        if not line.strip():
            k = j
            while k < len(lines) and not lines[k].strip():
                k += 1
            if indented and k < len(lines) and lines[k][:1] in ("\t", " ") and not _label(lines[k]):
                body.append("")
                j = k
                continue
            break
        if _label(line) or line.lstrip().startswith("#"):
            break
        body.append(line)
        j += 1
    return ("\n".join(body) if body else None), j


def _labeled(text: str):
    lines = text.split("\n")
    pairs, pending, j = [], None, 0
    while j < len(lines):
        kind = _label(lines[j])
        if not kind:
            j += 1
            continue
        block, nxt = _block_after(lines, j + 1, kind[1])
        if block is None:
            j += 1
            continue
        if kind[0] == "in":
            pending = block
        elif pending is not None:
            pairs.append((pending, block))
            pending = None
        j = max(nxt, j + 1)
    return pairs


_TAG = re.compile(r"</?[A-Za-z][\w-]*(?:\s[^<>]*)?/?>")
_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_CELL = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
_HTML_TABLE = re.compile(r"<table[^>]*>.*?</table>", re.S | re.I)
_IO_HEADER_IN = re.compile(r"(?i)^(?:sample\s*)?input\s*\d*$|^standard input$|\.in$|^输入|^入力|^входные|^stdin$")
_IO_HEADER_OUT = re.compile(r"(?i)^(?:sample\s*)?output\s*\d*$|^standard output$|\.out$|\.ans$|^输出|^出力|^выходные|^stdout$")


_LINE_TAG = re.compile(r"<br\s*/?>|</(?:p|div|li|pre|tr)>|<(?:p|div|pre)[^>]*>", re.I)
_BR = re.compile(r"<br\s*/?>", re.I)


def _cell_text(cell: str) -> str:
    text = _TAG.sub("", _LINE_TAG.sub("\n", cell))
    text = _BR.sub("\n", html.unescape(text))
    return _INLINE_CODE.sub(r"\1", text).strip()


_INLINE_CODE = re.compile(r"`([^`\n]*)`")
_TABLE_BREAK = re.compile(r"</t[dhr]>|<br\s*/?>|</br>", re.I)
_TABLE_TAG = re.compile(r"</?(?:table|tbody|thead|tr|td|th)(?:\s[^>]*)?>", re.I)


_WRAPPED_LINE = re.compile(r"^([ \t]*)`([^`\n]*)`[ \t]*$", re.M)


def _demarkup(block: str) -> str:
    """Strip table/line-break markup that wraps sample text; other tags may be real sample content."""
    if "<" in block:
        block = _TABLE_TAG.sub("", _TABLE_BREAK.sub("\n", block))
    if "`" in block:
        block = _WRAPPED_LINE.sub(r"\1\2", block)
    return block


def _group_rows(rows: list[tuple[str, str]]):
    """Split two-column table rows into samples: a new sample starts at a row with both cells filled
    after a row that had an empty cell."""
    samples, cur_in, cur_out, prev_full = [], [], [], True
    for a, b in rows:
        full = bool(a) and bool(b)
        if full and not prev_full and (cur_in or cur_out):
            samples.append(("\n".join(cur_in), "\n".join(cur_out)))
            cur_in, cur_out = [], []
        if a:
            cur_in.append(a)
        if b:
            cur_out.append(b)
        prev_full = full
    if cur_in or cur_out:
        samples.append(("\n".join(cur_in), "\n".join(cur_out)))
    return samples


def _html_tables(text: str):
    pairs = []
    for table in _HTML_TABLE.findall(text):
        rows = [[_cell_text(c) for c in _CELL.findall(r)] for r in _ROW.findall(table)]
        rows = [r for r in rows if r]
        if not rows:
            continue
        labelled = [c for r in rows for c in r if re.match(r"(?i)^(input|output)\s*\n", c)]
        if labelled:
            ins = [re.sub(r"(?i)^input\s*\n", "", c) for c in labelled if c.lower().startswith("input")]
            outs = [re.sub(r"(?i)^output\s*\n", "", c) for c in labelled if c.lower().startswith("output")]
            pairs.extend(zip(ins, outs))
            continue
        head = rows[0]
        if len(head) >= 2 and _IO_HEADER_IN.search(head[0]) and _IO_HEADER_OUT.search(head[1]):
            pairs.extend(_group_rows([(r[0], r[1] if len(r) > 1 else "") for r in rows[1:]]))
    return pairs


def _md_tables(text: str):
    pairs, lines, j = [], text.split("\n"), 0
    while j < len(lines):
        if not lines[j].lstrip().startswith("|"):
            j += 1
            continue
        block = []
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            block.append([_cell_text(c) for c in lines[j].strip().strip("|").split("|")])
            j += 1
        head = block[0]
        if len(head) < 2 or not (_IO_HEADER_IN.search(head[0]) and _IO_HEADER_OUT.search(head[1])):
            continue
        rows = [(r[0], r[1] if len(r) > 1 else "") for r in block[1:] if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
        pairs.extend(_group_rows(rows))
    return pairs


def _regex_rule(pattern):
    return lambda text: [(m.group("i"), m.group("o")) for m in pattern.finditer(text)]


RULES: list[tuple[str, Callable[[str], list]]] = [
    ("std", _regex_rule(_STD)),
    ("iofence", _regex_rule(_IOFENCE)),
    ("labeled", _labeled),
    ("html_table", _html_tables),
    ("md_table", _md_tables),
    ("leetcode", lambda text: _regex_rule(_LEET)(text) + _regex_rule(_LEET_DESIGN)(text)),
]

_JUNK = re.compile(r"^(?:file:|le:)\s|^#{1,6}\s|standard (?:input|output)$|^\|?\s*:?-{3,}")
_TRAILING_HEADING = re.compile(r"\n#{1,6}\s.*\Z", re.S)


def _valid(inp: str, out: str) -> bool:
    if not (inp or out) or not out:
        return False
    if len(inp) > MAX_SAMPLE_CHARS or len(out) > MAX_SAMPLE_CHARS:
        return False
    return not (_JUNK.search(inp) or _JUNK.search(out))


def extract_samples(text: str) -> tuple[str | None, list[tuple[str, str]]]:
    """Return (rule name, [(input, output), ...]) using the first rule that yields valid samples."""
    if not text:
        return None, []
    for name, rule in RULES:
        found, seen = [], set()
        for raw_in, raw_out in rule(text):
            inp = clean_block(_demarkup(_TRAILING_HEADING.sub("", raw_in)))
            out = clean_block(_demarkup(_TRAILING_HEADING.sub("", raw_out)))
            key = (exact_key(inp), exact_key(out))
            if _valid(inp, out) and key not in seen:
                seen.add(key)
                found.append((inp, out))
        if found:
            return name, found
    return None, []


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def default_cache_dir() -> Path:
    base = Path(__file__).resolve().parents[1] / ".runtime" / "samples"
    return Path(os.getenv("SAMPLE_CACHE_DIR", str(base)))


def cache_path(cache_dir: Path, problems_sha256: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", problems_sha256 or ""):
        raise ValueError("Invalid problems checksum")
    return Path(cache_dir) / f"samples-v{EXTRACTOR_VERSION}-{problems_sha256[:24]}.jsonl"


def _extract_rows(texts: list[str]):
    return [extract_samples(t) for t in texts]


def build_records(texts: list[str], jobs: int = 1) -> list[tuple[str | None, list]]:
    if jobs <= 1 or len(texts) < 2000:
        return _extract_rows(texts)
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    size = max(500, len(texts) // (jobs * 4))
    chunks = [texts[i:i + size] for i in range(0, len(texts), size)]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        return [rec for part in pool.map(_extract_rows, chunks) for rec in part]


def write_cache(path: Path, problems_sha256: str, records) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    header = {"version": EXTRACTOR_VERSION, "problems_sha256": problems_sha256, "count": len(records),
              "rows_with_samples": sum(1 for _, s in records if s)}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".samples-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(header) + "\n")
            for row, (rule, samples) in enumerate(records):
                if samples:
                    stream.write(json.dumps({"row": row, "rule": rule,
                                             "samples": [{"in": i, "out": o} for i, o in samples]},
                                            ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_cache(path: Path, problems_sha256: str, count: int):
    """Yield (row, rule, [(in, out)]) after validating the header."""
    with Path(path).open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        if (header.get("version") != EXTRACTOR_VERSION or header.get("problems_sha256") != problems_sha256
                or header.get("count") != count):
            raise ValueError("Sample cache does not match the problem data")
        for line in stream:
            rec = json.loads(line)
            row = rec.get("row")
            if type(row) is not int or not 0 <= row < count:
                raise ValueError("Invalid row in sample cache")
            pairs = [(s["in"], s["out"]) for s in rec.get("samples", [])
                     if isinstance(s.get("in"), str) and isinstance(s.get("out"), str)]
            yield row, rec.get("rule"), pairs


def ensure_cache(problems_path: Path, problems_sha256: str | None = None, cache_dir: Path | None = None,
                 jobs: int = 1, texts: list[str] | None = None) -> Path:
    from retrieval.retrieval_state import sha256_file

    problems_sha256 = problems_sha256 or sha256_file(Path(problems_path))
    path = cache_path(cache_dir or default_cache_dir(), problems_sha256)
    if path.exists():
        return path
    if texts is None:
        with Path(problems_path).open(encoding="utf-8") as stream:
            texts = [json.loads(line).get("text") or "" for line in stream]
    write_cache(path, problems_sha256, build_records(texts, jobs))
    return path


# ---------------------------------------------------------------------------
# Index and search
# ---------------------------------------------------------------------------
@dataclass
class SampleHit:
    row: int
    sample: int
    sample_no: int
    score: float
    exact: bool


@dataclass
class SampleResult:
    hits: list[SampleHit]
    exact_total: int
    fuzzy_total: int
    fuzzy_threshold: float | None
    fuzzy_skipped: bool
    elapsed_ms: float


@dataclass
class SampleIndex:
    count: int = 0
    rows: array = field(default_factory=lambda: array("I"))
    sample_no: array = field(default_factory=lambda: array("H"))
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    size_in: array = field(default_factory=lambda: array("I"))
    size_out: array = field(default_factory=lambda: array("I"))
    exact_pair: dict = field(default_factory=lambda: defaultdict(list))
    exact_in: dict = field(default_factory=lambda: defaultdict(list))
    exact_out: dict = field(default_factory=lambda: defaultdict(list))
    values_pair: dict = field(default_factory=lambda: defaultdict(list))
    values_in: dict = field(default_factory=lambda: defaultdict(list))
    post_in: dict = field(default_factory=dict)
    post_out: dict = field(default_factory=dict)
    rows_with_samples: int = 0

    @classmethod
    def build(cls, records: Iterable[tuple[int, str | None, list]], count: int) -> "SampleIndex":
        index = cls(count=count)
        post_in, post_out = defaultdict(list), defaultdict(list)
        last_row = None
        for row, _rule, pairs in records:
            for number, (inp, out) in enumerate(pairs, 1):
                sid = len(index.rows)
                index.rows.append(row)
                index.sample_no.append(min(number, 65535))
                index.inputs.append(inp)
                index.outputs.append(out)
                ki, ko = exact_key(inp), exact_key(out)
                index.exact_pair[(ki, ko)].append(sid)
                index.exact_in[ki].append(sid)
                index.exact_out[ko].append(sid)
                if _VAR_ASSIGN.search(inp):
                    vi = values_key(inp)
                    index.values_pair[(vi, values_key(out))].append(sid)
                    index.values_in[vi].append(sid)
                ti = fuzzy_tokens(inp, MAX_INDEX_TOKENS)
                to = fuzzy_tokens(out, MAX_INDEX_TOKENS)
                gi, go = gram_hashes(ti), gram_hashes(to)
                index.size_in.append(len(gi))
                index.size_out.append(len(go))
                for g in gi:
                    post_in[g].append(sid)
                for g in go:
                    post_out[g].append(sid)
            if pairs and row != last_row:
                index.rows_with_samples += 1
                last_row = row
        index.post_in = {g: array("I", v) for g, v in post_in.items()}
        index.post_out = {g: array("I", v) for g, v in post_out.items()}
        del post_in, post_out
        index._finalise()
        for name in ("exact_pair", "exact_in", "exact_out", "values_pair", "values_in"):
            setattr(index, name, dict(getattr(index, name)))
        return index

    def _finalise(self) -> None:
        self.np_rows = np.frombuffer(self.rows, dtype=np.uint32).astype(np.int64)
        self.np_size_in = np.maximum(np.frombuffer(self.size_in, dtype=np.uint32), 1).astype(np.float32)
        self.np_size_out = np.maximum(np.frombuffer(self.size_out, dtype=np.uint32), 1).astype(np.float32)

    @property
    def samples(self) -> int:
        return len(self.rows)

    def _side(self, grams: set[int], post: dict, sizes) -> "np.ndarray | None":
        """Per-sample score: 0.7 * (query covered) + 0.3 * (sample covered), vectorised with bincount."""
        lists = [np.frombuffer(post[g], dtype=np.uint32) for g in grams if g in post]
        if not lists:
            return None
        counts = np.bincount(np.concatenate(lists), minlength=len(self.rows)).astype(np.float32)
        return counts * (0.7 / len(grams)) + 0.3 * counts / sizes

    def search(self, inp: str, out: str, allowed=None, row_limit: int | None = None) -> SampleResult:
        """``allowed`` is either a callable(row) -> bool or a boolean numpy mask indexed by problem row."""
        tic = time.perf_counter()
        inp, out = clean_query(inp), clean_query(out)
        limit = self.count if row_limit is None else min(row_limit, self.count)
        mask = allowed if isinstance(allowed, np.ndarray) else None
        func = allowed if callable(allowed) else None

        def ok(row: int) -> bool:
            if row >= limit:
                return False
            if mask is not None:
                return row < len(mask) and bool(mask[row])
            return func is None or func(row)

        ki, ko = exact_key(inp), exact_key(out)
        vi, vo = values_key(inp), values_key(out)
        if inp and out:
            exact_sids = self.exact_pair.get((ki, ko), []) + self.values_pair.get((vi, vo), [])
        elif inp:
            exact_sids = self.exact_in.get(ki, []) + self.values_in.get(vi, [])
        elif out:
            exact_sids = self.exact_out.get(ko, [])
        else:
            exact_sids = []
        exact: dict[int, int] = {}
        for sid in exact_sids:
            row = self.rows[sid]
            if ok(row) and row not in exact:
                exact[row] = sid
        exact_rows = sorted(exact)

        q_tokens = len(fuzzy_tokens(inp)) + len(fuzzy_tokens(out))
        fuzzy_skipped = q_tokens < MIN_FUZZY_TOKENS
        fuzzy_hits: list[tuple] = []
        fuzzy_total, threshold = 0, None
        if not fuzzy_skipped:
            gq_in = gram_hashes(fuzzy_tokens(inp)) if inp else set()
            gq_out = gram_hashes(fuzzy_tokens(out)) if out else set()
            si = self._side(gq_in, self.post_in, self.np_size_in) if gq_in else None
            so = self._side(gq_out, self.post_out, self.np_size_out) if gq_out else None
            w_in, w_out = (0.7, 0.3) if inp and out else ((1.0, 0.0) if inp else (0.0, 1.0))
            total = None
            for weight, part in ((w_in, si), (w_out, so)):
                if part is not None and weight:
                    total = part * weight if total is None else total + part * weight
            if total is not None:
                cand = np.nonzero(total >= FUZZY_FLOOR)[0]
                rows = self.np_rows[cand]
                keep = rows < limit
                if mask is not None:
                    inside = rows < len(mask)
                    keep &= inside
                    keep[inside] &= mask[rows[inside]]
                if exact:
                    keep &= ~np.isin(rows, np.fromiter(exact, dtype=np.int64, count=len(exact)))
                cand, rows = cand[keep], rows[keep]
                scores = np.round(total[cand].astype(np.float64), 6)
                if func is not None and len(cand):
                    keep = np.fromiter((func(int(r)) for r in rows), dtype=bool, count=len(rows))
                    cand, rows, scores = cand[keep], rows[keep], scores[keep]
                # best sample per problem
                order = np.lexsort((cand, -scores))
                rows_sorted = rows[order]
                _, first = np.unique(rows_sorted, return_index=True)
                best = order[first]
                fuzzy_total = len(best)
                b_cand, b_rows, b_scores = cand[best], rows[best], scores[best]
                size = np.zeros(len(best), dtype=np.float64)
                if gq_in:
                    size += self.np_size_in[b_cand]
                if gq_out:
                    size += self.np_size_out[b_cand]
                gap = np.abs(size - (len(gq_in) + len(gq_out)))
                rank = np.lexsort((b_rows, gap, -b_scores))[:FUZZY_LIMIT]
                fuzzy_hits = [(int(b_rows[k]), int(b_cand[k]), float(b_scores[k])) for k in rank]
                if fuzzy_total > FUZZY_LIMIT:
                    threshold = fuzzy_hits[-1][2]

        hits = [SampleHit(r, exact[r], self.sample_no[exact[r]], 1.0, True) for r in exact_rows[:EXACT_LIMIT]]
        hits += [SampleHit(r, sid, self.sample_no[sid], s, False) for r, sid, s in fuzzy_hits]
        return SampleResult(hits, len(exact_rows), fuzzy_total, threshold, fuzzy_skipped,
                            (time.perf_counter() - tic) * 1000)

    def fold_key(self, sid: int) -> tuple[str, str] | None:
        ki = exact_key(self.inputs[sid])
        if len(ki) < FOLD_MIN_CHARS:
            return None
        return ki, exact_key(self.outputs[sid])


class SampleService:
    """Owns the active SampleIndex; rebuilds in a background thread when problem data changes.

    While a rebuild runs, the previous index keeps serving: hot updates only append rows, and
    results are limited to rows that exist in the active data.
    """

    def __init__(self, cache_dir: Path | None = None, logger: Callable[[str], None] = print):
        self._cache_dir = cache_dir
        self._log = logger
        self._lock = threading.Lock()
        self._index: SampleIndex | None = None
        self._key: str | None = None
        self._target: str | None = None
        self._state = "empty"
        self._error: str | None = None
        self.generation = 0

    def activate(self, problems_sha256: str, texts: list[str], problems_path: Path | None = None) -> None:
        with self._lock:
            if problems_sha256 == self._key:
                # e.g. a rollback while a newer index was still building: keep the current one
                self._target, self._state = None, "ready"
                return
            if problems_sha256 == self._target:
                return
            self._target = problems_sha256
            self._state = "building"
        thread = threading.Thread(target=self._build, args=(problems_sha256, texts, problems_path),
                                  name="sample-index", daemon=True)
        thread.start()

    def _build(self, problems_sha256: str, texts: list[str], problems_path: Path | None) -> None:
        tic = time.perf_counter()
        try:
            path = cache_path(self._cache_dir or default_cache_dir(), problems_sha256)
            if not path.exists():
                self._log(f"[samples] extracting samples for {len(texts)} problems (cache miss)")
                write_cache(path, problems_sha256, build_records(texts))
            index = SampleIndex.build(read_cache(path, problems_sha256, len(texts)), len(texts))
            with self._lock:
                if self._target != problems_sha256:
                    return
                self._index, self._key, self._state, self._error = index, problems_sha256, "ready", None
                self._target = None
                self.generation += 1
            self._log(f"[samples] index ready: {index.samples} samples, {index.rows_with_samples} problems, "
                      f"{time.perf_counter() - tic:.1f}s")
        except Exception as error:  # keep serving the previous index
            with self._lock:
                if self._target == problems_sha256:
                    self._state, self._error, self._target = "error", repr(error), None
            self._log(f"[samples] index build failed: {error!r}")

    def current(self) -> SampleIndex | None:
        with self._lock:
            return self._index

    def snapshot(self) -> tuple[SampleIndex | None, int, str]:
        with self._lock:
            return self._index, self.generation, self._state

    def status(self) -> dict:
        with self._lock:
            index = self._index
            return {"state": self._state, "error": self._error, "generation": self.generation,
                    "samples": index.samples if index else 0,
                    "problems": index.rows_with_samples if index else 0,
                    "stale": self._target is not None and index is not None}


def problems_checksum(problems: list[dict]) -> str:
    """Checksum of the problems as written to JSONL; used when no file checksum is available."""
    digest = hashlib.sha256()
    for problem in problems:
        digest.update((json.dumps(problem, ensure_ascii=False) + "\n").encode("utf-8"))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _coverage(path: Path, problems_path: Path, sha: str) -> None:
    from collections import Counter

    sources, rules = [], Counter()
    with problems_path.open(encoding="utf-8") as stream:
        sources = [json.loads(line).get("source") or "?" for line in stream]
    total, hit = Counter(sources), Counter()
    samples = 0
    for row, rule, pairs in read_cache(path, sha, len(sources)):
        hit[sources[row]] += 1
        rules[rule] += 1
        samples += len(pairs)
    for name, n in total.most_common():
        print(f"  {name:14s} {hit[name]:6d}/{n:6d} = {hit[name] / n:6.1%}")
    print(f"  overall {sum(hit.values())}/{len(sources)} = {sum(hit.values()) / len(sources):.1%}, "
          f"samples={samples}, rules={dict(rules)}")


def main() -> None:
    import argparse

    from retrieval.retrieval_state import sha256_file

    parser = argparse.ArgumentParser(description="Extract and cache problem samples")
    parser.add_argument("inputs", nargs="+", type=Path, help="problems.jsonl files")
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="rebuild even if the cache exists")
    parser.add_argument("--stats", action="store_true", help="print coverage per source")
    args = parser.parse_args()
    for problems_path in args.inputs:
        tic = time.perf_counter()
        sha = sha256_file(problems_path)
        path = cache_path(args.cache_dir or default_cache_dir(), sha)
        if args.force and path.exists():
            path.unlink()
        ensure_cache(problems_path, sha, args.cache_dir, jobs=max(1, args.jobs))
        print(f"{problems_path}: {path} ({time.perf_counter() - tic:.1f}s)")
        if args.stats:
            _coverage(path, problems_path, sha)


if __name__ == "__main__":
    main()
