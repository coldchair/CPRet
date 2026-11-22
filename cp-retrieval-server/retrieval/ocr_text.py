"""Reading order and conservative sample-label parsing for screenshot OCR."""
from __future__ import annotations

import re
import unicodedata


def _gaps(intervals):
    intervals = sorted(intervals)
    best, cut, end = 0.0, None, intervals[0][1]
    for a, b in intervals[1:]:
        if a - end > best:
            best, cut = a - end, (a + end) / 2
        end = max(end, b)
    return best, cut


def _xy_cut(items, depth=0):
    if len(items) < 2 or depth > 40:
        return [items]
    h = sorted(it[4] - it[2] for it in items)[len(items) // 2] or 1.0
    gy, cy = _gaps([(it[2], it[4]) for it in items])
    gx, cx = _gaps([(it[1], it[3]) for it in items])
    score_y, score_x = gy / (0.9 * h), gx / ((4.0 if gy <= 0 else 2.0) * h)
    if max(score_x, score_y) <= 1:
        return [items]
    key, cut = ((lambda it: (it[1] + it[3]) / 2), cx) if score_x > score_y else (
        (lambda it: (it[2] + it[4]) / 2), cy)
    first, second = [it for it in items if key(it) < cut], [it for it in items if key(it) >= cut]
    if not first or not second:
        return [items]
    return _xy_cut(first, depth + 1) + _xy_cut(second, depth + 1)


def _lines(items):
    lines = []
    for it in sorted(items, key=lambda it: ((it[2] + it[4]) / 2, it[1])):
        cy, h = (it[2] + it[4]) / 2, max(1.0, it[4] - it[2])
        if lines:
            last = lines[-1]
            ly0, ly1 = min(x[2] for x in last), max(x[4] for x in last)
            if ly0 - 0.1 * h <= cy <= ly1 + 0.1 * h and abs(cy - (ly0 + ly1) / 2) < 0.6 * max(h, ly1 - ly0):
                last.append(it)
                continue
        lines.append([it])
    out = []
    for line in lines:
        line.sort(key=lambda it: it[1])
        parts = [line[0][0]]
        for cur in line[1:]:
            cjk = not parts[-1][-1:].isascii() and not cur[0][:1].isascii()
            parts.append(("" if cjk else " ") + cur[0])
        out.append("".join(parts))
    return out


def boxes_to_text(items) -> str:
    items = [it for it in items if it[0].strip()]
    return "\n".join(line for block in _xy_cut(items) for line in _lines(block)) if items else ""


_NUM = r"\s*(?:#\s*)?[0-9０-９]*\s*"
_TAIL = r"\s*(?:copy|复制|コピー|copied)?\s*[:：]?"
_IN = re.compile(
    rf"^\s*(?:(?:sample|example)\s*[il1]nputs?{_NUM}|[il1]nputs?{_NUM}|标准输入|输入(?:样例|数据)?{_NUM}"
    rf"|样例输入{_NUM}|入力例{_NUM}|入力{_NUM}|stdin){_TAIL}(?P<rest>.*)$", re.I)
_OUT = re.compile(
    rf"^\s*(?:(?:sample|example)\s*[o0]utputs?{_NUM}|[o0]utputs?{_NUM}|标准输出|输出(?:样例|数据)?{_NUM}"
    rf"|样例输出{_NUM}|出力例{_NUM}|出力{_NUM}|stdout){_TAIL}(?P<rest>.*)$", re.I)
_STOP = re.compile(r"^\s*(?:(?:explanation|notes?|hint|constraints?|example\s*\d+|sample\s*\d+)\b"
                   r"|说明|提示|解释|样例解释|输入输出样例)", re.I)
_JUNK = re.compile(r"^\s*(?:copy|复制|コピー|copied|examples?\s*\d*\s*:?|输入输出样例|样例\s*\d*)\s*$", re.I)
_LEAD_BTN = re.compile(r"^\s*(?:复制|copy|コピー|copied)\s*(?=\S)", re.I)


def _label(line):
    line = _LEAD_BTN.sub("", line)
    for side, rx in (("in", _IN), ("out", _OUT)):
        match = rx.match(line)
        if match:
            rest = match.group("rest").strip()
            label = line[:len(line) - len(match.group("rest"))]
            if len(label.strip()) <= 24 and (not rest or ":" in label or "：" in label):
                return side, rest
    return None


def split_sample_text(text: str) -> tuple[str, str, bool]:
    lines = unicodedata.normalize("NFKC", text).replace("\r", "").split("\n")
    blocks, current = {}, None
    for line in lines:
        label = _label(line)
        if label:
            side, rest = label
            if side in blocks:
                if side == "in":
                    break
                current = None
                continue
            current = side
            blocks[side] = [rest] if rest else []
            continue
        if current and _STOP.match(line) and blocks.get(current):
            if current == "out":
                break
            current = None
            continue
        if _JUNK.match(line):
            continue
        if current:
            blocks[current].append(line)
    if blocks:
        return "\n".join(blocks.get("in", [])).strip("\n"), "\n".join(blocks.get("out", [])).strip("\n"), True
    return "\n".join(ln for ln in lines if not _JUNK.match(ln)).strip("\n"), "", False
