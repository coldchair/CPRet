"""Private JSON-lines worker; run with the isolated Paddle Python, never with vLLM."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import sys
import unicodedata

import numpy as np
from PIL import Image

from retrieval.ocr_text import boxes_to_text


def patch_paddlex_per_char():
    from paddlex.inference.models.text_recognition import processors

    def get_word_info(self, text, selection):
        valid_col = np.flatnonzero(selection)
        return [[ch] for ch in text], [[int(col)] for col in valid_col[:len(text)]], ["en&num"] * len(text)

    processors.CTCLabelDecode.get_word_info = get_word_info


def _ink_columns(gray, x0, y0, x1, y1):
    crop = gray[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if crop.size == 0 or int(crop.max()) - int(crop.min()) < 30:
        return None, 0.0
    hist = np.bincount(crop.ravel(), minlength=256).astype(float)
    total, cum, cum_mean = crop.size, np.cumsum(hist), np.cumsum(hist * np.arange(256))
    w0 = cum / total
    m0, m1 = cum_mean / np.maximum(cum, 1), (cum_mean[-1] - cum_mean) / np.maximum(total - cum, 1)
    threshold = int(np.argmax(w0 * (1 - w0) * (m0 - m1) ** 2))
    dark = crop <= threshold
    ink = dark if dark.mean() < 0.5 else ~dark
    bands, start = [], None
    rows = ink.any(axis=1)
    for i, value in enumerate(rows):
        if value and start is None:
            start = i
        elif not value and start is not None:
            bands.append((start, i))
            start = None
    if start is not None:
        bands.append((start, len(rows)))
    if not bands:
        return None, 0.0
    middle = len(rows) / 2
    a, b = min(bands, key=lambda band: 0 if band[0] <= middle < band[1]
               else min(abs(middle - band[0]), abs(middle - band[1])))
    return ink[a:b].any(axis=0), float(b - a)


def _groups(cols, min_blank):
    runs, start = [], None
    for i, value in enumerate(cols):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(cols)))
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= min_blank:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def _respace(chars, centers, cols, x0, glyph_h):
    if len(chars) < 2 or cols is None or glyph_h <= 0:
        return "".join(chars)
    groups = _groups(cols, 0.7 * glyph_h)
    if len(groups) < 2:
        return "".join(chars)

    def group_of(x):
        x -= x0
        return min(range(len(groups)), key=lambda g: 0 if groups[g][0] <= x < groups[g][1]
                   else min(abs(x - groups[g][0]), abs(x - groups[g][1] + 1)))

    out, last_g = [chars[0]], group_of(centers[0])
    for ch, x in zip(chars[1:], centers[1:]):
        if ch.isspace():
            if out[-1] != " ":
                out.append(" ")
            continue
        group = max(group_of(x), last_g)
        if group != last_g and out[-1] != " " and out[-1].isascii() and ch.isascii():
            out.append(" ")
        out.append(ch)
        last_g = group
    return "".join(out)


def line_items(result, gray=None):
    items = []
    texts, boxes = result["rec_texts"], result["rec_boxes"]
    words = result.get("text_word") or [None] * len(texts)
    regions = result.get("text_word_region") or [None] * len(texts)
    for text, box, word, region in zip(texts, boxes, words, regions):
        x0, y0, x1, y1 = map(int, box)
        if gray is not None and word and region and len(word) == len(region):
            chars = [w[0] if isinstance(w, (list, tuple)) else w for w in word]
            if "".join(chars) == text:
                chars = [unicodedata.normalize("NFKC", ch) or ch for ch in chars]
                centers = [float(np.mean([p[0] for p in poly])) for poly in region]
                cols, glyph_h = _ink_columns(gray, x0, y0, x1, y1)
                text = _respace(chars, centers, cols, x0, glyph_h)
        items.append((text, float(x0), float(y0), float(x1), float(y1)))
    return items


def main():
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1, encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        model_dir = Path(os.environ["OCR_MODEL_DIR"])
        det, rec = model_dir / "PP-OCRv5_mobile_det", model_dir / "PP-OCRv5_mobile_rec"
        if not det.is_dir() or not rec.is_dir():
            raise ValueError("missing local OCR models")
        import paddle
        from paddleocr import PaddleOCR

        paddle.set_device("cpu")
        paddle.set_flags({"FLAGS_use_mkldnn": True})
        patch_paddlex_per_char()
        engine = PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det", text_recognition_model_name="PP-OCRv5_mobile_rec",
            text_detection_model_dir=str(det), text_recognition_model_dir=str(rec),
            use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
            device="cpu", cpu_threads=int(os.environ.get("OCR_THREADS", "4")), return_word_box=True)
        protocol.write(json.dumps({"ready": True}) + "\n")
    except Exception:
        protocol.write(json.dumps({"ready": False}) + "\n")
        return 1
    for line in sys.stdin.buffer:
        try:
            payload = json.loads(line)
            with Image.open(io.BytesIO(base64.b64decode(payload["image"], validate=True))) as image:
                rgb = np.asarray(image.convert("RGB"))
                gray = np.asarray(image.convert("L")) if payload["mode"] == "sample" else None
            result = engine.predict(rgb[:, :, ::-1].copy())[0]
            text = boxes_to_text(line_items(result, gray))
            if len(text) > 100000:
                raise ValueError("too much text")
            reply = {"text": text}
        except Exception:
            reply = {"error": "ocr_failed"}
        protocol.write(json.dumps(reply, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
