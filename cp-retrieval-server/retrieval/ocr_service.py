"""Bounded, CPU-only OCR worker isolated from the retrieval Python environment."""
from __future__ import annotations

import atexit
import base64
import io
import json
import os
from pathlib import Path
import selectors
import subprocess
import threading
import time
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
MAX_IMAGE_SIDE = 12000
MAX_TEXT_CHARS = 100000
MAX_REPLY_BYTES = MAX_TEXT_CHARS * 12 + 4096
FORMATS = {"PNG", "JPEG", "WEBP"}


class OcrError(Exception):
    def __init__(self, code: str, status: int = 400):
        super().__init__(code)
        self.code, self.status = code, status


def prepare_image(stream) -> bytes:
    data = stream.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise OcrError("ocr_image_too_large", 413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in FORMATS or getattr(image, "n_frames", 1) != 1:
                    raise OcrError("ocr_invalid_image")
                w, h = image.size
                if w * h > MAX_IMAGE_PIXELS or max(w, h) > MAX_IMAGE_SIDE:
                    raise OcrError("ocr_image_too_large", 413)
                if min(w, h) < 8:
                    raise OcrError("ocr_invalid_image")
                image.load()
                image = ImageOps.exif_transpose(image).convert("RGBA")
                background = Image.new("RGB", image.size, "white")
                background.paste(image, mask=image.getchannel("A"))
                output = io.BytesIO()
                background.save(output, format="PNG")
                return output.getvalue()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise OcrError("ocr_image_too_large", 413) from error
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
        raise OcrError("ocr_invalid_image") from error


class OcrService:
    def __init__(self, python: str, model_dir: str, *, timeout: float = 30, startup_timeout: float = 90,
                 threads: int = 4):
        self.python, self.model_dir = python, str(Path(model_dir).resolve())
        self.timeout, self.startup_timeout, self.threads = timeout, startup_timeout, threads
        self._lock = threading.Lock()
        self._process = None
        self._buffer = b""
        atexit.register(self.close)

    def _reply(self, timeout):
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self._process.stdout, selectors.EVENT_READ)
            while b"\n" not in self._buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise OcrError("ocr_timeout", 504)
                chunk = os.read(self._process.stdout.fileno(), 65536)
                if not chunk:
                    raise OcrError("ocr_unavailable", 503)
                self._buffer += chunk
                if len(self._buffer) > MAX_REPLY_BYTES:
                    raise OcrError("ocr_failed", 502)
        line, self._buffer = self._buffer.split(b"\n", 1)
        try:
            reply = json.loads(line)
            if not isinstance(reply, dict):
                raise ValueError("invalid reply")
            return reply
        except (ValueError, UnicodeDecodeError) as error:
            raise OcrError("ocr_failed", 502) from error

    def _start(self):
        if self._process is not None and self._process.poll() is None:
            return
        self._stop()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OCR_MODEL_DIR=self.model_dir,
                   OCR_THREADS=str(self.threads), OMP_NUM_THREADS=str(self.threads),
                   OPENBLAS_NUM_THREADS=str(self.threads), PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True")
        self._process = subprocess.Popen(
            [self.python, "-u", "-m", "retrieval.ocr_worker"],
            cwd=Path(__file__).resolve().parents[1], env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        if self._reply(self.startup_timeout).get("ready") is not True:
            raise OcrError("ocr_unavailable", 503)

    def _send(self, payload, timeout):
        deadline = time.monotonic() + timeout
        fd = self._process.stdin.fileno()
        os.set_blocking(fd, False)
        view = memoryview(payload)
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_WRITE)
            while view:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise OcrError("ocr_timeout", 504)
                try:
                    view = view[os.write(fd, view):]
                except BlockingIOError:
                    continue
        return max(0, deadline - time.monotonic())

    def recognise(self, image: bytes, mode: str) -> str:
        if not self._lock.acquire(blocking=False):
            raise OcrError("ocr_busy", 503)
        try:
            self._start()
            payload = json.dumps({"image": base64.b64encode(image).decode("ascii"), "mode": mode}).encode() + b"\n"
            remaining = self._send(payload, self.timeout)
            reply = self._reply(remaining)
            text = reply.get("text")
            if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS or reply.get("error"):
                raise OcrError("ocr_failed", 502)
            if not text.strip():
                raise OcrError("ocr_empty", 422)
            return text
        except OcrError as error:
            if error.code != "ocr_empty":
                self._stop()
            raise
        except (OSError, ValueError) as error:
            self._stop()
            raise OcrError("ocr_unavailable", 503) from error
        finally:
            self._lock.release()

    def _stop(self):
        process, self._process = self._process, None
        self._buffer = b""
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            for handle in (process.stdin, process.stdout):
                if handle:
                    handle.close()

    def close(self):
        with self._lock:
            self._stop()
