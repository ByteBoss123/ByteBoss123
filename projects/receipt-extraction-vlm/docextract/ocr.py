"""OCR engines that turn a receipt image into reading-order text rows.

Two engines with the same interface:
  - RapidOCREngine: PP-OCRv3 DBNet text detector + recognizer, ONNX Runtime (CPU)
  - TesseractEngine: Tesseract 5 LSTM, word-level boxes

Each returns a list of Token(text, x0, y0, x1, y1, conf); group_rows() turns tokens
into rows by vertical overlap, which is what the field extractor consumes.
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass

from PIL import Image

# Some scans are 35 MP (4961x7016). The detector's memory grows with pixel count, so
# cap the longest side; 2000 px keeps receipt text well above recognizer resolution.
MAX_SIDE = 2000


def _cap(img: Image.Image) -> Image.Image:
    if max(img.size) > MAX_SIDE:
        img = img.copy()
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


@dataclass
class Token:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 1.0

    def to_dict(self):
        return asdict(self)


class RapidOCREngine:
    name = "rapidocr"

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self._ocr = RapidOCR()
        # ONNX Runtime sessions are thread-safe for inference, but RapidOCR keeps
        # some per-call state; serialise calls per engine instance to be safe.
        self._lock = threading.Lock()

    def __call__(self, img: Image.Image) -> list[Token]:
        import numpy as np
        img = _cap(img)
        arr = np.asarray(img.convert("RGB"))[:, :, ::-1]  # RGB -> BGR
        with self._lock:
            res, _ = self._ocr(arr)
        out = []
        for box, text, conf in res or []:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            out.append(Token(text, min(xs), min(ys), max(xs), max(ys), float(conf)))
        return out


class TesseractEngine:
    name = "tesseract"

    def __call__(self, img: Image.Image) -> list[Token]:
        import pytesseract
        img = _cap(img)
        d = pytesseract.image_to_data(img.convert("L"), lang="eng", config="--psm 4",
                                      output_type=pytesseract.Output.DICT)
        out = []
        for i, text in enumerate(d["text"]):
            text = text.strip()
            conf = float(d["conf"][i])
            if not text or conf < 0:
                continue
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            out.append(Token(text, x, y, x + w, y + h, conf / 100.0))
        return out


ENGINES = {"rapidocr": RapidOCREngine, "tesseract": TesseractEngine}


def group_rows(tokens: list[Token]) -> list[str]:
    """Cluster tokens into text rows: a token joins a row when its vertical
    centre falls inside the row's band. Rows are ordered top-to-bottom and
    tokens left-to-right within a row."""
    rows: list[list[Token]] = []
    for t in sorted(tokens, key=lambda t: (t.y0 + t.y1) / 2):
        cy = (t.y0 + t.y1) / 2
        for row in rows:
            top = min(r.y0 for r in row)
            bot = max(r.y1 for r in row)
            h = bot - top
            if top + 0.2 * h <= cy <= bot - 0.2 * h:
                row.append(t)
                break
        else:
            rows.append([t])
    return [" ".join(t.text for t in sorted(r, key=lambda t: t.x0)) for r in rows]
