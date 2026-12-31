"""HTTP service: POST a receipt image, get back company/date/address/total.

Modes (EXTRACT_MODE):
  ocr      : RapidOCR (PP-OCRv3, ONNX) -> rule extractor          [default, CPU-only]
  vlm      : vision-language model on the image                    (needs VLM_* env)
  cascade  : OCR + rules first; any field the rules leave empty is filled by the VLM

Operational endpoints: /healthz (liveness), /readyz (models loaded), /metrics (Prometheus).
"""
from __future__ import annotations

import asyncio
import io
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from .extract import FIELDS, extract_fields
from .ocr import RapidOCREngine, group_rows

MODE = os.environ.get("EXTRACT_MODE", "ocr")
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "2"))
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(8 * 1024 * 1024)))

REQS = Counter("docextract_requests_total", "Extraction requests", ["mode", "status"])
LAT = Histogram("docextract_request_seconds", "End-to-end extraction latency", ["mode"],
                buckets=(0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30))
STAGE = Histogram("docextract_stage_seconds", "Per-stage latency", ["stage"],
                  buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13))
EMPTY = Counter("docextract_empty_field_total",
                "Fields returned empty -- a label-free quality signal for alerting", ["field"])
INFLIGHT = Gauge("docextract_inflight", "Requests currently being processed")
QUEUED = Gauge("docextract_queued", "Requests waiting for a worker slot")

_state: dict = {"ready": False}
_sem = asyncio.Semaphore(MAX_CONCURRENCY)


def _load():
    if MODE in ("ocr", "cascade"):
        _state["ocr"] = RapidOCREngine()
        # warm-up so the first real request doesn't pay ONNX session init
        _state["ocr"](Image.new("RGB", (64, 64), "white"))
    if MODE in ("vlm", "cascade"):
        from .vlm import VLMExtractor
        _state["vlm"] = VLMExtractor()
    _state["ready"] = True


@asynccontextmanager
async def lifespan(_app):
    await asyncio.to_thread(_load)
    yield


app = FastAPI(title="docextract", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    if not _state["ready"]:
        raise HTTPException(503, "loading")
    return {"status": "ready", "mode": MODE}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _run(img: Image.Image) -> dict:
    out = {f: "" for f in FIELDS}
    if MODE in ("ocr", "cascade"):
        t = time.perf_counter()
        toks = _state["ocr"](img)
        STAGE.labels("ocr").observe(time.perf_counter() - t)
        t = time.perf_counter()
        out = extract_fields(group_rows(toks))
        STAGE.labels("rules").observe(time.perf_counter() - t)
    if MODE == "vlm" or (MODE == "cascade" and any(not out[f] for f in FIELDS)):
        t = time.perf_counter()
        v = _state["vlm"](img)
        STAGE.labels("vlm").observe(time.perf_counter() - t)
        out = {f: (out[f] or v.get(f, "")) for f in FIELDS}
    return out


@app.post("/extract")
async def extract(file: UploadFile = File(...)):  # noqa: B008 -- FastAPI idiom
    if not _state["ready"]:
        REQS.labels(MODE, "not_ready").inc()
        raise HTTPException(503, "loading")
    data = await file.read()
    if len(data) > MAX_BYTES:
        REQS.labels(MODE, "too_large").inc()
        raise HTTPException(413, "file too large")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        REQS.labels(MODE, "bad_image").inc()
        raise HTTPException(415, "not a readable image") from None
    t0 = time.perf_counter()
    QUEUED.inc()
    async with _sem:  # bound CPU-heavy OCR so a burst queues instead of thrashing
        QUEUED.dec()
        INFLIGHT.inc()
        try:
            fields = await asyncio.to_thread(_run, img)
        except Exception as e:  # surface as 502, count it
            REQS.labels(MODE, "error").inc()
            raise HTTPException(502, f"extraction failed: {type(e).__name__}") from e
        finally:
            INFLIGHT.dec()
    dt = time.perf_counter() - t0
    LAT.labels(MODE).observe(dt)
    REQS.labels(MODE, "ok").inc()
    for f in FIELDS:
        if not fields[f]:
            EMPTY.labels(f).inc()
    return {"fields": fields, "mode": MODE, "seconds": round(dt, 3)}
