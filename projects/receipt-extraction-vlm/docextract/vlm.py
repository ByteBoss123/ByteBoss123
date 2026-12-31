"""Vision-language-model extractor: sends the receipt image itself to a VLM and
asks for the four fields as JSON.

Backends (selected by VLM_BACKEND):
  openai    : any OpenAI-compatible /v1/chat/completions endpoint, e.g. vLLM or
              SGLang serving Qwen/Qwen2.5-VL-3B-Instruct (VLM_BASE_URL, VLM_MODEL)
  anthropic : Anthropic Messages API (ANTHROPIC_API_KEY, VLM_MODEL)
  bedrock   : Amazon Bedrock Converse API (AWS credentials, VLM_MODEL = model id)

The same prompt and the same JSON parsing are used for every backend, so results
are comparable to the offline notebook run (notebooks/vlm_eval_colab.ipynb).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re

from PIL import Image

FIELDS = ("company", "date", "address", "total")

PROMPT = (
    "You are extracting key fields from a scanned retail receipt.\n"
    "Return ONLY a JSON object with exactly these keys:\n"
    '  "company": the seller/business name as printed at the top,\n'
    '  "date": the transaction date exactly as printed,\n'
    '  "address": the seller address as printed (all lines joined with spaces),\n'
    '  "total": the final amount paid, digits and decimal point only (e.g. "33.90").\n'
    "Copy text exactly as printed. Use an empty string for any field you cannot find. "
    "Do not guess."
)


def parse_fields(text: str) -> dict:
    """Pull the first JSON object out of a model reply; tolerate code fences."""
    m = re.search(r"\{.*\}", text or "", re.S)
    out = {f: "" for f in FIELDS}
    if not m:
        return out
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return out
    for f in FIELDS:
        v = d.get(f, "")
        out[f] = "" if v is None else str(v).strip()
    return out


def _jpeg_b64(img: Image.Image, max_side: int = 1600) -> str:
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


class VLMExtractor:
    def __init__(self, backend: str | None = None, model: str | None = None, timeout: float = 60):
        self.backend = backend or os.environ.get("VLM_BACKEND", "openai")
        self.model = model or os.environ.get("VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.timeout = timeout

    def __call__(self, img: Image.Image) -> dict:
        return parse_fields(getattr(self, f"_{self.backend}")(img))

    def _openai(self, img):
        import httpx
        base = os.environ["VLM_BASE_URL"].rstrip("/")
        body = {
            "model": self.model, "temperature": 0, "max_tokens": 300,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(img)}"}},
                {"type": "text", "text": PROMPT}]}],
        }
        r = httpx.post(f"{base}/v1/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def _anthropic(self, img):
        import httpx
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            json={"model": self.model, "max_tokens": 300, "temperature": 0,
                  "messages": [{"role": "user", "content": [
                      {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                   "data": _jpeg_b64(img)}},
                      {"type": "text", "text": PROMPT}]}]},
            timeout=self.timeout)
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])

    def _bedrock(self, img):
        import boto3
        buf = io.BytesIO()
        im = img.convert("RGB")
        im.thumbnail((1600, 1600))
        im.save(buf, format="JPEG", quality=90)
        client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))
        r = client.converse(
            modelId=self.model,
            messages=[{"role": "user", "content": [
                {"image": {"format": "jpeg", "source": {"bytes": buf.getvalue()}}},
                {"text": PROMPT}]}],
            inferenceConfig={"maxTokens": 300, "temperature": 0})
        return "".join(c.get("text", "") for c in r["output"]["message"]["content"])
