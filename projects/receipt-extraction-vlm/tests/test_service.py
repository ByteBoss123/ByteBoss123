"""API tests against the real app (real RapidOCR model, real SROIE image if present)."""
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from PIL import Image

from docextract.service import app

SAMPLE = os.path.join(os.environ.get("SROIE_DIR", "/root/ICDAR-2019-SROIE/data"), "img", "002.jpg")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_probes(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["status"] == "ready"


def test_rejects_non_image(client):
    r = client.post("/extract", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 415


def test_blank_image_returns_empty_fields(client):
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), "white").save(buf, format="PNG")
    r = client.post("/extract", files={"file": ("b.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    assert set(r.json()["fields"]) == {"company", "date", "address", "total"}


@pytest.mark.skipif(not os.path.exists(SAMPLE), reason="SROIE sample not available")
def test_real_receipt(client):
    with open(SAMPLE, "rb") as f:
        r = client.post("/extract", files={"file": ("r.jpg", f.read(), "image/jpeg")})
    f = r.json()["fields"]
    assert f["total"] == "33.90"
    assert "D.I.Y" in f["company"]


def test_metrics_exposed(client):
    body = client.get("/metrics").text
    assert "docextract_request_seconds_bucket" in body
    assert "docextract_empty_field_total" in body
