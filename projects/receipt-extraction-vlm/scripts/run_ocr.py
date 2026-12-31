"""Read every test receipt with RapidOCR and save the text rows (one JSON line per receipt; restartable)."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

_engine = None


def rows(path):
    global _engine
    from docextract.ocr import RapidOCREngine, group_rows
    _engine = _engine or RapidOCREngine()
    return Path(path).stem, group_rows(_engine(Image.open(path)))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="sroie/data")
    a.add_argument("--out", default="results/ocr_rows.jsonl")
    a.add_argument("--workers", type=int, default=2)
    x = a.parse_args()
    out = Path(x.out)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [f"{x.data}/img/{i}.jpg" for i in json.loads(Path("split.json").read_text())["test"] if i not in done]
    with ProcessPoolExecutor(x.workers) as ex, out.open("a") as f:
        for i, r in ex.map(rows, todo):
            f.write(json.dumps({"id": i, "rows": r}) + "\n")
            f.flush()
