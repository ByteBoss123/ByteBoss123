"""Score OCR + rules and the VLM on the same held-out receipts, with a paired bootstrap on the gap."""
import argparse
import json
from pathlib import Path

import numpy as np

from docextract.extract import extract_fields
from docextract.metrics import field_scores

FIELDS = ("company", "date", "address", "total")
SLICES = ("rotate4", "blur1.5", "lowres3x", "jpeg10")


def score(pred, gold, ids):
    return np.array([[field_scores(f, pred[i].get(f, ""), gold[i].get(f, ""))[0] for f in FIELDS] for i in ids])


def row(m):
    return {**{f: round(float(v), 3) for f, v in zip(FIELDS, m.mean(0))}, "mean": round(float(m.mean()), 3),
            "all_four": round(float(m.all(1).mean()), 3), "receipts": len(m)}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="sroie/data")
    x = a.parse_args()
    ids = json.loads(Path("split.json").read_text())["test"]
    gold = {i: json.loads(Path(f"{x.data}/key/{i}.json").read_text()) for i in ids}
    vlm = json.loads(Path("results/vlm/llama4-scout_clean.json").read_text())
    V, out = score(vlm, gold, ids), {}
    out["vlm"] = row(V)
    ocr = Path("results/ocr_rows.jsonl")
    if ocr.exists():
        rows = {r["id"]: r["rows"] for r in map(json.loads, ocr.read_text().splitlines())}
        if set(ids) <= set(rows):
            R = score({i: extract_fields(rows[i]) for i in ids}, gold, ids)
            out["ocr_rules"] = row(R)
            rng = np.random.default_rng(0)
            d = [(V[k] - R[k]).mean() for k in (rng.integers(0, len(ids), len(ids)) for _ in range(2000))]
            out["gain_ci95"] = [round(float(q), 3) for q in np.percentile(d, [2.5, 97.5])]
    for s in SLICES:
        p = json.loads(Path(f"results/vlm/llama4-scout_{s}.json").read_text())
        k = [i for i in ids if i in p]
        out[f"vlm_{s}"] = row(score(p, gold, k))
        out[f"vlm_clean_same_{len(k)}"] = row(score(vlm, gold, k))
    Path("results/report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
