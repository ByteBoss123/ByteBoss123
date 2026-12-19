"""Check the C++ onboard port against the Python reference on every trip and
several threshold settings. Writes outputs/parity_report.json.

    python -m ded.parity --bin cpp/build/detector_cli
"""
from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .rules import BrakeParams, SwerveParams, run_brake, run_swerve
from .signals import add_filtered, load_all

SETTINGS = [
    {"brake.on_thr": 3.0, "swerve.lobe_thr": 0.25},   # defaults
    {"brake.on_thr": 3.75, "swerve.lobe_thr": 0.30},  # LOTO-tuned values
    {"brake.on_thr": 2.0, "swerve.lobe_thr": 0.15},   # permissive: many events
]


def run_cpp(binary: str, csv: Path, setting: dict) -> pd.DataFrame:
    args = [binary, str(csv)] + [f"{k}={v}" for k, v in setting.items()]
    out = subprocess.run(args, check=True, capture_output=True, text=True).stdout
    from io import StringIO
    return pd.read_csv(StringIO(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--bin", default="cpp/build/detector_cli")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    out = Path(a.out)
    cin = out / "cpp_in"
    cin.mkdir(parents=True, exist_ok=True)

    report, n_events, max_dev, all_ok = [], 0, 0.0, True
    for tr in load_all(a.raw):
        csv = cin / f"trip_{tr.trip_id}.csv"
        tr.signals[["t", "ax", "ay", "gz"]].to_csv(csv, index=False, float_format="%.17g")
        f = add_filtered(tr.signals)
        for st in SETTINGS:
            bp = replace(BrakeParams(), on_thr=st["brake.on_thr"])
            sp = replace(SwerveParams(), lobe_thr=st["swerve.lobe_thr"])
            py = pd.concat([run_brake(f, bp).assign(detector="hard_brake"),
                            run_swerve(f, sp).assign(detector="hard_swerve")])
            cc = run_cpp(a.bin, csv, st)
            ok = True
            for det in ("hard_brake", "hard_swerve"):
                p = py[py.detector == det].sort_values("start").reset_index(drop=True)
                c = cc[cc.detector == det].sort_values("start").reset_index(drop=True)
                if len(p) != len(c):
                    ok = False
                    continue
                if len(p):
                    dev = float(np.abs(p[["start", "end", "emit_t", "score"]].to_numpy()
                                       - c[["start", "end", "emit_t", "score"]].to_numpy()).max())
                    max_dev = max(max_dev, dev)
                    ok &= dev < 1e-5
                n_events += len(p)
            all_ok &= ok
            report.append({"trip": tr.trip_id, **st, "py_events": len(py), "cpp_events": len(cc), "match": ok})

    res = {"all_match": bool(all_ok), "events_compared": n_events, "max_abs_deviation": max_dev,
           "cases": report}
    (out / "parity_report.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
