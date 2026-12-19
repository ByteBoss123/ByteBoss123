"""End-to-end run: leave-one-trip-out evaluation of the rules and ML detectors.

    python -m ded.pipeline --raw data/raw --out outputs

Protocol (no test-trip information reaches any tuned value):
  * Rules: for each held-out trip, the primary threshold is chosen on the other
    three trips (max F1, ties go to the higher threshold) and applied once.
  * ML:   for each held-out trip, the model is trained on the other three and
    its event threshold is fixed at 0.5 (not tuned on any test data).
The threshold sweeps written to pr_curves.csv are diagnostics, not headline numbers.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import ml
from .evaluate import latency, match, prf, score_trips
from .rules import BrakeParams, SwerveParams, params_dict, run_brake, run_swerve
from .signals import add_filtered, load_all

TARGETS = {
    "hard_brake": dict(run=run_brake, params=BrakeParams(), knob="on_thr",
                       grid=np.round(np.arange(2.0, 5.01, 0.25), 2)),
    "hard_swerve": dict(run=run_swerve, params=SwerveParams(), knob="lobe_thr",
                        grid=np.round(np.arange(0.15, 0.501, 0.025), 3)),
}
ML_TAU = 0.5
COMPANION_WINDOW = 8.0  # s, for triage notes


def _rules_eval(trips, filt, target, thr):
    cfg = TARGETS[target]
    p = replace(cfg["params"], **{cfg["knob"]: float(thr)})
    ms = [match(cfg["run"](filt[tr.trip_id], p), tr.events, target) for tr in trips]
    return ms, score_trips(ms, [tr.events for tr in trips], target)


def tune_threshold(trips, filt, target):
    best = None
    for thr in TARGETS[target]["grid"]:
        _, s = _rules_eval(trips, filt, target, thr)
        key = (s["f1"], thr)
        if best is None or key > best[0]:
            best = (key, thr)
    return float(best[1])


def triage_notes(m: pd.DataFrame, gt: pd.DataFrame, target: str) -> pd.DataFrame:
    fp = m[m.matched_event_id.isna()].copy()
    same = gt[gt.label == target]
    notes = []
    for _, d in fp.iterrows():
        dist = [min(abs(d.start - g.end), abs(g.start - d.end)) for _, g in same.iterrows()]
        near = min(dist) if dist else np.inf
        if d.fp_source == "unlabeled" and near <= COMPANION_WINDOW:
            notes.append(f"within {near:.1f}s of a labeled {target}: possible unlabeled companion maneuver")
        elif d.fp_source == "unlabeled":
            notes.append("unlabeled driving, no nearby labeled event")
        elif d.fp_source == "duplicate":
            notes.append("second detection on an already-matched event")
        else:
            notes.append(f"fired on a labeled {d.fp_source} event (confusion)")
    fp["triage_note"] = notes
    return fp


def run(raw: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    trips = load_all(raw)
    filt = {tr.trip_id: add_filtered(tr.signals) for tr in trips}
    ids = [tr.trip_id for tr in trips]

    metrics, det_rows, triage, curves, folds = {}, [], [], [], []

    for target in TARGETS:
        # ---------------- rules, leave-one-trip-out ----------------
        ms, lat = [], []
        for k, test in enumerate(trips):
            train = [tr for j, tr in enumerate(trips) if j != k]
            thr = tune_threshold(train, filt, target)
            (m,), s = _rules_eval([test], filt, target, thr)
            m["trip_id"], m["detector"], m["target"], m["threshold"] = test.trip_id, "rules", target, thr
            ms.append(m)
            lat.extend(latency(m, test.events))
            folds.append({"detector": "rules", "target": target, "test_trip": test.trip_id,
                          "threshold": thr, **s})
            triage.append(triage_notes(m, test.events, target).assign(trip_id=test.trip_id,
                                                                     detector="rules", target=target))
        s = score_trips(ms, [tr.events for tr in trips], target)
        s["latency_after_end_median_s"] = float(np.median(lat)) if lat else None
        s["latency_after_end_max_s"] = float(np.max(lat)) if lat else None
        metrics[f"rules/{target}"] = s
        det_rows.extend(ms)

        # diagnostic sweep (all trips, same structure)
        for thr in TARGETS[target]["grid"]:
            _, s2 = _rules_eval(trips, filt, target, thr)
            curves.append({"detector": "rules", "target": target, "threshold": float(thr), **s2})

        # ---------------- ML, leave-one-trip-out ----------------
        wins = {tid: ml.window_features(filt[tid]) for tid in ids}
        ys = {tr.trip_id: ml.label_windows(wins[tr.trip_id], tr.events, target) for tr in trips}
        probs = {}
        for k, test in enumerate(trips):
            tr_ids = [t for t in ids if t != test.trip_id]
            X = pd.concat([wins[t][ml.FEATURES] for t in tr_ids])
            y = np.concatenate([ys[t] for t in tr_ids])
            model = ml.make_model().fit(X, y)
            probs[test.trip_id] = model.predict_proba(wins[test.trip_id][ml.FEATURES])[:, 1]
        ms, lat = [], []
        for tr in trips:
            ev = ml.windows_to_events(wins[tr.trip_id], probs[tr.trip_id], ML_TAU)
            m = match(ev, tr.events, target)
            m["trip_id"], m["detector"], m["target"], m["threshold"] = tr.trip_id, "ml", target, ML_TAU
            ms.append(m)
            lat.extend(latency(m, tr.events))
            folds.append({"detector": "ml", "target": target, "test_trip": tr.trip_id,
                          "threshold": ML_TAU, **score_trips([m], [tr.events], target)})
            triage.append(triage_notes(m, tr.events, target).assign(trip_id=tr.trip_id,
                                                                   detector="ml", target=target))
        s = score_trips(ms, [tr.events for tr in trips], target)
        s["latency_after_end_median_s"] = float(np.median(lat)) if lat else None
        s["latency_after_end_max_s"] = float(np.max(lat)) if lat else None
        metrics[f"ml/{target}"] = s
        det_rows.extend(ms)
        for tau in np.round(np.arange(0.05, 0.96, 0.05), 2):   # out-of-fold probabilities
            mm = [match(ml.windows_to_events(wins[tr.trip_id], probs[tr.trip_id], tau), tr.events, target)
                  for tr in trips]
            curves.append({"detector": "ml", "target": target, "threshold": float(tau),
                           **score_trips(mm, [tr.events for tr in trips], target)})

    # ---------------- write artefacts ----------------
    sig = pd.concat([filt[t].assign(trip_id=t) for t in ids])
    sig.to_parquet(out / "signals.parquet", index=False)
    pd.concat([tr.events for tr in trips]).to_parquet(out / "ground_truth.parquet", index=False)
    dets = pd.concat(det_rows, ignore_index=True)
    dets.insert(0, "detection_id", [f"d{i:04d}" for i in range(len(dets))])
    dets.to_parquet(out / "detections.parquet", index=False)
    dets.to_csv(out / "detections.csv", index=False)
    pd.concat(triage, ignore_index=True).to_csv(out / "triage_queue.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "pr_curves.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "fold_results.csv", index=False)
    defaults = {t: params_dict(TARGETS[t]["params"]) for t in TARGETS}
    (out / "metrics.json").write_text(json.dumps(
        {"metrics": metrics, "rule_defaults": defaults, "ml_tau": ML_TAU,
         "n_trips": len(trips), "gt_counts": pd.concat([tr.events for tr in trips]).label.value_counts().to_dict()},
        indent=2, default=float))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    m = run(Path(a.raw), Path(a.out))
    for k, v in m.items():
        print(f"{k:20s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} "
              f"({v['tp']}/{v['detections']} det, {v['gt_events']} gt) "
              f"emit after maneuver end: median={v['latency_after_end_median_s']:.2f}s max={v['latency_after_end_max_s']:.2f}s")


if __name__ == "__main__":
    main()
