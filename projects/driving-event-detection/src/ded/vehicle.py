"""Vehicle-frame evaluation on comma2k19 (real highway driving, CAN + IMU).

    python -m ded.vehicle --data data/comma2k19 --out outputs

1. Mount and grade compensation: the IMU's forward axis carries an offset from
   mount pitch, plus a slowly changing gravity component from road grade.
   Baseline: offset estimated over each segment's first 10 s against
   CAN-derived acceleration, then frozen. Fused: the offset keeps tracking
   (IMU minus CAN) through a first-order low-pass with time constant tau, so
   braking transients come from the IMU and only the slow drift from CAN.
   tau is chosen on half of the drives and reported on the other half.
2. Agreement: compensated IMU longitudinal acceleration vs the derivative of
   CAN wheel speed for the rest of each segment.
3. False alarms on normal driving: the hard-brake and hard-swerve detectors
   at the thresholds tuned on the labeled dataset, run over all segments.
   In vehicle frame the brake detector uses signed deceleration, so hard
   acceleration can no longer trigger it.
4. Cross-sensor check: IMU-based braking detections vs reference braking
   episodes found in CAN wheel speed alone, swept over thresholds.
There are no human labels in comma2k19, so step 4 measures agreement with
a second sensor, not accuracy against triaged ground truth.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import prf
from .rules import BrakeParams, SwerveParams, run_brake, run_swerve
from .signals import butter2_lowpass, causal_filter

FS = 25.0
CAL_S = 10.0
TUNED_BRAKE = 3.75   # median LOTO-tuned value on the labeled dataset
TUNED_SWERVE = 0.30
TOL = 0.5
TAU_GRID = [5.0, 10.0, 20.0, 40.0]
SWEEP = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
TUNE_THRESHOLDS = [1.25, 1.5, 1.75, 2.0]


def drive_of(segment_id: str) -> str:
    return segment_id.rsplit("/", 1)[0]


def apply_tracking(df: pd.DataFrame, tau: float | None) -> pd.DataFrame:
    """Re-derive a_long with a bias that tracks (IMU - CAN) after calibration.
    tau=None keeps the frozen first-10-s bias. Causal, O(1) state per stream."""
    if tau is None:
        return df
    alpha = np.exp(-(1 / FS) / tau)
    parts = []
    for _, g in df.groupby("segment_id", sort=True):
        g = g.copy()
        raw = (g.a_long + g.mount_bias).to_numpy()
        can = g.a_can.to_numpy()
        cal = g.is_cal.to_numpy()
        b = float(g.mount_bias.iloc[0])
        out = np.empty(len(g))
        for i in range(len(g)):
            out[i] = raw[i] - b
            if not cal[i]:
                b = alpha * b + (1 - alpha) * (raw[i] - can[i])
        g["a_long"] = out
        g["decel_imu"] = np.clip(-out, 0, None)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    b, a = butter2_lowpass(1.0)
    out = []
    for sid, g in df.groupby("segment_id", sort=True):
        g = g.copy()
        v = causal_filter(g.speed_can.to_numpy(), b, a)
        g["a_can"] = np.gradient(v, 1 / FS)
        ax = causal_filter(g.ax_imu.to_numpy(), b, a)
        n_cal = int(CAL_S * FS)
        bias = float(np.median(ax[5:n_cal] - g.a_can.to_numpy()[5:n_cal]))
        g["a_long"] = ax - bias
        g["mount_bias"] = bias
        g["a_long_frozen"] = g["a_long"]
        g["gz_f"] = causal_filter(g.yaw_imu.to_numpy(), b, a)
        ay = causal_filter(g.ay_imu.to_numpy(), b, a)
        g["a_lat"] = ay - float(np.median(ay[5:n_cal]))   # lateral, mount offset removed
        g["is_cal"] = np.arange(len(g)) < n_cal
        g["decel_imu"] = np.clip(-g.a_long, 0, None)
        g["decel_can"] = np.clip(-g.a_can, 0, None)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def _brake(g, col, thr, yaw_col="gz_f"):
    f = pd.DataFrame({"t": g.t.to_numpy(), "ah_f": g[col].to_numpy(), "gz_f": g[yaw_col].to_numpy()})
    return run_brake(f, replace(BrakeParams(), on_thr=thr))


def _match_count(det: pd.DataFrame, ref: pd.DataFrame) -> int:
    used, tp = set(), 0
    for _, d in det.sort_values("score", ascending=False).iterrows():
        for j, r in ref.iterrows():
            if j not in used and d.start <= r.end + TOL and r.start <= d.end + TOL:
                used.add(j); tp += 1
                break
    return tp


def _sweep(df: pd.DataFrame, thresholds) -> list[dict]:
    rows = []
    for thr in thresholds:
        n_tp = n_det = n_ref = 0
        for sid, g in df.groupby("segment_id", sort=True):
            ref = _brake(g, "decel_can", thr)
            det = _brake(g, "decel_imu", thr)
            n_tp += _match_count(det, ref); n_det += len(det); n_ref += len(ref)
        rows.append({"threshold": thr, **prf(n_tp, n_det, n_ref)})
    return rows


def _rmse(df: pd.DataFrame) -> pd.Series:
    ev = df[~df.is_cal]
    return ev.groupby("segment_id").apply(
        lambda g: float(np.sqrt(np.mean((g.a_long - g.a_can) ** 2))), include_groups=False)


def run(data: Path, out: Path) -> dict:
    base = prepare(pd.read_parquet(data / "comma_vehicle_frame.parquet"))
    drives = sorted(base.segment_id.map(drive_of).unique())
    tune_drives = set(drives[0::2])
    base["split"] = np.where(base.segment_id.map(drive_of).isin(tune_drives), "tune", "test")

    # choose tau on tune drives only
    tune = base[base.split == "tune"]
    scores = {}
    for tau in TAU_GRID:
        sw = _sweep(apply_tracking(tune, tau), TUNE_THRESHOLDS)
        scores[tau] = float(np.mean([r["f1"] for r in sw]))
    tau = max(scores, key=lambda k: (scores[k], -k))

    test = base[base.split == "test"]
    test_frozen, test_fused = test, apply_tracking(test, tau)
    fused_all = apply_tracking(base, tau)
    hours = len(base) / FS / 3600

    # false alarms at the thresholds tuned on the labeled dataset, all segments
    fa_brake = can_hard = fa_swerve = 0
    for sid, g in fused_all.groupby("segment_id", sort=True):
        fa_brake += len(_brake(g, "decel_imu", TUNED_BRAKE))
        can_hard += len(_brake(g, "decel_can", TUNED_BRAKE))
        f = pd.DataFrame({"t": g.t, "gz_f": g.gz_f, "ah_f": np.hypot(g.a_long, g.a_lat)})
        fa_swerve += len(run_swerve(f, replace(SwerveParams(), lobe_thr=TUNED_SWERVE)))

    rf, rz = _rmse(test_frozen), _rmse(test_fused)
    res = {
        "dataset": "comma2k19 Hugging Face preview (commaai, MIT), real highway driving",
        "segments": int(base.segment_id.nunique()), "drives": len(drives),
        "minutes": round(hours * 60, 1),
        "split": {"tune_drives": len(tune_drives), "test_drives": len(drives) - len(tune_drives),
                  "tune_segments": int(tune.segment_id.nunique()),
                  "test_segments": int(test.segment_id.nunique())},
        "tau_selection_on_tune_drives": {"scores_mean_f1": scores, "chosen_tau_s": tau},
        "agreement_vs_can_test_drives": {
            "mount_bias_median": float(base.groupby("segment_id").mount_bias.first().median()),
            "rmse_frozen_bias_median": float(rf.median()),
            "rmse_tracked_bias_median": float(rz.median()),
            "rmse_tracked_bias_p90": float(rz.quantile(0.9)),
        },
        "braking_vs_can_reference_test_drives": {
            "frozen_bias": _sweep(test_frozen, SWEEP),
            "tracked_bias": _sweep(test_fused, SWEEP),
        },
        "false_alarms_all_segments": {
            "hard_brake_threshold": TUNED_BRAKE, "hard_brake_alarms": int(fa_brake),
            "can_reference_hard_brakes": int(can_hard),
            "hard_swerve_threshold": TUNED_SWERVE, "hard_swerve_alarms": int(fa_swerve),
            "max_can_deceleration": float(base.decel_can[~base.is_cal].max()),
        },
    }
    (out / "vehicle_frame_metrics.json").write_text(json.dumps(res, indent=2))
    fused_all.assign(split=base.split.to_numpy()).to_parquet(out / "vehicle_frame_signals.parquet", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/comma2k19")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    r = run(Path(a.data), Path(a.out))
    print(json.dumps({k: v for k, v in r.items() if k != "braking_vs_can_reference_test_drives"}, indent=1))
    for mode, rows in r["braking_vs_can_reference_test_drives"].items():
        for s in rows:
            print(f"{mode:12s} thr {s['threshold']:.2f}: P={s['precision']:.3f} R={s['recall']:.3f} "
                  f"({s['tp']}/{s['detections']} det, {s['gt_events']} ref)")


if __name__ == "__main__":
    main()
