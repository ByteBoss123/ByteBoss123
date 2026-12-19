"""comma2k19 (commaai, MIT license): real highway driving with CAN bus and IMU.

Vehicle-frame extension. Uses the 66 one-minute segments in the dataset's
Hugging Face preview parquet files (data/demo-0000{0,1,2}-of-00003.parquet):
CAN wheel speed and steering angle, plus the comma device's accelerometer and
gyroscope. The script puts every stream on the same 25 Hz grid.

Axis mapping (verified on the data, see README): IMU x is forward (correlates
with d(CAN speed)/dt), IMU gyro z is minus the yaw rate (correlates at -0.97 to
-0.99 with steering angle x speed). There are no human labels in comma2k19, so
the reference events come from an independent sensor channel: CAN wheel speed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FS = 25.0
DT = 1 / FS
COLS = {
    "st": "processed_log__CAN__speed__t", "sv": "processed_log__CAN__speed__value",
    "sat": "processed_log__CAN__steering_angle__t", "sav": "processed_log__CAN__steering_angle__value",
    "at": "processed_log__IMU__accelerometer__t", "av": "processed_log__IMU__accelerometer__value",
    "gt": "processed_log__IMU__gyro__t", "gv": "processed_log__IMU__gyro__value",
}


def _seg_frame(seg_id: str, L: dict) -> pd.DataFrame | None:
    st = np.asarray(L[COLS["st"]], float); sv = np.asarray(L[COLS["sv"]], float).ravel()
    at = np.asarray(L[COLS["at"]], float); av = np.asarray(L[COLS["av"]], float)
    gt = np.asarray(L[COLS["gt"]], float); gv = np.asarray(L[COLS["gv"]], float)
    sat = np.asarray(L[COLS["sat"]], float); sav = np.asarray(L[COLS["sav"]], float).ravel()
    if min(len(st), len(at), len(gt), len(sat)) < 100:
        return None
    o = np.argsort(st, kind="stable")
    t0 = max(st[0], at[0], gt[0], sat[0]) + 0.5
    t1 = min(st[-1], at[-1], gt[-1], sat[-1]) - 0.5
    g = np.arange(t0, t1, DT)
    return pd.DataFrame({
        "segment_id": seg_id,
        "t": np.round(g - g[0], 4),
        "speed_can": np.interp(g, st[o], sv[o]),          # m/s, CAN
        "steer_can": np.interp(g, sat, sav),              # deg, CAN
        "ax_imu": np.interp(g, at, av[:, 0]),             # m/s^2, forward
        "ay_imu": np.interp(g, at, av[:, 1]),
        "yaw_imu": -np.interp(g, gt, gv[:, 2]),           # rad/s, left-positive
    })


def extract(parquets: list[Path], out: Path) -> pd.DataFrame:
    frames = []
    for p in parquets:
        tab = pq.read_table(p, columns=["segment_id", "log"])
        for row in tab.to_pylist():
            f = _seg_frame(row["segment_id"], row["log"])
            if f is not None:
                frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    import sys
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "data/comma2k19")
    df = extract(sorted(src.glob("demo-*.parquet")), src / "comma_vehicle_frame.parquet")
    print(df.segment_id.nunique(), "segments,", round(len(df) / FS / 60, 1), "minutes")
