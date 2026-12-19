"""ML detector: sliding-window features + gradient boosting, one binary model per
failure mode. Windows are built from the same causal filtered signals the rules
use, so the feature vector only needs a 3 s ring buffer onboard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .signals import FS, DT

WIN = 3.0     # s
STRIDE = 0.5  # s

FEATURES = [
    "ah_max", "ah_mean", "ah_p90", "ah_jerk_max",
    "gz_absmax", "gz_max", "gz_min", "yaw_net", "yaw_abs",
    "gz_sign_changes", "lobe_gap", "raw_ah_std", "ah_rise_time",
]


def window_features(df: pd.DataFrame) -> pd.DataFrame:
    n = int(WIN * FS)
    step = int(STRIDE * FS)
    t = df.t.to_numpy()
    ah = df.ah_f.to_numpy()
    gz = df.gz_f.to_numpy()
    raw_ah = np.hypot(df.ax.to_numpy(), df.ay.to_numpy())
    rows = []
    for i in range(0, len(df) - n, step):
        a, g = ah[i:i + n], gz[i:i + n]
        sig = np.sign(np.where(np.abs(g) > 0.1, g, 0))
        nz = sig[sig != 0]
        sc = int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0
        imax, imin = int(np.argmax(g)), int(np.argmin(g))
        rows.append({
            "t_start": t[i], "t_end": t[i + n - 1], "t_center": t[i + n // 2],
            "ah_max": a.max(), "ah_mean": a.mean(), "ah_p90": np.percentile(a, 90),
            "ah_jerk_max": np.abs(np.diff(a)).max() / DT,
            "gz_absmax": np.abs(g).max(), "gz_max": g.max(), "gz_min": g.min(),
            "yaw_net": g.sum() * DT, "yaw_abs": np.abs(g).sum() * DT,
            "gz_sign_changes": sc, "lobe_gap": abs(imax - imin) * DT,
            "raw_ah_std": raw_ah[i:i + n].std(),
            "ah_rise_time": (int(np.argmax(a)) - int(np.argmax(a > 0.5 * a.max()))) * DT,
        })
    return pd.DataFrame(rows)


def label_windows(win: pd.DataFrame, events: pd.DataFrame, target: str) -> np.ndarray:
    ev = events[events.label == target]
    y = np.zeros(len(win), dtype=int)
    for _, e in ev.iterrows():
        y |= ((win.t_center >= e.start) & (win.t_center <= e.end)).to_numpy().astype(int)
    return y


def make_model(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
        l2_regularization=1.0, class_weight="balanced", random_state=seed)


def windows_to_events(win: pd.DataFrame, prob: np.ndarray, tau: float) -> pd.DataFrame:
    """Merge consecutive above-threshold windows into one event; the event spans
    the middle second of each window (where the label was taken from)."""
    hit = prob >= tau
    out, cur = [], None
    for c, p, h in zip(win.t_center.to_numpy(), prob, hit):
        if h:
            if cur and c - cur["last"] <= STRIDE * 1.5:
                cur["last"], cur["score"] = c, max(cur["score"], p)
            else:
                if cur:
                    out.append(cur)
                cur = {"first": c, "last": c, "score": p}
        # gaps close the running event
        elif cur and c - cur["last"] > STRIDE * 1.5:
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return pd.DataFrame(
        [{"start": e["first"] - 0.5, "end": e["last"] + 0.5,
          "emit_t": e["last"] + WIN / 2, "score": e["score"]} for e in out],
        columns=["start", "end", "emit_t", "score"])
