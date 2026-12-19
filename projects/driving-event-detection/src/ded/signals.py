"""Load a trip from the Driver Behavior Dataset and put it on a uniform time grid.

The sensors log at ~51 Hz with irregular timestamps. Everything downstream
(Python reference, C++ onboard port, dbt layer) works on the same 25 Hz grid,
so the onboard port and the offline evaluation see identical inputs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FS = 25.0  # Hz, analysis grid
DT = 1.0 / FS

LABEL_MAP = {
    "freada_agressiva": "hard_brake",
    "aceleracao_agressiva": "hard_accel",
    "troca_faixa_direita_agressiva": "hard_swerve",   # aggressive lane change right
    "troca_faixa_esquerda_agressiva": "hard_swerve",  # aggressive lane change left
    "curva_direita_agressiva": "hard_turn",
    "curva_esquerda_agressiva": "hard_turn",
    "evento_nao_agressivo": "non_aggressive",
}


@dataclass
class Trip:
    trip_id: str
    signals: pd.DataFrame      # columns: t, ax, ay, az, gz (earth frame, 25 Hz)
    events: pd.DataFrame       # columns: trip_id, event_id, label, raw_label, start, end


def butter2_lowpass(fc: float, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order Butterworth low-pass via the bilinear transform with prewarping.

    Written out by hand (not scipy.signal.butter) so the C++ port can use the
    identical closed-form coefficients. tests/test_filters.py checks it matches scipy.
    """
    k = np.tan(np.pi * fc / fs)
    q = 1.0 / np.sqrt(2.0)
    norm = 1.0 / (1.0 + k / q + k * k)
    b0 = k * k * norm
    b = np.array([b0, 2 * b0, b0])
    a = np.array([1.0, 2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm])
    return b, a


def causal_filter(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Direct-form-I biquad, sample by sample, initialised at the first sample
    (steady state), exactly as the C++ streaming filter does."""
    y = np.empty_like(x, dtype=float)
    x1 = x2 = x[0]
    y1 = y2 = x[0]
    for i, xi in enumerate(x):
        yi = b[0] * xi + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        y[i] = yi
    return y


def load_trip(trip_dir: str | Path) -> Trip:
    trip_dir = Path(trip_dir)
    tid = trip_dir.name
    meta = json.loads((trip_dir / "viagem.json").read_text())
    t0 = meta["firstCollectionUptimeNanos"]

    lin = pd.read_csv(trip_dir / "aceleracaoLinear_terra.csv")
    gyr = pd.read_csv(trip_dir / "giroscopio_terra.csv")
    t_lin = (lin.uptimeNanos.to_numpy() - t0) / 1e9
    t_gyr = (gyr.uptimeNanos.to_numpy() - t0) / 1e9

    start = max(t_lin.min(), t_gyr.min())
    stop = min(t_lin.max(), t_gyr.max())
    t = np.arange(np.ceil(start * FS) / FS, stop, DT)
    sig = pd.DataFrame({
        "t": np.round(t, 4),
        "ax": np.interp(t, t_lin, lin.x),
        "ay": np.interp(t, t_lin, lin.y),
        "az": np.interp(t, t_lin, lin.z),
        "gz": np.interp(t, t_gyr, gyr.z),
    })

    gt = pd.read_csv(trip_dir / "groundTruth.csv", skipinitialspace=True)
    gt.columns = [c.strip() for c in gt.columns]
    ev = pd.DataFrame({
        "trip_id": tid,
        "raw_label": gt["evento"].str.strip(),
        "start": gt["inicio"].astype(float),
        "end": gt["fim"].astype(float),
    })
    ev["label"] = ev.raw_label.map(LABEL_MAP)
    if ev.label.isna().any():
        raise ValueError(f"unknown labels in trip {tid}: {ev[ev.label.isna()].raw_label.tolist()}")
    ev = ev.sort_values("start").reset_index(drop=True)
    ev.insert(1, "event_id", [f"{tid}_{i:02d}" for i in range(len(ev))])
    return Trip(tid, sig, ev[["trip_id", "event_id", "label", "raw_label", "start", "end"]])


def load_all(raw_dir: str | Path) -> list[Trip]:
    raw_dir = Path(raw_dir)
    dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir() and (p / "groundTruth.csv").exists())
    return [load_trip(d) for d in dirs]


def add_filtered(sig: pd.DataFrame, fc: float = 1.0) -> pd.DataFrame:
    """Causal low-pass of the horizontal acceleration and yaw rate."""
    b, a = butter2_lowpass(fc)
    out = sig.copy()
    for c in ("ax", "ay", "gz"):
        out[c + "_f"] = causal_filter(out[c].to_numpy(), b, a)
    out["ah_f"] = np.hypot(out.ax_f, out.ay_f)   # horizontal accel magnitude, m/s^2
    return out
