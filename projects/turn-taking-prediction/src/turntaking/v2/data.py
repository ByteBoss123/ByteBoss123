from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import HISTORY


def load(root: Path, parts):
    """Events and features for these parts only, so the final test can stay unread until the end."""
    ev, P, R, T, files = [], [], [], [], []
    for f in sorted((root / "feats2").glob("*.npz")):
        if "tmp" in f.name:
            continue
        e = pd.read_parquet(root / "clips2" / f"{f.stem}.parquet")
        if e.part.iloc[0] not in parts:
            continue
        z = np.load(f)
        ev.append(e)
        P.append(z["pooled"])
        R.append(z["prosody"])
        T.append(z["smart_turn"])
        files += [(f.stem, i) for i in range(len(e))]
    ev = pd.concat(ev, ignore_index=True)
    h = ev[HISTORY].to_numpy(np.float32, copy=True)
    h[:, 0] = np.log1p(h[:, 0])
    h[:, 1] = np.log1p(h[:, 1])
    return ev, np.concatenate(P), np.concatenate([np.concatenate(R), h], 1), np.concatenate(T), files
