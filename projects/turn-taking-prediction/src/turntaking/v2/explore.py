"""Every choice is made here, on dev. The final-test meetings are never loaded."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ..policy import outcome
from .data import load
from .encode import LAYERS
from .models import fit_head
from .policy import GRID, saved, targets, tune, waits

ROOT = Path(__file__).resolve().parents[3]


def score(p, hold, gap):
    s = {t: saved(hold, gap, waits(p, tune(p, hold, gap, t))) for t in (0.05, 0.1, 0.2)}
    return {"auroc": round(roc_auc_score(1 - hold, 1 - p[:, 0]), 4), **{f"saved@{t}": round(v, 3) for t, v in s.items()}, "mean": round(float(np.mean(list(s.values()))), 4)}


if __name__ == "__main__":
    torch.set_num_threads(2)
    ev, P, R, smart, files = load(ROOT / "data", ("train", "dev"))
    hold, gap = ev.hold.to_numpy(), ev.resume_gap.to_numpy(float)
    Y, tr, de = targets(hold, gap), np.flatnonzero(ev.part == "train"), np.flatnonzero(ev.part == "dev")
    print(len(tr), len(de), ev.meeting[tr].nunique(), ev.meeting[de].nunique(), ev.person[tr].nunique(), ev.person[de].nunique(), flush=True)
    log = {}

    def go(name, X, **k):
        ps = [fit_head(X, Y, tr, seed=s, **k)[de] for s in range(2)]
        log[name] = score(np.mean(ps, 0), hold[de], gap[de])
        print(name, log[name], flush=True)
    print("smart turn auroc", round(roc_auc_score(1 - hold[de], smart[de]), 4))
    go("prosody only", R[:, :11], hidden=32, drop=0.0)
    go("history only", R[:, 11:], hidden=32, drop=0.0)
    go("prosody+history", R, hidden=32, drop=0.0)
    for j, L in enumerate(LAYERS):
        go(f"layer {L} linear", P[:, j].astype(np.float32))
    for a in ((3,), (4,), (2, 3), (3, 4), (2, 3, 4)):
        X = np.concatenate([P[:, j] for j in a], 1).astype(np.float32)
        for h in (0, 128):
            go(f"layers {[LAYERS[j] for j in a]} + extras, hidden={h}", np.concatenate([X, R], 1), hidden=h)
    (ROOT / "reports" / "v2_explore.json").write_text(json.dumps(log, indent=1))
