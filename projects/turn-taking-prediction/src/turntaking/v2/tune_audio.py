"""Fine-tune the top Whisper-small layers. Dev only; the final test is not loaded."""
import sys

import numpy as np
import torch

from ..v2.data import load
from .explore import ROOT, score
from .models import Mid, fine_tune
from .policy import targets

if __name__ == "__main__":
    torch.set_num_threads(2)
    seed = int(sys.argv[1])
    ev, P, R, _, files = load(ROOT / "data", ("train", "dev"))
    del P
    hold, gap = ev.hold.to_numpy(), ev.resume_gap.to_numpy(float)
    tr, de = np.flatnonzero(ev.part == "train"), np.flatnonzero(ev.part == "dev")
    rep = lambda p: score(p, hold[de], gap[de])
    m, preds = fine_tune(Mid(ROOT / "data" / "feats2", files), R, targets(hold, gap), tr, de, rep, seed=seed)
    for ep, (state, p) in enumerate(preds, 1):
        torch.save(state, ROOT / "data" / f"v2_seed{seed}_ep{ep}.pt")
        np.save(ROOT / "data" / f"v2_seed{seed}_ep{ep}_dev.npy", p)
