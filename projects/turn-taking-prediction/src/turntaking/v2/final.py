"""Fix every choice on dev, then score the 22 untouched meetings once. Writes reports/v2_results.json."""
from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from ..policy import outcome
from .data import load
from .encode import LAYERS
from .explore import ROOT, score
from .models import Mid, Tuned, fit_head, predict
from .policy import saved, targets, timer_wait, tune, waits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGETS, NEW = (0.05, 0.1, 0.2), {"frozen": "Whisper-small, frozen", "tuned": "Whisper-small, fine-tuned", "both": "Average of the two"}


def main(epoch):
    torch.set_num_threads(2)
    ev, P, R, smart, files = load(ROOT / "data", ("train", "dev", "final"))
    hold, gap = ev.hold.to_numpy(), ev.resume_gap.to_numpy(float)
    Y, (tr, de, fi) = targets(hold, gap), (np.flatnonzero(ev.part == p) for p in ("train", "dev", "final"))
    who = {p: set(ev.person[ev.part == p]) for p in ("train", "dev", "final")}
    assert not who["final"] & (who["train"] | who["dev"]) and not who["train"] & who["dev"]
    heads = lambda X, n=5, on=tr, **k: np.mean([fit_head(X, Y, on, seed=s, **k) for s in range(n)], 0)

    S = {}
    S["Prosody features"] = heads(R[:, :11], hidden=32, drop=0.0)
    S["Speaker's earlier pauses"] = heads(R[:, 11:], hidden=32, drop=0.0)
    z = np.clip(np.nan_to_num(smart, nan=0.5), 1e-4, 1 - 1e-4)          # its published score, mapped to waits on dev
    S["Smart Turn v3.2"] = heads(np.log(z / (1 - z))[:, None].astype(np.float32), on=de, hidden=16, drop=0.0, epochs=30)
    S[NEW["frozen"]] = heads(np.concatenate([P[:, LAYERS.index(10)].astype(np.float32), R], 1))
    del P
    m = Tuned(R.shape[1])
    m.load_state_dict(torch.load(ROOT / "data" / f"v2_seed0_ep{epoch}.pt"))
    Z = torch.from_numpy(((R - R[tr].mean(0)) / (R[tr].std(0) + 1e-5)).clip(-6, 6).astype(np.float32))
    t = np.zeros_like(Y)
    idx = np.concatenate([de, fi])
    t[idx] = predict(m, Mid(ROOT / "data" / "feats2", files), Z, idx)
    S[NEW["tuned"]] = t
    S[NEW["both"]] = (S[NEW["frozen"]] + t) / 2
    dev = {n: score(p[de], hold[de], gap[de]) for n, p in S.items()}
    chosen = max(NEW.values(), key=lambda n: dev[n]["saved@0.1"])
    print("dev", json.dumps(dev, indent=1), "\nchosen on dev:", chosen, flush=True)

    # ---- the final test is used from here on; nothing below changes a choice ----
    h, g = hold[fi], gap[fi]
    grp = ev.meeting.str[:6].replace({"EN2009": "EN2005"}).to_numpy()[fi]       # these two series share people
    u, rng = np.unique(grp), np.random.default_rng(0)
    D = [np.concatenate([np.flatnonzero(grp == k) for k in rng.choice(u, len(u))]) for _ in range(2000)]
    q = lambda v: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
    res, W = {}, {}
    for n, p in S.items():
        a = 1 - p[fi, 0]
        r = {"auroc": round(roc_auc_score(1 - h, a), 4), "auroc_ci95": q([roc_auc_score(1 - h[i], a[i]) for i in D]), "policy": {}}
        for t in TARGETS:
            w = W[n, t] = waits(p[fi], tune(p[de], hold[de], gap[de], t))
            i, d = outcome(h, g, w)
            r["policy"][str(t)] = {"interrupted": round(i, 4), "wait": round(d, 3), "timer_wait": round(timer_wait(h, g, i), 3), "saved": round(saved(h, g, w), 3),
                                   "saved_ci95": q([saved(h[j], g[j], w[j]) for j in D]),
                                   "saved_by_group": {k: round(saved(h[grp == k], g[grp == k], w[grp == k]), 3) for k in u}}
        res[n] = r
    diff = {n: {"auroc": q([roc_auc_score(1 - h[i], 1 - S[chosen][fi, 0][i]) - roc_auc_score(1 - h[i], 1 - S[n][fi, 0][i]) for i in D]),
                "saved@0.1": q([saved(h[i], g[i], W[chosen, .1][i]) - saved(h[i], g[i], W[n, .1][i]) for i in D])} for n in S if n != chosen}
    rep = {"events": {p: {"n": len(i), "meetings": int(ev.meeting.iloc[i].nunique()), "people": len(who[p]), "hold_share": round(float(hold[i].mean()), 3)} for p, i in (("train", tr), ("dev", de), ("final", fi))},
           "dev": dev, "chosen_on_dev": chosen, "epoch": epoch, "final": res, "chosen_minus_other_ci95": diff}
    (ROOT / "reports" / "v2_results.json").write_text(json.dumps(rep, indent=2))
    out = ev.iloc[fi][["meeting", "speaker", "start", "end", "hold", "resume_gap", "lapse"]].copy()
    for n, p in S.items():
        out[f"p_finished: {n}"], out[f"wait_10%: {n}"] = 1 - p[fi, 0], W[n, .1]
    out.to_csv(ROOT / "reports" / "v2_final_scores.csv", index=False, float_format="%.4f")
    print(json.dumps({k: rep[k] for k in ("events", "final", "chosen_minus_other_ci95")}, indent=1))

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    T = np.arange(0.2, 3.0, 0.02)
    ax.plot([100 * outcome(h, g, np.full(len(h), x))[0] for x in T], T, color="#8a949b", lw=2, label="Silence timer")
    for n, c in (("Smart Turn v3.2", "#c98a2b"), (chosen, "#1b6e8c")):
        pts = np.array([outcome(h, g, waits(S[n][fi], pr)) for pr in np.exp(np.linspace(np.log(0.3), np.log(60), 60))])
        ax.plot(100 * pts[:, 0], pts[:, 1], color=c, lw=2.4, label={"Smart Turn v3.2": "Smart Turn v3.2 score, same policy"}.get(n, "This model"))
    ax.set(xlim=(3, 40), ylim=(0.2, 2.2), xlabel="Mid-turn pauses interrupted (%)", ylabel="Average wait after a finished turn (s)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("Shorter waits at every interruption rate, on 22 untouched meetings", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "v2_tradeoff.png", dpi=140)


if __name__ == "__main__":
    main(int(sys.argv[1]))
