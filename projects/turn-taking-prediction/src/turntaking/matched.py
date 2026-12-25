"""Waiting time compared at equal interruptions. Settings are tuned on dev, so systems land on slightly different interruption
rates on test; here the silence timer is moved to exactly each system's test rate. Added after the main results were seen."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from .policy import draws, outcome, respond_at

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def timer_limit(hold, gap, rate):
    """Silence limit at which a plain timer interrupts this share of holds."""
    return float(np.quantile(gap[hold == 1], 1 - rate))


def main():
    out = Path(__file__).resolve().parents[2] / "reports"
    rep, d = json.loads((out / "results.json").read_text()), pd.read_csv(out / "test_scores.csv")
    hold, gap, D = d.hold.to_numpy(), d.resume_gap.to_numpy(float), draws(d.meeting)
    res = {}
    for name, r in rep["test"].items():
        if name == "Silence timer":
            continue
        res[name] = {}
        for t, p in r["policy"].items():
            w = respond_at(d[name].to_numpy(), np.inf if p["threshold"] is None else p["threshold"], p["limit"])

            def saved(i):
                a, b = outcome(hold[i], gap[i], w[i])
                return timer_limit(hold[i], gap[i], a) - b
            q = np.percentile([saved(i) for i in D], [2.5, 97.5])
            a, b = outcome(hold, gap, w)
            res[name][t] = {"interrupted": round(a, 4), "wait": round(b, 3), "timer_wait_same_interruptions": round(timer_limit(hold, gap, a), 3),
                            "seconds_saved": round(saved(np.arange(len(d))), 3), "ci95": [round(float(v), 3) for v in q]}
    (out / "matched.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    T = np.arange(0.2, 2.6, 0.02)
    ax.plot([100 * outcome(hold, gap, np.full(len(d), x))[0] for x in T], T, color="#8a949b", lw=2, label="Silence timer")
    s = d["Whisper-tiny, frozen"].to_numpy()
    best = {}
    for th in np.quantile(s, np.linspace(0.3, 1, 120)):
        for lim in np.arange(0.2, 2.6, 0.05):
            i, w = outcome(hold, gap, respond_at(s, th, lim))
            k = round(100 * i)
            best[k] = min(best.get(k, 9), w)
    k = sorted(best)
    ax.plot(k, [best[i] for i in k], color="#1b6e8c", lw=2.4, label="Whisper encoder + linear head (best settings)")
    ax.set(xlim=(3, 45), ylim=(0.2, 2), xlabel="Mid-turn pauses interrupted (%)", ylabel="Average wait after a finished turn (s)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("Listening to how something was said shortens the wait", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "tradeoff.png", dpi=140)


if __name__ == "__main__":
    main()
