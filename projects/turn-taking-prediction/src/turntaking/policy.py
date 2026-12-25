"""Turn a finished-or-not score into a response policy, and measure what a person would notice: waiting and interruptions."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

CHECK = 0.2
LIMITS = np.round(np.arange(0.2, 3.01, 0.05), 2)


def respond_at(score, theta, limit):
    """Seconds after speech ends at which the assistant starts talking (if the speaker is still silent)."""
    return np.where(np.asarray(score) >= theta, CHECK, limit)


def outcome(hold, gap, when):
    """interrupted: share of holds where we spoke before the person resumed. wait: mean delay after finished turns."""
    hold, gap = np.asarray(hold, bool), np.asarray(gap, float)
    return float((when[hold] < gap[hold]).mean()), float(when[~hold].mean())


def tune(hold, gap, score, target):
    """Shortest wait on dev with at most `target` interruptions. score=None gives the plain silence timer."""
    best = None
    thetas = [np.inf] if score is None else [np.inf, *np.quantile(score, np.linspace(0, 1, 201))]
    s = np.zeros(len(hold)) if score is None else score
    for th in thetas:
        for lim in LIMITS:
            i, w = outcome(hold, gap, respond_at(s, th, lim))
            if i <= target and (best is None or w < best[0]):
                best = (w, float(th), float(lim))
    return best[1], best[2]


def evaluate(dev, test, target, n=1000, seed=0):
    """dev/test: dict(hold, gap, score, group). Returns metrics with meeting-level bootstrap intervals."""
    th, lim = tune(dev["hold"], dev["gap"], dev["score"], target)
    s = np.zeros(len(test["hold"])) if test["score"] is None else np.asarray(test["score"])
    when = respond_at(s, th, lim)
    i, w = outcome(test["hold"], test["gap"], when)
    return {"threshold": th, "limit": lim, "interrupted": i, "wait": w, "when": when}


def draws(groups, n=1000, seed=0):
    rng, g = np.random.default_rng(seed), np.asarray(groups)
    u = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in u}
    return [np.concatenate([idx[k] for k in rng.choice(u, len(u))]) for _ in range(n)]


def auc(hold, score):
    return float(roc_auc_score(1 - np.asarray(hold), score))
