"""Waiting policy: predict how likely the speaker is to still come back after each possible wait, then pick the wait with the
lowest expected cost. One number (the price of an interruption) sets how careful it is, and is tuned on dev."""
from __future__ import annotations

import numpy as np

from ..policy import outcome

GRID = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.05, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5, 3.0])


def targets(hold, gap):
    """Column k: the speaker resumes, and only after GRID[k] seconds. Column 0 is simply 'hold'."""
    g = np.where(np.asarray(hold) == 1, np.nan_to_num(np.asarray(gap, float), nan=0.0), 0.0)
    y = (g[:, None] > GRID[None]).astype(np.float32)
    y[:, 0] = hold
    return y


FINE = np.round(np.arange(0.2, 3.001, 0.02), 2)


def waits(prob, price):
    """prob: predicted targets, (n, len(GRID)). Returns seconds to wait before answering."""
    S = np.minimum.accumulate(prob, 1)
    fine = np.stack([np.interp(FINE, GRID, s) for s in S])
    return FINE[((1 - S[:, :1]) * FINE + price * fine).argmin(1)]


def tune(prob, hold, gap, target):
    """Largest-speed price whose dev interruption rate is at most target."""
    lo, hi = np.log(0.05), np.log(200.0)
    for _ in range(18):
        mid = (lo + hi) / 2
        if outcome(hold, gap, waits(prob, np.exp(mid)))[0] <= target:
            hi = mid
        else:
            lo = mid
    return float(np.exp(hi))


def timer_wait(hold, gap, rate):
    """Wait of a plain silence timer that interrupts this share of pauses."""
    return float(np.quantile(np.asarray(gap, float)[np.asarray(hold) == 1], 1 - rate))


def saved(hold, gap, when):
    i, w = outcome(hold, gap, when)
    return timer_wait(hold, gap, i) - w
