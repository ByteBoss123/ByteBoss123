import numpy as np
import pandas as pd

from turntaking.policy import outcome
from turntaking.v2.policy import GRID, saved, targets, timer_wait, tune, waits
from turntaking.v2.prepare import history


def toy(n=4000, seed=0):
    r = np.random.default_rng(seed)
    hold = (r.random(n) < 0.8).astype(int)
    return hold, np.where(hold == 1, 0.2 + r.exponential(0.5, n), np.nan), r


def test_targets_fall_with_the_wait():
    y = targets(np.array([1, 0]), np.array([0.55, np.nan]))
    assert y[1].sum() == 0 and y[0].tolist() == (GRID < 0.55).astype(float).tolist()


def test_uninformative_score_saves_nothing():
    hold, gap, _ = toy()
    p = np.tile(targets(hold, gap).mean(0), (len(hold), 1))
    w = waits(p, tune(p, hold, gap, 0.1))
    assert len(np.unique(w)) == 1 and abs(saved(hold, gap, w)) < 0.03


def test_informative_score_saves_time_and_respects_the_target():
    hold, gap, r = toy()
    p = np.clip(targets(hold, gap) * 0.5 + 0.2, 0, 1)
    w = waits(p, tune(p, hold, gap, 0.1))
    assert outcome(hold, gap, w)[0] <= 0.1 and saved(hold, gap, w) > 0.3


def test_timer_matches_its_rate():
    hold, gap, _ = toy()
    t = timer_wait(hold, gap, 0.1)
    assert abs(outcome(hold, gap, np.full(len(hold), t))[0] - 0.1) < 0.01


def test_history_never_uses_the_future():
    ev = pd.DataFrame({"speaker": "A", "start": [0, 3, 10], "end": [2, 5, 12], "hold": [1, 0, 1], "resume_gap": [1.0, np.nan, 0.4]})
    a = history(ev)
    ev2 = ev.assign(hold=[1, 0, 0], resume_gap=[1.0, np.nan, np.nan])       # change only the last outcome
    b = history(ev2)
    pd.testing.assert_series_equal(a.earlier_hold_share, b.earlier_hold_share)
    assert a.earlier_pauses.tolist() == [0, 1, 2]
    late = ev.assign(end=[2, 5, 6.0], start=[0, 3, 5.5])                      # event 2 not yet resolved at 6.2 s
    assert history(late).earlier_pauses.tolist() == [0, 1, 1]
