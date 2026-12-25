import numpy as np

from turntaking.events import meeting_events, spans, stretches
from turntaking.policy import outcome, respond_at, tune


def S(a, b, t="we should pick a colour"):
    return (a, b, t.split())


def test_hold_and_finished():
    ev = meeting_events({"A": [S(0, 2), S(2.5, 4)], "B": [S(4.6, 6)]})
    a = {round(e["end"], 1): e for e in ev if e["speaker"] == "A"}
    assert a[2]["hold"] == 1 and abs(a[2]["resume_gap"] - 0.5) < 1e-9
    assert a[4]["hold"] == 0 and a[4]["lapse"] == 0


def test_backchannel_does_not_take_the_floor():
    ev = meeting_events({"A": [S(0, 2), S(3.5, 5)], "B": [S(2.5, 2.9, "mm-hmm")]})
    assert ev[0]["hold"] == 1
    ev = meeting_events({"A": [S(0, 2), S(3.5, 5)], "B": [S(2.5, 2.9, "no wait")]})
    assert ev[0]["hold"] == 0


def test_long_silence_is_finished_and_overlap_is_skipped():
    assert meeting_events({"A": [S(0, 2), S(6, 8)], "B": []})[0]["lapse"] == 1
    assert not [e for e in meeting_events({"A": [S(0, 2)], "B": [S(1.5, 3)]}) if e["speaker"] == "A"]


def test_vad_merges_short_gaps_only():
    p = [0.9] * 20 + [0.0] * 4 + [0.9] * 20 + [0.0] * 10 + [0.9] * 20      # gaps of 128 ms and 320 ms
    st = stretches(np.array(p), [])
    assert len(st) == 2


def test_spans_pad():
    assert spans([(1.0, 1.5, "a"), (1.6, 2.0, "b"), (5, 6, "c")]) == [[0.85, 2.15], [4.85, 6.15]]


def test_policy_timer_and_perfect_model():
    hold, gap = np.array([1, 1, 0, 0]), np.array([0.5, 1.0, np.nan, np.nan])
    assert outcome(hold, gap, respond_at(np.zeros(4), np.inf, 0.6)) == (0.5, 0.6)
    th, lim = tune(hold, gap, np.array([0.1, 0.2, 0.8, 0.9]), 0.0)
    assert outcome(hold, gap, respond_at(np.array([0.1, 0.2, 0.8, 0.9]), th, lim)) == (0.0, 0.2)
