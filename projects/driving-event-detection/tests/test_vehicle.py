import numpy as np
import pandas as pd

from ded.vehicle import FS, apply_tracking, drive_of


def _seg(grade_step=0.5, n=int(60 * FS)):
    t = np.arange(n) / FS
    can = np.zeros(n)
    raw = np.full(n, -0.7)                 # mount offset
    raw[n // 2:] += grade_step             # road grade changes mid-segment
    cal = np.arange(n) < int(10 * FS)
    return pd.DataFrame({"segment_id": "d|x/1", "t": t, "a_can": can, "mount_bias": -0.7,
                         "a_long": raw + 0.7, "is_cal": cal})


def test_tracking_removes_grade_drift_frozen_does_not():
    g = _seg()
    frozen_err = abs(g.a_long.iloc[-1])
    tracked = apply_tracking(g, 5.0)
    assert frozen_err > 0.45
    assert abs(tracked.a_long.iloc[-1]) < 0.01


def test_tracking_is_causal():
    g = _seg()
    tr = apply_tracking(g, 5.0)
    k = len(g) // 2
    np.testing.assert_allclose(tr.a_long.iloc[:k], g.a_long.iloc[:k], atol=1e-12)


def test_drive_id_groups_segments():
    assert drive_of("b0c9|2018-07-27--06-03-57/10") == drive_of("b0c9|2018-07-27--06-03-57/4")
