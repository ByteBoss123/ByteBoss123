import numpy as np
import pandas as pd

from ded.rules import BrakeParams, SwerveParams, run_brake, run_swerve
from ded.signals import DT


def frame(ah, gz):
    t = np.arange(len(ah)) * DT
    return pd.DataFrame({"t": t, "ah_f": ah, "gz_f": gz})


def pulse(n, i0, i1, amp):
    x = np.zeros(n); x[i0:i1] = amp
    return x


def test_brake_pulse_detected_once():
    n = 500
    ah = pulse(n, 100, 150, 4.5)
    ah[120:124] = 1.0            # brief dip inside the brake must not split it
    ev = run_brake(frame(ah, np.zeros(n)), BrakeParams())
    assert len(ev) == 1
    assert abs(ev.start[0] - 100 * DT) < 1e-9
    assert ev.emit_t[0] > ev.end[0]  # emitted only after the merge hold


def test_brake_rejected_when_yawing():
    n = 500
    ev = run_brake(frame(pulse(n, 100, 150, 4.5), pulse(n, 100, 150, 0.5)), BrakeParams())
    assert ev.empty


def test_brake_locked_out_right_after_turn():
    n = 500
    gz = pulse(n, 50, 95, 1.0)                   # turn ends at sample 95
    ah = pulse(n, 100, 125, 4.5)                 # 1 s of strong accel, 0.2 s after the turn
    assert run_brake(frame(ah, gz), BrakeParams()).empty
    # the same pulse well clear of the turn is a brake
    assert len(run_brake(frame(pulse(n, 200, 225, 4.5), gz), BrakeParams())) == 1


def test_moderate_accel_below_threshold_ignored():
    n = 500
    assert run_brake(frame(pulse(n, 100, 200, 2.0), np.zeros(n)), BrakeParams()).empty


def test_s_shaped_yaw_is_a_swerve():
    n = 500
    gz = np.zeros(n); gz[100:120] = 0.45; gz[125:145] = -0.45
    ah = pulse(n, 100, 145, 4.0)
    ev = run_swerve(frame(ah, gz), SwerveParams())
    assert len(ev) == 1


def test_turn_is_not_a_swerve():
    n = 500
    gz = np.zeros(n); gz[100:175] = 1.2          # ~90 deg heading change, single lobe
    gz[180:190] = -0.3                           # small straightening correction
    ah = pulse(n, 100, 190, 5.0)
    assert run_swerve(frame(ah, gz), SwerveParams()).empty


def test_gentle_weave_without_lateral_load_is_not_a_swerve():
    n = 500
    gz = np.zeros(n); gz[100:120] = 0.45; gz[125:145] = -0.45
    assert run_swerve(frame(pulse(n, 100, 145, 1.0), gz), SwerveParams()).empty
