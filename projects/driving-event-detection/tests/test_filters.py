import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi

from ded.signals import FS, butter2_lowpass, causal_filter


def test_coefficients_match_scipy():
    for fc in (0.5, 1.0, 2.0, 5.0):
        b, a = butter2_lowpass(fc)
        bs, as_ = butter(2, fc / (FS / 2))
        np.testing.assert_allclose(b, bs, rtol=1e-12)
        np.testing.assert_allclose(a, as_, rtol=1e-12)


def test_causal_filter_matches_lfilter_steady_state():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=2000)) + 5.0
    b, a = butter2_lowpass(1.0)
    y_ref, _ = lfilter(b, a, x, zi=lfilter_zi(b, a) * x[0])
    np.testing.assert_allclose(causal_filter(x, b, a), y_ref, atol=1e-9)


def test_filter_is_causal():
    b, a = butter2_lowpass(1.0)
    x = np.zeros(200); x[100:] = 1.0
    y = causal_filter(x, b, a)
    assert np.all(y[:100] == 0.0)
