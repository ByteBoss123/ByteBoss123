import numpy as np
import pytest
from risk_optimizer import compare, response, solve


def test_response_zero_discount():
    r, c = response(np.array([100.]), np.array([[-3., -4.]]))
    assert np.all(r[:, 0] == 0) and np.all(c[:, 0] == 0)


def test_scenario_plan_is_feasible_and_reproducible():
    rng = np.random.default_rng(15)
    base = np.linspace(400, 1000, 12)
    beta = rng.normal(-3.5, 1.5, (12, 120))
    result, _, robust = compare(base, beta, budget=500., design_size=30)
    order = np.random.default_rng(42).permutation(120)
    _, cost = response(base, beta[:, order[:30]])
    assert np.max(cost[np.arange(12), robust].sum(axis=0)) <= 500 + 1e-5
    assert result['evaluation_draws'] == 90
    assert compare(base, beta, 500., 30)[0] == result


def test_zero_is_feasible():
    r, c = response(np.array([1000.]), np.array([[-3., -4.]]))
    x, _ = solve(r, c, 1.)
    assert x.tolist() == [0]


def test_invalid_input():
    with pytest.raises(ValueError):
        compare([1], [[-1, -2]], design_size=2)
