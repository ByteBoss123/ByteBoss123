import copy
from lastmile import sim
from lastmile.travel import LegModel, lad
import numpy as np

LEG = LegModel({"approach": (40, 0.3), "first": (200, 0.25), "drop": (150, 0.3)})


def order(i, t, pickup, drop, promise=3600):
    return sim.Order(i, t, t + 300, t + promise, pickup, drop)


def test_route_delivers_every_order_after_ready_time():
    os = [order(1, 0, (45.0, 174.0), (45.01, 174.0)), order(2, 0, (45.0, 174.001), (45.0, 174.01))]
    end, pos, times = sim.plan_route((45.0, 174.0), 0, os, LEG)
    assert set(times) == {1, 2} and all(t > 300 for t in times.values()) and end == max(times.values())


def test_no_bundling_policy_makes_single_order_bundles():
    pool = [order(i, 0, (45.0, 174.0 + i * 1e-4), (45.01, 174.0)) for i in range(4)]
    bundles, waiting = sim.build_bundles(pool, 0, sim.Policy(1, 0, 0), LEG)
    assert all(len(b) == 1 for b in bundles) and not waiting


def test_bundling_respects_detour_cap():
    pool = [order(1, 0, (45.0, 174.0), (45.01, 174.0)), order(2, 0, (45.0, 174.0), (45.01, 174.0001)),
            order(3, 0, (45.0, 174.0), (44.95, 173.9))]  # far drop-off should not join
    bundles, _ = sim.build_bundles(pool, 0, sim.Policy(3, 300, 0), LEG)
    together = [b for b in bundles if len(b) > 1]
    assert together and all(3 not in [o.oid for o in b] for b in together)


def test_hold_keeps_lone_order_waiting():
    pool = [order(1, 0, (45.0, 174.0), (45.01, 174.0))]
    bundles, waiting = sim.build_bundles(pool, 30, sim.Policy(3, 300, 120), LEG)
    assert not bundles and len(waiting) == 1
    bundles, waiting = sim.build_bundles(pool, 200, sim.Policy(3, 300, 120), LEG)
    assert len(bundles) == 1 and not waiting


def test_simulation_delivers_all_orders_and_more_couriers_never_hurts():
    os = [order(i, i * 20, (45.0, 174.0 + (i % 5) * 1e-3), (45.01, 174.0 + (i % 7) * 1e-3), 1500) for i in range(60)]
    res = []
    for n in (3, 10):
        o = copy.deepcopy(os)
        c = sim.simulate(o, n, [(45.0, 174.0)], sim.Policy(2, 300, 0), LEG, 1500)
        assert all(x.delivered is not None for x in o)
        res.append(sim.metrics(o, c, 0, 1500)["ontime"])
    assert res[1] >= res[0]


def test_lad_recovers_line_despite_outliers():
    rng = np.random.default_rng(0)
    d = rng.uniform(100, 3000, 500); y = 120 + 0.3 * d + rng.normal(0, 5, 500)
    y[:40] += 2000  # detours / waiting
    a, b = lad(d, y)
    assert abs(a - 120) < 15 and abs(b - 0.3) < 0.02
