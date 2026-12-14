"""Discrete-event simulation (SimPy) of order bundling and hold-time policies for one district.

Orders arrive at their real order time and location. Every TICK seconds a dispatcher:
  1. groups waiting orders into bundles of up to `max_bundle` orders, accepting an order into a
     bundle only if no order in the bundle is delivered more than `detour_cap_s` later than it
     would be on its own,
  2. lets a lone order wait up to `hold_s` seconds for a bundle partner,
  3. gives each bundle to the courier who can reach the first pickup earliest, including couriers
     still finishing a trip who will be free within LOOKAHEAD seconds (their next trip).
A courier route is: pickups (waiting for the food if it is not ready), then drop-offs in
nearest-neighbour order. Leg times come from the travel model fit on real courier trips.
"""
from dataclasses import dataclass, field
import math
import simpy

TICK = 30
LOOKAHEAD = 600


def _hav(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


@dataclass
class Order:
    oid: int
    t_order: float
    ready: float
    promise: float
    pickup: tuple
    drop: tuple
    delivered: float = None
    bundle_size: int = 0


@dataclass
class Courier:
    cid: int
    pos: tuple
    free_at: float = 0.0
    busy_s: float = 0.0
    trips: int = 0


@dataclass
class Policy:
    max_bundle: int = 3
    detour_cap_s: float = 300
    hold_s: float = 0


def plan_route(start_pos, start_t, orders, leg):
    """Return (finish_time, end_pos, {oid: delivery_time}) for pickups-then-drops routing."""
    t, pos = start_t, start_pos
    pend = sorted(orders, key=lambda o: (o.ready, _hav(pos, o.pickup)))
    for o in pend:  # pickups in ready-time order
        t = max(t + leg("approach", _hav(pos, o.pickup)), o.ready); pos = o.pickup
    left, out, kind = list(orders), {}, "first"
    while left:  # drop-offs, nearest first
        o = min(left, key=lambda q: _hav(pos, q.drop))
        t += leg(kind, _hav(pos, o.drop)); pos = o.drop; out[o.oid] = t; left.remove(o); kind = "drop"
    return t, pos, out


def solo_time(o, start_t, leg):
    return plan_route(o.pickup, start_t, [o], leg)[2][o.oid]


CANDIDATES = 12      # nearest waiting orders (by pickup) considered for each bundle
MAX_PICKUP_GAP = 1500  # metres between restaurants in one bundle


def build_bundles(pool, now, policy, leg):
    """Greedy bundling of waiting orders; returns (bundles, still_waiting)."""
    pool = sorted(pool, key=lambda o: o.t_order)
    solo = {o.oid: solo_time(o, now, leg) for o in pool}
    bundles, waiting = [], []
    used = set()
    for seed in pool:
        if seed.oid in used:
            continue
        bundle = [seed]; used.add(seed.oid)
        if policy.max_bundle > 1:
            near = sorted((c for c in pool if c.oid not in used and _hav(seed.pickup, c.pickup) <= MAX_PICKUP_GAP),
                          key=lambda c: _hav(seed.pickup, c.pickup))[:CANDIDATES]
            for cand in near:
                if len(bundle) >= policy.max_bundle:
                    break
                trial = bundle + [cand]
                _, _, times = plan_route(seed.pickup, now, trial, leg)
                if all(times[o.oid] - solo[o.oid] <= policy.detour_cap_s for o in trial):
                    bundle = trial; used.add(cand.oid)
        if len(bundle) == 1 and policy.max_bundle > 1 and now - seed.t_order < policy.hold_s:
            used.discard(seed.oid); waiting.append(seed)
        else:
            bundles.append(bundle)
    return bundles, waiting


def simulate(orders, n_couriers, start_positions, policy, leg, t_end):
    env = simpy.Environment()
    couriers = [Courier(i, start_positions[i % len(start_positions)]) for i in range(n_couriers)]
    pool = []

    def arrivals():
        for o in orders:
            yield env.timeout(max(0.0, o.t_order - env.now))
            pool.append(o)

    def dispatcher():
        while env.now < t_end or pool:
            now = env.now
            bundles, waiting = build_bundles(pool, now, policy, leg)
            pool.clear(); pool.extend(waiting)
            for b in bundles:
                avail = [c for c in couriers if c.free_at <= now + LOOKAHEAD]
                if not avail:
                    pool.extend(b); continue
                first = min(b, key=lambda o: o.ready)
                c = min(avail, key=lambda c: max(now, c.free_at) + leg("approach", _hav(c.pos, first.pickup)))
                start = max(now, c.free_at)
                finish, end_pos, times = plan_route(c.pos, start, b, leg)
                for o in b:
                    o.delivered = times[o.oid]; o.bundle_size = len(b)
                c.busy_s += finish - start; c.free_at = finish; c.pos = end_pos; c.trips += 1
            yield env.timeout(TICK)

    env.process(arrivals()); env.process(dispatcher())
    env.run(until=t_end + 4 * 3600)
    return couriers


def metrics(orders, couriers, t0, t1):
    """Scored on orders placed in [t0, t1); labor = courier-hours over the window (fleet on shift)."""
    scored = [o for o in orders if t0 <= o.t_order < t1 and o.delivered is not None]
    undelivered = sum(1 for o in orders if t0 <= o.t_order < t1 and o.delivered is None)
    ontime = sum(o.delivered <= o.promise for o in scored) / max(len(scored), 1)
    hours = len(couriers) * (t1 - t0) / 3600
    return {"orders": len(scored), "undelivered": undelivered, "ontime": ontime,
            "deliveries_per_courier_hour": len(scored) / hours,
            "courier_minutes_per_order": hours * 60 / max(len(scored), 1),
            "mean_bundle_size": sum(o.bundle_size for o in scored) / max(len(scored), 1)}
