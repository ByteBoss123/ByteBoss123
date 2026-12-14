"""Last-mile network analysis on the Amazon Last Mile Routing Research Challenge (2021) data.

Covers: batching (dispatch waves), OR-Tools routing, Gurobi station-to-area assignment with
dark-mode (station-off) tests, an MDP (dynamic programming) + tabular Q-learning zone-sequencing
model, and cost per package (CPP) / deliveries per hour (DPH).

Real inputs only: Amazon routes, stops, zones, planned service times, package counts and
real stop-to-stop travel times. The one outside number is the labor rate: BLS median annual
wage for light truck drivers, May 2024 ($44,140 / 2,080 h = $21.22/h). Labor only, no vehicle cost.
"""
import json, os, sys, math, random, mmap, subprocess, time, collections

WAGE = 44140 / 2080.0
SEED = 7
N_ROUTES = int(os.environ.get("N_ROUTES", "60"))
METRO = os.environ.get("METRO", "DLA")
ORT_SECONDS = int(os.environ.get("ORT_SECONDS", "2"))
H3_RES = 7


def log(*a):
    print("[lm]", *a, flush=True)


# ---------------------------------------------------------------- data access
def load(data_dir):
    rd = json.load(open(f"{data_dir}/route_data.json"))
    seq = json.load(open(f"{data_dir}/actual_sequences.json"))
    pk = json.load(open(f"{data_dir}/package_data.json"))
    return rd, seq, pk


def travel_times_for(path, route_ids):
    """Pull single routes out of the 1.8 GB travel_times.json without parsing all of it."""
    out = {}
    dec = json.JSONDecoder()
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for rid in route_ids:
            i = mm.find(f'"{rid}"'.encode())
            if i < 0:
                continue
            j = mm.find(b"{", i)
            chunk = mm[j:j + 8_000_000].decode("utf-8", "ignore")
            out[rid], _ = dec.raw_decode(chunk)
    return out


# ---------------------------------------------------------------- helpers
def hav_m(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


def route_parts(rid, rd, pk):
    stops = rd[rid]["stops"]
    station = next(s for s, v in stops.items() if v["type"] == "Station")
    drops = [s for s, v in stops.items() if v["type"] != "Station"]
    svc = {s: sum(p.get("planned_service_time_seconds", 0) or 0 for p in pk[rid].get(s, {}).values()) for s in drops}
    npk = {s: len(pk[rid].get(s, {})) for s in drops}
    return station, drops, svc, npk


def actual_order(rid, seq):
    a = seq[rid]["actual"]
    return [s for s, _ in sorted(a.items(), key=lambda kv: kv[1])]


def path_time(order, tt):
    return sum(tt[a][b] for a, b in zip(order, order[1:]))


def cost(driver_s, pkgs):
    return WAGE * driver_s / 3600.0 / max(pkgs, 1)


# ---------------------------------------------------------------- OR-Tools
def solve_vrp(station, drops, tt, n_veh, svc, seconds):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    nodes = [station] + drops
    n = len(nodes)
    # open routes: vehicles start at station and may end anywhere (dummy end node, zero cost)
    end = n
    mgr = pywrapcp.RoutingIndexManager(n + 1, n_veh, [0] * n_veh, [end] * n_veh)
    r = pywrapcp.RoutingModel(mgr)

    def cb(i, j):
        a, b = mgr.IndexToNode(i), mgr.IndexToNode(j)
        if b == end:
            return 0
        if a == end:
            return 10 ** 7
        return int(round(tt[nodes[a]][nodes[b]] + svc.get(nodes[b], 0)))

    ti = r.RegisterTransitCallback(cb)
    r.SetArcCostEvaluatorOfAllVehicles(ti)
    if n_veh > 1:  # each wave may carry at most 55% of stops, so both vans do real work
        ci = r.RegisterUnaryTransitCallback(lambda i: 1 if 0 < mgr.IndexToNode(i) < n else 0)
        r.AddDimensionWithVehicleCapacity(ci, 0, [math.ceil(0.55 * len(drops))] * n_veh, True, "N")
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.seconds = seconds
    sol = r.SolveWithParameters(p)
    routes = []
    for v in range(n_veh):
        i = r.Start(v); seqv = []
        while not r.IsEnd(i):
            node = mgr.IndexToNode(i)
            if 0 < node < n:
                seqv.append(nodes[node])
            i = sol.Value(r.NextVar(i))
        routes.append(seqv)
    return routes


# ---------------------------------------------------------------- MDP / RL
def coarse(z):
    # "A-2.2A" -> "A-2.2": drop the final letter, keep the sub-zone number
    return z[:-1] if isinstance(z, str) and len(z) > 1 and z[-1].isalpha() else z if isinstance(z, str) else None


def zone_problem(rid, rd, seq, tt, station):
    stops = rd[rid]["stops"]
    order = actual_order(rid, seq)
    zseq = []
    for s in order[1:]:
        z = coarse(stops[s].get("zone_id"))
        if isinstance(z, str) and (not zseq or zseq[-1] != z):
            zseq.append(z)
    zones = list(dict.fromkeys(zseq))
    members = collections.defaultdict(list)
    for s, v in stops.items():
        if isinstance(coarse(v.get("zone_id")), str) and v["type"] != "Station":
            members[coarse(v["zone_id"])].append(s)
    nodes = ["__station__"] + zones
    grp = {"__station__": [station], **{z: members[z] for z in zones}}
    def zt(a, b):
        vals = [tt[x][y] for x in grp[a] for y in grp[b] if x != y]
        return sum(vals) / len(vals) if vals else 0.0
    D = [[zt(a, b) for b in nodes] for a in nodes]
    actual_idx = [0] + [nodes.index(z) for z in zones]
    return nodes, D, actual_idx


def dp_optimal(D):
    """Exact MDP solution (finite-horizon value iteration over (visited set, current zone))."""
    n = len(D) - 1
    full = (1 << n) - 1
    V = {}
    for mask in range(full, -1, -1):
        for cur in range(n + 1):
            if mask == full:
                V[(mask, cur)] = (0.0, None); continue
            best = (float("inf"), None)
            for nx in range(1, n + 1):
                if mask >> (nx - 1) & 1:
                    continue
                c = D[cur][nx] + V[(mask | 1 << (nx - 1), nx)][0]
                if c < best[0]:
                    best = (c, nx)
            V[(mask, cur)] = best
    path, mask, cur = [0], 0, 0
    while mask != full:
        nx = V[(mask, cur)][1]; path.append(nx); mask |= 1 << (nx - 1); cur = nx
    return V[(0, 0)][0], path


def q_learning(D, episodes=30000, alpha=0.2, eps0=0.3, seed=SEED):
    rng = random.Random(seed)
    n = len(D) - 1; full = (1 << n) - 1
    Q = collections.defaultdict(float)  # Q stores negative cost-to-go
    for ep in range(episodes):
        eps = eps0 * (1 - ep / episodes)
        mask, cur = 0, 0
        while mask != full:
            acts = [a for a in range(1, n + 1) if not mask >> (a - 1) & 1]
            a = rng.choice(acts) if rng.random() < eps else max(acts, key=lambda x: Q[(mask, cur, x)])
            nm = mask | 1 << (a - 1)
            nxt = [b for b in range(1, n + 1) if not nm >> (b - 1) & 1]
            target = -D[cur][a] + (max(Q[(nm, a, b)] for b in nxt) if nxt else 0.0)
            Q[(mask, cur, a)] += alpha * (target - Q[(mask, cur, a)])
            mask, cur = nm, a
    mask, cur, path, tot = 0, 0, [0], 0.0
    while mask != full:
        acts = [a for a in range(1, n + 1) if not mask >> (a - 1) & 1]
        a = max(acts, key=lambda x: Q[(mask, cur, x)])
        tot += D[cur][a]; path.append(a); mask |= 1 << (a - 1); cur = a
    return tot, path


def seq_cost(D, path):
    return sum(D[a][b] for a, b in zip(path, path[1:]))


# ---------------------------------------------------------------- Gurobi + dark mode
def network_model(rd, pk, metro, calib, res=H3_RES):
    import h3, gurobipy as gp
    from gurobipy import GRB
    a, b = calib
    st_loc, hex_dem, hex_loc = {}, collections.Counter(), {}
    day_vol = collections.defaultdict(collections.Counter)
    actual_assign = collections.defaultdict(collections.Counter)
    days = collections.defaultdict(set)
    for rid, r in rd.items():
        sc = r["station_code"]
        if not sc.startswith(metro):
            continue
        days[sc].add(r["date_YYYY_MM_DD"])
        for s, v in r["stops"].items():
            if v["type"] == "Station":
                st_loc[sc] = (v["lat"], v["lng"]); continue
            n = len(pk.get(rid, {}).get(s, {}))
            hx = h3.latlng_to_cell(v["lat"], v["lng"], res)
            hex_dem[hx] += n; actual_assign[hx][sc] += n
            day_vol[sc][r["date_YYYY_MM_DD"]] += n
    stations = sorted(st_loc)
    ndays = {s: len(days[s]) for s in stations}
    # demand per hex per day: total packages / number of distinct days in the metro sample
    all_days = len(set().union(*days.values()))
    dem = {h: q / all_days for h, q in hex_dem.items()}
    for h in dem:
        hex_loc[h] = h3.cell_to_latlng(h)
    cap = {s: max(day_vol[s].values()) for s in stations}  # observed peak daily volume
    if len(stations) * len(dem) > 1900 and res > 5:  # Gurobi pip license size limit
        return network_model(rd, pk, metro, calib, res - 1)
    t = {(s, h): (a + b * hav_m(st_loc[s], hex_loc[h])) / 60.0 for s in stations for h in dem}

    def solve(off=None):
        """Min package-weighted stem minutes; overflow above a station's observed peak day is
        allowed only at a large penalty, so the model reports how much extra capacity it needs."""
        m = gp.Model(); m.Params.OutputFlag = 0
        live = [s for s in stations if s != off]
        x = m.addVars([(s, h) for s in live for h in dem], lb=0, ub=1)
        u = m.addVars(live, lb=0)
        m.addConstrs(x.sum("*", h) == 1 for h in dem)
        m.addConstrs(gp.quicksum(dem[h] * x[s, h] for h in dem) <= cap[s] + u[s] for s in live)
        stem = gp.quicksum(dem[h] * t[s, h] * x[s, h] for s, h in x.keys())
        m.setObjective(stem + 1e4 * u.sum(), GRB.MINIMIZE)
        m.optimize()
        return {"stem_min_per_pkg": stem.getValue() / sum(dem.values()),
                "overflow_pkgs_per_day": u.sum().getValue(),
                "overflow_share": u.sum().getValue() / sum(dem.values())}

    actual = sum(q * t[sc, h] for h, c in actual_assign.items() for sc, q in c.items()) / sum(hex_dem.values())
    base = solve()
    dark = {s: solve(off=s) for s in stations}
    return {"h3_res": res, "stations": stations, "hexes": len(dem), "vars": len(stations) * len(dem),
            "daily_packages": round(sum(dem.values())), "capacity_peak_day": cap,
            "stem_min_actual_assignment": actual, "stem_min_optimized": base,
            "stem_min_dark_mode": dark}


# ---------------------------------------------------------------- main
def run(data_dir):
    t0 = time.time()
    rd, seq, pk = load(data_dir)
    log("loaded", len(rd), "routes", round(time.time() - t0), "s")
    rng = random.Random(SEED)
    cand = sorted(r for r, v in rd.items() if v["station_code"].startswith(METRO) and v["route_score"] == "High")
    sample = rng.sample(cand, min(N_ROUTES, len(cand)))
    TT = travel_times_for(f"{data_dir}/travel_times.json", sample)
    log("travel times for", len(TT), "routes", round(time.time() - t0), "s")

    rows, mdp_rows, calib_pts, zone_counts = [], [], [], []
    for rid in sample:
        if rid not in TT:
            continue
        tt = TT[rid]
        station, drops, svc, npk = route_parts(rid, rd, pk)
        pk_tot = sum(npk.values()); svc_tot = sum(svc.values())
        for s in drops:
            sl = (rd[rid]["stops"][station]["lat"], rd[rid]["stops"][station]["lng"])
            dl = (rd[rid]["stops"][s]["lat"], rd[rid]["stops"][s]["lng"])
            calib_pts.append((hav_m(sl, dl), tt[station][s]))
        act = actual_order(rid, seq)
        act_drive = path_time(act, tt)
        one = solve_vrp(station, drops, tt, 1, svc, ORT_SECONDS)[0]
        one_drive = path_time([station] + one, tt)
        two = solve_vrp(station, drops, tt, 2, svc, ORT_SECONDS)
        two_drive = [path_time([station] + w, tt) if w else 0.0 for w in two]
        two_svc = [sum(svc[s] for s in w) for w in two]
        rows.append({
            "route": rid, "station": rd[rid]["station_code"], "stops": len(drops), "packages": pk_tot,
            "actual_drive_s": act_drive, "ortools_drive_s": one_drive, "service_s": svc_tot,
            "actual_driver_s": act_drive + svc_tot, "ortools_driver_s": one_drive + svc_tot,
            "two_wave_driver_s": sum(two_drive) + sum(two_svc),
            "two_wave_makespan_s": max(d + s for d, s in zip(two_drive, two_svc)),
            "two_wave_stops": [len(w) for w in two]})
        nodes, D, act_idx = zone_problem(rid, rd, seq, tt, station)
        zone_counts.append(len(nodes) - 1)
        if 4 <= len(nodes) - 1 <= 15:
            opt, opt_path = dp_optimal(D)
            if time.time() - t0 > 720:  # stay inside the 15-minute Lambda limit
                continue
            ql, ql_path = q_learning(D, episodes=3000 * (len(nodes) - 1))
            mdp_rows.append({"route": rid, "zones": len(nodes) - 1, "actual_zone_s": seq_cost(D, act_idx),
                             "dp_opt_s": opt, "qlearn_s": ql})
    log("routing + mdp done", round(time.time() - t0), "s")

    # straight-line calibration of station->stop drive time (real Amazon times), used only for
    # station-to-area times across stations, which the data does not contain
    n = len(calib_pts); mx = sum(p[0] for p in calib_pts) / n; my = sum(p[1] for p in calib_pts) / n
    b = sum((p[0] - mx) * (p[1] - my) for p in calib_pts) / sum((p[0] - mx) ** 2 for p in calib_pts)
    a = my - b * mx
    pred = [a + b * p[0] for p in calib_pts]
    mae = sum(abs(p - q[1]) for p, q in zip(pred, calib_pts)) / n
    net = network_model(rd, pk, METRO, (a, b))

    def agg(k):
        return sum(r[k] for r in rows)
    P = agg("packages"); S = sum(r["stops"] for r in rows)
    out = {
        "data": "Amazon Last Mile Routing Research Challenge 2021 (training set), metro " + METRO,
        "wage_per_hour": WAGE, "routes": len(rows), "stops": S, "packages": P,
        "cpp_actual": cost(agg("actual_driver_s"), P),
        "cpp_ortools": cost(agg("ortools_driver_s"), P),
        "cpp_two_wave": cost(agg("two_wave_driver_s"), P),
        "dph_actual": S / (agg("actual_driver_s") / 3600), "dph_ortools": S / (agg("ortools_driver_s") / 3600),
        "dph_two_wave": S / (agg("two_wave_driver_s") / 3600),
        "drive_cut_ortools_vs_actual": 1 - agg("ortools_drive_s") / agg("actual_drive_s"),
        "routes_ortools_shorter": sum(r["ortools_drive_s"] < r["actual_drive_s"] for r in rows) / len(rows),
        "makespan_cut_two_wave": 1 - sum(r["two_wave_makespan_s"] for r in rows) / agg("ortools_driver_s"),
        "service_share_of_driver_time": agg("service_s") / agg("actual_driver_s"),
        "mdp_routes": len(mdp_rows), "zone_count_median": sorted(zone_counts)[len(zone_counts) // 2],
        "zone_count_range": [min(zone_counts), max(zone_counts)],
        "mdp_dp_vs_actual_zone_time_cut": 1 - sum(r["dp_opt_s"] for r in mdp_rows) / max(sum(r["actual_zone_s"] for r in mdp_rows), 1),
        "qlearn_gap_to_dp_median": sorted(r["qlearn_s"] / r["dp_opt_s"] - 1 for r in mdp_rows)[len(mdp_rows) // 2] if mdp_rows else None,
        "qlearn_gap_to_dp": sum(r["qlearn_s"] for r in mdp_rows) / max(sum(r["dp_opt_s"] for r in mdp_rows), 1) - 1,
        "qlearn_matches_dp_share": sum(abs(r["qlearn_s"] - r["dp_opt_s"]) < 1e-6 for r in mdp_rows) / max(len(mdp_rows), 1),
        "calibration": {"intercept_s": a, "s_per_m": b, "mae_s": mae, "pairs": n},
        "network": net, "runtime_s": round(time.time() - t0)}
    return out, rows, mdp_rows


if __name__ == "__main__":
    out, rows, mdp = run(sys.argv[1])
    print(json.dumps(out, indent=2, default=float))
