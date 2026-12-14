"""Calibrate, validate and compare bundling policies. Run: python -m lastmile.experiments DATA_DIR"""
import copy, json, sys, statistics as st
import multiprocessing as mp
import polars as pl
import h3
from . import etl, travel, sim, run

CAL_DAYS = [20221017, 20221018, 20221019]          # weekdays used to pick the reference policy
TEST_DAYS = [20221020, 20221021, 20221024]         # held-out weekdays
T0, T1 = 1800, 3.5 * 3600                          # score 10:30-13:30; 10:00-10:30 is warm-up
POLICIES = {"no_bundling": sim.Policy(1, 0, 0), "b3_cap5": sim.Policy(3, 300, 0), "b5_cap10": sim.Policy(5, 600, 0)}
G = {}


def _init(od, params):
    G["od"], G["leg"] = od, travel.LegModel(params)


def _run(args):
    day, name, fleet = args
    orders, starts, obs = run.day_inputs(G["od"], day)
    o = copy.deepcopy(orders)
    c = sim.simulate(o, fleet, starts, POLICIES[name], G["leg"], T1)
    return day, name, fleet, sim.metrics(o, c, T0, T1), obs


def main(data_dir):
    W = f"{data_dir}/all_waybill_info_meituan_0322.csv"; V = f"{data_dir}/courier_wave_info_meituan.csv"
    od = etl.load_orders(W)
    leg, leg_report = travel.fit_and_evaluate(travel.leg_tables(W, V, etl.DISTRICT), TEST_DAYS + [20221022, 20221023])
    fleet = {int(d): od.filter((pl.col("dt") == d) & (pl.col("t_local").dt.hour() >= 10))["courier_id"].n_unique()
             for d in CAL_DAYS + TEST_DAYS}
    out = {"leg_models": leg_report, "observed_fleet": fleet}
    with mp.get_context("spawn").Pool(2, initializer=_init, initargs=(od, leg.p)) as pool:
        # 1) calibration + validation with the real fleet
        rows = pool.map(_run, [(d, n, fleet[d]) for d in CAL_DAYS + TEST_DAYS for n in POLICIES])
        obs = {d: o for d, n, f, m, o in rows}
        cal_err = {n: st.mean(abs(m["ontime"] - obs[d]["ontime"]) for d, nn, f, m, o in rows if nn == n and d in CAL_DAYS)
                   for n in POLICIES}
        ref = min(cal_err, key=cal_err.get)
        out["calibration_abs_error_by_policy"] = cal_err; out["reference_policy"] = ref
        out["validation"] = {d: {"observed_ontime": obs[d]["ontime"], "simulated_ontime": m["ontime"],
                                 "sim_mean_bundle": m["mean_bundle_size"]}
                             for d, n, f, m, o in rows if n == ref and d in TEST_DAYS}
        # 2) smallest fleet per policy that matches each held-out day's observed on-time rate
        print("reference", ref, cal_err, flush=True)
        need = {}
        for name in POLICIES:
            lo = {d: 60 for d in TEST_DAYS}; hi = {d: fleet[d] + 40 for d in TEST_DAYS}
            while any(hi[d] - lo[d] > 4 for d in TEST_DAYS):
                mid = {d: (lo[d] + hi[d]) // 2 for d in TEST_DAYS}
                for d, n, f, m, o in pool.map(_run, [(d, name, mid[d]) for d in TEST_DAYS]):
                    if m["ontime"] >= obs[d]["ontime"]:
                        hi[d] = f
                    else:
                        lo[d] = f
            res = pool.map(_run, [(d, name, hi[d]) for d in TEST_DAYS])
            need[name] = {"couriers": {d: f for d, n, f, m, o in res},
                          "deliveries_per_courier_hour": st.mean(m["deliveries_per_courier_hour"] for *_, m, o in res),
                          "courier_minutes_per_order": st.mean(m["courier_minutes_per_order"] for *_, m, o in res),
                          "mean_bundle_size": st.mean(m["mean_bundle_size"] for *_, m, o in res)}
            print(name, need[name], flush=True)
        out["fleet_needed_to_match_observed_ontime"] = need
    # 3) H3 coverage on observed deliveries (resolution 8, drop-off cells)
    d = od.filter(pl.col("t_local").dt.hour() >= 10)
    d = d.with_columns(pl.Series("cell", [h3.latlng_to_cell(a, b, 8) for a, b in zip(d["recipient_lat"], d["recipient_lng"])]),
                       (pl.col("arrive_time") <= pl.col("estimate_arrived_time")).alias("ok"))
    cells = d.group_by("cell").agg(pl.len().alias("n"), pl.col("ok").mean().alias("ontime")).filter(pl.col("n") >= 50)
    avg = d["ok"].mean()
    weak = cells.filter(pl.col("ontime") < avg - 0.05)
    out["h3"] = {"cells": cells.height, "district_ontime": avg, "weak_cells": weak.height,
                 "share_orders_in_weak_cells": weak["n"].sum() / cells["n"].sum(),
                 "weak_cell_ontime": (weak["n"] * weak["ontime"]).sum() / max(weak["n"].sum(), 1)}
    json.dump(out, open("results/results.json", "w"), indent=2, default=float)
    print(json.dumps({k: out[k] for k in ["reference_policy", "validation", "h3"]}, indent=2, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
