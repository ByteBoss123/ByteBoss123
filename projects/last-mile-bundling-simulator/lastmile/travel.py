"""Leg-time models fit on real courier trips in the district (robust least-absolute-deviation fits).

Three leg types, each `a + b * haversine metres`:
- approach: pickup -> next pickup (consecutive restaurant pickups with no drop-off between)
- first:    restaurant -> customer, solo trips (one order in the courier's wave)
- drop:     customer -> next customer (consecutive drop-offs with no pickup between)
Each includes the stop's handling time (parking, handoff, waiting at a counter)."""
import numpy as np
import polars as pl
from .geo import hav_m


def lad(dist, sec):
    X = np.c_[np.ones_like(dist), dist]
    beta = np.linalg.lstsq(X, sec, rcond=None)[0]
    for _ in range(60):
        r = np.abs(sec - X @ beta); w = 1 / np.maximum(r, 1.0)
        beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], sec * np.sqrt(w), rcond=None)[0]
    return float(beta[0]), float(beta[1])


def _deg(s):
    return s.to_numpy() / 1e6


def leg_tables(waybills_path, waves_path, district):
    df = pl.read_csv(waybills_path).filter((pl.col("da_id") == district) & (pl.col("arrive_time") > 0)
                                           & (pl.col("fetch_time") > 0))
    w = pl.read_csv(waves_path).with_columns(pl.col("order_ids").str.strip_chars("[]").str.split(",").alias("ids"))
    solo = w.filter(pl.col("ids").list.len() == 1).with_columns(
        pl.col("ids").list.first().str.strip_chars(" ").cast(pl.Int64).alias("order_id")).select("dt", "order_id")
    f = df.join(solo, on=["dt", "order_id"]).with_columns((pl.col("arrive_time") - pl.col("fetch_time")).alias("sec"))
    first = f.with_columns(pl.Series("dist_m", hav_m(_deg(f["sender_lat"]), _deg(f["sender_lng"]),
                                                     _deg(f["recipient_lat"]), _deg(f["recipient_lng"]))))
    k = ["dt", "courier_id"]
    a = df.sort(k + ["arrive_time"]).with_columns(
        *[pl.col(c).shift(1).over(k).alias("p_" + c) for c in ["arrive_time", "recipient_lat", "recipient_lng"]])
    a = a.filter(pl.col("p_arrive_time").is_not_null() & (pl.col("fetch_time") <= pl.col("p_arrive_time")))
    drop = a.with_columns((pl.col("arrive_time") - pl.col("p_arrive_time")).alias("sec"),
                          pl.Series("dist_m", hav_m(_deg(a["p_recipient_lat"]), _deg(a["p_recipient_lng"]),
                                                    _deg(a["recipient_lat"]), _deg(a["recipient_lng"]))))
    p = df.sort(k + ["fetch_time"]).with_columns(
        *[pl.col(c).shift(1).over(k).alias("p_" + c) for c in ["fetch_time", "sender_lat", "sender_lng", "arrive_time"]])
    p = p.filter(pl.col("p_fetch_time").is_not_null() & (pl.col("p_arrive_time") >= pl.col("fetch_time")))
    appr = p.with_columns((pl.col("fetch_time") - pl.col("p_fetch_time")).alias("sec"),
                          pl.Series("dist_m", hav_m(_deg(p["p_sender_lat"]), _deg(p["p_sender_lng"]),
                                                    _deg(p["sender_lat"]), _deg(p["sender_lng"]))))
    clean = lambda t: t.filter((pl.col("sec") > 0) & (pl.col("sec") < 3600) & (pl.col("dist_m") < 10000)).select(
        "dt", "dist_m", "sec")
    return {"approach": clean(appr), "first": clean(first.filter(pl.col("dist_m") > 20)), "drop": clean(drop)}


class LegModel:
    def __init__(self, params):
        self.p = params  # {"approach": (a, b), "first": (a, b), "drop": (a, b)}

    def __call__(self, kind, d_m):
        a, b = self.p[kind]
        return a + b * d_m


def fit_and_evaluate(tables, test_days):
    params, report = {}, {}
    for kind, t in tables.items():
        tr = t.filter(~pl.col("dt").is_in(test_days)); te = t.filter(pl.col("dt").is_in(test_days))
        a, b = lad(tr["dist_m"].to_numpy().astype(float), tr["sec"].to_numpy().astype(float))
        speed = float(np.median(tr["dist_m"].to_numpy() / np.maximum(tr["sec"].to_numpy(), 1)))
        y, d = te["sec"].to_numpy(), te["dist_m"].to_numpy()
        mae_m = float(np.mean(np.abs(a + b * d - y))); mae_b = float(np.mean(np.abs(d / speed - y)))
        params[kind] = (a, b)
        report[kind] = {"train_legs": tr.height, "test_legs": te.height, "intercept_s": a, "s_per_m": b,
                        "test_mae_s": mae_m, "test_mae_constant_speed_s": mae_b, "error_reduction": 1 - mae_m / mae_b}
    return LegModel(params), report
