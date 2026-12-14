"""Load Meituan waybills, keep one district's lunch peak, convert units (polars)."""
import polars as pl

DISTRICT = 7
TZ_HOURS = 8  # timestamps are UTC epoch seconds; local time is UTC+8


def load_orders(path, district=DISTRICT, start="10:00", end="13:30"):
    """Delivered orders in the district placed between start and end local time.
    Coordinates are stored as degrees x 1e6 (shifted by the publisher)."""
    h0, m0 = map(int, start.split(":")); h1, m1 = map(int, end.split(":"))
    df = pl.read_csv(path).filter((pl.col("da_id") == district) & (pl.col("arrive_time") > 0)
                                  & (pl.col("is_prebook") == 0))
    df = df.with_columns(
        (pl.from_epoch("platform_order_time") + pl.duration(hours=TZ_HOURS)).alias("t_local"),
        *[(pl.col(c) / 1e6).alias(c) for c in ["sender_lat", "sender_lng", "recipient_lat", "recipient_lng"]],
    ).filter((pl.col("t_local").dt.time() >= pl.time(h0, m0)) & (pl.col("t_local").dt.time() < pl.time(h1, m1)))
    return df.select("dt", "order_id", "courier_id", "is_weekend", "platform_order_time",
                     "estimate_meal_prepare_time", "estimate_arrived_time", "grab_time", "fetch_time",
                     "arrive_time", "sender_lat", "sender_lng", "recipient_lat", "recipient_lng", "t_local").sort(
        "platform_order_time")


def active_couriers(waves_path, orders, start="10:30", end="13:30"):
    """Average number of couriers inside a delivery wave at each minute of the window, per day.
    Restricted to couriers who delivered district orders."""
    w = pl.read_csv(waves_path)
    out = {}
    for dt in orders["dt"].unique().sort().to_list():
        ids = orders.filter(pl.col("dt") == dt)["courier_id"].unique().implode()
        wd = w.filter((pl.col("dt") == dt) & pl.col("courier_id").is_in(ids))
        day0 = orders.filter(pl.col("dt") == dt)["platform_order_time"].min()
        # local midnight of that day in epoch seconds
        import datetime as _d
        base = _d.datetime.strptime(str(dt), "%Y%m%d").replace(tzinfo=_d.timezone(_d.timedelta(hours=TZ_HOURS))).timestamp()
        h0, m0 = map(int, start.split(":")); h1, m1 = map(int, end.split(":"))
        mins = range(int(base + h0 * 3600 + m0 * 60), int(base + h1 * 3600 + m1 * 60), 60)
        s, e = wd["wave_start_time"].to_numpy(), wd["wave_end_time"].to_numpy()
        cid = wd["courier_id"].to_numpy()
        import numpy as np
        counts = [len(np.unique(cid[(s <= t) & (e >= t)])) for t in mins]
        out[int(dt)] = float(np.mean(counts))
    return out
