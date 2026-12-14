"""Shared helpers to turn one day of real orders into simulator inputs."""
import datetime as dt_
import random
from .etl import TZ_HOURS
from .sim import Order


def day_inputs(orders_df, day, seed=0):
    d = orders_df.filter(orders_df["dt"] == day)
    base = dt_.datetime.strptime(str(day), "%Y%m%d").replace(
        tzinfo=dt_.timezone(dt_.timedelta(hours=TZ_HOURS))).timestamp() + 10 * 3600  # 10:00 local = t0
    orders = [Order(int(r["order_id"]), r["platform_order_time"] - base, r["estimate_meal_prepare_time"] - base,
                    r["estimate_arrived_time"] - base, (r["sender_lat"], r["sender_lng"]),
                    (r["recipient_lat"], r["recipient_lng"])) for r in d.iter_rows(named=True)]
    rng = random.Random(seed)
    starts = [o.pickup for o in rng.sample(orders, min(400, len(orders)))]  # couriers start near restaurants
    observed = {"orders": int(((d["platform_order_time"] - base) >= 1800).sum()),
                "ontime": float(((d["arrive_time"] <= d["estimate_arrived_time"]) & ((d["platform_order_time"] - base) >= 1800)).sum()
                                / max(((d["platform_order_time"] - base) >= 1800).sum(), 1))}
    return orders, starts, observed
