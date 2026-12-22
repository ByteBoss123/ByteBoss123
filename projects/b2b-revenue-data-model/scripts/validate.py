"""Recompute the reported numbers in pandas from the raw CSVs (no shared code with dbt),
compare them with the warehouse tables, and write the deep-dive statistics.
Usage: python scripts/validate.py   (local Postgres target)"""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from scipy import stats

R = Path(__file__).resolve().parents[1]
D = R / "data/raw"
OBS = pd.Timestamp("2018-08-31")
cur = psycopg2.connect(host="localhost", dbname="gtm", user="gtm",
                       password=os.getenv("PGPASSWORD", "gtm")).cursor()


def fetch(table):
    cur.execute(f"select * from gtm_{table}")
    return pd.DataFrame(cur.fetchall(), columns=[x[0] for x in cur.description])


# ---------- independent rebuild ----------
m = pd.read_csv(D / "olist_marketing_qualified_leads_dataset.csv", parse_dates=["first_contact_date"])
c = pd.read_csv(D / "olist_closed_deals_dataset.csv", parse_dates=["won_date"])
o = pd.read_csv(D / "olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp"])
i = pd.read_csv(D / "olist_order_items_dataset.csv")
m["channel"] = m.origin.fillna("unknown")
c["won"] = c.won_date.dt.normalize()
s = i.merge(o, on="order_id")
s["day"] = s.order_purchase_timestamp.dt.normalize()
s = s[s.seller_id.isin(c.seller_id) & ~s.order_status.isin(["canceled", "unavailable"]) & (s.day <= OBS)]
a = c.merge(m, on="mql_id").set_index("seller_id")
g = s.groupby("seller_id")
a["gmv"] = g.price.sum()
a["gmv"] = a.gmv.fillna(0)
a["first"], a["last"] = g.day.min(), g.day.max()
a["obs"] = (OBS - a.won).dt.days
a["elig"] = a.obs >= 60
a["act"] = (a["first"] - a.won).dt.days <= 60
gap = (OBS - a["last"]).dt.days
a["health"] = np.select(
    [a.obs < 0, a["last"].isna() & (a.obs < 60), a["last"].isna(), gap <= 30, gap <= 60],
    ["not_observable", "onboarding", "never_sold", "active", "at_risk"], "dormant")
a["close"] = (a.won - a.first_contact_date).dt.days
e = m[m.first_contact_date >= "2018-01-01"]
w = a[(a.first_contact_date >= "2018-01-01") & (a.close <= 160)]

# ---------- compare ----------
checks = bad = 0


def chk(name, x, y):
    global checks, bad
    checks += 1
    ok = (pd.isna(x) and pd.isna(y)) or abs(float(x) - float(y)) < 0.005
    if not ok:
        bad += 1
        print("MISMATCH", name, x, y)


f = fetch("reports.rpt_channel_funnel").set_index("channel")
for ch, x in e.groupby("channel"):
    y = w[w.channel == ch]
    el = y[y.elig]
    exp = dict(leads=len(x), won=len(y), win_rate=len(y) / len(x), eligible_accounts=len(el),
               activated_accounts=el.act.sum(), activation_rate=el.act.mean() if len(el) else np.nan,
               gmv=y.gmv.sum(), gmv_per_lead=y.gmv.sum() / len(x))
    for k, v in exp.items():
        chk(f"{ch}.{k}", v, f.loc[ch, k])
f = fetch("reports.rpt_rep_performance").set_index("sales_rep_id")
for rep, y in a.groupby("sr_id"):
    el = y[y.elig]
    exp = dict(deals_won=len(y), eligible_accounts=len(el), activated_accounts=el.act.sum(), gmv=y.gmv.sum())
    for k, v in exp.items():
        chk(f"{rep}.{k}", v, f.loc[rep, k])
f = fetch("reports.rpt_account_health").set_index("health_status")
for h, y in a.groupby("health"):
    chk(h, len(y), f.loc[h, "accounts"])
    chk(h + ".gmv", y.gmv.sum(), f.loc[h, "gmv"])
f = fetch("reports.rpt_monthly_summary")
f.index = pd.to_datetime(f.month_start).dt.to_period("M")
lm = m.groupby(m.first_contact_date.dt.to_period("M")).size()
dm = c.groupby(c.won.dt.to_period("M")).size()
sg = s.groupby(s.day.dt.to_period("M"))
for p, r in f.iterrows():
    chk(f"{p}.leads", lm.get(p, 0), r.leads)
    chk(f"{p}.deals", dm.get(p, 0), r.deals_won)
    chk(f"{p}.gmv", sg.price.sum().get(p, 0), r.gmv)
    chk(f"{p}.sellers", sg.seller_id.nunique().get(p, 0), r.selling_accounts)
print(f"{checks - bad} of {checks} values match")
(R / "results/validation.json").write_text(json.dumps({"checks": checks, "mismatches": bad}))


# ---------- deep dive ----------
def ci(k, n):
    x = stats.binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return [round(x.low, 4), round(x.high, 4)]


def rate(d, col="act"):
    return [int(len(d)), round(float(d[col].mean()), 4), ci(d[col].sum(), len(d))]


def p_value(d, k, v):
    return float(stats.chi2_contingency(pd.crosstab(d[k], d[v]))[1])


ob = a[a.elig]
top = a.gmv.sort_values(ascending=False)
big = e.assign(won=e.mql_id.isin(w.mql_id))
big3 = big[big.channel.isin(["organic_search", "paid_search", "social"])]
el = w[w.elig]
act5 = el[el.channel.isin(["organic_search", "paid_search", "social", "unknown", "direct_traffic"])]
two = el[el.channel.isin(["organic_search", "paid_search"])]
reps = ob[ob.sr_id.map(ob.sr_id.value_counts()) >= 30]
unk = w[w.channel == "unknown"]
top_in_unk = top.index[0] in unk.index
out = {
    "leads_2018": len(e), "won_2018": len(w), "win_rate_2018": round(len(w) / len(e), 4),
    "win_rate_by_channel [n, rate, ci]": {k: rate(v, "won") for k, v in big3.groupby("channel")},
    "win_rate_3_channels_p": p_value(big3, "channel", "won"),
    "no_channel_share_of_leads": round(float((e.channel == "unknown").mean()), 4),
    "no_channel_share_of_wins": round(len(unk) / len(w), 4),
    "no_channel_share_of_gmv": round(unk.gmv.sum() / w.gmv.sum(), 4),
    "no_channel_share_of_gmv_without_top_account":
        round((unk.gmv.sum() - top.iloc[0] * top_in_unk) / (w.gmv.sum() - top.iloc[0]), 4),
    "observed_60d": len(ob), "activated": rate(ob), "never_sold": int((ob.health == "never_sold").sum()),
    "never_sold_rate": round(float((ob.health == "never_sold").mean()), 4),
    "activation_by_channel_p": p_value(act5, "channel", "act"),
    "activation_paid_vs_organic": [rate(two[two.channel == x]) for x in ("paid_search", "organic_search")],
    "activation_paid_vs_organic_p": float(stats.fisher_exact(pd.crosstab(two.channel, two.act))[1]),
    "reps_with_30_accounts": int(reps.sr_id.nunique()),
    "activation_by_rep": sorted([rate(v)[:2] for _, v in reps.groupby("sr_id")], key=lambda x: x[1]),
    "activation_by_rep_p": p_value(reps, "sr_id", "act"),
    "accounts_with_sales": int((a.gmv > 0).sum()), "gmv": round(float(a.gmv.sum()), 2),
    "top_account_gmv_share": round(top.iloc[0] / top.sum(), 4),
    "top_10_gmv_share": round(top.head(10).sum() / top.sum(), 4),
    "median_days_to_close": float(a.close.median()),
    "median_days_to_first_sale": float((a["first"] - a.won).dt.days.median()),
    "activation_by_won_month": {str(k): rate(v)[:2] for k, v in ob.groupby(ob.won.dt.to_period("M"))},
    "activation_by_segment_30plus": {k: rate(v)[:2] for k, v in ob.groupby("business_segment") if len(v) >= 30},
}
(R / "results/analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
sys.exit(bool(bad))
