"""Create the GTM dashboard in a local Metabase through its REST API.

Env: MB_URL (default http://localhost:3000), MB_EMAIL, MB_PASSWORD, PGPASSWORD.
A fresh Metabase is set up with those credentials; an existing one is logged in to.
"""
import json, os, sys, time
import requests

URL = os.getenv("MB_URL", "http://localhost:3000")
EMAIL, PW = os.environ["MB_EMAIL"], os.environ["MB_PASSWORD"]
S = requests.Session()


def api(method, path, **body):
    r = S.request(method, f"{URL}/api/{path}", json=body or None, timeout=120)
    if r.status_code >= 400:
        sys.exit(f"{method} {path} -> {r.status_code}: {r.text[:400]}")
    return r.json() if r.text else {}


props = api("GET", "session/properties")
if not props.get("has-user-setup"):
    tok = api("POST", "setup", token=props["setup-token"],
              user=dict(email=EMAIL, password=PW, password_confirm=PW, first_name="Local", last_name="Admin"),
              prefs=dict(site_name="B2B Revenue", site_locale="en"))["id"]
else:
    tok = api("POST", "session", username=EMAIL, password=PW)["id"]
S.headers["X-Metabase-Session"] = tok

dbs = api("GET", "database")["data"]
db = next((d["id"] for d in dbs if d["name"] == "B2B Revenue"), None) or api(
    "POST", "database", engine="postgres", name="B2B Revenue",
    details=dict(host="localhost", port=5432, dbname="gtm", user="gtm", password=os.getenv("PGPASSWORD", "gtm"), ssl=False))["id"]

BLUE = "#2A78D6"
BRL = {"number_style": "currency", "currency": "BRL", "currency_style": "symbol", "decimals": 0}
PCT = {"number_style": "percent", "decimals": 1}


def col(name, **kw):
    return {json.dumps(["name", name]): kw}


def bar(x, y, xt, yt, fmt=None, display="bar"):
    return dict(display=display, visualization_settings={
        "graph.dimensions": [x], "graph.metrics": [y], "graph.show_values": True,
        "graph.x_axis.title_text": xt, "graph.y_axis.title_text": yt,
        "series_settings": {y: {"color": BLUE}}, "column_settings": col(y, **(fmt or {}))})


def num(c, fmt=None):
    return dict(display="scalar", visualization_settings={"scalar.field": c, "column_settings": col(c, **(fmt or {}))})


FUNNEL = "from gtm_reports.rpt_channel_funnel"
OBS = "from gtm_marts.dim_account where is_activation_eligible"
# name, description, sql, viz, (col, row, width, height)
CARDS = [
    ("2018 leads", None, f"select sum(leads) as leads {FUNNEL}", num("leads"), (0, 0, 6, 3)),
    ("Win rate", "Won within 160 days of first contact", f"select sum(won)::numeric / sum(leads) as win_rate {FUNNEL}", num("win_rate", PCT), (6, 0, 6, 3)),
    ("Sold within 60 days of signing", "Accounts observed for 60+ days",
     f"select avg(is_activated::int) as activation_rate {OBS}", num("activation_rate", PCT), (12, 0, 6, 3)),
    ("Never made a sale", "Accounts observed for 60+ days",
     f"select avg((health_status = 'never_sold')::int) as never_sold {OBS}", num("never_sold", PCT), (18, 0, 6, 3)),
    ("Account sales by month (BRL)", "Item value sold by signed accounts, not platform revenue",
     "select to_char(month_start, 'Mon YYYY') as month, gmv from gtm_reports.rpt_monthly_summary where month_start >= '2018-01-01' order by month_start",
     bar("month", "gmv", "Month", "Sales (BRL)", BRL), (0, 3, 12, 7)),
    ("Win rate by channel", "2018 leads, channels with 100+ leads",
     f"select replace(channel, '_', ' ') as channel, win_rate {FUNNEL} where leads >= 100 order by win_rate desc",
     bar("channel", "win_rate", "Channel", "Win rate", PCT, "row"), (12, 3, 12, 7)),
    ("Account health on Aug 31, 2018", "Active: sold in last 30 days. At risk: 31-60. Dormant: over 60",
     "select replace(health_status, '_', ' ') as status, accounts from gtm_reports.rpt_account_health where health_status <> 'not_observable' order by accounts desc",
     bar("status", "accounts", "Status", "Accounts", None, "row"), (0, 10, 12, 7)),
    ("Reps with 30+ observed accounts", "Accounts were not randomly assigned, so this is not a ranking of skill",
     "select left(sales_rep_id, 6) as rep, deals_won, activation_rate, gmv from gtm_reports.rpt_rep_performance where eligible_accounts >= 30 order by deals_won desc",
     dict(display="table", visualization_settings={"column_settings": {
         **col("rep", column_title="Rep"), **col("deals_won", column_title="Deals won"),
         **col("activation_rate", column_title="Sold within 60 days", **PCT), **col("gmv", column_title="Sales", **BRL)}}), (12, 10, 12, 7)),
]
cards, results = [], {}
for k, (name, desc, sql, viz, (c, r, w, h)) in enumerate(CARDS, 1):
    card = api("POST", "card", name=name, description=desc, type="question", parameters=[],
               dataset_query=dict(type="native", database=db, native=dict(query=sql)), **viz)
    res = api("POST", f"card/{card['id']}/query")
    if res.get("status") != "completed":
        sys.exit(f"{name}: {res.get('error')}")
    results[name] = res["data"]["rows"]
    cards.append(dict(id=-k, card_id=card["id"], col=c, row=r, size_x=w, size_y=h, parameter_mappings=[], visualization_settings={}))
dash = api("POST", "dashboard", name="B2B funnel to account health")
api("PUT", f"dashboard/{dash['id']}", dashcards=cards, width="full")
print(json.dumps(dict(dashboard=f"{URL}/dashboard/{dash['id']}", session_dashboard_id=dash["id"], results=results), indent=1, default=str))
