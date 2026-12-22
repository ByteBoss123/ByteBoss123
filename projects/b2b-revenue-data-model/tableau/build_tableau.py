"""Build tableau/B2B_Funnel_to_Account_Health.twbx from the verified extracts in dashboard/extracts.
The CSVs are packaged inside the workbook, so it opens on any machine. Usage: python tableau/build_tableau.py"""
import csv, io, uuid, zipfile
from pathlib import Path
from xml.sax.saxutils import quoteattr as q, escape

ROOT = Path(__file__).resolve().parents[1]
EX, OUT = ROOT / "dashboard/extracts", ROOT / "tableau/B2B_Funnel_to_Account_Health"
BLUE = "#2A78D6"
read = lambda t: list(csv.DictReader(open(EX / f"{t}.csv", encoding="utf-8")))

# ---------- data (reshaped from the extracts, no new numbers) ----------
f = read("rpt_channel_funnel")
a = [r for r in read("dim_account") if r["is_activation_eligible"] == "t"]
leads, won = (sum(int(r[k]) for r in f) for k in ("leads", "won"))
pct = lambda x, n: f"{100 * x / n:.1f}%"
DATA = {
    "kpis": [dict(metric=m, value=v) for m, v in [
        ("1. Leads in 2018", f"{leads:,}"),
        ("2. Win rate (160 days)", pct(won, leads)),
        ("3. Sold within 60 days", pct(sum(r["is_activated"] == "t" for r in a), len(a))),
        ("4. Never made a sale", pct(sum(r["health_status"] == "never_sold" for r in a), len(a)))]],
    "monthly_sales": [dict(month=r["month_start"][:7], sales=r["gmv"], selling_accounts=r["selling_accounts"], deals_won=r["deals_won"])
                      for r in read("rpt_monthly_summary") if r["month_start"] >= "2018-01-01"],
    "channel_funnel": [dict(channel=r["channel"].replace("_", " ").capitalize(), win_rate=r["win_rate"], leads=r["leads"], won=r["won"], sales=r["gmv"])
                       for r in f if int(r["leads"]) >= 100],
    "account_health": [dict(status=r["health_status"].replace("_", " ").capitalize(), accounts=r["accounts"], sales=r["gmv"])
                       for r in read("rpt_account_health") if r["health_status"] != "not_observable"],
    "sales_reps": [dict(rep="Rep " + r["sales_rep_id"][:6], activation_rate=r["activation_rate"], deals_won=r["deals_won"], sales=r["gmv"])
                   for r in read("rpt_rep_performance") if int(r["eligible_accounts"]) >= 30],
}
# field: (caption, type, number format)
F = {"metric": ("Metric", "string", ""), "value": ("Value", "string", ""), "month": ("Month", "string", ""),
     "channel": ("Channel", "string", ""), "status": ("Status", "string", ""), "rep": ("Sales rep", "string", ""),
     "sales": ("Account sales (BRL)", "real", "n#,##0"), "win_rate": ("Win rate", "real", "p0.0%"),
     "activation_rate": ("Sold within 60 days", "real", "p0.0%"), "leads": ("Leads", "integer", "n#,##0"),
     "won": ("Deals won", "integer", "n#,##0"), "deals_won": ("Deals won", "integer", "n#,##0"),
     "accounts": ("Accounts", "integer", "n#,##0"), "selling_accounts": ("Accounts that sold", "integer", "n#,##0")}


def column(c, pad):
    cap, dt, fmt = F[c]
    role = "role='dimension' type='nominal'" if dt == "string" else "role='measure' type='quantitative'"
    return f"{pad}<column caption={q(cap)} datatype='{dt}'{f' default-format={q(fmt)}' if fmt else ''} name='[{c}]' {role} />"


def datasource(t):
    cols = list(DATA[t][0])
    rel = "".join(f"<column datatype='{F[c][1]}' name='{c}' ordinal='{i}' />" for i, c in enumerate(cols))
    return f"""    <datasource caption='{t}' inline='true' name='federated.{t}' version='18.1'>
      <connection class='federated'>
        <named-connections><named-connection caption='{t}' name='textscan.{t}'>
          <connection class='textscan' directory='Data/b2b' filename='{t}.csv' password='' server='' />
        </named-connection></named-connections>
        <relation connection='textscan.{t}' name='{t}.csv' table='[{t}#csv]' type='table'>
          <columns character-set='UTF-8' header='yes' locale='en_US' separator=','>{rel}</columns>
        </relation>
      </connection>
""" + "\n".join(column(c, "      ") for c in cols) + "\n    </datasource>"


uid = lambda: "{" + str(uuid.uuid4()).upper() + "}"
inst = lambda c: f"[none:{c}:nk]" if F[c][1] == "string" else f"[sum:{c}:qk]"


def worksheet(name, t, rows, cols, label, sub, tips=(), sort=None, kpi=False):
    D = f"federated.{t}"
    ref = lambda c: f"[{D}].{inst(c)}"
    used = list(dict.fromkeys([x for x in (rows, cols, label, *tips) if x]))
    deps = "\n".join(column(c, "            ") for c in used) + "\n" + "\n".join(
        f"            <column-instance column='[{c}]' derivation='{'None' if F[c][1] == 'string' else 'Sum'}' name='{inst(c)}' pivot='key' type='{'nominal' if F[c][1] == 'string' else 'quantitative'}' />" for c in used)
    srt = "" if not sort else (f"          <filter class='categorical' column='{ref(sort[0])}'><groupfilter function='level-members' level='{inst(sort[0])}' user:ui-enumeration='all' user:ui-marker='enumerate' /></filter>\n"
                              f"          <computed-sort column='{ref(sort[0])}' direction='DESC' using='{ref(sort[1])}' />\n")
    style = "<style><style-rule element='cell'><format attr='font-size' value='22' /><format attr='font-weight' value='bold' /><format attr='text-align' value='center' /></style-rule></style>" if kpi else "<style />"
    pane = "" if kpi else f"<style><style-rule element='mark'><format attr='mark-color' value='{BLUE}' /><format attr='mark-labels-show' value='true' /></style-rule></style>"
    enc = f"<text column='{ref(label)}' />" + "".join(f"<tooltip column='{ref(c)}' />" for c in tips)
    return f"""    <worksheet name={q(name)}>
      <layout-options><title><formatted-text><run bold='true'>{escape(name)}</run><run fontcolor='#5b6472' fontsize='9'>&#10;{escape(sub)}</run></formatted-text></title></layout-options>
      <table>
        <view>
          <datasources><datasource caption='{t}' name='{D}' /></datasources>
          <datasource-dependencies datasource='{D}'>
{deps}
          </datasource-dependencies>
{srt}          <aggregation value='true' />
        </view>
        {style}
        <panes><pane selection-relaxation-option='selection-relaxation-allow'>
          <view><breakdown value='auto' /></view>
          <mark class='{'Text' if kpi else 'Bar'}' />
          <encodings>{enc}</encodings>{pane}
        </pane></panes>
        <rows>{ref(rows) if rows else ''}</rows>
        <cols>{ref(cols)}</cols>
      </table>
      <simple-id uuid='{uid()}' />
    </worksheet>"""


DASH = "B2B Funnel to Account Health"
SHEETS = {
    "Headline Numbers": worksheet("Headline Numbers", "kpis", None, "metric", "value",
        "Last two: 724 accounts observed for 60+ days", kpi=True),
    "Account Sales by Month": worksheet("Account Sales by Month", "monthly_sales", "sales", "month", "sales",
        "Item value sold by signed accounts, in BRL. Not platform revenue.", ("selling_accounts", "deals_won")),
    "Win Rate by Channel": worksheet("Win Rate by Channel", "channel_funnel", "channel", "win_rate", "win_rate",
        "2018 leads, channels with 100+ leads. Unknown means no source was recorded.", ("leads", "won", "sales"), ("channel", "win_rate")),
    "Account Health": worksheet("Account Health", "account_health", "status", "accounts", "accounts",
        "On Aug 31, 2018. Active: sold in last 30 days. At risk: 31-60. Dormant: over 60.", ("sales",), ("status", "accounts")),
    "Accounts Selling Within 60 Days, by Rep": worksheet("Accounts Selling Within 60 Days, by Rep", "sales_reps", "rep", "activation_rate", "activation_rate",
        "Reps with 30+ observed accounts. Accounts were not randomly assigned, so not a skill ranking.", ("deals_won", "sales"), ("rep", "activation_rate")),
}
W, H = 1400, 900
sx, sy = (lambda p: round(p * 100000 / W)), (lambda p: round(p * 100000 / H))
names = list(SHEETS)
boxes = [(names[0], 0, 50, 1400, 170), (names[1], 0, 220, 700, 340), (names[2], 700, 220, 700, 340), (names[3], 0, 560, 700, 340), (names[4], 700, 560, 700, 340)]
zones = f"<zone h='{sy(50)}' id='3' type-v2='title' w='100000' x='0' y='0' />" + "".join(
    f"\n          <zone h='{sy(h)}' id='{i}' name={q(n)} type-v2='visual' w='{sx(w)}' x='{sx(x)}' y='{sy(y)}' />" for i, (n, x, y, w, h) in enumerate(boxes, 4))
cards = "<cards><edge name='left'><strip size='160'><card type='pages' /><card type='filters' /><card type='marks' /></strip></edge><edge name='top'><strip size='31'><card type='columns' /></strip><strip size='31'><card type='rows' /></strip><strip size='31'><card type='title' /></strip></edge></cards>"
wins = "\n".join(f"    <window class='worksheet' name={q(n)}>{cards}<simple-id uuid='{uid()}' /></window>" for n in names)
twb = f"""<?xml version='1.0' encoding='utf-8' ?>
<workbook original-version='18.1' source-build='2026.2.0 (20262.26.0528.2205)' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
  <document-format-change-manifest><SheetIdentifierTracking /><SortTagCleanup /><WindowsPersistSimpleIdentifiers /></document-format-change-manifest>
  <preferences />
  <datasources>
{chr(10).join(datasource(t) for t in DATA)}
  </datasources>
  <worksheets>
{chr(10).join(SHEETS.values())}
  </worksheets>
  <dashboards>
    <dashboard name={q(DASH)}>
      <size maxheight='{H}' maxwidth='{W}' minheight='{H}' minwidth='{W}' sizing-mode='fixed' />
      <datasources />
      <zones><zone h='100000' id='2' type-v2='layout-basic' w='100000' x='0' y='0'>
          {zones}
      </zone></zones>
      <simple-id uuid='{uid()}' />
    </dashboard>
  </dashboards>
  <windows>
{wins}
    <window class='dashboard' maximized='true' name={q(DASH)}><viewpoints>{''.join(f'<viewpoint name={q(n)} />' for n in names)}</viewpoints><active id='-1' /><simple-id uuid='{uid()}' /></window>
  </windows>
</workbook>
"""
with zipfile.ZipFile(OUT.with_suffix(".twbx"), "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr(OUT.name + ".twb", twb)
    for t, rows in DATA.items():
        s = io.StringIO(); w = csv.DictWriter(s, list(rows[0]), lineterminator="\r\n"); w.writeheader(); w.writerows(rows)
        z.writestr(f"Data/b2b/{t}.csv", s.getvalue())
print(DATA["kpis"])
