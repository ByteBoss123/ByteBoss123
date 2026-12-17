"""Write Tableau-ready CSVs from the pipeline outputs and package them with a
workbook (dashboard/identity_retention.twbx). Open the .twbx in Tableau
Desktop or Tableau Public; data travels inside the package."""
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import quoteattr

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DASH = ROOT / "dashboard"
DATA = DASH / "data"
DATA.mkdir(parents=True, exist_ok=True)


def tables():
    er = json.loads((OUT / "er_metrics.json").read_text())
    rt = json.loads((OUT / "retention_metrics.json").read_text())
    rows = []
    for method, key in [("Exact first + last name + birth year", "deterministic_eval"),
                        ("Probabilistic + household guard", "probabilistic_eval")]:
        for m in ("precision", "recall", "f1"):
            rows.append({"method": method, "metric": m.upper() if m == "f1" else m.title(), "value": er[key][m]})
    t = {"er_methods": pd.DataFrame(rows)}

    sw = pd.read_csv(OUT / "threshold_sweep_calibration.csv")
    t["er_threshold_sweep"] = sw.melt(id_vars="threshold", value_vars=["precision", "recall", "f1"],
                                      var_name="metric", value_name="value")

    rows = []
    for label, key in [("Name changed", "name_changed"), ("Address changed", "address_changed")]:
        rows.append({"change_type": label, "method": "Exact rule", "recall": er["recall_by_change_type_deterministic"][key]})
        rows.append({"change_type": label, "method": "Probabilistic", "recall": er["recall_by_change_type_probabilistic"][key]})
    t["er_recall_by_change"] = pd.DataFrame(rows)

    rows = []
    names = {"rule_recency": "Recency rule", "logistic": "Logistic regression", "xgboost": "XGBoost"}
    for k, v in rt["models"].items():
        for m in ("roc_auc", "pr_auc"):
            rows.append({"model": names[k], "metric": m.upper().replace("_", "-"), "value": v["test"][m]})
    t["model_comparison"] = pd.DataFrame(rows)

    seg = pd.DataFrame(rt["segmentation"]["profiles"])
    t["segments"] = seg[["segment_name", "customers", "median_recency", "median_orders_365d", "median_revenue_365d"]]
    t["segment_lapse"] = seg.melt(id_vars="segment_name", value_vars=["predicted_lapse", "actual_lapse"],
                                  var_name="series", value_name="lapse_rate").replace(
        {"predicted_lapse": "Predicted", "actual_lapse": "Actual"})

    cal = pd.read_csv(OUT / "calibration_test.csv")
    cal["risk_decile"] = cal["bin"] + 1
    t["calibration"] = cal.melt(id_vars="risk_decile", value_vars=["pred", "actual"], var_name="series",
                                value_name="lapse_rate").replace({"pred": "Predicted", "actual": "Actual"})

    sc = pd.read_csv(OUT / "customer_scores_test.csv")
    t["customer_scores"] = sc[["customer_id", "segment_name", "recency_days", "orders_365d",
                               "revenue_365d", "lapse_risk", "lapsed"]].round(4)
    for name, df in t.items():
        df.to_csv(DATA / f"{name}.csv", index=False)
    return t


DTYPE = {"object": "string", "int64": "integer", "float64": "real", "str": "string", "string": "string"}


def ds_xml(name, df):
    cols, meta = [], []
    for i, (c, dt) in enumerate(df.dtypes.items()):
        t = DTYPE.get(str(dt), "string")
        cols.append(f"<column datatype='{t}' name='{c}' ordinal='{i}' />")
        role, typ = ("dimension", "nominal") if t == "string" else ("measure", "quantitative")
        meta.append(f"<column datatype='{t}' name='[{c}]' role='{role}' type='{typ}' />")
    return f"""
    <datasource caption='{name}' inline='true' name='federated.{name}' version='18.1'>
      <connection class='federated'>
        <named-connections>
          <named-connection caption='{name}' name='textscan.{name}'>
            <connection class='textscan' directory='Data/data' filename='{name}.csv' password='' server='' />
          </named-connection>
        </named-connections>
        <relation connection='textscan.{name}' name='{name}.csv' table='[{name}#csv]' type='table'>
          <columns character-set='UTF-8' header='yes' locale='en_US' separator=','>
            {''.join(cols)}
          </columns>
        </relation>
      </connection>
      {''.join(meta)}
    </datasource>"""


def inst(ds, col, kind, agg="Sum"):
    """column-instance xml + shelf reference. kind: nk | qk(measure) | dq (continuous dimension)"""
    if kind == "nk":
        n = f"[none:{col}:nk]"
        x = f"<column-instance column='[{col}]' derivation='None' name='{n}' pivot='key' type='nominal' />"
    elif kind == "dq":
        n = f"[none:{col}:qk]"
        x = f"<column-instance column='[{col}]' derivation='None' name='{n}' pivot='key' type='quantitative' />"
    else:
        n = f"[{agg.lower()}:{col}:qk]"
        x = f"<column-instance column='[{col}]' derivation='{agg}' name='{n}' pivot='key' type='quantitative' />"
    return x, f"[federated.{ds}].{n}"


def sheet(name, ds, df, rows, cols, mark, color=None, dims_cont=()):
    deps, refs = [], {}
    for c in [*rows, *cols, *([color] if color else [])]:
        kind = "dq" if c in dims_cont else ("nk" if str(df[c].dtype) in ("object", "str", "string") else "qk")
        agg = "Avg" if kind == "qk" else "Sum"
        x, r = inst(ds, c, kind, agg)
        deps.append(x)
        refs[c] = r
    meta = []
    for c in dict.fromkeys([*rows, *cols, *([color] if color else [])]):
        t = DTYPE.get(str(df[c].dtype), "string")
        if c in dims_cont:
            meta.append(f"<column datatype='{t}' name='[{c}]' role='dimension' type='quantitative' />")
        elif t == "string":
            meta.append(f"<column datatype='{t}' name='[{c}]' role='dimension' type='nominal' />")
        else:
            meta.append(f"<column datatype='{t}' name='[{c}]' role='measure' type='quantitative' />")
    shelf = lambda cs: " / ".join(refs[c] for c in cs) if len(cs) > 1 else refs[cs[0]]
    enc = f"<encodings><color column='{refs[color]}' /></encodings>" if color else ""
    return f"""
    <worksheet name={quoteattr(name)}>
      <layout-options><title><formatted-text><run>{name}</run></formatted-text></title></layout-options>
      <table>
        <view>
          <datasources><datasource caption='{ds}' name='federated.{ds}' /></datasources>
          <datasource-dependencies datasource='federated.{ds}'>
            {''.join(meta)}{''.join(dict.fromkeys(deps))}
          </datasource-dependencies>
          <aggregation value='true' />
        </view>
        <style />
        <panes><pane selection-relaxation-option='selection-relaxation-allow'>
          <view><breakdown value='auto' /></view><mark class='{mark}' />{enc}
        </pane></panes>
        <rows>{'(' + shelf(rows) + ')' if len(rows) > 1 else shelf(rows)}</rows>
        <cols>{'(' + shelf(cols) + ')' if len(cols) > 1 else shelf(cols)}</cols>
      </table>
    </worksheet>"""


def main():
    t = tables()
    used = ["er_methods", "er_threshold_sweep", "er_recall_by_change", "model_comparison",
            "segments", "segment_lapse", "calibration", "customer_scores"]
    sheets = [
        ("Voter Identity Resolution: Rule vs Probabilistic", "er_methods", ["method"], ["metric", "value"], "Bar", "metric", ()),
        ("Match Threshold Sweep (calibration set)", "er_threshold_sweep", ["value"], ["threshold"], "Line", "metric", ("threshold",)),
        ("Recall When a Person's Record Changed", "er_recall_by_change", ["change_type"], ["method", "recall"], "Bar", "method", ()),
        ("Lapse Model Comparison (test)", "model_comparison", ["model"], ["metric", "value"], "Bar", "metric", ()),
        ("Segments: Customers", "segments", ["segment_name"], ["customers"], "Bar", None, ()),
        ("Segments: Predicted vs Actual Lapse", "segment_lapse", ["segment_name"], ["series", "lapse_rate"], "Bar", "series", ()),
        ("Calibration by Risk Decile (test)", "calibration", ["lapse_rate"], ["risk_decile"], "Line", "series", ("risk_decile",)),
    ]
    ws = "".join(sheet(n, ds, t[ds], r, c, m, col, dc) for n, ds, r, c, m, col, dc in sheets)
    zones, zid = [], 3
    pos = [(0, 0), (33333, 0), (66666, 0), (0, 50000), (25000, 50000), (50000, 50000), (75000, 50000)]
    for (n, *_), (x, y) in zip(sheets, pos):
        w = 33334 if y == 0 else 25000
        zones.append(f"<zone h='50000' id='{zid}' name={quoteattr(n)} w='{w}' x='{x}' y='{y}' />")
        zid += 1
    dash = f"""
    <dashboard name='Fan Identity and Retention'>
      <style />
      <size maxheight='1000' maxwidth='1600' minheight='1000' minwidth='1600' />
      <zones><zone h='100000' id='2' type-v2='layout-flow' w='100000' x='0' y='0' param='vert'>
        <zone h='100000' id='1' type-v2='layout-basic' w='100000' x='0' y='0'>{''.join(zones)}</zone>
      </zone></zones>
    </dashboard>"""
    windows = "".join(f"<window class='worksheet' name={quoteattr(n)} />" for n, *_ in sheets)
    xml = f"""<?xml version='1.0' encoding='utf-8' ?>
<workbook source-build='2023.1.0 (20231.23.0310.1045)' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
  <preferences />
  <datasources>{''.join(ds_xml(n, t[n]) for n in used)}</datasources>
  <worksheets>{ws}</worksheets>
  <dashboards>{dash}</dashboards>
  <windows><window class='dashboard' maximized='true' name='Fan Identity and Retention' />{windows}</windows>
</workbook>"""
    twb = DASH / "identity_retention.twb"
    twb.write_text(xml, encoding="utf-8")
    with zipfile.ZipFile(DASH / "identity_retention.twbx", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(twb, "identity_retention.twb")
        for n in used:
            z.write(DATA / f"{n}.csv", f"Data/data/{n}.csv")
    print("wrote", twb, "and .twbx with", len(used), "tables")


if __name__ == "__main__":
    main()
