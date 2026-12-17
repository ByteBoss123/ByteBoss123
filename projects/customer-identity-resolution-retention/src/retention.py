"""Customer segmentation + 90-day lapse (churn) model with MLflow tracking.

Data: UCI Online Retail II (real UK gift/merchandise retailer, 1,067,371 invoice
lines, Dec 2009 - Dec 2011). Used as the closest public analogue to merchandise
buyer data; no public individual-level sports fan dataset exists.

Design: point-in-time snapshots. Features use only transactions before the
cutoff; the label is "no purchase in the 90 days after the cutoff".
Every cutoff has a full 365-day history (data starts 2009-12-01). Train on
4 monthly cutoffs (Dec 2010 - Mar 2011), tune on 2011-06-01, report once on
2011-09-01. No label window overlaps a later split's cutoff.
"""
import json
from pathlib import Path

import os
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "online_retail_II.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
HORIZON = pd.Timedelta(days=90)
TRAIN_CUTOFFS = ["2010-12-01", "2011-01-01", "2011-02-01", "2011-03-01"]
VALID_CUTOFF = "2011-06-01"
TEST_CUTOFF = "2011-09-01"


def load():
    d = pd.read_csv(RAW, encoding="latin1", parse_dates=["InvoiceDate"])
    raw_rows = len(d)
    d = d.dropna(subset=["Customer ID"])
    d["Customer ID"] = d["Customer ID"].astype(int)
    d["Invoice"] = d["Invoice"].astype(str)
    d["is_return"] = d["Invoice"].str.startswith("C")
    d["revenue"] = d["Quantity"] * d["Price"]
    returns = d[d["is_return"]]
    sales = d[~d["is_return"] & (d["Quantity"] > 0) & (d["Price"] > 0)]
    audit = {"raw_rows": raw_rows, "rows_with_customer_id": int(len(d)),
             "sale_rows": int(len(sales)), "return_rows": int(len(returns)),
             "customers": int(sales["Customer ID"].nunique())}
    return sales, returns, audit


def snapshot(sales, returns, cutoff):
    c = pd.Timestamp(cutoff)
    hist = sales[sales["InvoiceDate"] < c]
    active = hist[hist["InvoiceDate"] >= c - pd.Timedelta(days=365)]["Customer ID"].unique()
    h = hist[hist["Customer ID"].isin(active)]
    inv = h.groupby(["Customer ID", "Invoice"]).agg(t=("InvoiceDate", "min"), rev=("revenue", "sum")).reset_index()
    g = inv.groupby("Customer ID")
    f = pd.DataFrame({
        "recency_days": (c - g["t"].max()).dt.days,
        "tenure_days": (c - g["t"].min()).dt.days,
        "orders_total": g.size(),
        "revenue_total": g["rev"].sum(),
        "avg_order_value": g["rev"].mean(),
    })
    for w in (90, 180, 365):
        x = inv[inv["t"] >= c - pd.Timedelta(days=w)].groupby("Customer ID")
        f[f"orders_{w}d"] = x.size()
        f[f"revenue_{w}d"] = x["rev"].sum()
    prev = inv[(inv["t"] >= c - pd.Timedelta(days=180)) & (inv["t"] < c - pd.Timedelta(days=90))]
    f["orders_prev_90d"] = prev.groupby("Customer ID").size()
    gaps = inv.sort_values("t").groupby("Customer ID")["t"].diff().dt.days
    f["mean_gap_days"] = gaps.groupby(inv.sort_values("t")["Customer ID"]).mean()
    f["distinct_products"] = h.groupby("Customer ID")["StockCode"].nunique()
    r = returns[(returns["InvoiceDate"] < c) & (returns["Customer ID"].isin(active))]
    f["return_invoices"] = r.groupby("Customer ID")["Invoice"].nunique()
    f["uk"] = (h.groupby("Customer ID")["Country"].agg(lambda s: s.mode().iloc[0]) == "United Kingdom").astype(int)
    f = f.fillna(0)
    f["order_trend"] = f["orders_90d"] - f["orders_prev_90d"]
    # seasonality: did they buy in the same 90-day window one year earlier?
    ly = inv[(inv["t"] >= c - pd.Timedelta(days=365)) & (inv["t"] < c - pd.Timedelta(days=365) + HORIZON)]
    f["orders_same_window_last_year"] = ly.groupby("Customer ID").size().reindex(f.index).fillna(0)
    fut = sales[(sales["InvoiceDate"] >= c) & (sales["InvoiceDate"] < c + HORIZON)]["Customer ID"].unique()
    f["lapsed"] = (~f.index.isin(fut)).astype(int)
    f["cutoff"] = cutoff
    return f


def top_decile_lift(y, p):
    k = max(1, int(len(y) * 0.1))
    idx = np.argsort(-p)[:k]
    return float(np.mean(np.asarray(y)[idx]) / np.mean(y))


def evaluate(y, p):
    return {"roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4),
            "brier": round(brier_score_loss(y, p), 4), "top_decile_lift": round(top_decile_lift(y, p), 3)}


def psi(a, b, bins=10):
    q = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    ea = np.histogram(np.clip(a, q[0], q[-1]), q)[0] / len(a) + 1e-6
    eb = np.histogram(np.clip(b, q[0], q[-1]), q)[0] / len(b) + 1e-6
    return float(np.sum((eb - ea) * np.log(eb / ea)))


def main():
    sales, returns, audit = load()
    train = pd.concat([snapshot(sales, returns, c) for c in TRAIN_CUTOFFS])
    valid = snapshot(sales, returns, VALID_CUTOFF)
    test = snapshot(sales, returns, TEST_CUTOFF)
    feats = [c for c in train.columns if c not in ("lapsed", "cutoff")]
    Xtr, ytr = train[feats], train["lapsed"]
    Xva, yva = valid[feats], valid["lapsed"]
    Xte, yte = test[feats], test["lapsed"]

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("customer_lapse_90d")
    results = {"data_audit": audit,
               "snapshot_sizes": {"train": int(len(train)), "valid": int(len(valid)), "test": int(len(test))},
               "lapse_rate": {"train": round(ytr.mean(), 4), "valid": round(yva.mean(), 4), "test": round(yte.mean(), 4)},
               "models": {}}

    # 1) rule baseline: "lapsed if no order in the last 90 days"
    rule = lambda X: (X["recency_days"] / 365).clip(0, 1).to_numpy()
    with mlflow.start_run(run_name="rule_recency"):
        m = {"valid": evaluate(yva, rule(Xva)), "test": evaluate(yte, rule(Xte))}
        mlflow.log_metrics({f"{k}_{s}": v for s in m for k, v in m[s].items()})
        results["models"]["rule_recency"] = m

    # 2) logistic regression on log features
    logf = lambda X: np.log1p(X.clip(lower=0)).assign(order_trend=X["order_trend"])
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    with mlflow.start_run(run_name="logistic"):
        lr.fit(logf(Xtr), ytr)
        m = {"valid": evaluate(yva, lr.predict_proba(logf(Xva))[:, 1]),
             "test": evaluate(yte, lr.predict_proba(logf(Xte))[:, 1])}
        mlflow.log_params({"C": 1.0, "features": len(feats)})
        mlflow.log_metrics({f"{k}_{s}": v for s in m for k, v in m[s].items()})
        results["models"]["logistic"] = m

    # 3) XGBoost: small grid, pick on validation PR-AUC, test touched once
    best = None
    for depth in (3, 4, 6):
        for lr_ in (0.03, 0.1):
            params = {"max_depth": depth, "learning_rate": lr_, "n_estimators": 2000, "subsample": 0.8,
                      "colsample_bytree": 0.8, "min_child_weight": 5, "eval_metric": "logloss",
                      "early_stopping_rounds": 100, "random_state": 42}
            with mlflow.start_run(run_name=f"xgb_d{depth}_lr{lr_}"):
                clf = xgb.XGBClassifier(**params)
                clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
                v = evaluate(yva, clf.predict_proba(Xva)[:, 1])
                mlflow.log_params({k: params[k] for k in ("max_depth", "learning_rate")} | {"best_iteration": clf.best_iteration})
                mlflow.log_metrics({f"{k}_valid": x for k, x in v.items()})
                if best is None or v["pr_auc"] > best[1]["pr_auc"]:
                    best = (clf, v, params)
    clf, v, params = best
    p_te = clf.predict_proba(Xte)[:, 1]
    with mlflow.start_run(run_name="xgb_selected_test"):
        t = evaluate(yte, p_te)
        mlflow.log_params({k: params[k] for k in ("max_depth", "learning_rate")})
        mlflow.log_metrics({f"{k}_test": x for k, x in t.items()})
        mlflow.xgboost.log_model(clf, name="model")
    results["models"]["xgboost"] = {"selected": {"max_depth": params["max_depth"], "learning_rate": params["learning_rate"]},
                                    "valid": v, "test": t}
    # seasonal prior-shift correction: at scoring time (2011-09-01) the lapse rate
    # observed for the same season last year (cutoff 2010-09-01, labels closed
    # 2010-11-30) is already known; shift the model's intercept to that rate.
    ly_rate = snapshot(sales, returns, "2010-09-01")["lapsed"].mean()
    tr_rate = ytr.mean()
    logit = lambda p: np.log(p / (1 - p))
    shift = logit(ly_rate) - logit(tr_rate)
    p_adj = 1 / (1 + np.exp(-(logit(np.clip(p_te, 1e-6, 1 - 1e-6)) + shift)))
    results["seasonal_recalibration"] = {
        "train_lapse_rate": round(float(tr_rate), 4), "same_season_last_year_lapse_rate": round(float(ly_rate), 4),
        "test_actual_lapse_rate": round(float(yte.mean()), 4),
        "mean_predicted_before": round(float(p_te.mean()), 4), "mean_predicted_after": round(float(p_adj.mean()), 4),
        "brier_before": round(brier_score_loss(yte, p_te), 4), "brier_after": round(brier_score_loss(yte, p_adj), 4)}
    with mlflow.start_run(run_name="xgb_selected_test_recalibrated"):
        mlflow.log_metrics({"brier_test": results["seasonal_recalibration"]["brier_after"],
                            "lapse_prior_shift_logit": float(shift)})
    p_te = p_adj
    imp = pd.Series(clf.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    results["xgb_top_features_by_gain"] = imp.head(6).round(2).to_dict()

    # monitoring: feature drift between training and the scored test population
    results["psi_train_vs_test"] = {c: round(psi(Xtr[c].to_numpy(), Xte[c].to_numpy()), 3)
                                    for c in ["recency_days", "orders_365d", "revenue_365d", "avg_order_value"]}
    # calibration table on test
    cal = pd.DataFrame({"p": p_te, "y": yte.to_numpy()})
    cal["bin"] = pd.qcut(cal["p"], 10, labels=False, duplicates="drop")
    cal.groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size")).round(4).to_csv(OUT / "calibration_test.csv")

    # segmentation at the test cutoff (log RFM, k by silhouette)
    rfm = np.log1p(test[["recency_days", "orders_365d", "revenue_365d"]])
    Z = StandardScaler().fit_transform(rfm)
    sil = {}
    for k in range(3, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Z)
        sil[k] = round(silhouette_score(Z, km.labels_, sample_size=3000, random_state=42), 4)
    k = max(sil, key=sil.get)
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Z)
    test = test.assign(segment=km.labels_, lapse_risk=p_te)
    prof = test.groupby("segment").agg(
        customers=("lapsed", "size"), median_recency=("recency_days", "median"),
        median_orders_365d=("orders_365d", "median"), median_revenue_365d=("revenue_365d", "median"),
        predicted_lapse=("lapse_risk", "mean"), actual_lapse=("lapsed", "mean")).round(3)
    # name segments by revenue then recency
    order = prof.sort_values(["median_revenue_365d"], ascending=False).index.tolist()
    names = ["Core high-value", "Regular", "Occasional", "Lapsing / one-off", "Dormant", "Other"]
    name_map = {seg: names[i] for i, seg in enumerate(order)}
    prof.insert(0, "segment_name", prof.index.map(name_map))
    test["segment_name"] = test["segment"].map(name_map)
    results["segmentation"] = {"k": k, "silhouette_by_k": sil, "profiles": prof.reset_index().to_dict(orient="records")}

    # action list: highest-risk customers among above-median 365d revenue,
    # sized to 10% of the scored base
    hv = test[test["revenue_365d"] >= test["revenue_365d"].median()]
    act = hv.sort_values("lapse_risk", ascending=False).head(int(len(test) * 0.1))
    results["outreach_list"] = {"customers": int(len(act)), "actual_lapse_rate": round(act["lapsed"].mean(), 4),
                                "revenue_365d_at_risk": round(float(act["revenue_365d"].sum()), 2)}

    test.reset_index().rename(columns={"Customer ID": "customer_id"}).to_csv(OUT / "customer_scores_test.csv", index=False)
    (OUT / "retention_metrics.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
