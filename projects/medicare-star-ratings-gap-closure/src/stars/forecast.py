"""Which contracts will score low on member experience next year?

Target: next year's average CAHPS star (the 8 survey measures) is below 3.5, for contracts rated on at least 5
of them in both years. Models learn from 2024->2025 and 2025->2026 and are scored once on 2026->2027. Every input
is known when the earlier year's ratings are published."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .load import CAHPS
from .rating import group

LOW = 3.5


def features(m: pd.DataFrame, year: int) -> pd.DataFrame:
    x = m[m.year == year]
    f = pd.DataFrame(index=sorted(x.contract.unique()))
    c = x[x.is_cahps]
    n = c.groupby("contract").star.count()
    f["cahps_star"] = c.groupby("contract").star.mean().where(n >= 5)
    f["cahps_score"] = c.groupby("contract").score.mean()
    f["plan_rating_score"] = x[x.measure == "Rating of Health Plan"].set_index("contract").score
    f["needed_care_score"] = x[x.measure == "Getting Needed Care"].set_index("contract").score
    f["complaints"] = x[x.measure == "Complaints about the Health Plan"].set_index("contract").score
    f["leaving"] = x[(x.measure == "Members Choosing to Leave the Plan") & (x.part == "C")].set_index("contract").score
    g = x.assign(g=x.measure.map(group))
    f["clinical_star"] = g[g.g == "Clinical and other"].groupby("contract").star.mean()
    f["adherence_star"] = g[g.g == "Medication adherence"].groupby("contract").star.mean()
    # the parent organization's other contracts
    p = x.drop_duplicates("contract").set_index("contract").parent
    t = f.cahps_star.groupby(p).agg(["sum", "count"])
    tot, cnt = p.map(t["sum"]), p.map(t["count"])
    own = f.cahps_star
    f["parent_other_cahps"] = ((tot - own.fillna(0)) / (cnt - own.notna()).replace(0, np.nan))
    return f


def pairs(m, y0):
    a, b = features(m, y0), features(m, y0 + 1)[["cahps_star", "cahps_score"]].rename(columns=lambda c: "next_" + c)
    d = a.join(b, how="inner").dropna(subset=["cahps_star", "next_cahps_star"])
    return d.assign(low_next=(d.next_cahps_star < LOW).astype(int), year0=y0, contract=d.index).reset_index(drop=True)


X = ["cahps_star", "cahps_score", "plan_rating_score", "needed_care_score", "complaints", "leaving",
     "clinical_star", "adherence_star", "parent_other_cahps"]


def boot(y, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, a, b))
    v = []
    while len(v) < n:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append((roc_auc_score(y[i], a[i]), roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i])))
    q = np.percentile(v, [2.5, 97.5], axis=0).round(3)
    return q[:, 0].tolist(), q[:, 1].tolist()


def run(m) -> tuple[dict, pd.DataFrame]:
    tr, te = pd.concat([pairs(m, 2024), pairs(m, 2025)], ignore_index=True), pairs(m, 2026)
    mk = lambda C: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    cv = {C: roc_auc_score(tr.low_next, cross_val_predict(mk(C), tr[X], tr.low_next, groups=tr.contract, cv=GroupKFold(5), method="predict_proba")[:, 1])
          for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1)}
    C = max(cv, key=cv.get)
    mod = mk(C).fit(tr[X], tr.low_next)
    te["p"] = mod.predict_proba(te[X])[:, 1]
    base = -te.cahps_star
    ci, dci = boot(te.low_next, te.p, base)
    k = int(round(len(te) * 0.25))
    top, topb = te.nlargest(k, "p"), te.assign(b=base).sort_values(["b", "cahps_score"], ascending=[False, True]).head(k)
    coef = pd.Series(mod[-1].coef_[0][:len(X)], index=X).round(3).sort_values()
    rep = {"train_pairs": len(tr), "test_contracts": len(te), "test_low_next_year": int(te.low_next.sum()),
           "chosen_C": C, "cv_auc": round(cv[C], 3),
           "test_auc": round(roc_auc_score(te.low_next, te.p), 3), "test_auc_ci95": ci,
           "test_auc_last_year_star_only": round(roc_auc_score(te.low_next, base), 3), "auc_gain_ci95": dci,
           "test_ap": round(average_precision_score(te.low_next, te.p), 3), "base_rate": round(te.low_next.mean(), 3),
           "watchlist_size": k, "watchlist_hits_model": int(top.low_next.sum()), "watchlist_hits_last_year": int(topb.low_next.sum()),
           "coefficients_standardized": coef.to_dict()}
    return rep, te


def change_association(m) -> dict:
    """Within contract: when clinical stars improve, does the CAHPS score improve too?"""
    import statsmodels.formula.api as smf
    ds = []
    for y in (2024, 2025, 2026):
        a, b = features(m, y), features(m, y + 1)
        # clinical change uses only measures present in both years
        x = m[(~m.is_cahps) & m.year.isin([y, y + 1])]
        x = x[x.measure.map(group) == "Clinical and other"].pivot_table(index=["contract", "measure"], columns="year", values="star").dropna()
        clin = (x[y + 1] - x[y]).groupby("contract").mean()
        c = m[m.is_cahps & m.year.isin([y, y + 1])].pivot_table(index=["contract", "measure"], columns="year", values="score").dropna()
        n = c.groupby("contract").size()
        d = (c[y + 1] - c[y]).groupby("contract").mean()[n >= 5]
        cm = b.complaints - a.complaints
        ds.append(pd.DataFrame({"d_cahps": d, "d_clinical": clin, "d_complaints": cm, "y": y}).dropna().rename_axis("contract").reset_index())
    d = pd.concat(ds, ignore_index=True)
    f = smf.ols("d_cahps ~ d_clinical + d_complaints + C(y)", d).fit(cov_type="cluster", cov_kwds={"groups": d.contract.astype("category").cat.codes})
    ci = f.conf_int()
    return {"contract_changes": len(d), "contracts": int(d.contract.nunique()), "r2": round(f.rsquared, 3),
            **{k: {"coef": round(f.params[k], 3), "ci95": ci.loc[k].round(3).tolist(), "p": float(f"{f.pvalues[k]:.2g}")} for k in ("d_clinical", "d_complaints")}}
