"""Which Medicare members still have an open flu-shot gap, and how could a plan reach them?

Survey rounds are in time order: member traits come from the fall 2023 and winter 2024 interviews, the outcome
(no flu shot last winter) from the summer 2024 interview."""
from __future__ import annotations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COVID = "covid_vaccine"
YES_NO = {  # 1 = yes, 2 = no; everything else is missing
    "saw_provider": "ACW_PROVYR", "wellness_visit": "PRV_WELLNESS", COVID: "PRV_ONEDOSE",
    "avoids_doctor": "ACC_MCAVOID", "goes_soon_when_sick": "ACC_MCDRSOON", "keeps_sickness_private": "ACC_MCSICK",
    "delayed_care_cost": "ACC_HCDELAY", "trouble_getting_care": "ACC_HCTROUBL", "usual_place": "ACW_PLACEPAR",
    "smartphone": "KNW_COMPPHON", "internet": "KNW_INTERNET", "online_health_info": "KNW_KCOMINTE",
    "messages_provider_online": "KNW_KCOMCOMM", "books_online": "KNW_KCOMAPPO", "takes_rx": "ACW_ANYRX",
    "hypertension": "HLT_OCHBP", "high_cholesterol": "HLT_OCCHOLES", "diabetes": "HLT_OCBETES", "copd_asthma": "HLT_OCEMPHYS",
    "cancer": "HLT_OCCANCER", "depression": "HLT_OCDEPRSS", "kidney": "HLT_OCKIDNY", "smokes": "RSK_SMKNOWAL",
    "walking_difficulty": "HLT_DISWALK", "eye_exam": "HLT_EDOCEXAM", "fell": "FAL_FALLANY",
}
CODES = {"age_group": "DEM_AGE", "sex": "DEM_SEX", "race": "DEM_RACE", "education": "DEM_EDU", "marital": "DEM_MARSTA",
         "income": "DEM_INCOME", "metro": "DEM_CBSA", "general_health": "HLT_GENHELTH", "knows_medicare": "KNW_KCARKNOW"}


def load(root: Path) -> pd.DataFrame:
    f, w, s = (pd.read_csv(root / "2023" / f"sfpuf2023_{k}.csv", low_memory=False) for k in ("1_fall", "2_winter", "3_summer"))
    d = s[["PUF_ID", "PVS_FLUSHOT", "PUFSWGT"]].merge(f, on="PUF_ID", validate="1:1").merge(w, on="PUF_ID", validate="1:1", suffixes=("", "_w"))
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    o = pd.DataFrame({"id": d.PUF_ID, "weight": d.PUFSWGT, "age": num("DEM_AGE")})
    o["ma"] = (num("ADM_MA_FLAG_YR") == 3).astype(int)          # Medicare Advantage all year
    o["dual"] = (num("ADM_DUAL_FLAG_YR") != 1).astype(int)       # Medicaid for part or all of the year
    o["gap"] = num("PVS_FLUSHOT").map({1: 0, 2: 1})
    for k, c in YES_NO.items():
        o[k] = num(c).map({1: 1, 2: 0})
    for k, c in CODES.items():
        o[k] = num(c)
    # age group 1 is under 65
    return o[(o.age >= 2) & o.gap.notna()].drop(columns="age").reset_index(drop=True)


def design(d: pd.DataFrame, covid: bool = True) -> pd.DataFrame:
    x = d[["ma", "dual", *[k for k in YES_NO if covid or k != COVID]]].copy()
    for k in CODES:
        x = x.join(pd.get_dummies(d[k], prefix=k, dtype=float))
    return x


def logit():
    return make_pipeline(SimpleImputer(strategy="most_frequent", add_indicator=True), StandardScaler(), LogisticRegression(C=0.03, max_iter=5000))


def gbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=60, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.5, reg_lambda=10, random_state=0, n_jobs=2, verbose=-1)


def top(y, p, frac):
    k = int(round(len(y) * frac))
    hit = int(np.asarray(y)[np.argsort(-np.asarray(p), kind="stable")[:k]].sum())
    return {"contacted": k, "open_gaps_reached": hit, "hit_rate": round(hit / k, 3), "vs_random": round(hit / k / np.mean(y), 2)}


def boot(y, p, n=2000, seed=0):
    r, y, p = np.random.default_rng(seed), np.asarray(y), np.asarray(p)
    v = [roc_auc_score(y[i], p[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5]).round(3).tolist()


def run(d: pd.DataFrame) -> dict:
    tr, te = train_test_split(d, test_size=0.3, stratify=d.gap.astype(str) + d.ma.astype(str), random_state=0)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    X, Xt = design(tr), design(te).reindex(columns=design(tr).columns, fill_value=0)
    score = {n: roc_auc_score(tr.gap, cross_val_predict(m, X, tr.gap, cv=cv, method="predict_proba")[:, 1]) for n, m in (("logistic", logit()), ("lightgbm", gbm()))}
    best = max(score, key=score.get)
    make = {"logistic": logit, "lightgbm": gbm}[best]
    p = make().fit(X, tr.gap).predict_proba(Xt)[:, 1]
    X2, X2t = design(tr, False), design(te, False).reindex(columns=design(tr, False).columns, fill_value=0)
    p2 = make().fit(X2, tr.gap).predict_proba(X2t)[:, 1]
    rule = (te.wellness_visit.fillna(1) == 0).astype(int)
    ma = (te.ma == 1).to_numpy()
    lr = logit().fit(X, tr.gap)
    names = lr[0].get_feature_names_out(X.columns)
    co = pd.Series(lr[-1].coef_[0], index=names).sort_values()
    return {"members": len(d), "ma_members": int(d.ma.sum()), "train": len(tr), "test": len(te), "test_gaps": int(te.gap.sum()),
            "cv_auc": {k: round(v, 3) for k, v in score.items()}, "chosen": best,
            "test_auc": round(roc_auc_score(te.gap, p), 3), "test_auc_ci95": boot(te.gap, p), "test_ap": round(average_precision_score(te.gap, p), 3),
            "test_auc_ma_only": round(roc_auc_score(te.gap[ma], p[ma]), 3), "test_ma": int(ma.sum()),
            "test_auc_without_covid_vaccine": round(roc_auc_score(te.gap, p2), 3),
            "test_auc_rule_no_wellness_visit": round(roc_auc_score(te.gap, rule), 3),
            "top20": top(te.gap, p, 0.2), "top20_without_covid_vaccine": top(te.gap, p2, 0.2), "base_rate": round(te.gap.mean(), 3),
            "lowest_risk_signs": co.head(5).round(2).to_dict(), "highest_risk_signs": co.tail(5).round(2).to_dict()}
