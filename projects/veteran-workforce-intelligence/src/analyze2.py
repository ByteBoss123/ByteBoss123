"""Part 2: earnings gap, industry representation, occupations, geography, VA disability."""
import duckdb, json, os, numpy as np, pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data"); REP = os.path.join(HERE, "..", "reports")
RAW = os.path.join(HERE, "..", "data_raw")
SRC = f"read_parquet('{DATA}/pums_universe.parquet')"
con = duckdb.connect(); con.execute("PRAGMA threads=2; PRAGMA memory_limit='4GB'")

def lab(var):
    d = pd.read_csv(os.path.join(RAW, "dict.csv"), header=None, dtype=str,
                    names=["rt","var","c","len","a","b","label"])
    d = d[(d.rt=="VAL") & (d["var"]==var)]
    return dict(zip(d["a"], d["label"]))

def wmedian(v, w):
    o = np.argsort(v); v, w = np.asarray(v)[o], np.asarray(w, float)[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1]/2.0)]) if c[-1] > 0 else float("nan")

out = {}
FT = "ESR IN ('1','2') AND CAST(WKHP AS INTEGER) >= 35 AND CAST(WKWN AS INTEGER) >= 50 AND CAST(WAGP AS DOUBLE) > 0"

# ---- 1. Earnings ------------------------------------------------------------
ft = con.execute(f"""
  SELECT CAST(WAGP AS DOUBLE) wagp, CAST(AGEP AS INTEGER) age, CAST(SCHL AS INTEGER) schl,
         CAST(SEX AS INTEGER) sex, STATE, INDP, OCCP, CAST(PWGTP AS DOUBLE) wt,
         CASE WHEN MIL='2' THEN 1 ELSE 0 END vet
  FROM {SRC} WHERE {FT}""").df()
print("full-time year-round records:", len(ft), "veterans:", int(ft.vet.sum()))

med_v = wmedian(ft.loc[ft.vet==1,"wagp"], ft.loc[ft.vet==1,"wt"])
med_n = wmedian(ft.loc[ft.vet==0,"wagp"], ft.loc[ft.vet==0,"wt"])
out["earnings"] = {
    "sample": "full-time year-round workers (35+ hrs, 50+ weeks) with positive wages",
    "records": int(len(ft)), "veteran_records": int(ft.vet.sum()),
    "median_wage_veteran": round(med_v), "median_wage_non_veteran": round(med_n),
    "raw_median_gap_pct": round(100*(med_v-med_n)/med_n, 1),
}

# Regression-adjusted gap on log wages
ft["logw"] = np.log(ft["wagp"])
X = pd.DataFrame({"vet": ft.vet, "age": ft.age, "age2": ft.age**2, "female": (ft.sex==2).astype(int)})
X = pd.concat([X,
               pd.get_dummies(ft.schl, prefix="ed", drop_first=True, dtype=float),
               pd.get_dummies(ft.STATE, prefix="st", drop_first=True, dtype=float)], axis=1)
m = sm.WLS(ft.logw, sm.add_constant(X), weights=ft.wt).fit(cov_type="HC1")
b, s = float(m.params["vet"]), float(m.bse["vet"])
out["earnings"]["adjusted_log_wage_premium"] = {
    "controls": "age, age squared, sex, educational attainment, state fixed effects",
    "coefficient": round(b, 4), "std_error": round(s, 4),
    "pct_effect": round(100*(np.exp(b)-1), 2),
    "ci95_pct": [round(100*(np.exp(b-1.96*s)-1), 2), round(100*(np.exp(b+1.96*s)-1), 2)],
    "n": int(m.nobs), "r_squared": round(float(m.rsquared), 4),
}
print("adjusted veteran wage effect:", out["earnings"]["adjusted_log_wage_premium"])

# ---- 2. Industry representation --------------------------------------------
ind = con.execute(f"""
  SELECT INDP, SUM(CAST(PWGTP AS DOUBLE)) FILTER (WHERE MIL='2') vet_emp,
         SUM(CAST(PWGTP AS DOUBLE)) tot_emp
  FROM {SRC} WHERE ESR IN ('1','2') AND INDP IS NOT NULL AND INDP <> 'bbbb'
  GROUP BY 1""").df()
ilab = lab("INDP")
ind["label"] = ind.INDP.map(ilab)
ind["sector"] = ind.label.str.split("-").str[0]
overall = ind.vet_emp.sum()/ind.tot_emp.sum()
sec = ind.groupby("sector", as_index=False)[["vet_emp","tot_emp"]].sum()
sec["vet_share"] = sec.vet_emp/sec.tot_emp
sec["representation_index"] = sec.vet_share/overall
sec = sec[sec.tot_emp > 500_000].sort_values("representation_index", ascending=False)
sec.round(4).to_csv(os.path.join(REP, "industry_representation.csv"), index=False)
out["industry"] = {
    "veteran_share_of_all_employment": round(float(overall), 4),
    "most_over_represented": sec.head(5)[["sector","vet_share","representation_index","tot_emp"]].round(3).to_dict("records"),
    "most_under_represented": sec.tail(5)[["sector","vet_share","representation_index","tot_emp"]].round(3).to_dict("records"),
}

# Detailed industries, for the dashboard
ind["vet_share"] = ind.vet_emp/ind.tot_emp
ind["representation_index"] = ind.vet_share/overall
ind[ind.tot_emp > 200_000].sort_values("representation_index", ascending=False)\
   .round(4).to_csv(os.path.join(REP, "industry_detail.csv"), index=False)

# ---- 3. Occupations veterans concentrate in --------------------------------
occ = con.execute(f"""
  SELECT OCCP, SUM(CAST(PWGTP AS DOUBLE)) FILTER (WHERE MIL='2') vet_emp,
         SUM(CAST(PWGTP AS DOUBLE)) tot_emp
  FROM {SRC} WHERE ESR IN ('1','2') AND OCCP IS NOT NULL AND OCCP <> 'bbbb'
  GROUP BY 1""").df()
olab = lab("OCCP"); occ["label"] = occ.OCCP.map(olab)
occ["vet_share"] = occ.vet_emp/occ.tot_emp
occ["representation_index"] = occ.vet_share/overall
occ[occ.vet_emp > 20_000].sort_values("vet_emp", ascending=False).head(25)\
   .round(4).to_csv(os.path.join(REP, "top_veteran_occupations.csv"), index=False)
out["occupations_top_by_veteran_headcount"] = occ[occ.vet_emp>20_000]\
    .sort_values("vet_emp", ascending=False).head(8)[["label","vet_emp","representation_index"]]\
    .round(2).to_dict("records")

# ---- 4. Geography: where the hiring pool is --------------------------------
st = con.execute(f"""
  SELECT STATE,
    SUM(CAST(PWGTP AS DOUBLE)) FILTER (WHERE MIL='2') vet_pop,
    SUM(CAST(PWGTP AS DOUBLE)) pop,
    SUM(CAST(PWGTP AS DOUBLE)) FILTER (WHERE MIL='2' AND ESR IN ('1','2')) vet_emp,
    SUM(CAST(PWGTP AS DOUBLE)) FILTER (WHERE MIL='2' AND ESR IN ('1','2','3')) vet_lf
  FROM {SRC} GROUP BY 1""").df()
slab = lab("STATE")
st["state"] = st.STATE.map(lambda x: slab.get(x, x).split("/")[0])
st["state_abbr"] = st.STATE.map(lambda x: slab.get(x, x).split("/")[-1])
st["vet_share_of_working_age"] = st.vet_pop/st["pop"]
st["vet_emp_ratio"] = st.vet_emp/st.vet_pop
st = st.sort_values("vet_pop", ascending=False)
st.round(4).to_csv(os.path.join(REP, "state_veteran_workforce.csv"), index=False)
out["geography"] = {
    "largest_veteran_hiring_pools": st.head(8)[["state","vet_pop","vet_share_of_working_age","vet_emp_ratio"]].round(4).to_dict("records"),
    "highest_veteran_density": st.sort_values("vet_share_of_working_age", ascending=False)\
        .head(5)[["state","vet_share_of_working_age","vet_pop"]].round(4).to_dict("records"),
}

# ---- 5. VA service-connected disability ------------------------------------
dis = con.execute(f"""
  SELECT DRATX, DRAT,
    SUM(CAST(PWGTP AS DOUBLE)) pop,
    SUM(CAST(PWGTP AS DOUBLE)) FILTER (WHERE ESR IN ('1','2')) emp
  FROM {SRC} WHERE MIL='2' GROUP BY 1,2""").df()
dlab = lab("DRAT")
tot = dis["pop"].sum()
rated = dis.loc[dis.DRATX=="1","pop"].sum()
band = dis[dis.DRATX=="1"].groupby("DRAT", as_index=False)[["pop","emp"]].sum()
band["label"] = band.DRAT.map(dlab)
band["emp_ratio"] = band.emp/band["pop"]
band.round(4).to_csv(os.path.join(REP, "va_disability_employment.csv"), index=False)
out["va_service_connected_disability"] = {
    "share_of_working_age_veterans_with_a_rating": round(float(rated/tot), 4),
    "employment_ratio_by_rating": band[["label","pop","emp_ratio"]].round(4).to_dict("records"),
}

json.dump(out, open(os.path.join(REP, "results_part2.json"), "w"), indent=2)
print(json.dumps({k: out[k] for k in ["earnings","industry","geography","va_service_connected_disability"]}, indent=2)[:4000])
