"""Veteran workforce and market analysis from ACS 2023 1-Year PUMS.

Veteran = MIL=='2' (served on active duty in the past, not now).
Universe = civilian, age 18-64.
Standard errors use the 80 ACS replicate weights (successive difference replication).
All weighting is done in SQL so the 81 weight columns are never held in memory at once.
"""
import duckdb, json, os, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
REP = os.path.join(HERE, "..", "reports")
RAW = os.path.join(HERE, "..", "data_raw")
os.makedirs(REP, exist_ok=True)
WCOLS = ["PWGTP"] + [f"PWGTP{i}" for i in range(1, 81)]
SRC = f"read_parquet('{DATA}/pums_universe.parquet')"

con = duckdb.connect()
con.execute("PRAGMA threads=2; PRAGMA memory_limit='4GB'")

VET = "MIL = '2'"
LF = "ESR IN ('1','2','3')"
EMP = "ESR IN ('1','2')"
UNEMP = "ESR = '3'"


def se(point, reps):
    reps = np.asarray(reps, dtype=float)
    return float(np.sqrt((4.0 / 80.0) * np.sum((reps - point) ** 2)))


def weighted_counts(group_sql, measures, where="TRUE"):
    """Return a DataFrame: one row per replicate weight, one column per measure."""
    sel = []
    for w in WCOLS:
        for name, cond in measures.items():
            sel.append(f"SUM(CASE WHEN {cond} THEN CAST({w} AS DOUBLE) ELSE 0 END) AS \"{name}__{w}\"")
    q = f"SELECT {', '.join(sel)} FROM {SRC} WHERE {where} AND ({group_sql})"
    row = con.execute(q).df().iloc[0]
    data = {name: [row[f"{name}__{w}"] for w in WCOLS] for name in measures}
    return pd.DataFrame(data, index=WCOLS)


def rate(counts, num, den):
    vals = (counts[num] / counts[den]).values
    return round(float(vals[0]), 4), round(se(vals[0], vals[1:]), 4)


MEAS = {"pop": "TRUE", "lf": LF, "emp": EMP, "unemp": UNEMP}
out = {
    "source": "ACS 2023 1-Year PUMS, national person file (psam_pusa/b)",
    "universe": "civilian, age 18-64, not currently on active duty",
    "veteran_definition": "MIL=2, served on active duty in the past but not now",
    "standard_errors": "80 replicate weights, successive difference replication",
}
out["unweighted_records"] = int(con.execute(f"SELECT COUNT(*) FROM {SRC}").fetchone()[0])
out["unweighted_veterans"] = int(
    con.execute(f"SELECT COUNT(*) FROM {SRC} WHERE {VET}").fetchone()[0])

cv = weighted_counts(VET, MEAS)
cn = weighted_counts(f"NOT ({VET})", MEAS)

out["population"] = {
    "veterans": round(float(cv["pop"].iloc[0])),
    "non_veterans": round(float(cn["pop"].iloc[0])),
    "veteran_share_of_working_age": round(
        float(cv["pop"].iloc[0] / (cv["pop"].iloc[0] + cn["pop"].iloc[0])), 4),
}

out["headline_rates"] = {}
for name, c in [("veteran", cv), ("non_veteran", cn)]:
    r1, s1 = rate(c, "lf", "pop")
    r2, s2 = rate(c, "emp", "pop")
    r3, s3 = rate(c, "unemp", "lf")
    out["headline_rates"][name] = {
        "labor_force_participation": {"rate": r1, "se": s1},
        "employment_population_ratio": {"rate": r2, "se": s2},
        "unemployment_rate": {"rate": r3, "se": s3},
    }

# ---- age structure and direct standardisation ------------------------------
BANDS = [(18, 24), (25, 34), (35, 44), (45, 54), (55, 64)]
rows = []
for lo, hi in BANDS:
    where = f"CAST(AGEP AS INTEGER) BETWEEN {lo} AND {hi}"
    a = weighted_counts(VET, MEAS, where)
    b = weighted_counts(f"NOT ({VET})", MEAS, where)
    rv, sv = rate(a, "emp", "pop")
    rn, sn = rate(b, "emp", "pop")
    rows.append({"age_band": f"{lo}-{hi}",
                 "veteran_pop": round(float(a["pop"].iloc[0])),
                 "non_veteran_pop": round(float(b["pop"].iloc[0])),
                 "veteran_emp_ratio": rv, "veteran_emp_ratio_se": sv,
                 "non_veteran_emp_ratio": rn, "non_veteran_emp_ratio_se": sn})
age = pd.DataFrame(rows)
age.to_csv(os.path.join(REP, "employment_by_age.csv"), index=False)

w = age["non_veteran_pop"] / age["non_veteran_pop"].sum()
out["age_standardised"] = {
    "veteran_crude_emp_ratio": out["headline_rates"]["veteran"]["employment_population_ratio"]["rate"],
    "veteran_standardised_to_non_veteran_age_mix": round(float((age["veteran_emp_ratio"] * w).sum()), 4),
    "non_veteran_crude_emp_ratio": out["headline_rates"]["non_veteran"]["employment_population_ratio"]["rate"],
    "veteran_share_aged_55_64": round(float(age.loc[4, "veteran_pop"] / age["veteran_pop"].sum()), 4),
    "non_veteran_share_aged_55_64": round(float(age.loc[4, "non_veteran_pop"] / age["non_veteran_pop"].sum()), 4),
}

json.dump(out, open(os.path.join(REP, "results_part1.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
