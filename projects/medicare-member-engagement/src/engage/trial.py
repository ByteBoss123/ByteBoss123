"""Does an engagement program change behavior, or do people who already behave well sign up?

Illinois Workplace Wellness Study: 4,834 employees, 3,300 randomly offered a paid wellness program. Compares the
randomized effect with what a plan would see by comparing participants to non-participants."""
from __future__ import annotations
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

BASE = "male + age50 + age37_49 + white"
OUT = {"Ever had a health screening": ("online_surveys", "everscreen_0717", "everscreen_0716"),
       "Physically active": ("online_surveys", "active_0717", "active_0716"),
       "Current smoker": ("online_surveys", "cursmk_0717", "cursmk_0716"),
       "Campus gym visits (days a year)": ("firm_admin", "gym_0816_0717", "gym_0815_0716")}


def run(root: Path):
    f = {n: pd.read_stata(root / "trial" / f"{n}.dta", convert_categoricals=False) for n in ("participation", "online_surveys", "firm_admin")}
    p = f["participation"]
    t = p[p.treat == 1]
    funnel = {"employees": len(p), "offered": len(t), "completed_assessment_year1": round(t.hra_c_yr1.mean(), 3),
              "completed_assessment_year2": round(t.hra_c_yr2.mean(), 3),
              "fall_activity_year1": round(t.activity_f_c_yr1.mean(), 3), "spring_activity_year2": round(t.activity_s_c_yr2.mean(), 3)}
    rows = []
    for name, (file, y, y0) in OUT.items():
        d = f[file].dropna(subset=[y, y0])
        for kind, data, x in (("randomized offer", d, "treat"), ("participants vs non-participants", d[d.treat == 1].dropna(subset=["hra_c_yr1"]), "hra_c_yr1")):
            # the naive row deliberately omits the baseline, as a simple dashboard comparison would
            m = smf.ols(f"{y} ~ {x} + {y0} + {BASE}" if x == "treat" else f"{y} ~ {x}", data).fit(cov_type="HC1")
            lo, hi = m.conf_int().loc[x]
            rows.append((name, kind, len(data), data[data[x] == 0][y].mean(), m.params[x], lo, hi, m.pvalues[x]))
    r = pd.DataFrame(rows, columns=["outcome", "comparison", "n", "reference_mean", "difference", "ci_low", "ci_high", "p"]).round(4)
    s = f["online_surveys"]
    response = s.assign(r=s.everscreen_0717.notna()).groupby("treat").r.mean().round(3).to_dict()
    return funnel, r, response
