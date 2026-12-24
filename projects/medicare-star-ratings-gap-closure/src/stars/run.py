from __future__ import annotations
import json
from pathlib import Path

import duckdb
import pandas as pd

from . import forecast, gaps
from .load import load_cai, load_cut_points, load_measures, load_summary

ROOT = Path(__file__).resolve().parents[2]


def main():
    data, out = ROOT / "data", ROOT / "reports"
    m, s, cai, cuts = load_measures(data), load_summary(data), load_cai(data), load_cut_points(data)
    m27, s27 = m[m.year == 2027], s[s.year == 2027]
    reb = gaps.rebuild(m27, s27, cai)
    sim, pts = gaps.simulate(m27, reb, cai), gaps.points_to_next_star(m27, cuts)
    fc, te = forecast.run(m)

    con = duckdb.connect()
    for n, d in (("measures", m), ("summary", s), ("sim", sim), ("points", pts), ("rebuilt", reb)):
        con.register(n, d)
    q = {p.stem: con.sql(p.read_text()).df() for p in sorted((ROOT / "sql").glob("*.sql"))}
    for n, d in q.items():
        d.to_csv(out / f"{n}.csv", index=False)

    below = reb[reb.match & (reb.published == 3.5)]
    lift = sim[sim.contract.isin(below.contract) & sim.lifts]
    anyc = lambda g: int(lift[lift.group.isin(g)].contract.nunique())
    rep = {
        "data": {"contract_years": int(m.groupby("year").contract.nunique().sum()), "measure_stars": int(m.star.notna().sum()),
                 "contracts_2027": int(m27.contract.nunique())},
        "rating_check_2027": {"rated": len(reb), "matching": int(reb.match.sum()), "share": round(reb.match.mean(), 4),
                              "not_matching": reb[~reb.match].contract.tolist()},
        "one_star_below_4": {"contracts_at_3_5": len(below), "reach_4_by_closing_one_measure": int(lift.contract.nunique()),
                             "via_cahps": anyc(["CAHPS survey"]), "via_adherence": anyc(["Medication adherence"]),
                             "via_clinical": anyc(["Clinical and other"]), "via_complaints_access": anyc(["Complaints, access, disenrollment"])},
        "cahps_forecast_2027": fc, "change_association": forecast.change_association(m),
    }
    (out / "results.json").write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps(rep, indent=1, default=float))
    for n, d in q.items():
        print("\n==", n); print(d.head(14).to_string())


if __name__ == "__main__":
    main()
