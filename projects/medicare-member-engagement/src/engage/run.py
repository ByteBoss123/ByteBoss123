from __future__ import annotations
import json
from pathlib import Path

import duckdb

from . import members, trial

ROOT = Path(__file__).resolve().parents[2]


def main():
    out = ROOT / "reports"
    d = members.load(ROOT / "data")
    funnel, effects, response = trial.run(ROOT / "data")
    con = duckdb.connect()
    con.register("members", d)
    q = {p.stem: con.sql(p.read_text()).df() for p in sorted((ROOT / "sql").glob("*.sql"))}
    for k, v in {**q, "trial_effects": effects}.items():
        v.to_csv(out / f"{k}.csv", index=False)
        print("\n==", k); print(v.to_string())
    rep = {"gap_model": members.run(d), "trial_funnel": funnel, "trial_survey_response_by_arm": response}
    (out / "results.json").write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
