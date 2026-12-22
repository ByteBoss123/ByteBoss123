"""Compare every value in the four Snowflake report tables with the extracts in dashboard/extracts,
which come from the PostgreSQL build that was checked against pandas."""
import csv, json, os, sys
from datetime import datetime, timezone
from pathlib import Path
import snowflake.connector
R = Path(__file__).resolve().parents[1]; e = os.environ
cur = snowflake.connector.connect(account=e["SNOWFLAKE_ACCOUNT"], user=e["SNOWFLAKE_USER"], role=e["SNOWFLAKE_ROLE"], warehouse=e["SNOWFLAKE_WAREHOUSE"],
    database=e.get("SNOWFLAKE_DATABASE", "ANALYTICS"), private_key_file=e["SNOWFLAKE_PRIVATE_KEY_PATH"]).cursor()
checks = bad = 0
for t in ("rpt_channel_funnel", "rpt_rep_performance", "rpt_account_health", "rpt_monthly_summary"):
    rows = list(csv.reader(open(R / f"dashboard/extracts/{t}.csv"))); head, want = rows[0], {r[0]: r for r in rows[1:]}
    cur.execute(f"select {', '.join(head)} from gtm_reports.{t}"); got = {str(r[0]): r for r in cur.fetchall()}
    if want.keys() != got.keys(): sys.exit(f"{t}: row keys differ")
    for k, w in want.items():
        for h, a, b in zip(head[1:], w[1:], got[k][1:]):
            checks += 1
            if not ((a == "" and b is None) or (a != "" and b is not None and abs(float(a) - float(b)) < 0.005)):
                bad += 1; print("MISMATCH", t, k, h, a, b)
print(f"Snowflake: {checks - bad} of {checks} values match")
(R / "snowflake/snowflake_run.json").write_text(json.dumps({"checked_at": datetime.now(timezone.utc).isoformat(), "checks": checks, "mismatches": bad}))
sys.exit(bool(bad))
