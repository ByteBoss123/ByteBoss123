#!/usr/bin/env python3
"""Compare events published by the ROS 2 node with the Python reference."""
import csv, json, sys
from pathlib import Path

exp = list(csv.DictReader(open(sys.argv[1])))
got_dir = Path(sys.argv[2])
ok, n, maxdev, cases = True, 0, 0.0, []
for trip in sorted({r["trip"] for r in exp} | {p.stem.split("_")[-1] for p in got_dir.glob("events_*.csv")}):
    e = sorted([r for r in exp if r["trip"] == trip], key=lambda r: (r["detector"], float(r["start"])))
    gp = got_dir / f"events_{trip}.csv"
    g = sorted(list(csv.DictReader(open(gp))) if gp.exists() else [], key=lambda r: (r["detector"], float(r["start"])))
    match = len(e) == len(g) and all(a["detector"] == b["detector"] for a, b in zip(e, g))
    for a, b in zip(e, g):
        for k in ("start", "end", "emit_t", "score"):
            maxdev = max(maxdev, abs(float(a[k]) - float(b[k])))
    match = match and maxdev < 1e-5
    ok &= match
    n += len(g)
    cases.append({"trip": trip, "expected": len(e), "ros_node": len(g), "match": match})
res = {"all_match": ok, "events": n, "max_abs_deviation": maxdev, "cases": cases}
print(json.dumps(res, indent=1))
Path(sys.argv[3]).write_text(json.dumps(res, indent=2))
sys.exit(0 if ok else 1)
