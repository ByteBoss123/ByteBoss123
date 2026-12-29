"""Validate the PUMS weighting against Census's own published ACS 2023 table B21001."""
import duckdb, json, os
HERE=os.path.dirname(os.path.abspath(__file__)); RAW=os.path.join(HERE,"..","data_raw"); REP=os.path.join(HERE,"..","reports")
con=duckdb.connect(); con.execute("PRAGMA threads=2; PRAGMA memory_limit='4GB'")
src=f"read_csv_auto('{RAW}/psam_pus*.csv', all_varchar=true, union_by_name=true)"
q=f"""SELECT
  SUM(CAST(PWGTP AS DOUBLE)) FILTER (WHERE MIL='2') vets,
  SUM(CAST(PWGTP AS DOUBLE)) civ18
FROM {src}
WHERE CAST(AGEP AS INTEGER) >= 18 AND COALESCE(MIL,'') <> '1' AND COALESCE(ESR,'') NOT IN ('4','5')"""
r=con.execute(q).fetchone()
pums_vets, pums_civ = float(r[0]), float(r[1])

# Published: ACS 2023 1-Year table B21001, United States (GEO_ID 0100000US)
with open(os.path.join(RAW,"b21001.dat")) as f:
    cols = f.readline().strip().split("|")
    for ln in f:
        p = ln.strip().split("|")
        if p[0] == "0100000US":
            line = dict(zip(cols, p)); break
pub_civ = float(line["B21001_E001"]); pub_vets = float(line["B21001_E002"])
pub_vets_moe = float(line["B21001_M002"])

out = {
  "check": "PUMS weighted totals vs published ACS 2023 1-Year table B21001 (civilian population 18+)",
  "published_civilian_18plus": round(pub_civ), "pums_civilian_18plus": round(pums_civ),
  "civilian_diff_pct": round(100*(pums_civ-pub_civ)/pub_civ, 3),
  "published_veterans_18plus": round(pub_vets), "published_veterans_moe": round(pub_vets_moe),
  "pums_veterans_18plus": round(pums_vets),
  "veteran_diff": round(pums_vets-pub_vets),
  "veteran_diff_pct": round(100*(pums_vets-pub_vets)/pub_vets, 3),
  "within_published_moe": bool(abs(pums_vets-pub_vets) <= pub_vets_moe),
}
json.dump(out, open(os.path.join(REP,"validation.json"),"w"), indent=2)
print(json.dumps(out, indent=2))
