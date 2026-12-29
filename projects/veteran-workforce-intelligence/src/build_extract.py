"""Extract the veteran workforce analysis set from ACS 2023 1-Year PUMS."""
import duckdb, os

RAW = os.path.join(os.path.dirname(__file__), "..", "data_raw")
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)

KEEP = ["SERIALNO","SPORDER","STATE","PUMA","REGION","DIVISION","AGEP","SEX","SCHL",
        "MIL","VPS","ESR","COW","OCCP","INDP","NAICSP","SOCP","WAGP","PERNP","PINCP",
        "WKHP","WKWN","DIS","DRAT","DRATX","PWGTP"] + [f"PWGTP{i}" for i in range(1,81)]

con = duckdb.connect()
con.execute("PRAGMA threads=2; PRAGMA memory_limit='5GB'")
cols = ", ".join(KEEP)
src = f"read_csv_auto('{RAW}/psam_pus*.csv', all_varchar=true, union_by_name=true)"

# Universe: civilian, age 18-64. MIL=1 is currently on active duty; ESR 4/5 are armed forces.
con.execute(f"""
CREATE TABLE p AS
SELECT {cols}
FROM {src}
WHERE TRY_CAST(AGEP AS INTEGER) BETWEEN 18 AND 64
  AND COALESCE(MIL,'') <> '1'
  AND COALESCE(ESR,'') NOT IN ('4','5')
""")
n = con.execute("SELECT COUNT(*) FROM p").fetchone()[0]
print("rows in universe:", n)

con.execute(f"COPY p TO '{OUT}/pums_universe.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
print("MIL distribution (unweighted):")
print(con.execute("SELECT MIL, COUNT(*) c FROM p GROUP BY 1 ORDER BY 1").df())
print("ESR distribution (unweighted):")
print(con.execute("SELECT ESR, COUNT(*) c FROM p GROUP BY 1 ORDER BY 1").df())
