"""Load the raw CSVs, unchanged, into the `b2b_raw` schema. Usage: python scripts/load_raw.py [dev|snowflake]"""
import os, sys
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = {"leads": "olist_marketing_qualified_leads_dataset.csv", "deals": "olist_closed_deals_dataset.csv",
         "orders": "olist_orders_dataset.csv", "order_items": "olist_order_items_dataset.csv"}

def dev():
    import psycopg2
    con = psycopg2.connect(host="localhost", dbname="gtm", user="gtm", password=os.getenv("PGPASSWORD", "gtm"))
    cur = con.cursor(); cur.execute("create schema if not exists b2b_raw")
    for t, f in FILES.items():
        cols = pd.read_csv(RAW / f, nrows=0).columns
        cur.execute(f"drop table if exists b2b_raw.{t} cascade")
        cur.execute(f"create table b2b_raw.{t} ({', '.join(c + ' text' for c in cols)})")
        with open(RAW / f) as fh:
            cur.copy_expert(f"copy b2b_raw.{t} from stdin with csv header", fh)
        cur.execute(f"select count(*) from b2b_raw.{t}"); print(t, cur.fetchone()[0])
    con.commit()

def snowflake():
    import snowflake.connector
    from snowflake.connector.pandas_tools import write_pandas
    e = os.environ
    con = snowflake.connector.connect(account=e["SNOWFLAKE_ACCOUNT"], user=e["SNOWFLAKE_USER"], role=e["SNOWFLAKE_ROLE"],
        warehouse=e["SNOWFLAKE_WAREHOUSE"], private_key_file=e["SNOWFLAKE_PRIVATE_KEY_PATH"])
    db = e.get("SNOWFLAKE_DATABASE", "ANALYTICS"); cur = con.cursor()
    for s in (f"use database {db}", "create schema if not exists B2B_RAW", "use schema B2B_RAW"):
        cur.execute(s)
    for t, f in FILES.items():
        df = pd.read_csv(RAW / f, dtype=str); df.columns = df.columns.str.upper()
        cur.execute(f"create or replace table {t} ({', '.join(c + ' string' for c in df.columns)})")
        print(t, write_pandas(con, df, t.upper())[2])

{"dev": dev, "snowflake": snowflake}[sys.argv[1] if len(sys.argv) > 1 else "dev"]()
