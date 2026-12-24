import ast
import io
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spark"))
sys.path.insert(0, str(ROOT / "functions" / "validate_landing"))


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession
    s = SparkSession.builder.master("local[1]").appName("t").config("spark.ui.enabled", "false").getOrCreate()
    yield s
    s.stop()


def _rows():
    base = dict(store_name="a", city="x", county="c", category_name="k", vendor_number="v",
                item_description="d", pack=6, bottle_volume_ml=750, state_bottle_cost=5.0,
                state_bottle_retail=7.5, volume_sold_liters=0.75)
    return [
        dict(base, invoice_and_item_number="1", date="2024-01-02", store_number="10", item_number="9",
             bottles_sold=2, sale_dollars=15.0),
        dict(base, invoice_and_item_number="1", date="2024-01-02", store_number="10", item_number="9",
             bottles_sold=2, sale_dollars=15.0),                         # duplicate line
        dict(base, invoice_and_item_number="2", date="2024-01-03", store_number=None, item_number="9",
             bottles_sold=1, sale_dollars=7.5),                          # missing store
        dict(base, invoice_and_item_number="3", date="2024-01-03", store_number="11", item_number="8",
             bottles_sold=-1, sale_dollars=-7.5),                        # return / bad units
        dict(base, invoice_and_item_number="4", date="2024-01-04", store_number="11", item_number="8",
             bottles_sold=4, sale_dollars=30.0),
    ]


def test_clean_accounts_for_every_row(spark):
    from transform_sales import clean
    df = spark.createDataFrame(_rows())
    good, bad = clean(df)
    assert good.count() + bad.count() == df.count()
    assert sorted(r.invoice_and_item_number for r in good.collect()) == ["1", "4"]
    reasons = sorted(r.dq_reason for r in bad.collect())
    assert reasons == ["duplicate_key", "missing_store", "non_positive_units"]


def test_unit_retail_computed(spark):
    from transform_sales import clean
    good, _ = clean(spark.createDataFrame(_rows()))
    r = {x.invoice_and_item_number: x.unit_retail for x in good.collect()}
    assert r["4"] == 7.5


def _parquet(cols):
    t = pa.table({c: [1] for c in cols})
    buf = io.BytesIO()
    pq.write_table(t, buf)
    return buf.getvalue()


def test_function_accepts_valid_file():
    from main import REQUIRED, check_file
    ok, rows, missing = check_file(_parquet(REQUIRED | {"extra"}))
    assert ok and rows == 1 and missing == []


def test_function_rejects_missing_columns():
    from main import check_file
    ok, _, missing = check_file(_parquet({"date", "store_number"}))
    assert not ok and "sale_dollars" in missing


def test_dag_parses_and_has_expected_order():
    src = (ROOT / "dags" / "retail_sales_dag.py").read_text()
    ast.parse(src)
    assert "extract >> transform >> compile_marts >> marts >> dq >> snapshot >> record" in src


def test_sql_templates_have_no_unfilled_placeholders_after_render():
    for f in ("dq_checks.sql",):
        s = (ROOT / "sql" / f).read_text().replace("${P}", "p").replace("${RUN}", "r")
        assert "${" not in s


def test_publisher_counts_duplicates_and_bad_events():
    sys.path.insert(0, str(ROOT / "streaming"))
    from publish_sales import build_events
    rows = [dict(invoice_and_item_number=str(i), sale_date="2024-01-02", store_number="1", item_number="2",
                 bottles_sold=1.0, sale_dollars=2.0) for i in range(250)]
    events, n = build_events(rows)
    assert n == {"unique": 250, "duplicates": 3, "malformed": 25} and len(events) == 278
    assert sum(e["sale_date"] == "not-a-date" for e in events) == 25


def _render(name):
    import re
    s = (ROOT / "dataform" / "definitions" / name).read_text()
    s = s[s.index("\n}") + 2:] if "\n}" in s else s.split("}", 1)[1]
    return re.sub(r'\$\{ref\("(\w+)"\)\}', r"\1", s)


def test_stream_dedupe_and_reconciliation_sql():
    duckdb = pytest.importorskip("duckdb")
    c = duckdb.connect()
    c.execute("""CREATE TABLE sales_events_raw AS SELECT * FROM (VALUES
      ('a', DATE '2024-01-02', '1','9',1.0,5.0, TIMESTAMP '2024-01-02 01:00:00','m1'),
      ('a', DATE '2024-01-02', '1','9',1.0,5.0, TIMESTAMP '2024-01-02 01:00:05','m2'),
      ('b', DATE '2024-01-02', '1','8',2.0,7.0, TIMESTAMP '2024-01-02 01:00:01','m3'))
      t(invoice_and_item_number,sale_date,store_number,item_number,bottles_sold,sale_dollars,publish_time,message_id)""")
    c.execute("CREATE TABLE sales_events AS " + _render("streaming/sales_events.sqlx"))
    assert c.execute("SELECT count(*) FROM sales_events").fetchone()[0] == 2
    c.execute("CREATE TABLE fact_sales AS SELECT invoice_and_item_number, sale_date, sale_dollars FROM sales_events")
    q = _render("assertions/stream_matches_batch.sqlx")
    assert c.execute(q).fetchall() == []
    c.execute("DELETE FROM fact_sales WHERE invoice_and_item_number='b'")
    assert len(c.execute(q).fetchall()) == 1
