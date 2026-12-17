"""Cloud Function (2nd gen, GCS finalize trigger): validates each Parquet file
that lands in the landing bucket before Spark reads it, and records an audit row.

Checks: required columns present, row count > 0. Bad files are copied to
quarantine/ and flagged in the audit table so the DAG can fail fast.
"""
import io
import os
from datetime import datetime, timezone

import functions_framework
import pyarrow.parquet as pq
from google.cloud import bigquery, storage

REQUIRED = {"invoice_and_item_number", "date", "store_number", "item_number",
            "bottles_sold", "sale_dollars"}
AUDIT_TABLE = os.environ.get("AUDIT_TABLE", "")


def check_file(blob_bytes: bytes):
    """Return (ok, rows, missing_columns). Pure: unit-tested locally."""
    meta = pq.ParquetFile(io.BytesIO(blob_bytes))
    cols = set(meta.schema_arrow.names)
    missing = sorted(REQUIRED - cols)
    rows = meta.metadata.num_rows
    return (not missing and rows > 0), rows, missing


@functions_framework.cloud_event
def validate(event):
    d = event.data
    name, bucket = d["name"], d["bucket"]
    if not name.startswith("landing/") or not name.endswith(".parquet"):
        return
    gcs = storage.Client()
    blob = gcs.bucket(bucket).blob(name)
    ok, rows, missing = check_file(blob.download_as_bytes())
    if not ok:
        gcs.bucket(bucket).copy_blob(blob, gcs.bucket(bucket), name.replace("landing/", "quarantine/", 1))
    row = {"file": f"gs://{bucket}/{name}", "rows": rows, "ok": ok,
           "missing_columns": ",".join(missing), "checked_at": datetime.now(timezone.utc).isoformat()}
    errs = bigquery.Client().insert_rows_json(AUDIT_TABLE, [row])
    if errs:
        raise RuntimeError(errs)
    print(("FILE_OK " if ok else "FILE_REJECTED ") + row["file"])
