"""Replay one real day of sales as Pub/Sub events.

On purpose, 1% of events are sent twice and a few are malformed, so the run
proves that duplicates are removed and bad events reach the dead-letter topic.

usage: python publish_sales.py PROJECT [YYYY-MM-DD]
"""
import json
import sys
import time

FIELDS = ["invoice_and_item_number", "sale_date", "store_number", "item_number", "bottles_sold", "sale_dollars"]
N_BAD = 25


def build_events(rows, dup_every=100, n_bad=N_BAD):
    """rows -> (payloads to publish, counts). Pure: unit-tested."""
    good = [{f: (str(r[f]) if f == "sale_date" else r[f]) for f in FIELDS} for r in rows]
    dups = good[::dup_every]
    # an unparseable date cannot be written to a DATE column
    bad = [dict(g, invoice_and_item_number=f"BAD-{i}", sale_date="not-a-date") for i, g in enumerate(good[:n_bad])]
    counts = {"unique": len(good), "duplicates": len(dups), "malformed": len(bad)}
    return good + dups + bad, counts


def main():
    from google.cloud import bigquery, pubsub_v1
    project = sys.argv[1]
    bq = bigquery.Client(project=project)
    fact = f"{project}.retail_staging.fact_sales"
    day = sys.argv[2] if len(sys.argv) > 2 else str(
        next(iter(bq.query(f"SELECT MAX(sale_date) d FROM `{fact}`").result())).d)
    rows = [dict(r) for r in bq.query(
        f"SELECT {', '.join(FIELDS)} FROM `{fact}` WHERE sale_date = @d",
        bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("d", "DATE", day)])).result()]
    if not rows:
        raise SystemExit(f"no rows for {day}")
    events, counts = build_events(rows)
    pub = pubsub_v1.PublisherClient()
    topic = pub.topic_path(project, "retail-sales-events")
    t = time.time()
    futures = [pub.publish(topic, json.dumps(e).encode()) for e in events]
    for f in futures:
        f.result(timeout=120)
    print(json.dumps({"day": day, **counts, "published": len(futures), "seconds": round(time.time() - t, 1)}))


if __name__ == "__main__":
    main()
