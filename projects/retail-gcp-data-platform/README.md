# Retail Sales Data Platform on GCP

A production-style batch pipeline on Google Cloud for real retail sales: files land in Cloud Storage, a Cloud Function validates each one, Spark on Dataproc Serverless cleans and deduplicates them into a partitioned BigQuery fact table, SQL builds business marts, and data-quality checks and a freshness SLO decide whether the run passes. Cloud Composer (managed Airflow) orchestrates the steps. Everything is defined in Terraform and tested in CI (Jenkins and GitHub Actions).

## Data

The `bigquery-public-data.iowa_liquor_sales.sales` table: real store-level retail transactions published by the State of Iowa (every wholesale purchase by licensed retailers, with store, item, vendor, units and dollars).

## Architecture

```
BigQuery public table ──EXPORT DATA──> GCS landing (US multi-region, versioned)
                                           │  object finalized
                                           ▼
                              Cloud Function (2nd gen): schema + row-count check
                                           │  -> retail_ops.load_audit
                                           ▼
                 Dataproc Serverless PySpark: type casting, validation, dedupe
                     ├─> retail_staging.fact_sales  (partitioned by day, clustered store/item)
                     └─> retail_ops.quarantine      (every rejected row + reason)
                                           ▼
            BigQuery SQL marts: daily_store_sales, item_weekly_velocity
                                           ▼
       DQ checks + freshness SLO (fails the run, logs FRESHNESS_SLO_BREACH -> alert policy)
                                           ▼
                       DR: BigQuery snapshot of the marts (7-day retention)
```

All of it is orchestrated by the `retail_sales_pipeline` DAG in Cloud Composer and provisioned by `terraform/`.

## Verified run (Dec 17, 2026, in my GCP project)

Sales from 2020-01-02 to 2026-04-30:

| Step | Result |
|---|---|
| Export to landing | 189 Parquet files, 702.5 MB, 3 seconds |
| Spark (Dataproc Serverless 2.2) | 16,281,666 rows in; 16,270,932 loaded; 10,734 quarantined (every row accounted for), 502 seconds |
| Marts build | 38 seconds |
| Coverage | 2,790 stores, 10,409 items, $2.70B in sales |
| Data-quality checks | 4 of 4 passed: no duplicate invoice lines, no null keys, quarantine rate 0.066% (SLO < 1%), marts reconcile to the fact table to the dollar |
| Quarantine reasons | 10,734 non-positive unit counts (returns and adjustments) |

## Reliability design

- **SLOs:** freshness (a valid file within 26 hours), quarantine rate under 1%, and mart-to-fact reconciliation. A breach fails the DAG; a freshness breach also raises a Cloud Monitoring alert through a log-based metric.
- **Disaster recovery:** the landing bucket is US multi-region with object versioning (raw files survive a regional outage and accidental overwrite). Each run snapshots the marts (7-day retention). Everything can be rebuilt from Terraform plus the landing zone.
- **Idempotency:** the fact table is overwritten per run, the quarantine table is keyed by `run_id`, and DAG retries are safe.
- **Security:** one least-privilege service account runs the Function, Spark and Composer. Raw data never leaves the project.

## Extension: Dataform, Pub/Sub and a one-off Composer run

**Status: code complete and tested locally, not yet run on Google Cloud.** Results will be added here after the run.

- **Dataform** (`dataform/`): replaces the hand-run marts SQL with 3 models and 7 assertions, including mart-to-fact and stream-to-batch reconciliation.
- **Pub/Sub** (`streaming/`, `terraform/streaming.tf`): replays one real day of sales as events into BigQuery. 1% are sent twice and 25 are malformed on purpose, to test deduplication and the dead-letter topic.
- **Composer** (`composer/`): a Cloud Build job creates Composer, waits for one DAG run, saves each task's state to `retail_ops.dag_runs`, then deletes Composer.

Run: `bash scripts/run_extension.sh PROJECT_ID`, then about 90 minutes later `bash scripts/results.sh PROJECT_ID`.

## CI

- **Jenkins:** `Jenkinsfile` runs unit tests, compile checks and `terraform fmt` + `validate`. Run on Jenkins 2.580.3: SUCCESS, 6/6 JUnit tests passed (`docs/ci/jenkins-build-1.log`).
- **GitHub Actions:** `.github/workflows/ci.yml` runs the same checks on every push.
- **Unit tests:** cover the Spark cleaning logic (row accounting, dedupe, rejection reasons), the Function's file validation, DAG structure and SQL templates.

## Deploy

```bash
bash scripts/deploy.sh <PROJECT_ID>                            # enable APIs, terraform apply
bash scripts/run_now.sh 2020                                    # run every step directly, print metrics
bash scripts/run_pipeline.sh                                    # trigger the Composer DAG
bash scripts/deploy.sh <PROJECT_ID> -var create_composer=false  # remove Composer (~$0.5-1/hour)
```

## Limits

- **Scale:** about 16M rows (0.7 GB of Parquet), not petabytes. The design (partitioning, clustering, serverless Spark) is what scales, not this dataset.
- **Composer run:** the DAG deployed and ran automatically, but its first run failed at the Spark step. A transient network error during the first `terraform apply` had skipped creating the `retail_ops` dataset; that has since been fixed. The verified numbers above come from `scripts/run_now.sh`, which runs the same code step by step.
- **Daily data:** the public table is a snapshot, so the daily schedule re-processes it in full instead of loading only new rows.

## Scale test and disaster-recovery drill (verified Dec 18, 2026)

Run with `scripts/scale_test.sh 10` and `scripts/dr_drill.sh` in the deployed project.

**Scale (real 2020+ sales replayed 10x, unique key per replica, same Spark job, separate table):**

| | Baseline | 10x |
|---|---|---|
| Rows loaded | 16,270,932 | 162,709,320 (exactly 10x) |
| Rows quarantined | 10,734 | 107,340 (exactly 10x) |
| Dataproc Serverless wall time | 502 s | 838 s (max 9 executors, sized to regional quota) |
| Landing parquet | 0.70 GB | 4.33 GB |

10x the data took 1.7x the wall time. The 10x table has 1,880 daily partitions (33.9 GiB logical). Partition pruning: summing one month scans 35.0 MB vs 1.30 GB for the full table (2.7%). Adding a store filter did not reduce bytes further in this test, so clustering benefit is not claimed.

**Disaster-recovery drill:**

| Failure simulated | Recovery | Time | Check |
|---|---|---|---|
| Mart table dropped | Restore from BigQuery snapshot | 39 s (39-53 s across runs) | 465,470 rows and $2,699,870,409.48 match |
| Day of rows deleted (on a zero-copy clone) | BigQuery time travel | 12.5 s | 13,625 rows match |
| Raw landing file deleted | GCS object versioning (US multi-region bucket) | 2.1 s | MD5 match |
| Freshness SLO breach (synthetic) | Log-based metric for the alert policy | metric point within ~30 s | 3 points recorded |

Real freshness at drill time: 0 hours since the last valid file (SLO 26 h), read from the Cloud Function's `load_audit` table.

Limits: snapshots and time travel protect against deletion and bad writes, not a regional BigQuery outage; only the landing bucket is multi-region. The alert incident itself was not confirmed in the console.
