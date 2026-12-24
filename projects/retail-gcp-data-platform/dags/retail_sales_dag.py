"""Cloud Composer (Airflow 2) DAG: extract -> validate -> transform -> Dataform (marts +
assertions) -> DQ/SLO -> snapshot -> run record.

Extract exports the public Iowa liquor retail sales table (real transactions)
to the landing bucket; the Cloud Function validates each file as it lands.
"""
import logging
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.google.cloud.operators.bigquery import BigQueryInsertJobOperator
from airflow.providers.google.cloud.operators.dataform import (
    DataformCreateCompilationResultOperator, DataformCreateWorkflowInvocationOperator)
from airflow.providers.google.cloud.operators.dataproc import DataprocCreateBatchOperator

P = os.environ["PIPELINE_PROJECT"]
REGION = os.environ.get("PIPELINE_REGION", "us-central1")
BUCKET = os.environ["LANDING_BUCKET"]
SA = os.environ["PIPELINE_SA"]
START_YEAR = int(os.environ.get("START_YEAR", "2020"))
SQL_DIR = os.path.join(os.path.dirname(__file__), "sql")
FRESHNESS_SLO_HOURS = 26  # daily load + 2h grace


def _sql(name, **kw):
    s = open(os.path.join(SQL_DIR, name)).read().replace("${P}", P)
    for k, v in kw.items():
        s = s.replace("${" + k + "}", v)
    return s


def check_dq_and_freshness(run_id, **_):
    from google.cloud import bigquery
    bq = bigquery.Client(project=P)
    rows = list(bq.query(_sql("dq_checks.sql", RUN=run_id)).result())
    for r in rows:
        logging.info("DQ %s passed=%s detail=%s", r.check_name, r.passed, r.detail)
    last = list(bq.query(
        f"SELECT TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(checked_at), HOUR) h FROM `{P}.retail_ops.load_audit` WHERE ok"
    ).result())[0].h
    bq.insert_rows_json(f"{P}.retail_ops.freshness", [{
        "run_id": run_id, "hours_since_last_valid_file": last,
        "slo_hours": FRESHNESS_SLO_HOURS, "measured_at": datetime.utcnow().isoformat()}])
    if last is None or last > FRESHNESS_SLO_HOURS:
        logging.error("FRESHNESS_SLO_BREACH hours=%s slo=%s", last, FRESHNESS_SLO_HOURS)
    failed = [r.check_name for r in rows if not r.passed]
    if failed:
        raise ValueError(f"DQ checks failed: {failed}")


def record_run(dag_run, run_id, **_):
    """Save every task's final state, so the result outlives the Composer environment."""
    from google.cloud import bigquery
    tis = [t for t in dag_run.get_task_instances() if t.task_id != "record_run"]
    errs = bigquery.Client(project=P).insert_rows_json(f"{P}.retail_ops.dag_runs", [{
        "run_id": run_id, "task_id": t.task_id, "state": str(t.state), "seconds": t.duration,
        "recorded_at": datetime.utcnow().isoformat()} for t in tis])
    if errs:
        raise RuntimeError(errs)
    bad = [t.task_id for t in tis if str(t.state) != "success"]
    if bad:
        raise ValueError(f"tasks not successful: {bad}")


with DAG("retail_sales_pipeline", start_date=datetime(2026, 12, 1), schedule="@daily",
         catchup=False, max_active_runs=1,
         default_args={"retries": 2, "retry_delay": timedelta(minutes=5)}) as dag:
    extract = BigQueryInsertJobOperator(task_id="export_public_sales_to_landing", location="US", configuration={"query": {
        "useLegacySql": False,
        "query": f"""EXPORT DATA OPTIONS(uri='gs://{BUCKET}/landing/iowa/run={{{{ ds_nodash }}}}/*.parquet',
                     format='PARQUET', overwrite=true) AS
                     SELECT * EXCEPT(store_location) FROM `bigquery-public-data.iowa_liquor_sales.sales`
                     WHERE EXTRACT(YEAR FROM date) >= {START_YEAR}"""}})
    transform = DataprocCreateBatchOperator(
        task_id="spark_clean_dedupe_load", region=REGION, project_id=P,
        batch_id="retail-{{ macros.datetime.utcnow().strftime('%Y%m%d%H%M%S') }}",
        batch={"pyspark_batch": {"main_python_file_uri": f"gs://{BUCKET}/code/transform_sales.py", "args": [
            "--input", f"gs://{BUCKET}/landing/iowa/run={{{{ ds_nodash }}}}/",
            "--fact", f"{P}.retail_staging.fact_sales", "--quarantine", f"{P}.retail_ops.quarantine",
            "--run-id", "{{ run_id }}", "--temp-bucket", BUCKET]},
            "runtime_config": {"version": "2.2"},
            "environment_config": {"execution_config": {"service_account": SA}}})
    compile_marts = DataformCreateCompilationResultOperator(
        task_id="dataform_compile", project_id=P, region=REGION, repository_id="retail-marts",
        compilation_result={"git_commitish": "main", "code_compilation_config": {"default_database": P}})
    marts = DataformCreateWorkflowInvocationOperator(
        task_id="dataform_marts_and_assertions", project_id=P, region=REGION, repository_id="retail-marts",
        workflow_invocation={
            "compilation_result": "{{ ti.xcom_pull('dataform_compile')['name'] }}",
            "invocation_config": {"service_account": SA}})
    dq = PythonOperator(task_id="dq_and_freshness_slo", python_callable=check_dq_and_freshness,
                        op_kwargs={"run_id": "{{ run_id }}"})
    snapshot = BigQueryInsertJobOperator(task_id="dr_snapshot_marts", location="US", configuration={"query": {
        "useLegacySql": False, "query": f"""CREATE SNAPSHOT TABLE IF NOT EXISTS
          `{P}.retail_dr.daily_store_sales_{{{{ ds_nodash }}}}` CLONE `{P}.retail_marts.daily_store_sales`
          OPTIONS(expiration_timestamp = TIMESTAMP_ADD(CURRENT_TIMESTAMP(), INTERVAL 7 DAY))"""}})
    record = PythonOperator(task_id="record_run", python_callable=record_run, trigger_rule="all_done", retries=0)
    extract >> transform >> compile_marts >> marts >> dq >> snapshot >> record
