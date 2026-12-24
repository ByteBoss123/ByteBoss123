#!/usr/bin/env bash
# Runs inside Cloud Build: create Composer, run the DAG once, always delete Composer.
# Server-side on purpose: closing Cloud Shell cannot leave Composer billing.
set -uo pipefail
ENV=retail-composer; R=us-central1; SA=retail-pipeline@$P.iam.gserviceaccount.com
gcloud config set project "$P" -q
cleanup() {
  for i in 1 2 3; do
    gcloud composer environments delete $ENV --location $R --quiet && break
    gcloud composer environments describe $ENV --location $R >/dev/null 2>&1 || break
    sleep 60
  done
  gcloud composer environments describe $ENV --location $R --format='value(state)' 2>/dev/null \
    && echo "COMPOSER_STILL_EXISTS" || echo "COMPOSER_DELETED"
}
trap cleanup EXIT
START=$(date -u +'%F %T')
gcloud composer environments create $ENV --location $R --image-version composer-3-airflow-2 \
  --environment-size small --service-account "$SA" \
  --env-variables "PIPELINE_PROJECT=$P,PIPELINE_REGION=$R,LANDING_BUCKET=$P-retail-landing,PIPELINE_SA=$SA,START_YEAR=2020" || exit 1
gcloud composer environments storage dags import --environment $ENV --location $R --source sql || exit 1
gcloud composer environments storage dags import --environment $ENV --location $R --source dags/retail_sales_dag.py || exit 1
# the daily schedule starts one run by itself; wait for its record
for i in $(seq 1 70); do
  N=$(bq query --quiet --use_legacy_sql=false --location=US --format=csv \
    "SELECT COUNT(*) FROM \`$P.retail_ops.dag_runs\` WHERE recorded_at >= TIMESTAMP('$START')" | tail -1)
  [ "${N:-0}" -gt 0 ] 2>/dev/null && break
  sleep 60
done
BAD=$(bq query --quiet --use_legacy_sql=false --location=US --format=csv \
  "SELECT IF(COUNT(*)=0, 99, COUNTIF(state!='success')) FROM \`$P.retail_ops.dag_runs\` WHERE recorded_at >= TIMESTAMP('$START')" | tail -1)
echo "DAG_TASKS_NOT_SUCCESSFUL=$BAD"
[ "$BAD" = 0 ]
