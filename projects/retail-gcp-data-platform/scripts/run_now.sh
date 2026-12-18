#!/usr/bin/env bash
# Run the pipeline steps directly (same code the Composer DAG runs) and log timings + counts.
# usage: bash scripts/run_now.sh [START_YEAR]
set -euo pipefail
P=$(gcloud config get-value project 2>/dev/null); B=$P-retail-landing; Y=${1:-2020}
SA=retail-pipeline@$P.iam.gserviceaccount.com; RUN=manual-$(date +%s); R=us-central1
cd "$(dirname "$0")/.."
t() { date +%s; }
echo "RUN=$RUN START_YEAR=$Y"
gcloud services enable compute.googleapis.com --project "$P"
gcloud compute networks subnets update default --region $R --enable-private-ip-google-access --project "$P" >/dev/null
s=$(t); bq query --quiet --use_legacy_sql=false --location=US \
 "EXPORT DATA OPTIONS(uri='gs://$B/landing/iowa/run=$RUN/*.parquet', format='PARQUET', overwrite=true) AS
  SELECT * EXCEPT(store_location) FROM \`bigquery-public-data.iowa_liquor_sales.sales\` WHERE EXTRACT(YEAR FROM date) >= $Y"
echo "EXPORT_SECONDS=$(( $(t)-s ))"; echo "LANDING_FILES=$(gsutil ls gs://$B/landing/iowa/run=$RUN/ | wc -l)"
echo "LANDING_BYTES=$(gsutil du -s gs://$B/landing/iowa/run=$RUN/ | awk '{print $1}')"
s=$(t); gcloud dataproc batches submit pyspark gs://$B/code/transform_sales.py --region $R --version 2.2 \
 --service-account $SA --batch r$(date +%s) --project "$P" -- \
 --input gs://$B/landing/iowa/run=$RUN/ --fact $P.retail_staging.fact_sales \
 --quarantine $P.retail_ops.quarantine --run-id $RUN --temp-bucket $B 2>&1 | grep -E "ROWS_|ERROR|state|Batch" | tail -5
echo "SPARK_SECONDS=$(( $(t)-s ))"
s=$(t); sed "s/\${P}/$P/g" sql/marts.sql | bq query --quiet --use_legacy_sql=false --location=US >/dev/null
echo "MARTS_SECONDS=$(( $(t)-s ))"
sed -e "s/\${P}/$P/g" -e "s/\${RUN}/$RUN/g" sql/dq_checks.sql | bq query --use_legacy_sql=false --location=US --format=pretty
bq query --use_legacy_sql=false --location=US --format=pretty \
 "SELECT (SELECT COUNT(*) FROM \`$P.retail_staging.fact_sales\`) fact_rows,
  (SELECT COUNT(*) FROM \`$P.retail_ops.quarantine\` WHERE run_id='$RUN') quarantined,
  (SELECT COUNT(DISTINCT store_number) FROM \`$P.retail_staging.fact_sales\`) stores,
  (SELECT COUNT(DISTINCT item_number) FROM \`$P.retail_staging.fact_sales\`) items,
  (SELECT MIN(sale_date) FROM \`$P.retail_staging.fact_sales\`) min_d,(SELECT MAX(sale_date) FROM \`$P.retail_staging.fact_sales\`) max_d,
  (SELECT ROUND(SUM(sale_dollars)/1e6,1) FROM \`$P.retail_staging.fact_sales\`) sales_musd"
bq query --use_legacy_sql=false --location=US --format=pretty \
 "SELECT dq_reason, COUNT(*) n FROM \`$P.retail_ops.quarantine\` WHERE run_id='$RUN' GROUP BY 1 ORDER BY 2 DESC"
bq query --use_legacy_sql=false --location=US --format=pretty \
 "SELECT ok, COUNT(*) AS files, SUM(\`rows\`) AS total_rows FROM \`$P.retail_ops.load_audit\` WHERE file LIKE '%$RUN%' GROUP BY 1"
echo DONE
