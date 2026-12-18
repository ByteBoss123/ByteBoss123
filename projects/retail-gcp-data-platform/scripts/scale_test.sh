#!/usr/bin/env bash
# Scale test: replay the real 2020+ sales N times (unique keys per replica) through the same Spark job.
# usage: bash scripts/scale_test.sh [N=10]          (writes retail_staging.fact_sales_scale, not the real fact)
#        bash scripts/scale_test.sh --report BATCH RUN   (re-attach after a Cloud Shell disconnect)
set -euo pipefail
P=$(gcloud config get-value project 2>/dev/null); B=$P-retail-landing
SA=retail-pipeline@$P.iam.gserviceaccount.com; R=us-central1
if [ "${1:-}" = --report ]; then BID=$2; RUN=$3; else
N=${1:-10}; RUN=scale${N}x-$(date +%s)
CPU=$(gcloud compute regions describe $R --flatten=quotas --filter="quotas.metric=CPUS" --format="value(quotas.limit)" | cut -d. -f1)
DSK=$(gcloud compute regions describe $R --flatten=quotas --filter="quotas.metric=DISKS_TOTAL_GB" --format="value(quotas.limit)" | cut -d. -f1)
MX=$(( (CPU-4)/4 )); MD=$(( DSK/400-1 )); [ $MD -lt $MX ] && MX=$MD; [ $MX -gt 25 ] && MX=25; [ $MX -lt 2 ] && MX=2
echo "RUN=$RUN REPLICAS=$N REGIONAL_CPU_QUOTA=$CPU MAX_EXECUTORS=$MX"
s=$(date +%s); bq query --quiet --use_legacy_sql=false --location=US \
 "EXPORT DATA OPTIONS(uri='gs://$B/landing/scale/run=$RUN/*.parquet', format='PARQUET', overwrite=true) AS
  SELECT * EXCEPT(store_location, invoice_and_item_number),
         CONCAT(invoice_and_item_number, '-r', CAST(r AS STRING)) AS invoice_and_item_number
  FROM \`bigquery-public-data.iowa_liquor_sales.sales\`, UNNEST(GENERATE_ARRAY(1, $N)) AS r
  WHERE EXTRACT(YEAR FROM date) >= 2020"
echo "EXPORT_SECONDS=$(( $(date +%s)-s )) LANDING_BYTES=$(gsutil du -s gs://$B/landing/scale/run=$RUN/ | awk '{print $1}')"
BID=s$(date +%s)
gcloud dataproc batches submit pyspark gs://$B/code/transform_sales.py --region $R --version 2.2 --async \
 --service-account $SA --batch $BID --project "$P" \
 --properties spark.dynamicAllocation.maxExecutors=$MX -- \
 --input gs://$B/landing/scale/run=$RUN/ --fact $P.retail_staging.fact_sales_scale \
 --quarantine $P.retail_ops.quarantine --run-id $RUN --temp-bucket $B
echo "batch $BID submitted; if Cloud Shell disconnects, re-run: bash scripts/scale_test.sh --report $BID $RUN"
fi
while :; do st=$(gcloud dataproc batches describe $BID --region $R --format="value(state)")
  case $st in SUCCEEDED|FAILED|CANCELLED) break;; esac; sleep 60; echo "  $(date +%T) $st"; done
echo "STATE=$st"
gcloud dataproc batches describe $BID --region $R --format="value(createTime,stateTime,runtimeInfo.approximateUsage.milliDcuSeconds,stateMessage)"
gcloud dataproc batches list --region $R --filter="state=SUCCEEDED" --limit 10 \
 --format="table(name.basename(),createTime,stateTime,runtimeInfo.approximateUsage.milliDcuSeconds)"
T=$P.retail_staging.fact_sales_scale
echo "expected if linear: loaded = N x 16,270,932 ; quarantined = N x 10,734"
bq query --use_legacy_sql=false --location=US --format=pretty \
 "SELECT (SELECT COUNT(*) FROM \`$T\`) loaded,
  (SELECT COUNT(*) FROM \`$P.retail_ops.quarantine\` WHERE run_id='$RUN') quarantined,
  (SELECT COUNT(*) FROM \`$P.retail_staging.INFORMATION_SCHEMA.PARTITIONS\` WHERE table_name='fact_sales_scale') partitions,
  (SELECT ROUND(SUM(total_logical_bytes)/POW(1024,3),2) FROM \`$P.retail_staging.INFORMATION_SCHEMA.PARTITIONS\` WHERE table_name='fact_sales_scale') table_gib"
scan() { j=sc$RANDOM$RANDOM; bq query --quiet --nouse_cache --job_id=$j --use_legacy_sql=false --location=US "$1" >/dev/null
  bq show --format=json -j --location=US $j | python3 -c "import json,sys;print(json.load(sys.stdin)['statistics']['totalBytesProcessed'])"; }
echo "SCAN_BYTES full_table=$(scan "SELECT SUM(sale_dollars) FROM \`$T\`")"
echo "SCAN_BYTES one_month=$(scan "SELECT SUM(sale_dollars) FROM \`$T\` WHERE sale_date BETWEEN '2025-06-01' AND '2025-06-30'")"
echo "SCAN_BYTES one_month_one_store=$(scan "SELECT SUM(sale_dollars) FROM \`$T\` WHERE sale_date BETWEEN '2025-06-01' AND '2025-06-30' AND store_number='2633'")"
gsutil -m -q rm -r gs://$B/landing/scale/run=$RUN/ || true
echo DONE
