#!/usr/bin/env bash
# Put back the 2024-06-18 rows removed by the first drill attempt, then re-run the fixed drill.
set -euo pipefail; export PYTHONWARNINGS=ignore
P=$(gcloud config get-value project 2>/dev/null); F=$P.retail_staging.fact_sales; D=2024-06-18
n=$(bq query --quiet --use_legacy_sql=false --location=US --format=csv "SELECT COUNT(*) FROM \`$F\` WHERE sale_date='$D'" | tail -1)
if [ "$n" = 0 ]; then
 bq query --quiet --use_legacy_sql=false --location=US "CREATE OR REPLACE TABLE \`$P.retail_dr.recover_tmp\` AS SELECT * FROM \`$F\` FOR SYSTEM_TIME AS OF TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 30 MINUTE) WHERE sale_date='$D'"
 bq query --quiet --use_legacy_sql=false --location=US "INSERT INTO \`$F\` SELECT * FROM \`$P.retail_dr.recover_tmp\`; DROP TABLE \`$P.retail_dr.recover_tmp\`"
fi
echo "RESTORED $D rows=$(bq query --quiet --use_legacy_sql=false --location=US --format=csv "SELECT COUNT(*) FROM \`$F\` WHERE sale_date='$D'" | tail -1) (expected 13625)"
cd ~ && rm -rf bb && git clone -q --depth 1 https://github.com/ByteBoss123/ByteBoss123.git bb && cd bb/projects/retail-gcp-data-platform
nohup bash scripts/scale_test.sh 10 > ~/scale.log 2>&1 &
bash scripts/dr_drill.sh > ~/dr.log 2>&1; echo "DR exit=$?" >> ~/dr.log; clear; grep -v -e arn -e "match a sup" ~/dr.log; echo "--- scale test:"; tail -5 ~/scale.log
