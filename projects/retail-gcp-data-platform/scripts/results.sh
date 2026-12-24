#!/usr/bin/env bash
# Print the evidence, confirm Composer is gone, remove the temporary rights. usage: bash scripts/results.sh PROJECT_ID
set -uo pipefail
P=$1; SA=retail-pipeline@$P.iam.gserviceaccount.com; ID=$(cat ~/composer_build_id.txt)
q() { bq query --quiet --use_legacy_sql=false --location=US --format=pretty "$1"; }
ST=$(gcloud builds describe "$ID" --project "$P" --format='value(status)'); echo "BUILD=$ST"
case "$ST" in WORKING|QUEUED|PENDING) echo "Still running. Try again later."; exit;; esac
echo "COMPOSER_ENVIRONMENTS:"; gcloud composer environments list --locations us-central1 --project "$P"
q "SELECT run_id, task_id, state, ROUND(seconds,1) seconds FROM \`$P.retail_ops.dag_runs\` ORDER BY recorded_at DESC, task_id LIMIT 12"
cat ~/stream_result.json
q "SELECT COUNT(*) raw_events, COUNT(DISTINCT invoice_and_item_number) unique_lines FROM \`$P.retail_ops.sales_events_raw\`"
q "SELECT COUNT(*) deduped_lines, ROUND(SUM(sale_dollars),2) usd FROM \`$P.retail_marts.sales_events\`"
echo "DEAD_LETTERS=$(gcloud pubsub subscriptions pull retail-sales-dead-letter-sub --limit 100 --project "$P" --format='value(message.messageId)' | wc -l) (one pull, may be partial)"
for ROLE in roles/composer.admin roles/composer.environmentAndStorageObjectAdmin; do
  gcloud projects remove-iam-policy-binding "$P" --member "serviceAccount:$SA" --role $ROLE --condition=None -q >/dev/null 2>&1
done
