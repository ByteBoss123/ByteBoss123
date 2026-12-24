#!/usr/bin/env bash
# Deploy Pub/Sub + Dataform, stream one real day, then start the one-off Composer run in Cloud Build.
# usage: bash scripts/run_extension.sh PROJECT_ID
set -euo pipefail
P=$1; cd "$(dirname "$0")/.."; SA=retail-pipeline@$P.iam.gserviceaccount.com
gcloud config set project "$P" -q
bash scripts/deploy.sh "$P" -var create_composer=false
NUM=$(gcloud projects describe "$P" --format='value(projectNumber)')
gcloud beta services identity create --service=dataform.googleapis.com --project "$P" -q
for ROLE in roles/iam.serviceAccountTokenCreator roles/iam.serviceAccountUser; do
  gcloud iam service-accounts add-iam-policy-binding "$SA" --role $ROLE -q >/dev/null \
    --member "serviceAccount:service-$NUM@gcp-sa-dataform.iam.gserviceaccount.com"
done
python3 scripts/dataform_setup.py "$P"
python3 -m venv ~/retail-venv && ~/retail-venv/bin/pip -q install google-cloud-pubsub google-cloud-bigquery
bq query --quiet --use_legacy_sql=false --location=US "TRUNCATE TABLE \`$P.retail_ops.sales_events_raw\`"
~/retail-venv/bin/python streaming/publish_sales.py "$P" | tee ~/stream_result.json
# Composer create/delete rights are granted only for the build and removed by scripts/results.sh
for ROLE in roles/composer.admin roles/composer.environmentAndStorageObjectAdmin; do
  gcloud projects add-iam-policy-binding "$P" --member "serviceAccount:$SA" --role $ROLE --condition=None -q >/dev/null
done
sleep 60
gcloud builds submit . --config composer/cloudbuild.yaml --async --region=global \
  --service-account "projects/$P/serviceAccounts/$SA" --format='value(id)' | tee ~/composer_build_id.txt
echo "STARTED. Safe to close this window. In about 90 minutes: bash scripts/results.sh $P"
