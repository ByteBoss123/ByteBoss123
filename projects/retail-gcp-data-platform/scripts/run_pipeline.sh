#!/usr/bin/env bash
# Trigger the Composer DAG and record start time. usage: bash scripts/run_pipeline.sh
set -euo pipefail
date -u +%FT%TZ > ~/pipeline_start.txt
gcloud composer environments run retail-composer --location us-central1 dags trigger -- retail_sales_pipeline
