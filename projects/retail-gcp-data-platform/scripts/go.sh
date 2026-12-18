#!/usr/bin/env bash
# One-shot runner for Cloud Shell: fresh clone, DR drill (foreground), scale test (background, logged).
set -uo pipefail
cd ~ && rm -rf bb && git clone -q --depth 1 https://github.com/ByteBoss123/ByteBoss123.git bb
cd bb/projects/retail-gcp-data-platform
bash scripts/dr_drill.sh > ~/dr.log 2>&1; echo "DR exit=$?" >> ~/dr.log
nohup bash scripts/scale_test.sh "${1:-10}" > ~/scale.log 2>&1 &
clear; cat ~/dr.log; echo "--- scale test running in background: tail ~/scale.log"
