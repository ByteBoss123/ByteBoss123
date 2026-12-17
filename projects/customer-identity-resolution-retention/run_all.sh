#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[ -f data/raw/online_retail_II.csv ] && [ -f data/raw/county1_2026.tsv ] || bash scripts/get_data.sh
python src/er.py
python src/retention.py
python src/build_tableau.py
python -m pytest -q tests
