#!/usr/bin/env bash
# The Meituan data (CC BY-NC 4.0) may not be redistributed, so it is not in this repo.
set -euo pipefail
mkdir -p data && cd data
git clone --depth 1 https://github.com/meituan/Meituan-INFORMS-TSL-Research-Challenge.git src
unzip -o -q src/all_waybill_info_meituan_0322.csv.zip all_waybill_info_meituan_0322.csv
cp src/courier_wave_info_meituan.csv .
