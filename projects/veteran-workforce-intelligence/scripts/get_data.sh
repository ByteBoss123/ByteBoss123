#!/usr/bin/env bash
# Download the ACS 2023 1-Year PUMS national person file, dictionary and validation table.
set -euo pipefail
B=https://www2.census.gov/programs-surveys/acs
mkdir -p data_raw && cd data_raw
curl -O "$B/data/pums/2023/1-Year/csv_pus.zip"
unzip -o csv_pus.zip
curl -o dict.csv "$B/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2023.csv"
curl -o b21001.dat "$B/summary_file/2023/table-based-SF/data/1YRData/acsdt1y2023-b21001.dat"
