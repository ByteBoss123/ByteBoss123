#!/usr/bin/env bash
# Download the public datasets. Voter snapshots are ~1 GB (2018) and ~1.3 GB (2026).
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
NC=https://s3.amazonaws.com/dl.ncsbe.gov/data/Snapshots
for d in 20180101 20260101; do
  [ -f VR_Snapshot_$d.zip ] || curl -sSL -o VR_Snapshot_$d.zip $NC/VR_Snapshot_$d.zip
done
python ../../scripts/extract_county.py VR_Snapshot_20180101.zip county1_2018.tsv 1   # 1 = Alamance
python ../../scripts/extract_county.py VR_Snapshot_20260101.zip county1_2026.tsv 1
curl -sSL -o orii.zip https://media.githubusercontent.com/media/dsfsi/dsfsi-datasets/master/data/cos781/online_retail_II.csv.zip
unzip -o -q orii.zip
sha256sum -c <<SUMS
32569a66f3842a82b0d8c4d63b263c5d98a76bde5d1f65c6c01bf457e541d3a9  online_retail_II.csv
SUMS
