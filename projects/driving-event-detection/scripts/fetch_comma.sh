#!/usr/bin/env bash
# comma2k19 preview parquet files (commaai, MIT license), ~228 MB, from Hugging Face.
set -euo pipefail
DEST=${1:-data/comma2k19}
mkdir -p "$DEST"
for i in 0 1 2; do
  f="demo-0000${i}-of-00003.parquet"
  [ -s "$DEST/$f" ] || curl -fsSL --retry 3 -o "$DEST/$f" \
    "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/data/$f"
done
ls -la "$DEST"
