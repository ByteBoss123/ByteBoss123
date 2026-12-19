#!/usr/bin/env bash
# Fetch the Driver Behavior Dataset (Ferreira Junior et al., PLOS ONE 2017) at a pinned commit.
set -euo pipefail
COMMIT=b65118d794432a559932a4f58b9b6dd612f0bb22
DEST=${1:-data/raw}
if [ -d "$DEST/16" ]; then echo "data already present in $DEST"; exit 0; fi
tmp=$(mktemp -d)
git clone -q https://github.com/jair-jr/driverBehaviorDataset.git "$tmp/dbd"
git -C "$tmp/dbd" checkout -q "$COMMIT"
mkdir -p "$DEST"
cp -r "$tmp/dbd/data/"* "$DEST/"
cp "$tmp/dbd/README.md" "$DEST/DATASET_README.md"
rm -rf "$tmp"
echo "trips: $(ls -d "$DEST"/*/ | wc -l)"
