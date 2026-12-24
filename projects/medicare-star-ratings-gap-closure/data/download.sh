#!/usr/bin/env bash
# Fetch the public CMS Medicare Part C and D Star Ratings tables, 2024 to 2027.
set -euo pipefail
cd "$(dirname "$0")"
B=https://www.cms.gov/files/zip
get(){ [ -d "$1" ] && return 0; curl -fsSL -o "$1.zip" "$B/$2"; mkdir -p "$1"; unzip -q -o -j "$1.zip" -d "$1"; rm "$1.zip"; }
get 2024 2024-star-ratings-data-tables-jul-2-2024.zip
get 2025 2025-star-ratings-data-tables.zip
get 2026 2026-star-ratings-data-tables.zip
get 2027 2027-star-ratings-data-tables-oct-8-2026.zip
echo "OK: $(ls -d 20* | tr '\n' ' ')"
