#!/usr/bin/env bash
# Medicare Current Beneficiary Survey public use files (CMS) and Illinois Workplace Wellness Study data (CC0).
set -euo pipefail
cd "$(dirname "$0")"
B=https://data.cms.gov/sites/default/files
get(){ [ -d "$1" ] && return 0; curl -fsSL -o "$1.zip" "$2"; mkdir -p "$1"; unzip -q -o -j "$1.zip" '*.csv' '*Import.txt' -d "$1"; rm "$1.zip"; }
get 2023 $B/2025-11/b76a3bff-b0fa-418b-92ed-5e4875b8f43f/SFPUF2023_Data.zip
R=https://raw.githubusercontent.com/reifjulian/illinois-wellness-data/$(cat trial_commit.txt)/data/stata
mkdir -p trial
for f in participation online_surveys firm_admin; do [ -f trial/$f.dta ] || curl -fsSL -o trial/$f.dta "$R/$f.dta"; done
echo "OK: $(ls -d 2023 trial | tr '\n' ' ')"
