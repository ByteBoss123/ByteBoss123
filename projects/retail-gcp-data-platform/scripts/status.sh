#!/usr/bin/env bash
# Compact view of terraform apply progress.
L=~/tf_apply.log
grep -E "Error|Apply complete" "$L" | head -5
grep -A8 "Error" "$L" | head -30
grep -E "Creation complete" "$L" | sed 's/: Creation.*//' | tail -n 8
tail -n 2 "$L"
