#!/usr/bin/env bash
# Build the marts and run the Dataform assertions with the CLI. usage: bash scripts/build_marts.sh PROJECT_ID
set -euo pipefail
P=$1; T=$(mktemp -d); cp -r "$(dirname "$0")/../dataform" "$T"
sed -i "s/YOUR_PROJECT/$P/" "$T/dataform/workflow_settings.yaml"
echo "{\"projectId\":\"$P\",\"location\":\"US\"}" > "$T/dataform/.df-credentials.json"
npx -y @dataform/cli@3.0.0 run "$T/dataform"
