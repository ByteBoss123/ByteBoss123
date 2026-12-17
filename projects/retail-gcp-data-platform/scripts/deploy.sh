#!/usr/bin/env bash
# Cloud Shell: install Terraform into ~/bin (Cloud Shell's 'terraform' is only an install hint), then apply.
# usage: bash scripts/deploy.sh PROJECT_ID [extra tf args]
set -euo pipefail
P=$1; shift || true
TF=~/bin/terraform
if [ ! -x "$TF" ]; then
  mkdir -p ~/bin && curl -sSL -o /tmp/tf.zip https://releases.hashicorp.com/terraform/1.9.8/terraform_1.9.8_linux_amd64.zip
  unzip -o -q /tmp/tf.zip -d ~/bin
fi
cd "$(dirname "$0")/../terraform"
$TF init -input=false
$TF apply -auto-approve -input=false -var project_id="$P" "$@"
