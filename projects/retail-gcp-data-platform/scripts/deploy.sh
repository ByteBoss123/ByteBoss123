#!/usr/bin/env bash
# Cloud Shell: install Terraform if needed, then apply. usage: bash scripts/deploy.sh PROJECT_ID [extra tf args]
set -euo pipefail
P=$1; shift || true
cd "$(dirname "$0")/../terraform"
if ! command -v terraform >/dev/null; then
  mkdir -p ~/bin && curl -sSL -o /tmp/tf.zip https://releases.hashicorp.com/terraform/1.9.8/terraform_1.9.8_linux_amd64.zip
  unzip -o -q /tmp/tf.zip -d ~/bin && export PATH=~/bin:$PATH
fi
terraform init -input=false
terraform apply -auto-approve -input=false -var project_id="$P" "$@"
