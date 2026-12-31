#!/usr/bin/env bash
# CI/CD pipeline for docextract, run by AWS CodeBuild:
#   lint + tests -> Docker build -> push to ECR -> deploy to a temporary EKS cluster
#   -> smoke test a real receipt -> load test -> rolling restart under traffic
#   -> ALWAYS delete the cluster (trap), upload evidence to S3.
set -uo pipefail
REGION=us-east-1
CLUSTER=docextract-ci
REPO=docextract
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
IMAGE="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO:${CODEBUILD_RESOLVED_SOURCE_VERSION:-ci}-$(date +%s)"
OUT=evidence; mkdir -p $OUT
log() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a $OUT/steps.log; }
fail() { log "FAILED: $*"; echo "FAILED: $*" > $OUT/status.txt; exit 1; }

cleanup() {
  log "teardown: deleting load balancer, then EKS cluster"
  kubectl -n docextract delete svc docextract --wait=true --timeout=300s >> $OUT/teardown.log 2>&1
  sleep 30
  eksctl delete cluster --name $CLUSTER --region $REGION --wait >> $OUT/teardown.log 2>&1 \
    && log "teardown complete" || log "teardown reported an error (see teardown.log)"
  aws s3 cp $OUT "s3://$BUCKET/cicd/$CODEBUILD_BUILD_NUMBER/" --recursive >/dev/null
}

# ---------- CI ----------
log "CI: lint"
ruff check docextract scripts tests > $OUT/ruff.txt 2>&1 || fail "ruff"
log "CI: tests"
SROIE_DIR=$PWD/sroie/data python -m pytest -q tests > $OUT/pytest.txt 2>&1 || { cat $OUT/pytest.txt; fail "pytest"; }
tail -1 $OUT/pytest.txt | tee -a $OUT/steps.log

log "CD: docker build"
docker build -t "$IMAGE" . > $OUT/docker_build.txt 2>&1 || { tail -30 $OUT/docker_build.txt; fail "docker build"; }
aws ecr describe-repositories --repository-names $REPO --region $REGION >/dev/null 2>&1 \
  || aws ecr create-repository --repository-name $REPO --region $REGION >/dev/null
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com" >/dev/null
log "CD: push $IMAGE"
docker push "$IMAGE" > $OUT/docker_push.txt 2>&1 || fail "docker push"
docker images "$IMAGE" --format '{{.Repository}}:{{.Tag}} {{.Size}}' | tee -a $OUT/steps.log

# ---------- EKS ----------
trap cleanup EXIT
log "CD: create EKS cluster (managed node group, 2x t3.medium)"
eksctl create cluster --name $CLUSTER --region $REGION --version 1.32 \
  --nodegroup-name ng --node-type t3.medium --nodes 2 --managed > $OUT/eksctl_create.txt 2>&1 \
  || { tail -30 $OUT/eksctl_create.txt; fail "eksctl create"; }
kubectl get nodes -o wide | tee $OUT/nodes.txt

log "CD: metrics-server (for HPA)"
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml > /dev/null

log "CD: deploy"
sed "s#image: docextract:0.1.1#image: $IMAGE#; s#command: \[\"/usr/bin/python3\"\]#command: [\"python\"]#; s#\"/usr/bin/python3\", \"-c\"#\"python\", \"-c\"#" \
  deploy/k8s/docextract.yaml > $OUT/deployed.yaml
kubectl apply -f $OUT/deployed.yaml | tee -a $OUT/steps.log
kubectl -n docextract rollout status deploy/docextract --timeout=600s | tee -a $OUT/steps.log || {
  kubectl -n docextract describe pods > $OUT/describe.txt; fail "rollout"; }
kubectl -n docextract get pods -o wide | tee $OUT/pods.txt

log "expose the Service through a temporary load balancer"
kubectl -n docextract patch svc docextract -p '{"spec":{"type":"LoadBalancer"}}'
for i in $(seq 1 60); do
  LB=$(kubectl -n docextract get svc docextract -o jsonpath='{.status.loadBalancer.ingress[0].hostname}')
  [ -n "$LB" ] && break; sleep 10; done
[ -n "$LB" ] || fail "no load balancer hostname"
BASE="http://$LB"
for i in $(seq 1 60); do curl -sf "$BASE/readyz" > /dev/null && break; sleep 10; done
log "smoke test through the load balancer"
curl -sf $BASE/readyz | tee $OUT/readyz.json; echo
curl -sf -F file=@sroie/data/img/002.jpg $BASE/extract | tee $OUT/smoke.json; echo
python - <<'EOF' || fail "smoke assertion"
import json; f = json.load(open("evidence/smoke.json"))["fields"]
assert f["total"] == "33.90", f
print("smoke OK", f)
EOF

log "load test: concurrency 2, 40 requests"
SROIE_DIR=sroie/data python scripts/loadtest.py --url $BASE/extract --concurrency 2 --requests 40 \
  | tee $OUT/loadtest.json

log "rolling restart under traffic"
SROIE_DIR=sroie/data python scripts/loadtest.py --url $BASE/extract --concurrency 2 --requests 40 \
  > $OUT/rollout_traffic.json 2>&1 &
LT=$!; sleep 5
kubectl -n docextract rollout restart deploy/docextract
kubectl -n docextract rollout status deploy/docextract --timeout=600s | tee -a $OUT/steps.log
wait $LT; cat $OUT/rollout_traffic.json
kubectl -n docextract get hpa,pods | tee $OUT/final_state.txt
echo "SUCCEEDED" > $OUT/status.txt
log "pipeline succeeded"
