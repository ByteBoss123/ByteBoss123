#!/usr/bin/env bash
# Disaster-recovery + alerting drill. Simulates 4 failures and measures recovery.
# usage: bash scripts/dr_drill.sh
set -euo pipefail
P=$(gcloud config get-value project 2>/dev/null); B=$P-retail-landing
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
q() { bq query --quiet --use_legacy_sql=false --location=US --format=csv "$1" > /tmp/q.out 2>&1 || { cat /tmp/q.out >&2; return 1; }; tail -n +2 /tmp/q.out; }
T=$P.retail_marts.daily_store_sales; S=$P.retail_dr.daily_store_sales_drill; F=$P.retail_staging.fact_sales
stats() { q "SELECT CONCAT(CAST(COUNT(*) AS STRING),'|',CAST(ROUND(SUM(sales_usd),2) AS STRING)) FROM \`$T\`"; }

echo "== 1. Table loss: snapshot -> DROP -> restore from snapshot =="
B1=$(stats); echo "BEFORE rows|sales_usd=$B1"
q "DROP SNAPSHOT TABLE IF EXISTS \`$S\`; CREATE SNAPSHOT TABLE \`$S\` CLONE \`$T\`" >/dev/null
q "DROP TABLE \`$T\`" >/dev/null; echo "mart dropped (simulated loss)"
trap 'echo "restore failed - rebuilding mart from fact"; sed "s/\${P}/$P/g" sql/marts.sql | bq query --quiet --use_legacy_sql=false --location=US' ERR
s=$(date +%s%3N); q "CREATE TABLE \`$T\` CLONE \`$S\`" >/dev/null; e=$(date +%s%3N); trap - ERR
A1=$(stats); echo "AFTER  rows|sales_usd=$A1"
echo "TABLE_RESTORE_SECONDS=$(awk "BEGIN{print ($e-$s)/1000}") MATCH=$([ "$B1" = "$A1" ] && echo TRUE || echo FALSE)"

echo "== 2. Bad DELETE: recover with BigQuery time travel (on a zero-copy clone, never the live fact) =="
C=$P.retail_dr.fact_drill
q "DROP TABLE IF EXISTS \`$C\`; CREATE TABLE \`$C\` CLONE \`$F\`" >/dev/null
D=$(q "SELECT CAST(sale_date AS STRING) FROM \`$C\` WHERE sale_date BETWEEN '2024-06-01' AND '2024-06-30' GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1")
n0=$(q "SELECT COUNT(*) FROM \`$C\` WHERE sale_date='$D'"); TS=$(q "SELECT UNIX_MICROS(CURRENT_TIMESTAMP())")
sleep 3; q "DELETE FROM \`$C\` WHERE sale_date='$D'" >/dev/null
n1=$(q "SELECT COUNT(*) FROM \`$C\` WHERE sale_date='$D'"); echo "rows for $D: before=$n0 after_delete=$n1"
s=$(date +%s%3N)
q "CREATE OR REPLACE TABLE \`$P.retail_dr.recover_tmp\` AS SELECT * FROM \`$C\` FOR SYSTEM_TIME AS OF TIMESTAMP_MICROS($TS) WHERE sale_date='$D'" >/dev/null
q "INSERT INTO \`$C\` SELECT * FROM \`$P.retail_dr.recover_tmp\`; DROP TABLE \`$P.retail_dr.recover_tmp\`" >/dev/null
e=$(date +%s%3N); n2=$(q "SELECT COUNT(*) FROM \`$C\` WHERE sale_date='$D'")
echo "TIME_TRAVEL_RESTORE_SECONDS=$(awk "BEGIN{print ($e-$s)/1000}") rows_after_restore=$n2 MATCH=$([ "$n0" = "$n2" ] && echo TRUE || echo FALSE)"
q "DROP TABLE \`$C\`" >/dev/null

echo "== 3. Deleted raw file: recover from GCS object versioning =="
gsutil ls -L -b gs://$B | grep -E "Location (type|constraint)|Versioning"
set +o pipefail; O=$(gsutil ls -r gs://$B/landing/iowa/ 2>/dev/null | grep -m1 '\.parquet$'); set -o pipefail; echo "object=$O"
M0=$(gsutil hash -h -m "$O" | awk '/md5/{print $NF}'); gsutil -q rm "$O"
V=$(gsutil ls -a "$O" | tail -1); s=$(date +%s%3N); gsutil -q cp "$V" "$O"; e=$(date +%s%3N)
M1=$(gsutil hash -h -m "$O" | awk '/md5/{print $NF}')
echo "FILE_RESTORE_SECONDS=$(awk "BEGIN{print ($e-$s)/1000}") MATCH=$([ "$M0" = "$M1" ] && echo TRUE || echo FALSE)"

echo "== 4. Freshness SLO check + alert path =="
# point the alert at the metric from any resource (it was scoped to Composer, which is torn down)
TOK=$(gcloud auth print-access-token); API=https://monitoring.googleapis.com/v3/projects/$P/alertPolicies
curl -s -H "Authorization: Bearer $TOK" "$API" | python3 -c '
import json,sys,subprocess
for p in json.load(sys.stdin).get("alertPolicies",[]):
  if p["displayName"]=="Retail pipeline freshness SLO breach":
    c=p["conditions"][0]["conditionThreshold"]; c["filter"]=c["filter"].split(" AND resource.type")[0]+" AND resource.type=one_of(\x22global\x22,\x22cloud_composer_environment\x22)"
    print(p["name"]); open("/tmp/pol.json","w").write(json.dumps({"conditions":p["conditions"]}))' > /tmp/pol.name || true
if [ -s /tmp/pol.name ]; then curl -s -X PATCH -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  "https://monitoring.googleapis.com/v3/$(cat /tmp/pol.name)?updateMask=conditions" -d @/tmp/pol.json > /tmp/pol.out || true; python3 -c "import json;d=json.load(open('/tmp/pol.out'));print('ALERT_FILTER=',d.get('conditions',[{}])[0].get('conditionThreshold',{}).get('filter'),d.get('error',{}).get('message',''))" || head -c 300 /tmp/pol.out
else echo "WARN: alert policy not found"; fi
H=$(q "SELECT IFNULL(CAST(TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(checked_at), HOUR) AS STRING),'none') FROM \`$P.retail_ops.load_audit\` WHERE ok")
echo "hours_since_last_valid_file=$H slo_hours=26"
echo "SLO_MET=$([ "$H" != none ] && [ "$H" -le 26 ] && echo TRUE || echo FALSE); injecting a synthetic breach to test the alert path"
if true; then
  gcloud logging write retail-pipeline "FRESHNESS_SLO_BREACH hours=$H slo=26 source=dr_drill" --severity=ERROR >/dev/null
  echo "SLO breached -> breach logged at $(date -u +%T)Z; waiting for log-based metric (up to 6 min)"
  START=$(date -u -d '-10 min' +%FT%TZ)
  for i in $(seq 1 12); do sleep 30
    N=$(curl -s -H "Authorization: Bearer $(gcloud auth print-access-token)" \
      "https://monitoring.googleapis.com/v3/projects/$P/timeSeries?filter=metric.type%3D%22logging.googleapis.com%2Fuser%2Fretail_freshness_slo_breach%22&interval.startTime=$START&interval.endTime=$(date -u +%FT%TZ)" \
      | grep -c '"int64Value"' || true)
    [ "$N" -gt 0 ] && { echo "METRIC_POINTS=$N detected after ~$((i*30))s"; break; }
  done
  [ "${N:-0}" -gt 0 ] || echo "METRIC_POINTS=0 (not seen yet; check again in a few minutes)"
fi
echo "Open Monitoring > Alerting to confirm the incident opened."
echo DONE
