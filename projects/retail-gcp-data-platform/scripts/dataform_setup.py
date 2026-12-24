"""Create the managed Dataform repository and commit dataform/ to it. usage: python dataform_setup.py PROJECT"""
import base64
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

P = sys.argv[1]
SA = f"retail-pipeline@{P}.iam.gserviceaccount.com"
BASE = f"https://dataform.googleapis.com/v1/projects/{P}/locations/us-central1/repositories"
TOKEN = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
ROOT = Path(__file__).resolve().parents[1] / "dataform"


def post(url, body, ok=()):
    req = urllib.request.Request(url, json.dumps(body).encode(), {
        "Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "x-goog-user-project": P})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        if e.code in ok:
            return {}
        raise SystemExit(f"Dataform API error {e.code}: {e.read().decode()[:600]}")


post(f"{BASE}?repositoryId=retail-marts", {"serviceAccount": SA}, ok=(409,))
files = {str(f.relative_to(ROOT)): f.read_text().replace("YOUR_PROJECT", P)
         for f in sorted(ROOT.rglob("*")) if f.suffix in (".sqlx", ".js", ".yaml") and "node_modules" not in f.parts}
post(f"{BASE}/retail-marts:commit", {
    "commitMetadata": {"author": {"name": "retail-pipeline", "emailAddress": SA}, "commitMessage": "Sync models"},
    "fileOperations": {k: {"writeFile": {"contents": base64.b64encode(v.encode()).decode()}} for k, v in files.items()}})
print(f"DATAFORM_FILES_COMMITTED={len(files)}")
