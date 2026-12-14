# Lambda entry: fixed code. Downloads the public Amazon dataset anonymously, installs solvers, runs analysis.
import os, sys, json, subprocess, boto3
from botocore import UNSIGNED
from botocore.config import Config
def _prep():
    sys.path.insert(0, "/tmp/py")
    try:
        import ortools, gurobipy, h3  # noqa
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--target", "/tmp/py",
                               "ortools==9.15.6755", "gurobipy==14.0.0", "h3==4.5.1"])
        import importlib; importlib.invalidate_caches()
    s3 = boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))
    for f in ["route_data.json", "actual_sequences.json", "package_data.json", "travel_times.json"]:
        p = "/tmp/data/" + f
        if not os.path.exists(p):
            os.makedirs("/tmp/data", exist_ok=True)
            s3.download_file("amazon-last-mile-challenges",
                             "almrrc2021/almrrc2021-data-training/model_build_inputs/" + f, p)
from analysis import run  # noqa: E402  (drop this line when bundling into one file)

def handler(ev, ctx):
    _prep()
    out, rows, mdp = run("/tmp/data")
    print("RESULT_JSON " + json.dumps(out, default=float))
    print("ROWS_JSON " + json.dumps(rows, default=float))
    print("MDP_JSON " + json.dumps(mdp, default=float))
    return {"ok": True}
