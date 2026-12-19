"""Integration checks on the artefacts written by the pipeline, the C++ parity
run and dbt. Skipped if those steps have not been run yet (`make all`)."""
import json
from pathlib import Path

import pandas as pd
import pytest

OUT = Path(__file__).resolve().parents[1] / "outputs"


@pytest.mark.skipif(not (OUT / "parity_report.json").exists(), reason="run `make parity` first")
def test_cpp_matches_python_reference():
    r = json.loads((OUT / "parity_report.json").read_text())
    assert r["all_match"] and r["events_compared"] > 0
    assert r["max_abs_deviation"] < 1e-5


@pytest.mark.skipif(not (OUT / "driving_events.duckdb").exists(), reason="run `make dbt` first")
def test_sql_metrics_equal_python_metrics():
    duckdb = pytest.importorskip("duckdb")
    py = json.loads((OUT / "metrics.json").read_text())["metrics"]
    con = duckdb.connect(str(OUT / "driving_events.duckdb"), read_only=True)
    sql = con.sql("select detector, target, tp, detections, gt_events from fct_detector_metrics").df()
    for _, r in sql.iterrows():
        p = py[f"{r.detector}/{r.target}"]
        assert (r.tp, r.detections, r.gt_events) == (p["tp"], p["detections"], p["gt_events"])


@pytest.mark.skipif(not (OUT / "fold_results.csv").exists(), reason="run `make pipeline` first")
def test_every_trip_held_out_once_per_detector():
    f = pd.read_csv(OUT / "fold_results.csv")
    assert (f.groupby(["detector", "target"]).test_trip.nunique() == 4).all()
