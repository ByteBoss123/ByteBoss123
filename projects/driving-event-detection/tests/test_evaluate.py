import pandas as pd

from ded.evaluate import match, prf


GT = pd.DataFrame({
    "trip_id": "x", "event_id": ["x_00", "x_01", "x_02"],
    "label": ["hard_brake", "hard_accel", "hard_brake"],
    "start": [10.0, 30.0, 50.0], "end": [12.0, 33.0, 52.0]})


def test_matching_tp_duplicate_confusion_unlabeled():
    dets = pd.DataFrame({
        "start": [10.5, 11.0, 31.0, 80.0], "end": [12.5, 12.0, 32.0, 81.0],
        "emit_t": [14.0, 13.0, 33.0, 82.0], "score": [5.0, 4.0, 3.5, 3.6]})
    m = match(dets, GT, "hard_brake").set_index("start")
    assert m.loc[10.5, "matched_event_id"] == "x_00"      # highest score wins
    assert m.loc[11.0, "fp_source"] == "duplicate"
    assert m.loc[31.0, "fp_source"] == "hard_accel"
    assert m.loc[80.0, "fp_source"] == "unlabeled"
    n_tp = int(m.matched_event_id.notna().sum())
    s = prf(n_tp, len(m), 2)
    assert (s["precision"], s["recall"]) == (0.25, 0.5)


def test_tolerance_window():
    dets = pd.DataFrame({"start": [52.4], "end": [53.0], "emit_t": [54.0], "score": [1.0]})
    assert match(dets, GT, "hard_brake").matched_event_id.notna().all()
    dets.loc[0, "start"] = 52.6
    assert match(dets, GT, "hard_brake").matched_event_id.isna().all()
