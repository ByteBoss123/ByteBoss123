import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import er  # noqa: E402
import retention  # noqa: E402


def test_scores():
    truth = {("a1", "b1"), ("a2", "b2")}
    s = er.scores({("a1", "b1"), ("a3", "b3")}, truth)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["correct_links"] == 1


def test_one_to_one_keeps_strongest_edge_per_record():
    p = pd.DataFrame({"unique_id_l": ["a1", "a1", "a2"], "unique_id_r": ["b1", "b2", "b1"],
                      "match_weight": [10.0, 5.0, 8.0], "match_probability": [0.99, 0.95, 0.98]})
    # a1-b1 wins; a2 cannot reuse b1; a1 cannot reuse itself for b2
    assert er.one_to_one(p, 0.9) == {("a1", "b1")}


def test_one_to_one_respects_threshold():
    p = pd.DataFrame({"unique_id_l": ["a1"], "unique_id_r": ["b1"], "match_weight": [1.0],
                      "match_probability": [0.4]})
    assert er.one_to_one(p, 0.5) == set()


def test_deterministic_requires_all_key_fields():
    a = pd.DataFrame({"unique_id": ["a1", "a2"], "first_name": ["ANN", "BO"], "last_name": ["LEE", "LI"],
                      "birth_year": ["1980", None]})
    b = pd.DataFrame({"unique_id": ["b1", "b2"], "first_name": ["ANN", "BO"], "last_name": ["LEE", "LI"],
                      "birth_year": ["1980", None]})
    assert er.deterministic(a, b) == {("a1", "b1")}


def test_hash_is_stable_and_not_raw():
    assert er.hid("AA123") == er.hid("AA123") and "AA123" not in er.hid("AA123")


def _toy_sales():
    rows = [  # customer 1 buys before and after cutoff; customer 2 only before
        (1, "a1", "2011-01-10", 10.0), (1, "a2", "2011-02-10", 20.0), (1, "a3", "2011-03-10", 5.0),
        (2, "b1", "2011-01-15", 50.0),
    ]
    s = pd.DataFrame(rows, columns=["Customer ID", "Invoice", "InvoiceDate", "revenue"])
    s["InvoiceDate"] = pd.to_datetime(s["InvoiceDate"])
    s["StockCode"], s["Country"] = "X", "United Kingdom"
    return s, s.iloc[0:0].copy()


def test_snapshot_uses_only_pre_cutoff_data_and_labels_future():
    s, r = _toy_sales()
    f = retention.snapshot(s, r, "2011-03-01")
    assert f.loc[1, "orders_total"] == 2 and f.loc[1, "revenue_total"] == 30.0  # March order excluded
    assert f.loc[1, "lapsed"] == 0 and f.loc[2, "lapsed"] == 1


def test_psi_identical_is_zero():
    a = np.random.default_rng(0).normal(size=1000)
    assert abs(retention.psi(a, a)) < 1e-9
