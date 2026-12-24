from pathlib import Path

import pytest

from stars import gaps
from stars.load import load_cai, load_cut_points, load_measures, load_summary
from stars.rating import CAI, _one, half_star, overall, reward, weight

DATA = Path(__file__).resolve().parents[1] / "data"
need = pytest.mark.skipif(not (DATA / "2027").exists(), reason="run data/download.sh first")


def test_half_star_rounding():
    assert [half_star(x) for x in (3.249999, 3.25, 3.749999, 3.75, 5.4)] == [3.0, 3.5, 3.5, 4.0, 5.0]


def test_reward_grid():
    assert reward(3.9, 1.0, True) == 0.4 and reward(3.9, 1.2, True) == 0.3
    assert reward(3.6, 1.0, True) == 0.2 and reward(3.6, 1.2, True) == 0.1
    assert reward(3.9, 1.4, True) == 0 and reward(3.5, 0.5, True) == 0


def test_weighted_mean_and_variance_by_hand():
    # stars 4, 2 with weights 3, 1: mean 3.5, below the reward threshold, so only the CAI is added
    assert _one([4, 2], [3, 1], CAI[7], True) == pytest.approx(3.5 + 0.108248)


def test_weights():
    assert weight("Rating of Health Plan") == 2 and weight("Breast Cancer Screening") == 1
    assert weight("Plan All-Cause Readmissions") == 3 and weight("Health Plan Quality Improvement") == 5


def test_adherence_ignored_for_puerto_rico():
    s = {("C", "Breast Cancer Screening"): 4, ("C", "Rating of Health Plan"): 4, ("D", "Medication Adherence for Diabetes Medications"): 1}
    assert overall(s, 4, True)[0] > overall(s, 4, False)[0]


@need
def test_rebuilt_ratings_match_cms():
    m, s = load_measures(DATA), load_summary(DATA)
    r = gaps.rebuild(m[m.year == 2027], s[s.year == 2027], load_cai(DATA))
    assert len(r) == 508 and r.match.sum() == 502


@need
def test_no_duplicate_gaps_and_five_cut_points():
    m, s, cai, cuts = load_measures(DATA), load_summary(DATA), load_cai(DATA), load_cut_points(DATA)
    m27 = m[m.year == 2027]
    r = gaps.rebuild(m27, s[s.year == 2027], cai)
    sim, pts = gaps.simulate(m27, r, cai), gaps.points_to_next_star(m27, cuts)
    k = ["contract", "part", "measure"]
    assert not sim.duplicated(k).any() and not pts.duplicated(k).any()
    assert (cuts.groupby("code").star.nunique() == 5).all()


@need
def test_published_stars_agree_with_cut_points():
    """Non-CAHPS stars in the CMS table should follow from score and cut points (MA-PD contracts)."""
    m, cuts = load_measures(DATA), load_cut_points(DATA)
    pts = gaps.points_to_next_star(m[(m.year == 2027) & (m.org_type == "Local CCP")], cuts)
    assert (pts.points_needed > 0).mean() > 0.97
