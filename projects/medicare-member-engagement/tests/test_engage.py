from pathlib import Path

import numpy as np
import pytest

from engage import members, trial

DATA = Path(__file__).resolve().parents[1] / "data"
need = pytest.mark.skipif(not (DATA / "2023").exists(), reason="run data/download.sh first")


def test_top_counts_hits():
    r = members.top([1, 0, 1, 0], np.array([0.9, 0.8, 0.1, 0.2]), 0.5)
    assert r["contacted"] == 2 and r["open_gaps_reached"] == 1 and r["vs_random"] == 1.0


@need
def test_member_table():
    d = members.load(DATA)
    assert len(d) == 6796 and d.id.is_unique and d.gap.isin([0, 1]).all()
    assert not any("FLU" in c.upper() or c == "gap" for c in members.design(d).columns)
    assert members.COVID not in members.design(d, covid=False).columns


@need
def test_trial_matches_raw_difference():
    """Random assignment means covariates should barely move the estimate."""
    import pandas as pd
    _, r, _ = trial.run(DATA)
    g = pd.read_stata(DATA / "trial" / "firm_admin.dta", convert_categoricals=False)
    adj = r[(r.outcome.str.startswith("Campus")) & (r.comparison == "randomized offer")].iloc[0]
    change = (g.gym_0816_0717 - g.gym_0815_0716).groupby(g.treat).mean()
    assert abs(adj.difference - (change[1] - change[0])) < 0.8
    assert adj.ci_low < 0 < adj.ci_high
