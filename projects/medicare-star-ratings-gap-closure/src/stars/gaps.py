"""Which measure gaps, closed by one star, lift a contract's published overall rating?

Each simulation raises one measure by one star, holds everything else fixed (including the improvement measures
and the published reward thresholds), and reruns the full rating calculation. Contracts whose rebuilt rating does
not match CMS are left out."""
from __future__ import annotations

import pandas as pd

from .rating import IMPROVEMENT, DUPLICATED, group, overall, weight


def star_dicts(m: pd.DataFrame) -> dict:
    m = m[m.star.notna()]
    return {c: {(p, x): s for p, x, s in zip(g.part, g.measure, g.star)} for c, g in m.groupby("contract")}


def rebuild(m, s, cai) -> pd.DataFrame:
    d, c = star_dicts(m), cai.set_index("contract")
    out = []
    for r in s[s.overall.notna()].itertuples():
        raw, half = overall(d[r.contract], c.overall_fac.get(r.contract, float("nan")), bool(c.puerto_rico.get(r.contract, False)))
        out.append((r.contract, r.overall, raw, half))
    return pd.DataFrame(out, columns=["contract", "published", "rebuilt_raw", "rebuilt"]).assign(match=lambda t: t.published == t.rebuilt)


def simulate(m, reb, cai) -> pd.DataFrame:
    d, c = star_dicts(m), cai.set_index("contract")
    out = []
    for r in reb[reb.match].itertuples():
        base, fac, pr = d[r.contract], c.overall_fac.get(r.contract, float("nan")), bool(c.puerto_rico.get(r.contract, False))
        for k, v in base.items():
            if k in DUPLICATED or k[1] in IMPROVEMENT or v >= 5:
                continue
            raw, half = overall({**base, k: v + 1}, fac, pr)
            out.append((r.contract, r.published, k[0], k[1], group(k[1]), weight(k[1]), v, raw - r.rebuilt_raw, half, half > r.rebuilt))
    return pd.DataFrame(out, columns=["contract", "published", "part", "measure", "group", "weight", "star", "gain_raw", "new_rating", "lifts"])


def points_to_next_star(m, cuts) -> pd.DataFrame:
    """Score points to the next cut point. CAHPS is excluded: its stars also depend on significance and reliability."""
    lo = {}
    for r in cuts.itertuples():
        lower_is_better = cuts[(cuts.code == r.code) & (cuts.star == 1)].rule.iloc[0].startswith(">")
        lo[(r.code, r.star)] = (r.nums, lower_is_better)
    out = []
    for r in m[m.star.between(1, 4) & m.score.notna() & ~m.is_cahps].itertuples():
        nums, low = lo.get((r.code, int(r.star) + 1), (None, None))
        if not nums:
            continue
        target = max(nums) if low else min(nums)
        gap = (r.score - target) if low else (target - r.score)
        out.append((r.contract, r.part, r.measure, r.score, r.star, target, gap))
    return pd.DataFrame(out, columns=["contract", "part", "measure", "score", "star", "target", "points_needed"])
