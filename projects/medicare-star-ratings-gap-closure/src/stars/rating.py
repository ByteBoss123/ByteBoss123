"""Rebuild the CMS overall MA-PD Star Rating for 2027 from measure stars.

Implements the 2027 Star Ratings Technical Notes: weighted mean, weighted variance, reward factor (Tables 8, 9),
Categorical Adjustment Index (Table 12), the improvement-measure rule, and rounding to half stars.
"""
from __future__ import annotations
from collections import Counter

import numpy as np

from .load import CAHPS

IMPROVEMENT = {"Health Plan Quality Improvement", "Drug Plan Quality Improvement"}
# Part D copies of measures that CMS counts once in the overall rating
DUPLICATED = {("D", "Complaints about the Drug Plan"), ("D", "Members Choosing to Leave the Plan")}
OUTCOME = {"Improving or Maintaining Physical Health", "Improving or Maintaining Mental Health",
           "Diabetes Care - Blood Sugar Controlled", "Controlling High Blood Pressure", "Plan All-Cause Readmissions",
           "Medication Adherence for Diabetes Medications", "Medication Adherence for Hypertension (RAS antagonists)",
           "Medication Adherence for Cholesterol (Statins)"}
EXPERIENCE_ACCESS = set(CAHPS) | {
    "Complaints about the Health Plan", "Complaints about the Drug Plan", "Members Choosing to Leave the Plan",
    "Plan Makes Timely Decisions about Appeals", "Reviewing Appeals Decisions",
    "Call Center - Foreign Language Interpreter and TTY Availability"}
CAI = {1: -0.069659, 2: -0.036054, 3: -0.010250, 4: 0.008676, 5: 0.042618, 6: 0.075637, 7: 0.108248}
# improvement included? -> (mean 65th, mean 85th, variance 30th, variance 70th); "with new measures" rows
THRESHOLDS = {True: (3.545455, 3.871795, 1.036449, 1.378508), False: (3.550000, 3.866667, 1.033077, 1.385220)}


def weight(measure: str) -> int:
    if measure in IMPROVEMENT:
        return 5
    if measure in OUTCOME:
        return 3
    return 2 if measure in EXPERIENCE_ACCESS else 1


def group(measure: str) -> str:
    if measure in CAHPS:
        return "CAHPS survey"
    if measure in IMPROVEMENT:
        return "Improvement"
    if measure in EXPERIENCE_ACCESS:
        return "Complaints, access, disenrollment"
    if measure.startswith("Medication Adherence"):
        return "Medication adherence"
    return "Clinical and other"


def reward(mean: float, var: float, with_improvement: bool) -> float:
    m65, m85, v30, v70 = THRESHOLDS[with_improvement]
    if var >= v70 or mean < m65:
        return 0.0
    low = var < v30
    if mean >= m85:
        return 0.4 if low else 0.3
    return 0.2 if low else 0.1


def half_star(x: float) -> float:
    return float(np.clip(np.floor(x * 2 + 0.5) / 2, 1, 5))


def _one(stars, weights, cai, with_improvement):
    s, w = np.asarray(stars, float), np.asarray(weights, float)
    n, W = len(s), w.sum()
    mean = (s * w).sum() / W
    var = n * (w * (s - mean) ** 2).sum() / (W * (n - 1))
    return round(mean, 6) + reward(round(mean, 6), round(var, 6), with_improvement) + cai


def overall(stars: dict[tuple[str, str], float], cai_group: float, puerto_rico: bool = False) -> tuple[float, float]:
    """stars maps (part, measure) to a measure star. Returns (unrounded, rounded to half stars).

    CMS gives adherence measures zero weight in the overall rating of Puerto Rico-only contracts."""
    use = {k: v for k, v in stars.items() if k not in DUPLICATED and v == v
           and not (puerto_rico and k[1].startswith("Medication Adherence"))}
    cai = CAI.get(int(cai_group), 0.0) if cai_group == cai_group else 0.0
    base = {k: v for k, v in use.items() if k[1] not in IMPROVEMENT}
    without = _one(list(base.values()), [weight(k[1]) for k in base], cai, False)
    if len(base) == len(use):
        return without, half_star(without)
    with_ = _one(list(use.values()), [weight(k[1]) for k in use], cai, True)
    final = without if half_star(without) >= 4 and with_ < without else with_
    return final, half_star(final)
