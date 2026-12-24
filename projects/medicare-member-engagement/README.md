# Medicare Member Engagement: Who Has a Care Gap, and Does Outreach Change Behavior?

Two questions sit behind any member outreach program: whom to contact, and whether contact changes what people do.
This project answers each with real person-level data.

**Stack:** Python (pandas, scikit-learn, LightGBM, statsmodels), SQL (DuckDB), pytest

## 1. Which members have an open flu-shot gap?

**Data:** CMS Medicare Current Beneficiary Survey, 2023 public use file. 6,796 Medicare members aged 65 and over, 3,482 of them in
Medicare Advantage all year. Traits come from the fall and winter interviews; the flu-shot answer comes from the
following summer. Annual flu vaccine is also a Star Ratings measure collected through the CAHPS survey.

| Held-out test, 2,039 members, 535 open gaps | AUROC | Gaps reached by contacting the top 20% (408) |
|---|---|---|
| Rule: no annual wellness visit | 0.540 | |
| Model without COVID vaccine history | 0.694 | 190 (1.8x random) |
| **Full model (LightGBM)** | **0.746** (95% CI 0.721 to 0.769) | **233 (2.2x random)** |

Among Medicare Advantage members with an open gap (survey-weighted, `reports/how_to_reach.csv`):
- **91% had seen a provider** in the past 12 months, so most gaps are missed opportunities, not members out of reach.
- 77% have a smartphone but only 32% message their provider online, so portal messages alone would miss most of them.
- Members who say they avoid the doctor have a 39% gap rate, against 25% for the rest (`reports/who_has_gaps.csv`).

## 2. Does an engagement program change behavior?

**Data:** [Illinois Workplace Wellness Study](https://github.com/reifjulian/illinois-wellness-data) (Jones, Molitor and Reif; CC0).
4,834 employees; 3,300 were randomly offered a paid wellness program.

| After one year | Participants vs non-participants | Effect of the randomized offer |
|---|---|---|
| Campus gym visits (days a year) | +3.5 (1.9 to 5.1) | +0.4 (-0.4 to +1.2), not significant |
| Ever had a health screening | +7.3 points (5.2 to 9.4) | **+3.6 points (2.1 to 5.1)** |
| Current smoker | -3.3 points (-5.3 to -1.2) | -1.0 point (-2.0 to -0.0), borderline |
| Physically active | +2.0 points (-2.1 to +6.1) | -0.8 points (-3.3 to +1.7), not significant |

Comparing participants with non-participants makes the program look far stronger than it was. Healthier people signed up.
The offer did raise screening. Engagement also faded: 56% completed the first-year assessment, 39% the second.

**Takeaway:** measure outreach against a randomized holdout, not against members who didn't respond.

The published study reports the same pattern; this is an independent reanalysis of its public data, not a new finding.

## Run

```bash
pip install -e ".[test]"
bash data/download.sh
python -m engage.run
pytest -q
```

## Limits

- Flu shots are self-reported, and the survey is a sample, not a plan's own membership.
- Model scores are unweighted; the gap rates by group use the survey weights but no design-based intervals.
- The member data shows who has a gap, not who would respond to outreach. Only the trial speaks to cause.
- The trial covers university employees, not Medicare members. Screening and activity are self-reported, and about a quarter
  didn't answer the one-year survey (73% response when offered the program, 75% when not). Gym visits are complete.
- Four outcomes were tested without a multiple-comparison correction. The smoking result wouldn't survive one.
