# Medicare Star Ratings: Which Care and Experience Gaps Are Worth Closing?

A Medicare Advantage contract at 3.5 stars has dozens of open gaps: overdue screenings, missed medication refills,
poor CAHPS survey scores. Closing any of them helps members. Only some would lift the contract to 4 stars.
This project rebuilds the official rating calculation, then tests every gap one at a time.

**Stack:** Python (pandas, scikit-learn, statsmodels), SQL (DuckDB), pytest

**Data:** public CMS Part C and D Star Ratings tables for 2024 to 2027: 3,150 contract-years and 87,994 measure stars,
covering HEDIS clinical measures, CAHPS member surveys, medication adherence, complaints and disenrollment.

## Results (`reports/results.json`)

**1. The rebuilt rating matches CMS.** Weights, reward factor, Categorical Adjustment Index, improvement-measure rule and
rounding come from the 2027 Technical Notes. The rebuilt overall rating equals the published one for **502 of 508
contracts (98.8%)**. The other 6 are listed in the results file and left out of the simulation.

**2. Few contracts are one measure away.** Of 160 contracts at 3.5 stars, **31 (19%) would reach 4.0 by gaining one star on
a single measure**.

![Best gaps to close](reports/best_gaps.png)

- Diabetes medication adherence lifts the most contracts (25). Each of the 25 is within 2 points of its next cut point.
- 17 of the 31 could get there through a CAHPS survey measure.
- `reports/contract_worklist.csv` lists each contract's options, closest cut point first.

**3. Clinical and experience gains move together, modestly.** Across 1,278 year-over-year changes in 493 contracts, a
one-star average gain on clinical measures goes with a 0.60-point gain in CAHPS score (95% CI 0.33 to 0.87). This is an
association, not proof that closing care gaps raises survey scores.

**4. Next year's CAHPS problem is predictable, and a model isn't needed.** Predicting which contracts average below 3.5 CAHPS
stars, trained on 2024 to 2026 and tested once on 2027:

| Ranking | AUROC (414 contracts) | Low scorers in top 104 |
|---|---|---|
| Logistic regression, 9 inputs | 0.887 (95% CI 0.855 to 0.915) | 94 |
| Last year's average CAHPS star alone | 0.884 | 94 |

The difference is not significant (95% CI -0.008 to +0.013), so I'd use last year's star.

## How it works

| File | Purpose |
|---|---|
| `src/stars/load.py` | Reads four years of CMS files with changing layouts and encodings |
| `src/stars/rating.py` | The 2027 overall rating calculation |
| `src/stars/gaps.py` | One-star simulation and points to the next cut point |
| `src/stars/forecast.py` | CAHPS forecast and year-over-year association |
| `sql/` | Measure performance, best gaps to close, contract worklist |

```bash
pip install -e ".[test]"
bash data/download.sh
python -m stars.run && python -m stars.chart
pytest -q
```

## Limits

- Data is by contract, not member. It shows which measures to work on, not which members to call.
- The simulation holds everything else fixed: other measures, the improvement measures and the published thresholds.
  In practice cut points move every year.
- Points to the next star are not given for CAHPS, because those stars also depend on statistical significance and
  survey reliability.
- Published scores are rounded, so points needed are approximate.
