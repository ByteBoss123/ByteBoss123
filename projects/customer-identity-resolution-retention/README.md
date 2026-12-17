# Customer Identity Resolution, Segmentation and Lapse Prediction

Sports and entertainment teams hold the same fan in many systems (ticketing, merchandise store, app, email list, CRM), each with a slightly different name, birth date or address. This project does the two jobs a fan data platform runs on top of that data:

1. **Identity resolution:** link duplicate person records into one "golden record" per person, using probabilistic matching.
2. **Retention analytics:** segment buyers and predict who will stop purchasing in the next 90 days, with experiment tracking in MLflow and a Tableau dashboard.

Both parts use real public data.

## Data

| Part | Dataset | What is real |
|---|---|---|
| Identity resolution | NC State Board of Elections voter registration snapshots, 2018-01-01 and 2026-01-01, Alamance County, active and inactive voters (99,248 records in 2018, 118,519 in 2026) | Everything. The same person keeps the same state voter ID (NCID) across snapshots, so NCID is the answer key. All differences between the two years are real: moves, marriage name changes, new phones, corrections. |
| Retention | UCI Online Retail II (dsfsi/dsfsi-datasets GitHub mirror), 1,067,371 invoice lines, 5,878 customers | All real transactions from a UK gift and merchandise retailer, used as a stand-in for merchandise-buyer data. No public individual-level sports-fan dataset exists. |

`scripts/get_data.sh` downloads everything. `scripts/extract_county.py` streams one county out of each 12–17 GB statewide snapshot. Race, ethnicity and party columns are dropped at extraction.

**Privacy:** names and addresses stay in `data/raw/`, which is git-ignored. Outputs contain only hashed IDs and aggregate metrics.

## 1. Identity resolution (`src/er.py`)

The task is to link 2018 records (system A) to 2026 records (system B), the way a CRM links records about the same customer from two systems.

**Matching inputs:** first, middle and last name, suffix, birth year (snapshot year minus age), sex, birth state, street address, city, ZIP and phone. NCID, voter registration number and registration date are never used for matching.

**Method**
- **Baseline:** a typical CRM merge key, exact first name + last name + birth year.
- **Model:** probabilistic Fellegi-Sunter matching in Splink on DuckDB, with 7 blocking rules and fuzzy name, address and birth-year comparisons. m and u probabilities are learned without labels (random sampling plus EM).
- **One-to-one assignment:** each record keeps only its strongest link, so a weak edge can't chain two people together.
- **Maiden-name handling:** the last-name comparison scores a match when one record's surname is the other record's middle name (a maiden name moved into the middle-name field), or when one surname contains the other (hyphenated names).
- **Household guard:** links where first names differ (Jaro-Winkler < 0.9) and birth years differ by more than 1 year are sent to review instead of merged. These are usually a spouse, parent or child at the same address.
- **No leakage:** people are hashed 20% calibration / 80% evaluation. The match threshold (0.95) and the guard settings were chosen on calibration only.

**Results** (evaluation set: 48,651 true links; 29% of people moved and 4.7% changed name)

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Exact first + last + birth year | 0.975 | 0.953 | 0.963 |
| Probabilistic + household guard | **0.981** | **0.980** | **0.981** |

**On people whose record changed** (15,017):

| | Exact rule | Probabilistic |
|---|---|---|
| Overall recall | 84.9% | 93.4% |
| Name changed | 0% | 68.6% auto-merged; 77.2% with the review queue |
| Address changed | 90.3% | 93.1% |

**Other results**
- The household guard sent 379 evaluation links to review. All 379 were wrong links.
- **Golden records:** 60,576 people linked. Of the linked 2018 records that were missing a phone number, 3,416 (out of 9,591) got one from the 2026 record. 16,929 addresses were updated to the newer value.

**Limits**
- **Name changes are the hard case.** 31% of the missed ones had moved the maiden name into the middle-name field (now handled). Most of the rest share only first name, birth year and sex with their old record, because the address and phone changed too. In a county of 99K voters those fields alone are ambiguous, so they go to the human-review queue instead of auto-merging (auto-merge 68.6%, auto-merge plus review 77.2%).
- **Possible same-person "errors":** 333 of the 906 remaining wrong links agree exactly on first, middle and last name, birth year and sex. In 329 of them, the 2018 registration was no longer active by 2026, which fits a person re-registering under a new state ID. They share no registration date or number, so this can't be confirmed, and they are counted as errors.

## 2. Segmentation and 90-day lapse model (`src/retention.py`)

**Setup**
- **Point-in-time snapshots:** features use only purchases before each cutoff. The label is "no purchase in the next 90 days."
- **Cutoffs:** every cutoff has a full year of history.
  - Train: 4 monthly cutoffs, Dec 2010 – Mar 2011 (17,010 customer snapshots).
  - Validate: 2011-06-01.
  - Test: 2011-09-01 (4,335 customers), scored once.
- **Models:** recency rule, logistic regression, and XGBoost (6-setting grid chosen on validation PR-AUC). All 10 runs are logged to MLflow.

**Test results**

| Model | ROC-AUC | PR-AUC | Top-decile lift |
|---|---|---|---|
| Recency rule | 0.709 | 0.682 | 1.47 |
| Logistic regression | 0.769 | 0.746 | 1.63 |
| XGBoost (depth 3, lr 0.03) | 0.767 | 0.742 | 1.62 |

XGBoost was chosen by the rule fixed in advance (best validation PR-AUC). It does **not** beat logistic regression on test; the two are tied.

**Seasonal recalibration.** Training lapse rate was 65.7%, but the September test window, which runs into the holiday buying season, had 50.5%. The model's average prediction was 66.3%.

- Fix: shift the model's intercept to the lapse rate already observed for the same season last year (41.9%, cutoff 2010-09-01). That number is known on the scoring date, so no test labels are used.
- After the shift, the mean prediction is 48.4% against 50.5% actual, and the Brier score improves from 0.221 to 0.194.
- Population Stability Index (PSI) on recency between train and test is 0.224, which flags the shift.

**Segments.** Log RFM features (recency, frequency, monetary value), k-means with k=4 chosen by silhouette score (0.368).

| Segment | Customers | Median orders (365d) | Median revenue (365d, £) | Predicted lapse | Actual lapse |
|---|---|---|---|---|---|
| Core high-value | 656 | 10 | 4,057 | 10.0% | 9.6% |
| Regular | 1,234 | 3 | 1,204 | 41.0% | 41.7% |
| Occasional | 644 | 2 | 606 | 45.1% | 46.1% |
| Lapsing / one-off | 1,801 | 1 | 299 | 68.7% | 73.0% |

**Outreach list.** The 433 highest-risk customers among above-median spenders (10% of the scored base) had a 58.0% actual lapse rate against 50.5% overall. They spent £795,669 in the prior 365 days.

## Tableau dashboard

`dashboard/identity_retention.twbx` is a packaged workbook with its data inside. It has 7 views: rule vs probabilistic matching, the threshold sweep, recall when a person's record changed, model comparison, segment sizes, predicted vs actual lapse by segment, and calibration by risk decile. The CSVs in `dashboard/data/` also include per-customer scores for further views.

## Container (AWS ECR)

`Dockerfile` builds a batch image that runs the unit tests at build time and the full pipeline at run time. Data is downloaded when the container runs and is never baked into the image. `buildspec.yml` lets AWS CodeBuild build the image and push it to Amazon ECR, tagged with the git commit and `latest`.

## Run

```bash
pip install -r requirements.txt
./run_all.sh               # downloads data, runs both pipelines, builds the dashboard, runs tests
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

After the download, the pipeline takes about 3 minutes on a laptop CPU. 7 unit tests cover the link metrics, one-to-one assignment, the baseline rule, ID hashing, snapshot leakage and PSI.
