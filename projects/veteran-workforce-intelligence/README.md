# Veteran Workforce and Market Intelligence

Where the US veteran talent pool is, how it performs in the labour market, and which of the
common claims about it survive contact with person-level data.

Built on the **2023 American Community Survey 1-Year PUMS** national person file: 1,963,311
civilian records aged 18–64, of whom 82,147 are veterans, representing **8.09 million
working-age veterans** — 4.0% of the working-age civilian population.

**Stack:** Python (pandas, statsmodels, matplotlib), SQL (DuckDB), ACS replicate weights

---

## The use case

An employer that wants to recruit veterans has to answer four questions before it can plan
anything: how big is the pool, where is it, what is it already doing, and is it under-served.
Published summaries answer none of these at the level a hiring plan needs — they report one
national unemployment rate and stop.

This project answers them from microdata, and then checks whether its own headline findings
hold up.

## What I built

| Step | File |
|---|---|
| Extract the analysis universe from 2.4 GB of raw PUMS CSV | `src/build_extract.py` |
| Labour-force rates with replicate-weight standard errors | `src/analyze.py` |
| Earnings gap, industry representation, geography, VA disability | `src/analyze2.py` |
| Validate the weighting against Census's own published table | `src/validate.py` |
| Charts | `src/plots.py` |
| Talent pipeline and turnover by sector, from BLS JOLTS | `src/pipeline_jolts.py`, `src/pipeline_plots.py` |

Every rate carries a standard error computed from the 80 ACS replicate weights using
successive difference replication, `SE = sqrt((4/80) · Σ(X_r − X)²)`. Weighted sums are done
in SQL so the 81 weight columns are never held in memory at once.

**Veteran** means `MIL = 2`, served on active duty in the past but not now. People currently
on active duty and those whose only service was Reserve or National Guard training are
excluded, as is anyone recorded in the armed forces employment categories.

## Validation

Before trusting any estimate, the weighted totals are checked against Census's own published
ACS 2023 table B21001:

| | Published | This analysis | Difference |
|---|---|---|---|
| Civilian population 18+ | 260,971,464 | 261,033,970 | +0.024% |
| Veterans 18+ | 15,813,955 (MOE ±66,116) | 15,857,646 | +43,691, **inside the published margin of error** |

## What it found

### 1. Veterans and non-veterans are employed at the same rate — and the adjustment that seems to change that does not hold

The crude employment-population ratio is 74.96% for veterans and 74.97% for non-veterans.
Veteran unemployment is **lower**: 3.33% (SE 0.09) against 4.31% (SE 0.02).

Veterans skew much older — 36.3% are aged 55–64 against 20.1% of non-veterans — so the
standard move is to age-standardise, which lifts the veteran rate to 76.4% and appears to
show a 1.4-point veteran advantage.

That advantage is an artifact. It comes almost entirely from the 18–24 band, which holds only
about 208,000 veterans and carries a wide interval. Drop that band and the standardised rates
are 77.07% for veterans and 77.10% for non-veterans — a gap of **0.04 points, i.e. nothing**.

![age standardised](reports/age_standardised.png)
![employment by age](reports/employment_by_age.png)

The honest conclusion is the dull one: on employment, veterans are an ordinary slice of the
workforce, neither disadvantaged nor exceptional.

### 2. The veteran earnings premium is mostly composition

Among full-time year-round workers (1,016,785 records, 48,660 of them veterans), median wages
are **$70,000 for veterans against $59,000 for non-veterans — a raw gap of +18.6%**.

A weighted log-wage regression controlling for age, age squared, sex, educational attainment
and state fixed effects leaves **+3.6%** (95% CI +2.8% to +4.4%, n = 1,016,785, R² = 0.29).
Roughly four-fifths of the raw gap is who veterans are and where they live, not service
itself.

![wage gap](reports/wage_gap.png)

### 3. The pool is concentrated in operationally adjacent sectors

Veterans are 4.01% of all employment. Against that baseline:

| Over-represented | Index | Under-represented | Index |
|---|---|---|---|
| Public administration | 3.01× | Social assistance | 0.36× |
| Utilities | 1.91× | Arts, entertainment and food | 0.50× |
| Transport and warehousing | 1.67× | Education | 0.60× |
| Mining and extraction | 1.60× | Health care | 0.70× |
| Manufacturing | 1.32× | Finance and insurance | 0.73× |

**Information sits at 0.94×** — just below parity — while utilities, transport and field
operations, which run on the same shift-based, safety-critical, technician-heavy work, draw
veterans at roughly twice the rate. The pool a network or field-operations employer wants is
already clustered next door, not somewhere it has to be created.

![industry representation](reports/industry_representation.png)

At occupation level the pattern is sharper still: police officers 4.24×, security 2.75×,
truck drivers 1.80×, managers 1.49×. Software developers sit at 1.02×.

### 4. Where the pool actually is

| State | Working-age veterans | Share of working-age population | Employment ratio |
|---|---|---|---|
| Texas | 835,465 | 4.5% | 76.0% |
| Florida | 642,474 | 4.9% | 71.0% |
| California | 602,656 | 2.5% | 74.6% |
| Virginia | 369,781 | **7.1%** | **78.9%** |
| Georgia | 353,719 | 5.3% | 74.0% |
| Pennsylvania | 279,933 | 3.6% | 74.7% |

Size and density point in different directions. Texas has the largest absolute pool; Virginia
has nearly twice Pennsylvania's density and the highest employment ratio of the large states.
Full table in `reports/state_veteran_workforce.csv`.

### 5. Service-connected disability is common and mostly not a barrier

**36.8%** of working-age veterans have a VA service-connected disability rating. Employment
holds up almost unchanged through a 60% rating — 78.4% at 0%, 80.1% at 10–20%, 81.4% at
30–40%, 77.7% at 50–60% — and then falls to **60.5%** at 70–100%.

![va disability](reports/va_disability.png)

So a rating by itself says little about availability for work; the drop is concentrated at the
top of the scale.

### 6. Talent pipeline: where veterans are actually movable

Density alone does not make a hiring pool. Joining the representation index above to **BLS JOLTS**
(national, seasonally adjusted, 12 months to October 2026) shows how much each sector's workforce
moves:

| Sector | Veteran index | Job openings rate | Hires rate | Quits rate | Openings per hire |
|---|---|---|---|---|---|
| Government | 3.00× | 3.19% | 1.38% | **0.77%** | 2.40 |
| Transport, warehousing, utilities | 1.78× | 4.28% | 4.10% | **2.21%** | 1.09 |
| Manufacturing | 1.32× | 3.78% | 2.38% | 1.43% | 1.64 |
| Information | 0.94× | 3.05% | 2.89% | 1.27% | 1.08 |
| Health care and social assistance | 0.70× | 5.62% | 2.85% | 1.92% | 2.07 |

![veteran density vs mobility](reports/veteran_density_vs_mobility.png)

**The two most veteran-dense sectors sit at opposite ends of mobility.** Government holds three
times its share of veterans and loses 0.77% of staff a month to quits — the lowest rate of any
sector here. Transport, warehousing and utilities holds 1.78× and loses 2.21% a month, nearly
three times as fast. A recruiter reading density alone would target government; the people who
are actually available are in transport and utilities.

**Information is a buyer's market and a layoff market.** At 1.08 job openings per hire it is among
the easiest sectors to hire into — against 2.59 in finance and 2.40 in government. But quits are
only **39% of all separations**, the lowest share of the thirteen sectors: most people leaving
Information are not choosing to.

![quits share](reports/quits_share.png)

**What this does not show.** JOLTS is industry-level and carries no veteran flag, so the veteran
index and the turnover rates come from different surveys and are joined by sector, not by person.
It says where veterans are concentrated and, separately, how much those sectors churn — not that
veterans themselves quit at those rates. A real sourcing plan would need employer-level applicant
data, which is not public.

## Honest limitations

- **ACS is a survey, not a register.** Veteran status is self-reported. Every figure carries
  sampling error; rates here carry replicate standard errors, the industry and occupation
  indices do not.
- **Cross-sectional, one year.** Nothing here identifies a causal effect of military service.
  The +3.6% adjusted wage figure is an association after observable controls; selection into
  service is not addressed.
- **The 18–24 veteran cell is thin** (about 208,000 people) and that is exactly the cell the
  age-standardised comparison leans on, which is why finding 1 reports the sensitivity rather
  than the headline.
- **Occupation and industry representation indices are unweighted by precision** and small
  cells are filtered out (industries under 200,000 employed, occupations under 20,000
  veterans) rather than modelled.
- **No PUMA-level geography.** State is the finest cut here; a real site-selection analysis
  would go to PUMA or commuting zone.
- `WKWN` and `WKHP` define full-time year-round; people with positive earnings but no recorded
  hours are excluded, which drops some self-employed workers.
- **The JOLTS join is by sector, not by person.** ACS sectors and JOLTS industries do not map
  one to one; utilities and transportation are a single JOLTS industry and are blended by
  employment weight on the ACS side. Agriculture has no JOLTS counterpart and is dropped.

## Running it

```bash
pip install duckdb pandas statsmodels matplotlib
bash scripts/get_data.sh      # ~600 MB download from www2.census.gov
python src/build_extract.py
python src/analyze.py
python src/analyze2.py
python src/validate.py
python src/plots.py
```

## Data sources

- [ACS 2023 1-Year PUMS person file](https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/), US Census Bureau (public domain)
- [ACS 2023 1-Year PUMS data dictionary](https://www2.census.gov/programs-surveys/acs/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2023.csv)
- [BLS JOLTS time series](https://download.bls.gov/pub/time.series/jt/), national seasonally adjusted, hires, quits, layoffs and job openings by industry
- [ACS 2023 1-Year summary table B21001](https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/1YRData/), used for validation only
