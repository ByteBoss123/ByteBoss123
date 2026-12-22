# B2B Revenue Data Model

A dbt warehouse that joins CRM leads, closed deals and post-sale transactions, so sales, finance and
product teams report on the same definitions from first contact to account health.

**Data:** real, anonymized B2B sales data from Olist, a Brazilian marketplace that recruits merchants:
8,000 marketing-qualified leads, 842 closed-won deals, 99,441 orders and 112,650 order lines (2017-2018).

## Status

| Part | Status |
|---|---|
| dbt build on PostgreSQL 16 | 14 models, 50 data tests, all passing |
| Independent pandas recompute (`scripts/validate.py`) | 240 of 240 reported values match |
| Tableau dashboard | `tableau/B2B_Funnel_to_Account_Health.twbx`, data packaged inside, for Tableau Desktop 2026.2. Built by `tableau/build_tableau.py` from the checked extracts |
| Metabase dashboard | Built and run on Metabase v0.66.3, created by `dashboard/build_metabase.py` |
| Snowflake | Run on 2026-12-22 (dbt 1.12.8): all 14 models and 50 tests passed, and 262 of 262 values in the report tables match the checked results (`snowflake/verify_snowflake.py`) |

![Metabase dashboard](dashboard/metabase_dashboard.png)

## Findings

Order data is complete through 2018-08-31, so account status is measured on that date.

1. **Half of signed accounts never sold.** Of 724 accounts observed for at least 60 days, 357 (49.3%) made no
   sale. Only 236 (32.6%, 95% CI 29.3-36.1%) sold within 60 days of signing. The larger leak is after the deal closes.
2. **Lead source is missing where it matters.** 14.3% of 2018 leads have no usable channel, but they are
   24.0% of wins and 32.4% of sales value (18.1% without the single largest account). Channel
   comparisons are unreliable until this is captured.
3. **Social leads win less than half as often as search leads.** 6.0% against 13.5% (organic) and 13.6% (paid);
   p < 0.001. Paid and organic search are level.
4. **Channel does not clearly predict activation.** Paid search accounts activate at 40.5% and organic at 31.5%,
   but that gap is within noise (p = 0.09).
5. **Activation varies by sales rep.** From 19% to 46% across the 11 reps with 30 or more accounts (p = 0.03).
   Reps were not randomly assigned accounts, so this is a question to investigate, not a ranking.
6. **Sales are concentrated.** One account is 16.9% of sales value and the top ten are 41.8%.

## Model

| Layer | Tables |
|---|---|
| staging | `stg_crm__leads`, `stg_crm__deals`, `stg_app__orders`, `stg_app__order_items` |
| intermediate | `int_account_sales` |
| marts | `dim_account`, `dim_date`, `fct_leads`, `fct_deals`, `fct_account_revenue_monthly` |
| reports | `rpt_channel_funnel`, `rpt_rep_performance`, `rpt_account_health`, `rpt_monthly_summary` |

## Metric definitions

| Metric | Definition |
|---|---|
| Won | Deal closed within 160 days of first contact. Every 2018 lead has at least that much tracking |
| Win rate | Won leads / all leads, 2018 leads only. Deal tracking starts in Dec 2017, so earlier leads can have missing wins |
| Activated | First sale within 60 days of the won date, among accounts observed for 60 days or more |
| GMV | Item value the account sold, in BRL, excluding canceled and unavailable orders. **Not the platform's own revenue** |
| Health | active: sold in last 30 days; at_risk: 31-60; dormant: over 60; never_sold; onboarding: under 60 days since won |

## Data issues handled

- 60 leads have a null origin and 1,099 say `unknown`; both are reported as `unknown`.
- One deal is dated 2 days before its lead's first contact. It is kept and flagged (`has_date_error`).
- September and October 2018 hold only 20 orders in total, so they are excluded.
- `declared_monthly_revenue` is zero for 797 of 842 deals, so it is not used.

## Run

```bash
pip install -r requirements.txt
python data/download.py
export DBT_PROFILES_DIR=$PWD/profiles
python scripts/load_raw.py            # needs a local Postgres database and user named gtm
dbt build
python scripts/validate.py
```

Dashboard: start Metabase, set `MB_EMAIL` and `MB_PASSWORD`, then run `python dashboard/build_metabase.py`.

Snowflake: set `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, `SNOWFLAKE_ROLE`, `SNOWFLAKE_WAREHOUSE` and
`SNOWFLAKE_PRIVATE_KEY_PATH`, then run `snowflake/run.ps1`. The role needs to create schemas in the
`ANALYTICS` database (change it with `SNOWFLAKE_DATABASE`).

## Limits

- Merchants on a marketplace, not software subscriptions: no contracts, renewals or invoices.
- CRM data comes from CSV exports, not a live Salesforce or HubSpot connection.

## Data license

Olist datasets are published on Kaggle under CC BY-NC-SA 4.0. Raw files are not included here; the small
extracts in `dashboard/extracts/` are derived from them and carry the same license.
