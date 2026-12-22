-- The same GMV must come out of the account, monthly, rep, health and summary tables, to the cent.
with t as (
    select 'source' as src, sum(item_price) as v from {{ ref('int_account_sales') }}
    union all select 'dim_account', sum(gmv) from {{ ref('dim_account') }}
    union all select 'monthly', sum(gmv) from {{ ref('fct_account_revenue_monthly') }}
    union all select 'rep', sum(gmv) from {{ ref('rpt_rep_performance') }}
    union all select 'health', sum(gmv) from {{ ref('rpt_account_health') }}
    union all select 'summary', sum(gmv) from {{ ref('rpt_monthly_summary') }}
)
select * from t where v <> (select v from t where src = 'source')
