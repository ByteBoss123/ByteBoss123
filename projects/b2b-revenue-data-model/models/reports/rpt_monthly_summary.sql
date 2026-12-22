with months as (
    select distinct month_start from {{ ref('dim_date') }}
    where month_start between cast('2017-06-01' as date) and {{ obs_date() }}
), l as (select lead_month m, count(*) leads from {{ ref('fct_leads') }} group by 1),
d as (select won_month m, count(*) deals from {{ ref('fct_deals') }} group by 1),
r as (select revenue_month m, count(*) selling_accounts, sum(gmv) gmv from {{ ref('fct_account_revenue_monthly') }} group by 1)
select
    months.month_start,
    coalesce(l.leads, 0) as leads,
    coalesce(d.deals, 0) as deals_won,
    coalesce(r.selling_accounts, 0) as selling_accounts,
    coalesce(r.gmv, 0) as gmv
from months
left join l on l.m = months.month_start
left join d on d.m = months.month_start
left join r on r.m = months.month_start
