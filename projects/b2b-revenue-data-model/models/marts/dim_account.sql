-- One row per signed account, with its health as of the observation date.
with sales as (
    select
        account_id,
        min(order_date) as first_order_date,
        max(order_date) as last_order_date,
        count(distinct order_id) as orders,
        sum(item_price) as gmv,
        sum(case when days_since_won <= 90 then item_price else 0 end) as gmv_90d
    from {{ ref('int_account_sales') }}
    group by 1
), base as (
    select
        d.account_id, d.lead_id, l.channel, d.sales_rep_id, d.sdr_id,
        d.business_segment, d.lead_type, d.business_type, d.won_date,
        s.first_order_date, s.last_order_date,
        coalesce(s.orders, 0) as orders,
        coalesce(s.gmv, 0) as gmv,
        coalesce(s.gmv_90d, 0) as gmv_90d,
        {{ dbt.datediff('d.won_date', 's.first_order_date', 'day') }} as days_to_first_order,
        {{ dbt.datediff('s.last_order_date', obs_date(), 'day') }} as days_since_last_order,
        {{ dbt.datediff('d.won_date', obs_date(), 'day') }} as days_observed
    from {{ ref('stg_crm__deals') }} d
    join {{ ref('stg_crm__leads') }} l on l.lead_id = d.lead_id
    left join sales s on s.account_id = d.account_id
)
select
    *,
    days_observed >= {{ var('activation_window_days') }} as is_activation_eligible,
    coalesce(days_to_first_order <= {{ var('activation_window_days') }}, false) as is_activated,
    case
        when days_observed < 0 then 'not_observable'
        when orders = 0 and days_observed < {{ var('activation_window_days') }} then 'onboarding'
        when orders = 0 then 'never_sold'
        when days_since_last_order <= 30 then 'active'
        when days_since_last_order <= 60 then 'at_risk'
        else 'dormant'
    end as health_status
from base
