-- Grain: account x calendar month with at least one sale.
select
    account_id,
    cast({{ dbt.date_trunc('month', 'order_date') }} as date) as revenue_month,
    count(distinct order_id) as orders,
    sum(item_price) as gmv
from {{ ref('int_account_sales') }}
group by 1, 2
