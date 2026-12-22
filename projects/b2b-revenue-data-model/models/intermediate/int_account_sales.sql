-- Order lines sold by accounts that came through the B2B funnel, up to the observation date.
-- Canceled and unavailable orders are not sales.
select
    i.order_id,
    i.line_number,
    i.account_id,
    d.won_date,
    o.order_date,
    {{ dbt.datediff('d.won_date', 'o.order_date', 'day') }} as days_since_won,
    i.item_price
from {{ ref('stg_app__order_items') }} i
join {{ ref('stg_crm__deals') }} d on d.account_id = i.account_id
join {{ ref('stg_app__orders') }} o on o.order_id = i.order_id
where o.order_status not in ('canceled', 'unavailable')
  and o.order_date <= {{ obs_date() }}
