select
    order_id,
    order_status,
    cast(order_purchase_timestamp as timestamp) as ordered_at,
    cast(cast(order_purchase_timestamp as timestamp) as date) as order_date
from {{ source('raw', 'orders') }}
