select
    order_id,
    cast(order_item_id as integer) as line_number,
    seller_id as account_id,
    cast(price as numeric(12,2)) as item_price
from {{ source('raw', 'order_items') }}
