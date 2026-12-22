select * from {{ ref('int_account_sales') }} where days_since_won < 0
