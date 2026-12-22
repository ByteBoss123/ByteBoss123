select account_id, revenue_month from {{ ref('fct_account_revenue_monthly') }} group by 1, 2 having count(*) > 1
