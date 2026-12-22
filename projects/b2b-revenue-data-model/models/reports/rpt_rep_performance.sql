select
    sales_rep_id,
    count(*) as deals_won,
    sum(case when is_activation_eligible then 1 else 0 end) as eligible_accounts,
    sum(case when is_activation_eligible and is_activated then 1 else 0 end) as activated_accounts,
    {{ safe_ratio('sum(case when is_activation_eligible and is_activated then 1 else 0 end)',
                  'sum(case when is_activation_eligible then 1 else 0 end)') }} as activation_rate,
    sum(gmv) as gmv
from {{ ref('dim_account') }}
group by 1
