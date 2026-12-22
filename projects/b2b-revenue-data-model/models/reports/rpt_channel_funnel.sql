-- Lead -> won -> activated -> GMV by acquisition channel (2018 leads).
with leads as (
    select channel, count(*) as leads, sum(is_won_in_window) as won
    from {{ ref('fct_leads') }} where is_conversion_eligible group by 1
), accts as (
    select
        a.channel,
        sum(case when a.is_activation_eligible then 1 else 0 end) as eligible_accounts,
        sum(case when a.is_activation_eligible and a.is_activated then 1 else 0 end) as activated_accounts,
        sum(a.gmv) as gmv
    from {{ ref('dim_account') }} a
    join {{ ref('fct_leads') }} l on l.lead_id = a.lead_id
    where l.is_conversion_eligible and l.is_won_in_window = 1
    group by 1
)
select
    l.channel, l.leads, l.won,
    {{ safe_ratio('l.won', 'l.leads') }} as win_rate,
    coalesce(a.eligible_accounts, 0) as eligible_accounts,
    coalesce(a.activated_accounts, 0) as activated_accounts,
    {{ safe_ratio('a.activated_accounts', 'a.eligible_accounts') }} as activation_rate,
    coalesce(a.gmv, 0) as gmv,
    {{ safe_ratio('coalesce(a.gmv, 0)', 'l.leads') }} as gmv_per_lead
from leads l left join accts a on a.channel = l.channel
