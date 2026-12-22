-- One row per lead. Won is measured in a fixed window so old and new leads compare fairly.
select
    l.lead_id,
    l.first_contact_date,
    cast({{ dbt.date_trunc('month', 'l.first_contact_date') }} as date) as lead_month,
    l.channel,
    l.landing_page_id,
    d.account_id,
    d.won_date,
    {{ dbt.datediff('l.first_contact_date', 'd.won_date', 'day') }} as days_to_close,
    -- Deal tracking starts Dec 2017, so earlier leads can have missing wins.
    l.first_contact_date >= cast('2018-01-01' as date) as is_conversion_eligible,
    case when {{ dbt.datediff('l.first_contact_date', 'd.won_date', 'day') }} <= {{ var('close_window_days') }}
         then 1 else 0 end as is_won_in_window
from {{ ref('stg_crm__leads') }} l
left join {{ ref('stg_crm__deals') }} d on d.lead_id = l.lead_id
