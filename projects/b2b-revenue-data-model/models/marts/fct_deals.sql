-- One row per closed-won deal.
select
    d.lead_id,
    d.account_id,
    d.sales_rep_id,
    d.sdr_id,
    l.channel,
    d.business_segment,
    d.won_date,
    cast({{ dbt.date_trunc('month', 'd.won_date') }} as date) as won_month,
    {{ dbt.datediff('l.first_contact_date', 'd.won_date', 'day') }} as days_to_close,
    -- One deal is dated 2 days before its lead's first contact. Kept and flagged.
    d.won_date < l.first_contact_date as has_date_error
from {{ ref('stg_crm__deals') }} d
join {{ ref('stg_crm__leads') }} l on l.lead_id = d.lead_id
