select
    mql_id as lead_id,
    seller_id as account_id,
    sdr_id,
    sr_id as sales_rep_id,
    cast(won_date as timestamp) as won_at,
    cast(cast(won_date as timestamp) as date) as won_date,
    coalesce(business_segment, 'unknown') as business_segment,
    coalesce(lead_type, 'unknown') as lead_type,
    coalesce(business_type, 'unknown') as business_type
from {{ source('raw', 'deals') }}
