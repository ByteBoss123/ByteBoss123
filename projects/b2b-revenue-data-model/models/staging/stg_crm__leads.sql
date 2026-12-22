select
    mql_id as lead_id,
    cast(first_contact_date as date) as first_contact_date,
    landing_page_id,
    -- 60 leads have a null origin; the source also uses the literal 'unknown'
    coalesce(origin, 'unknown') as channel
from {{ source('raw', 'leads') }}
