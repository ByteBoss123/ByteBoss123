-- Facts must keep every source row.
select 'leads' as t where (select count(*) from {{ source('raw','leads') }}) <> (select count(*) from {{ ref('fct_leads') }})
union all
select 'deals' where (select count(*) from {{ source('raw','deals') }}) <> (select count(*) from {{ ref('fct_deals') }})
union all
select 'accounts' where (select count(*) from {{ source('raw','deals') }}) <> (select count(*) from {{ ref('dim_account') }})
