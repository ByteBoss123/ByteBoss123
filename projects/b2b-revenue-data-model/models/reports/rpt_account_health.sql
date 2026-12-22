select health_status, count(*) as accounts, sum(gmv) as gmv
from {{ ref('dim_account') }} group by 1
