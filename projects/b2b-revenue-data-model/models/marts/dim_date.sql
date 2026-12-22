with digits as (
    {% for n in range(10) %}select {{ n }} as d{% if not loop.last %} union all {% endif %}{% endfor %}
), n as (
    select a.d + 10 * b.d + 100 * c.d as i from digits a cross join digits b cross join digits c
)
select
    cast({{ dbt.dateadd('day', 'i', "cast('2017-01-01' as date)") }} as date) as date_day,
    cast({{ dbt.date_trunc('month', dbt.dateadd('day', 'i', "cast('2017-01-01' as date)")) }} as date) as month_start
from n
where i < 730
