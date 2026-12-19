-- Per-trip sensor stream health: coverage, cadence, gaps, value ranges.
with s as (
    select *, t_s - lag(t_s) over (partition by trip_id order by t_s) as dt
    from {{ ref('stg_signals') }}
)
select
    trip_id,
    count(*)                                   as n_samples,
    min(t_s)                                   as first_t_s,
    max(t_s)                                   as last_t_s,
    round(count(*) / (max(t_s) - min(t_s)), 3) as effective_hz,
    max(dt)                                    as max_gap_s,
    sum(case when ax is null or ay is null or gz is null then 1 else 0 end) as null_samples,
    round(max(ah_f), 3)                        as max_ah_f,
    round(max(abs(gz_f)), 3)                   as max_abs_yaw_f
from s
group by trip_id
