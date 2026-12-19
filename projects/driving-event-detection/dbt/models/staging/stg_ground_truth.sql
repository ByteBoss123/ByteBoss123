-- Triaged ground-truth events, one row per labeled maneuver.
select
    trip_id::varchar          as trip_id,
    event_id::varchar         as event_id,
    label::varchar            as label,
    raw_label::varchar        as raw_label,
    start::double             as start_s,
    "end"::double             as end_s,
    "end" - start             as duration_s,
    row_number() over (partition by trip_id order by start, event_id) as event_order
from read_parquet('{{ var("outputs_dir") }}/ground_truth.parquet')
