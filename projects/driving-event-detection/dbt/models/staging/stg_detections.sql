-- Detector output only; matching is recomputed downstream in SQL
-- (independently of the Python matcher) so the two can be cross-checked.
select
    detection_id::varchar as detection_id,
    trip_id::varchar      as trip_id,
    detector::varchar     as detector,
    target::varchar       as target,
    threshold::double     as threshold,
    start::double         as start_s,
    "end"::double         as end_s,
    emit_t::double        as emit_s,
    score::double         as score
from read_parquet('{{ var("outputs_dir") }}/detections.parquet')
