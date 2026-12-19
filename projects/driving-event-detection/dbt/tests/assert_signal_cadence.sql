-- The 25 Hz grid must have no gaps and no nulls.
select * from {{ ref('signal_quality') }}
where max_gap_s > 0.041 or null_samples > 0
