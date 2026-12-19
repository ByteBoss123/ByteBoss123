-- Event-level matching, written in SQL. Same rule as src/ded/evaluate.py:
--   a detection takes the first (earliest) overlapping ground-truth event of its
--   target class; per event, the highest-scoring detection is the true positive
--   and any others are duplicates. Unmatched detections are attributed to the
--   first overlapping labeled event of another class, else "unlabeled".
{% set tol = var("match_tolerance_s") %}
with d as (select * from {{ ref('stg_detections') }}),
g as (select * from {{ ref('stg_ground_truth') }}),
target_hit as (
    select d.detection_id,
           arg_min(g.event_id, g.event_order) as hit_event_id
    from d join g
      on g.trip_id = d.trip_id and g.label = d.target
     and d.start_s <= g.end_s + {{ tol }} and g.start_s <= d.end_s + {{ tol }}
    group by d.detection_id
),
other_hit as (
    select d.detection_id,
           arg_min(g.label, g.event_order) as other_label
    from d join g
      on g.trip_id = d.trip_id and g.label <> d.target
     and d.start_s <= g.end_s + {{ tol }} and g.start_s <= d.end_s + {{ tol }}
    group by d.detection_id
),
ranked as (
    select d.*, th.hit_event_id, oh.other_label,
           case when th.hit_event_id is null then null
                else row_number() over (partition by d.detector, d.target, th.hit_event_id
                                        order by d.score desc, d.start_s) end as hit_rank
    from d
    left join target_hit th using (detection_id)
    left join other_hit oh using (detection_id)
)
select
    detection_id, trip_id, detector, target, threshold, start_s, end_s, emit_s, score,
    case when hit_rank = 1 then hit_event_id end                  as matched_event_id,
    case when hit_rank = 1 then 'true_positive'
         when hit_rank > 1 then 'duplicate'
         when other_label is not null then other_label
         else 'unlabeled' end                                      as outcome
from ranked
