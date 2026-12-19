-- Pooled leave-one-trip-out precision / recall / F1 per detector and failure mode.
with m as (select * from {{ ref('fct_detection_matches') }}),
gt as (select label, count(*) as gt_events from {{ ref('stg_ground_truth') }} group by label),
agg as (
    select detector, target,
           count(*) filter (where outcome = 'true_positive') as tp,
           count(*)                                         as detections,
           count(*) filter (where outcome = 'duplicate')     as fp_duplicate,
           count(*) filter (where outcome = 'unlabeled')     as fp_unlabeled,
           count(*) filter (where outcome not in ('true_positive','duplicate','unlabeled')) as fp_confusion,
           median(emit_s - g.end_s) filter (where outcome = 'true_positive') as median_emit_after_end_s
    from m
    left join {{ ref('stg_ground_truth') }} g on g.event_id = m.matched_event_id
    group by detector, target
)
select agg.*, gt.gt_events,
       tp::double / nullif(detections, 0)                    as precision,
       tp::double / nullif(gt.gt_events, 0)                  as recall,
       2.0 * tp / nullif(detections + gt.gt_events, 0)       as f1
from agg join gt on gt.label = agg.target
order by target, detector
