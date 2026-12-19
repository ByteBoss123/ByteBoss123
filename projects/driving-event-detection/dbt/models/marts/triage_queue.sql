-- Every false positive, highest score first: the list a triage reviewer works through.
select m.detector, m.target, m.trip_id, m.start_s, m.end_s, m.score, m.outcome,
       (select min(least(abs(m.start_s - g.end_s), abs(g.start_s - m.end_s)))
          from {{ ref('stg_ground_truth') }} g
         where g.trip_id = m.trip_id and g.label = m.target) as s_to_nearest_same_class_label
from {{ ref('fct_detection_matches') }} m
where m.outcome <> 'true_positive'
order by m.score desc
