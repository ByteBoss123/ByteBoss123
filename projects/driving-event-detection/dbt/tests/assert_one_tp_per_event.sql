-- A labeled event can be the true positive of at most one detection per detector.
select detector, matched_event_id, count(*) as n
from {{ ref('fct_detection_matches') }}
where matched_event_id is not null
group by detector, matched_event_id
having count(*) > 1
