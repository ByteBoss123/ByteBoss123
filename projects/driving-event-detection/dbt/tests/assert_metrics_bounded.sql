select * from {{ ref('fct_detector_metrics') }}
where tp > gt_events or tp > detections
   or precision not between 0 and 1 or recall not between 0 and 1
