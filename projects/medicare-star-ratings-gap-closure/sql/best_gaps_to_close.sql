-- For contracts at 3.5 overall: how often does one more star on a measure lift the contract to 4.0,
-- and how many score points is that contract from the measure's next cut point?
WITH open_gaps AS (
    SELECT s.*, p.points_needed
    FROM sim s LEFT JOIN points p USING (contract, part, measure)
    WHERE s.published = 3.5
)
SELECT measure, "group", max(weight) AS weight,
       count(*) AS open_gaps,
       count(*) FILTER (lifts) AS contracts_lifted_to_4,
       round(100.0 * count(*) FILTER (lifts) / count(*), 1) AS pct_lifted,
       round(median(points_needed) FILTER (lifts), 1) AS median_points_needed,
       count(*) FILTER (lifts AND points_needed <= 2 AND measure NOT LIKE 'Complaints%') AS lifted_within_2_points
FROM open_gaps
GROUP BY measure, "group"
ORDER BY contracts_lifted_to_4 DESC, weight DESC
