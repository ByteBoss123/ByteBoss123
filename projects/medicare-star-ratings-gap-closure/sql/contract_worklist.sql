-- One row per contract at 3.5: its options for reaching 4.0, closest cut point first
SELECT s.contract, m.name, m.parent, s.measure, s."group", s.star AS current_star,
       round(p.points_needed, 1) AS points_needed, s.new_rating,
       row_number() OVER (PARTITION BY s.contract ORDER BY p.points_needed NULLS LAST, s.weight DESC) AS option_rank
FROM sim s
LEFT JOIN points p USING (contract, part, measure)
JOIN (SELECT DISTINCT contract, name, parent FROM measures WHERE year = 2027) m USING (contract)
WHERE s.published = 3.5 AND s.lifts
ORDER BY s.contract, option_rank
