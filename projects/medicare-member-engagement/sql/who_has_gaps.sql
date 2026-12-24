-- Weighted flu-shot gap by member group, Medicare Advantage members 65 and over
WITH m AS (SELECT * FROM members WHERE ma = 1),
g AS (
    SELECT 'Annual wellness visit' AS trait, CASE wellness_visit WHEN 1 THEN 'yes' WHEN 0 THEN 'no' END AS value, gap, weight FROM m
    UNION ALL SELECT 'Saw a provider in 12 months', CASE saw_provider WHEN 1 THEN 'yes' WHEN 0 THEN 'no' END, gap, weight FROM m
    UNION ALL SELECT 'Avoids going to the doctor', CASE avoids_doctor WHEN 1 THEN 'yes' WHEN 0 THEN 'no' END, gap, weight FROM m
    UNION ALL SELECT 'Has a smartphone', CASE smartphone WHEN 1 THEN 'yes' WHEN 0 THEN 'no' END, gap, weight FROM m
    UNION ALL SELECT 'Messages provider online', CASE messages_provider_online WHEN 1 THEN 'yes' WHEN 0 THEN 'no' END, gap, weight FROM m
    UNION ALL SELECT 'On Medicaid', CASE dual WHEN 1 THEN 'yes' ELSE 'no' END, gap, weight FROM m
)
SELECT trait, value, count(*) AS members, round(100 * sum(gap * weight) / sum(weight), 1) AS pct_open_gap
FROM g WHERE value IS NOT NULL
GROUP BY trait, value
ORDER BY trait, value
