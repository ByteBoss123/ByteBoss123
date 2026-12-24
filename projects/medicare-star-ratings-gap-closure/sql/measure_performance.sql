-- 2027 results by measure: how many contracts still have a gap to 4 stars, and how the average moved since 2026
SELECT measure, any_value(is_cahps) AS is_cahps,
       count(star) FILTER (year = 2027) AS contracts_rated,
       round(avg(star) FILTER (year = 2027), 2) AS avg_star_2027,
       round(avg(star) FILTER (year = 2027) - avg(star) FILTER (year = 2026), 2) AS change_vs_2026,
       round(100.0 * count(*) FILTER (year = 2027 AND star < 4) / nullif(count(star) FILTER (year = 2027), 0), 1) AS pct_below_4
FROM measures
WHERE part = 'C' OR measure NOT IN ('Complaints about the Drug Plan', 'Members Choosing to Leave the Plan')
GROUP BY measure
HAVING count(star) FILTER (year = 2027) > 0
ORDER BY pct_below_4 DESC
