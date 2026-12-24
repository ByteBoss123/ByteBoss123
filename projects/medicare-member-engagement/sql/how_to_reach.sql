-- Of Medicare Advantage members with an open flu-shot gap, what share could each channel reach? (weighted)
SELECT count(*) AS members_with_gap,
       round(100 * sum(weight * saw_provider) / sum(weight) FILTER (saw_provider IS NOT NULL), 1) AS pct_saw_provider,
       round(100 * sum(weight * takes_rx) / sum(weight) FILTER (takes_rx IS NOT NULL), 1) AS pct_take_prescriptions,
       round(100 * sum(weight * smartphone) / sum(weight) FILTER (smartphone IS NOT NULL), 1) AS pct_smartphone,
       round(100 * sum(weight * messages_provider_online) / sum(weight) FILTER (messages_provider_online IS NOT NULL), 1) AS pct_message_provider_online,
       round(100 * sum(weight * (1 - wellness_visit)) / sum(weight) FILTER (wellness_visit IS NOT NULL), 1) AS pct_no_wellness_visit
FROM members WHERE ma = 1 AND gap = 1
