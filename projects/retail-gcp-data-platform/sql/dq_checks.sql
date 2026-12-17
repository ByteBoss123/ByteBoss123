-- Post-load data-quality and SLO checks. Each row is one check; the DAG fails
-- if any check has passed = FALSE, and logs FRESHNESS_SLO_BREACH for alerting.
WITH f AS (SELECT * FROM `${P}.retail_staging.fact_sales`),
q AS (SELECT * FROM `${P}.retail_ops.quarantine` WHERE run_id = '${RUN}')
SELECT 'unique_invoice_line' AS check_name,
       COUNT(*) = COUNT(DISTINCT invoice_and_item_number) AS passed,
       CAST(COUNT(*) - COUNT(DISTINCT invoice_and_item_number) AS STRING) AS detail FROM f
UNION ALL
SELECT 'no_null_keys', COUNTIF(store_number IS NULL OR item_number IS NULL OR sale_date IS NULL) = 0,
       CAST(COUNTIF(store_number IS NULL OR item_number IS NULL OR sale_date IS NULL) AS STRING) FROM f
UNION ALL
SELECT 'quarantine_rate_under_1pct',
       SAFE_DIVIDE((SELECT COUNT(*) FROM q), (SELECT COUNT(*) FROM q) + (SELECT COUNT(*) FROM f)) < 0.01,
       CAST(ROUND(100 * SAFE_DIVIDE((SELECT COUNT(*) FROM q), (SELECT COUNT(*) FROM q) + (SELECT COUNT(*) FROM f)), 4) AS STRING)
UNION ALL
SELECT 'marts_reconcile_to_fact',
       ABS((SELECT SUM(sales_usd) FROM `${P}.retail_marts.daily_store_sales`) - (SELECT SUM(sale_dollars) FROM f)) < 1,
       CAST(ROUND((SELECT SUM(sales_usd) FROM `${P}.retail_marts.daily_store_sales`) - (SELECT SUM(sale_dollars) FROM f), 2) AS STRING)
