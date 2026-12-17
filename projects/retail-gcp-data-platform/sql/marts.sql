-- Business marts built from the cleaned fact (run by the DAG; ${P} = project).
CREATE OR REPLACE TABLE `${P}.retail_marts.daily_store_sales`
PARTITION BY sale_date CLUSTER BY store_number AS
SELECT sale_date, store_number, ANY_VALUE(store_name) AS store_name, ANY_VALUE(city) AS city,
       SUM(sale_dollars) AS sales_usd, SUM(bottles_sold) AS units, COUNT(*) AS lines
FROM `${P}.retail_staging.fact_sales`
GROUP BY sale_date, store_number;

-- Weekly item velocity per store: the input to replenishment / inventory planning.
CREATE OR REPLACE TABLE `${P}.retail_marts.item_weekly_velocity`
PARTITION BY week CLUSTER BY item_number, store_number AS
SELECT DATE_TRUNC(sale_date, WEEK(MONDAY)) AS week, store_number, item_number,
       ANY_VALUE(item_description) AS item_description,
       SUM(bottles_sold) AS units, SUM(sale_dollars) AS sales_usd
FROM `${P}.retail_staging.fact_sales`
GROUP BY week, store_number, item_number;
