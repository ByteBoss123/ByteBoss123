// Tables owned by other steps: Spark loads fact_sales, Pub/Sub writes sales_events_raw.
declare({ schema: "retail_staging", name: "fact_sales" });
declare({ schema: "retail_ops", name: "sales_events_raw" });
