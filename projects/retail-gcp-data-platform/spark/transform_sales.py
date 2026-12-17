"""Dataproc Serverless PySpark job: landing Parquet -> cleaned, deduplicated
retail sales fact in BigQuery (partitioned by sale date, clustered by store/item).

Rows that fail validation are not dropped silently: they are written to a
quarantine table with the reason, so every input row is accounted for.

usage (Dataproc): transform_sales.py --input gs://BUCKET/landing/iowa \
    --fact PROJECT.retail_staging.fact_sales \
    --quarantine PROJECT.retail_ops.quarantine --run-id RUN --temp-bucket BUCKET
"""
import argparse

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

KEY = "invoice_and_item_number"
NUMERIC = ["pack", "bottle_volume_ml", "state_bottle_cost", "state_bottle_retail",
           "bottles_sold", "sale_dollars", "volume_sold_liters"]


def clean(df: DataFrame):
    """Return (valid, quarantined, stats). Pure function: unit-tested locally."""
    df = df.select(
        F.col(KEY).cast("string"),
        F.to_date("date").alias("sale_date"),
        F.col("store_number").cast("string"),
        F.trim(F.upper(F.col("store_name"))).alias("store_name"),
        F.trim(F.upper(F.col("city"))).alias("city"),
        F.col("county").cast("string"),
        F.col("category_name").cast("string"),
        F.col("vendor_number").cast("string"),
        F.col("item_number").cast("string"),
        F.col("item_description").cast("string"),
        *[F.col(c).cast("double").alias(c) for c in NUMERIC],
    )
    reason = (F.when(F.col(KEY).isNull(), "missing_key")
              .when(F.col("sale_date").isNull(), "missing_date")
              .when(F.col("store_number").isNull(), "missing_store")
              .when(F.col("item_number").isNull(), "missing_item")
              .when((F.col("bottles_sold") <= 0) | F.col("bottles_sold").isNull(), "non_positive_units")
              .when((F.col("sale_dollars") < 0) | F.col("sale_dollars").isNull(), "negative_or_null_sales"))
    df = df.withColumn("dq_reason", reason)
    bad = df.filter(F.col("dq_reason").isNotNull())
    good = df.filter(F.col("dq_reason").isNull()).drop("dq_reason")
    # duplicates: same invoice line delivered twice -> keep one, quarantine the rest
    w = Window.partitionBy(KEY).orderBy(F.col("sale_dollars").desc())
    good = good.withColumn("_rn", F.row_number().over(w))
    dups = good.filter("_rn > 1").drop("_rn").withColumn("dq_reason", F.lit("duplicate_key"))
    good = good.filter("_rn = 1").drop("_rn").withColumn(
        "unit_retail", F.round(F.col("sale_dollars") / F.col("bottles_sold"), 4))
    return good, bad.unionByName(dups)


def main():
    p = argparse.ArgumentParser()
    for a in ("--input", "--fact", "--quarantine", "--run-id", "--temp-bucket"):
        p.add_argument(a, required=True)
    a = p.parse_args()
    spark = SparkSession.builder.appName("retail-transform").getOrCreate()
    raw = spark.read.parquet(a.input)
    n_in = raw.count()
    good, bad = clean(raw)
    run = F.when(F.lit(True), F.lit(a.run_id))  # nullable column -> NULLABLE in BigQuery
    good = good.withColumn("run_id", run).cache()
    bad = bad.withColumn("run_id", run).cache()
    n_good, n_bad = good.count(), bad.count()
    assert n_good + n_bad == n_in, f"row accounting broken: {n_good}+{n_bad}!={n_in}"
    (good.write.format("bigquery").option("table", a.fact)
     .option("temporaryGcsBucket", a.temp_bucket)
     .option("partitionField", "sale_date").option("partitionType", "DAY")
     .option("clusteredFields", "store_number,item_number")
     .mode("overwrite").save())
    # quarantine is small: stream it with the Storage Write API (no load job)
    (bad.write.format("bigquery").option("table", a.quarantine)
     .option("writeMethod", "direct").mode("append").save())
    print(f"ROWS_IN={n_in} ROWS_LOADED={n_good} ROWS_QUARANTINED={n_bad}")


if __name__ == "__main__":
    main()
