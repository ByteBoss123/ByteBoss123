# ---------- Pub/Sub -> BigQuery stream with a dead-letter topic ----------
data "google_project" "this" {}

locals {
  pubsub_agent = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-pubsub.iam.gserviceaccount.com"
}

resource "google_pubsub_topic" "sales" {
  name       = "retail-sales-events"
  depends_on = [google_project_service.apis]
}

resource "google_pubsub_topic" "dead_letter" {
  name       = "retail-sales-dead-letter"
  depends_on = [google_project_service.apis]
}

resource "google_pubsub_subscription" "dead_letter" {
  name                       = "retail-sales-dead-letter-sub"
  topic                      = google_pubsub_topic.dead_letter.id
  message_retention_duration = "604800s"
}

resource "google_bigquery_table" "sales_events_raw" {
  dataset_id          = google_bigquery_dataset.ds["retail_ops"].dataset_id
  table_id            = "sales_events_raw"
  deletion_protection = false
  schema = jsonencode([
    { name = "invoice_and_item_number", type = "STRING" }, { name = "sale_date", type = "DATE" },
    { name = "store_number", type = "STRING" }, { name = "item_number", type = "STRING" },
    { name = "bottles_sold", type = "FLOAT64" }, { name = "sale_dollars", type = "FLOAT64" },
    { name = "subscription_name", type = "STRING" }, { name = "message_id", type = "STRING" },
  { name = "publish_time", type = "TIMESTAMP" }, { name = "attributes", type = "STRING" }])
}

resource "google_bigquery_table" "dag_runs" {
  dataset_id          = google_bigquery_dataset.ds["retail_ops"].dataset_id
  table_id            = "dag_runs"
  deletion_protection = false
  schema = jsonencode([
    { name = "run_id", type = "STRING" }, { name = "task_id", type = "STRING" }, { name = "state", type = "STRING" },
  { name = "seconds", type = "FLOAT64" }, { name = "recorded_at", type = "TIMESTAMP" }])
}

resource "google_bigquery_dataset_iam_member" "pubsub_writer" {
  dataset_id = google_bigquery_dataset.ds["retail_ops"].dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = local.pubsub_agent
}

resource "google_pubsub_topic_iam_member" "dead_letter_publisher" {
  topic  = google_pubsub_topic.dead_letter.id
  role   = "roles/pubsub.publisher"
  member = local.pubsub_agent
}

# IAM grants take a moment to apply; creating the subscription too early fails.
resource "time_sleep" "iam" {
  create_duration = "60s"
  depends_on      = [google_bigquery_dataset_iam_member.pubsub_writer]
}

resource "google_pubsub_subscription" "to_bigquery" {
  name  = "retail-sales-to-bigquery"
  topic = google_pubsub_topic.sales.id
  bigquery_config {
    table            = "${var.project_id}.retail_ops.${google_bigquery_table.sales_events_raw.table_id}"
    use_table_schema = true
    write_metadata   = true
  }
  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.dead_letter.id
    max_delivery_attempts = 5
  }
  retry_policy { minimum_backoff = "10s" }
  depends_on = [time_sleep.iam]
}

resource "google_pubsub_subscription_iam_member" "agent_acks" {
  subscription = google_pubsub_subscription.to_bigquery.name
  role         = "roles/pubsub.subscriber"
  member       = local.pubsub_agent
}
