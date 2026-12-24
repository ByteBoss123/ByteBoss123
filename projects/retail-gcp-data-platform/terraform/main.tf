terraform {
  required_version = ">= 1.5"
  required_providers {
    google  = { source = "hashicorp/google", version = "~> 6.0" }
    archive = { source = "hashicorp/archive", version = "~> 2.4" }
    time    = { source = "hashicorp/time", version = "~> 0.12" }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  apis = ["bigquery.googleapis.com", "storage.googleapis.com", "cloudfunctions.googleapis.com",
    "run.googleapis.com", "cloudbuild.googleapis.com", "eventarc.googleapis.com", "pubsub.googleapis.com",
    "dataproc.googleapis.com", "composer.googleapis.com", "artifactregistry.googleapis.com",
    "logging.googleapis.com", "monitoring.googleapis.com", "iam.googleapis.com",
  "cloudresourcemanager.googleapis.com", "serviceusage.googleapis.com", "dataform.googleapis.com"]
  sa_roles = ["roles/bigquery.dataEditor", "roles/bigquery.jobUser", "roles/dataproc.worker",
    "roles/composer.worker", "roles/eventarc.eventReceiver", "roles/run.invoker",
    "roles/logging.logWriter", "roles/iam.serviceAccountUser", "roles/dataproc.editor",
  "roles/cloudbuild.builds.builder", "roles/artifactregistry.writer", "roles/storage.objectViewer", "roles/dataform.editor"]
}

resource "google_project_service" "apis" {
  for_each           = toset(local.apis)
  service            = each.value
  disable_on_destroy = false
}

# ---------- storage: landing zone (US multi-region = survives a regional outage) ----------
resource "google_storage_bucket" "landing" {
  name                        = "${var.project_id}-retail-landing"
  location                    = "US"
  uniform_bucket_level_access = true
  force_destroy               = true
  versioning { enabled = true } # recover overwritten / deleted raw files
  lifecycle_rule {
    condition { age = 30 }
    action { type = "Delete" }
  }
  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket_object" "spark_job" {
  name   = "code/transform_sales.py"
  bucket = google_storage_bucket.landing.name
  source = "${path.module}/../spark/transform_sales.py"
}

# ---------- identity: one least-privilege runtime service account ----------
resource "google_service_account" "pipeline" {
  account_id   = "retail-pipeline"
  display_name = "Retail data pipeline runtime"
}

resource "google_project_iam_member" "pipeline" {
  for_each = toset(local.sa_roles)
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.pipeline.email}"
}

resource "google_storage_bucket_iam_member" "pipeline_bucket" {
  bucket = google_storage_bucket.landing.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.pipeline.email}"
}

# GCS must be able to publish events for the Eventarc trigger
data "google_storage_project_service_account" "gcs" {}
resource "google_project_iam_member" "gcs_pubsub" {
  project = var.project_id
  role    = "roles/pubsub.publisher"
  member  = "serviceAccount:${data.google_storage_project_service_account.gcs.email_address}"
}

# ---------- BigQuery ----------
resource "google_bigquery_dataset" "ds" {
  for_each                   = toset(["retail_staging", "retail_marts", "retail_ops", "retail_dr", "retail_assertions"])
  dataset_id                 = each.value
  location                   = "US"
  delete_contents_on_destroy = true
  depends_on                 = [google_project_service.apis]
}

resource "google_bigquery_table" "load_audit" {
  dataset_id          = google_bigquery_dataset.ds["retail_ops"].dataset_id
  table_id            = "load_audit"
  deletion_protection = false
  schema = jsonencode([
    { name = "file", type = "STRING" }, { name = "rows", type = "INT64" }, { name = "ok", type = "BOOL" },
  { name = "missing_columns", type = "STRING" }, { name = "checked_at", type = "TIMESTAMP" }])
}

resource "google_bigquery_table" "freshness" {
  dataset_id          = google_bigquery_dataset.ds["retail_ops"].dataset_id
  table_id            = "freshness"
  deletion_protection = false
  schema = jsonencode([
    { name = "run_id", type = "STRING" }, { name = "hours_since_last_valid_file", type = "INT64" },
  { name = "slo_hours", type = "INT64" }, { name = "measured_at", type = "TIMESTAMP" }])
}

# ---------- Cloud Function (2nd gen): validate files as they land ----------
data "archive_file" "fn" {
  type        = "zip"
  source_dir  = "${path.module}/../functions/validate_landing"
  output_path = "${path.module}/.build/validate_landing.zip"
}

resource "google_storage_bucket_object" "fn_src" {
  name   = "code/validate_landing_${data.archive_file.fn.output_md5}.zip"
  bucket = google_storage_bucket.landing.name
  source = data.archive_file.fn.output_path
}

resource "google_cloudfunctions2_function" "validate" {
  name     = "validate-landing"
  location = var.region
  build_config {
    runtime         = "python312"
    entry_point     = "validate"
    service_account = google_service_account.pipeline.id # build runs as the pipeline SA, not the default compute SA
    source {
      storage_source {
        bucket = google_storage_bucket.landing.name
        object = google_storage_bucket_object.fn_src.name
      }
    }
  }
  service_config {
    available_memory      = "512M"
    timeout_seconds       = 120
    max_instance_count    = 10
    service_account_email = google_service_account.pipeline.email
    environment_variables = {
      AUDIT_TABLE = "${var.project_id}.retail_ops.load_audit"
    }
  }
  event_trigger {
    trigger_region        = "us"
    event_type            = "google.cloud.storage.object.v1.finalized"
    retry_policy          = "RETRY_POLICY_RETRY"
    service_account_email = google_service_account.pipeline.email
    event_filters {
      attribute = "bucket"
      value     = google_storage_bucket.landing.name
    }
  }
  depends_on = [google_project_iam_member.gcs_pubsub, google_project_iam_member.pipeline]
}

# ---------- Cloud Composer (managed Airflow) ----------
resource "google_composer_environment" "airflow" {
  count  = var.create_composer ? 1 : 0
  name   = "retail-composer"
  region = var.region
  config {
    software_config {
      image_version = "composer-3-airflow-2"
      env_variables = {
        PIPELINE_PROJECT = var.project_id
        PIPELINE_REGION  = var.region
        LANDING_BUCKET   = google_storage_bucket.landing.name
        PIPELINE_SA      = google_service_account.pipeline.email
        START_YEAR       = tostring(var.start_year)
      }
    }
    environment_size = "ENVIRONMENT_SIZE_SMALL"
    node_config { service_account = google_service_account.pipeline.email }
  }
  depends_on = [google_project_iam_member.pipeline]
}

locals {
  dag_bucket = var.create_composer ? trimsuffix(trimprefix(google_composer_environment.airflow[0].config[0].dag_gcs_prefix, "gs://"), "/dags") : ""
}

resource "google_storage_bucket_object" "dag" {
  count  = var.create_composer ? 1 : 0
  bucket = local.dag_bucket
  name   = "dags/retail_sales_dag.py"
  source = "${path.module}/../dags/retail_sales_dag.py"
}

resource "google_storage_bucket_object" "dag_sql" {
  for_each = var.create_composer ? toset(["dq_checks.sql"]) : toset([])
  bucket   = local.dag_bucket
  name     = "dags/sql/${each.value}"
  source   = "${path.module}/../sql/${each.value}"
}

# ---------- Monitoring: freshness SLO alert ----------
resource "google_logging_metric" "freshness_breach" {
  name   = "retail_freshness_slo_breach"
  filter = "textPayload:\"FRESHNESS_SLO_BREACH\""
  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
  }
}

resource "google_monitoring_alert_policy" "freshness" {
  display_name = "Retail pipeline freshness SLO breach"
  combiner     = "OR"
  conditions {
    display_name = "FRESHNESS_SLO_BREACH logged"
    condition_threshold {
      filter          = "metric.type=\"logging.googleapis.com/user/${google_logging_metric.freshness_breach.name}\" AND resource.type=one_of(\"global\",\"cloud_composer_environment\")"
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "0s"
      aggregations {
        alignment_period   = "300s"
        per_series_aligner = "ALIGN_SUM"
      }
    }
  }
}
