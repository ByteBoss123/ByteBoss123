output "landing_bucket" { value = google_storage_bucket.landing.name }
output "pipeline_sa" { value = google_service_account.pipeline.email }
output "function" { value = google_cloudfunctions2_function.validate.name }
output "composer_airflow_uri" {
  value = var.create_composer ? google_composer_environment.airflow[0].config[0].airflow_uri : ""
}
