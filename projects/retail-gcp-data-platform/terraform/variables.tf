variable "project_id" {
  type = string
}
variable "region" {
  type    = string
  default = "us-central1"
}
variable "create_composer" {
  type        = bool
  default     = false
  description = "Composer costs ~$0.5-1/hour; set false to tear it down while keeping the rest."
}
variable "start_year" {
  type    = number
  default = 2020
}
