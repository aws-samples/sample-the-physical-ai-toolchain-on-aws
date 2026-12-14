output "farm_id" {
  description = "Deadline Cloud farm (deadline config set defaults.farm_id)"
  value       = module.deadline.farm_id
}

output "queue_id" {
  description = "Deadline Cloud queue (deadline config set defaults.queue_id)"
  value       = module.deadline.queue_id
}

output "fleet_id" {
  description = "Deadline Cloud GPU fleet"
  value       = module.deadline.fleet_id
}

output "job_attachments_bucket" {
  description = "S3 bucket that holds job attachments and job outputs (under DeadlineCloud/)"
  value       = module.deadline.job_attachments_bucket
}

output "queue_role_arn" {
  description = "Queue role. Jobs use it to read job attachments and the optional Hugging Face token secret"
  value       = module.deadline.queue_role_arn
}

output "monitor_url" {
  description = "Deadline Cloud monitor URL (when monitor_name is set)"
  value       = module.deadline.monitor_url
}

output "hf_token_secret_arn" {
  description = "Hugging Face token secret the jobs read (pass it as -p HuggingFaceTokenSecret=...). Null when neither create_hf_token_secret nor hf_token_secret_arn is set"
  value       = var.create_hf_token_secret ? module.deadline.hf_token_secret_arn : (var.hf_token_secret_arn == "" ? null : var.hf_token_secret_arn)

  precondition {
    condition     = !(var.create_hf_token_secret && var.hf_token_secret_arn != "")
    error_message = "Set either create_hf_token_secret or hf_token_secret_arn, not both."
  }
}

output "hf_token_set_command" {
  description = "Command that stores $HF_TOKEN in the created secret (when create_hf_token_secret is true)"
  value       = module.deadline.hf_token_set_command
}
