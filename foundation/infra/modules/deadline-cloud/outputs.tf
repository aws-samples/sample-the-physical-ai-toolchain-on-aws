output "farm_id" {
  description = "Deadline Cloud farm ID"
  value       = awscc_deadline_farm.this.farm_id
}

output "queue_id" {
  description = "Deadline Cloud queue ID"
  value       = awscc_deadline_queue.this.queue_id
}

output "fleet_id" {
  description = "Deadline Cloud GPU fleet ID"
  value       = awscc_deadline_fleet.gpu.fleet_id
}

output "job_attachments_bucket" {
  description = "S3 bucket that holds job attachments and job outputs (under DeadlineCloud/)"
  value       = local.bucket
}

output "queue_role_arn" {
  description = "Queue role ARN. Jobs run with it"
  value       = aws_iam_role.queue.arn
}

output "queue_role_name" {
  description = "Queue role name, for attaching more policies"
  value       = aws_iam_role.queue.name
}

output "monitor_url" {
  description = "Deadline Cloud monitor URL (when monitor_name is set)"
  value       = local.monitor_count == 1 ? awscc_deadline_monitor.this[0].url : null
}

output "hf_token_secret_arn" {
  description = "Hugging Face token secret ARN (when create_hf_token_secret is true)"
  value       = local.hf_token_secret_arn
}

output "hf_token_set_command" {
  description = "Command that stores a Hugging Face token from $HF_TOKEN in the secret (when create_hf_token_secret is true)"
  value       = var.create_hf_token_secret ? "printf '%s' \"$HF_TOKEN\" | aws secretsmanager put-secret-value --secret-id ${local.hf_token_secret_arn} --secret-string file:///dev/stdin --region ${local.region}" : null
}
