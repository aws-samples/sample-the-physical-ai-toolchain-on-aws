output "ecr_repository_url" {
  description = "ECR repository the SimFoundry image is pushed to"
  value       = local.ecr_repo_url
}

output "image_uri" {
  description = "Image URI of the default tag (use this as the Deadline Cloud DockerImage)"
  value       = "${local.ecr_repo_url}:${var.image_tag}"
}

output "bucket" {
  description = "Bucket for the CodeBuild source zip (and, in phase 2, job attachments and assets)"
  value       = local.bucket
}

output "codebuild_project" {
  description = "CodeBuild project that builds containers/simfoundry"
  value       = aws_codebuild_project.simfoundry.name
}

output "codebuild_source_location" {
  description = "Where scripts/build_image.sh uploads the repo zip (source_type = S3)"
  value       = "s3://${local.bucket}/${local.source_key}"
}

output "codebuild_source" {
  description = "What the CodeBuild project builds from"
  value       = var.source_type == "GITHUB" ? "${var.github_repo_url}@${var.github_branch}" : "s3://${local.bucket}/${local.source_key}"
}

output "codebuild_log_group" {
  description = "CloudWatch log group of the image builds"
  value       = aws_cloudwatch_log_group.codebuild.name
}

output "farm_id" {
  description = "Deadline Cloud farm (deadline config set defaults.farm_id)"
  value       = var.enable_deadline ? awscc_deadline_farm.simfoundry[0].farm_id : null
}

output "queue_id" {
  description = "Deadline Cloud queue (deadline config set defaults.queue_id)"
  value       = var.enable_deadline ? awscc_deadline_queue.simfoundry[0].queue_id : null
}

output "fleet_id" {
  description = "Deadline Cloud GPU fleet"
  value       = var.enable_deadline ? awscc_deadline_fleet.gpu[0].fleet_id : null
}

output "wheels_s3_uri" {
  description = "Where scripts/stage_wheels.sh uploads the staged wheels the image build needs"
  value       = "s3://${local.bucket}/${local.wheels_prefix}"
}

output "monitor_url" {
  description = "Deadline Cloud monitor URL (when monitor_name is set)"
  value       = local.monitor_count == 1 ? awscc_deadline_monitor.simfoundry[0].url : null
}
