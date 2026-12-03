output "ecr_repository_url" {
  description = "ECR repository the Real2Sim image is pushed to"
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
  description = "CodeBuild project that builds containers/real2sim"
  value       = aws_codebuild_project.real2sim.name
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
