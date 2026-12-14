output "ecr_repository_url" {
  description = "ECR repo for the annotation container"
  value       = aws_ecr_repository.annotation.repository_url
}

output "runs_table_name" {
  description = "DynamoDB table tracking run/episode state"
  value       = aws_dynamodb_table.runs.name
}

output "codebuild_project" {
  description = "CodeBuild project that builds the container"
  value       = aws_codebuild_project.build.name
}

output "datasets_bucket" {
  description = "Foundation datasets bucket (discovered via SSM)"
  value       = data.aws_ssm_parameter.datasets_bucket.value
}
