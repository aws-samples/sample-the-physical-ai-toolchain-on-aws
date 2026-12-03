variable "aws_region" {
  description = "AWS region. Use an AWS Deadline Cloud region; us-west-2 and us-east-1 are tested."
  type        = string
  default     = "us-west-2"
}

variable "environment" {
  description = "Environment name (dev, staging, prod)"
  type        = string
  default     = "dev"
}

variable "project_name" {
  description = "Project name prefix for all resources"
  type        = string
  default     = "physical-ai"
}

variable "use_foundation" {
  description = <<-EOT
    true: read the ECR repository and datasets bucket from the foundation component through SSM
    (/<project_name>/ecr/real2sim and /<project_name>/datasets-bucket), as the other components do.
    false: create a standalone ECR repository and bucket here, for accounts without foundation.
  EOT
  type        = bool
  default     = true
}

variable "image_tag" {
  description = "Image tag the CodeBuild project pushes by default (SimFoundry commit + recipe revision)"
  type        = string
  default     = "9e34ebe-r1"
}

variable "build_timeout_minutes" {
  description = "CodeBuild timeout. A full build takes about 2 h 15 min on BUILD_GENERAL1_2XLARGE."
  type        = number
  default     = 360
}

variable "source_type" {
  description = <<-EOT
    Where CodeBuild gets this repo's source.
    S3: a zip uploaded by scripts/build_image.sh (works with uncommitted changes).
    GITHUB: CodeBuild clones github_repo_url at github_branch itself, so nothing runs locally.
    The repo is public, so no CodeConnections authorization is needed.
  EOT
  type        = string
  default     = "S3"
  validation {
    condition     = contains(["S3", "GITHUB"], var.source_type)
    error_message = "source_type must be S3 or GITHUB."
  }
}

variable "github_repo_url" {
  description = "HTTPS clone URL used when source_type = GITHUB"
  type        = string
  default     = "https://github.com/aws-samples/sample-the-physical-ai-toolchain-on-aws.git"
}

variable "github_branch" {
  description = "Branch, tag or commit SHA built when source_type = GITHUB (override per build with --source-version)"
  type        = string
  default     = "main"
}
