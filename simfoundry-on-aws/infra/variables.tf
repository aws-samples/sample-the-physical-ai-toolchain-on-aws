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
    (/<project_name>/ecr/simfoundry and /<project_name>/datasets-bucket), as the other components do.
    false: create a standalone ECR repository and bucket here, for accounts without foundation.
  EOT
  type        = bool
  default     = true
}

variable "image_tag" {
  description = "Image tag the CodeBuild project pushes by default (SimFoundry commit + recipe revision)"
  type        = string
  default     = "9e34ebe-r3"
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

# =============================================================================
# DEADLINE CLOUD
# =============================================================================

variable "enable_deadline" {
  description = "Create the Deadline Cloud farm, queue, GPU fleet and queue environment (deadline.tf)"
  type        = bool
  default     = true
}

variable "fleet_max_workers" {
  description = <<-EOT
    Maximum GPU workers. Deadline Cloud checks three of its own quotas against
    max_workers x the per-worker maximums: OnDemand G instance GPUs (L-5D6BA491, 1 per worker),
    OnDemand vCPUs (L-3ED8FD3C, 32 per worker) and gp3 storage (L-711C7611, root volume per
    worker). New accounts have 0 GPUs, 50 vCPUs and 1 TiB: request increases first, or use 1.
  EOT
  type        = number
  default     = 4
}

variable "fleet_accelerators" {
  description = "GPUs the fleet may use. The image is built for compute capability 8.6 (A10G) and 8.9 (L4, L40S)."
  type        = list(string)
  default     = ["a10g", "l4", "l40s"]
}

variable "fleet_gpu_runtime" {
  description = "NVIDIA driver runtime. Isaac Sim 5.1 crashes at startup on the 595 drivers that `latest` gives."
  type        = string
  default     = "grid:r580"
}

variable "fleet_root_volume_gib" {
  description = "Worker root volume. The image is about 100 GB unpacked."
  type        = number
  default     = 500
}

variable "hf_secret_name" {
  description = <<-EOT
    Secrets Manager secret the queue role may read: a JSON object of environment variables such
    as {"HF_TOKEN": "hf_..."} for the gated SAM 3 and FLUX.1 Kontext weights. Terraform doesn't
    create it; jobs pass it with -p SecretId=<name>.
  EOT
  type        = string
  default     = "simfoundry/hf-token"
}

variable "bedrock_model_ids" {
  description = "Bedrock inference profiles (and their foundation models) the queue role may invoke"
  type        = list(string)
  default     = ["us.anthropic.claude-opus-5-5", "us.anthropic.claude-sonnet-5-5"]
}

variable "monitor_name" {
  description = <<-EOT
    Optional Deadline Cloud monitor (web/desktop app), https://<monitor_name>.<region>.deadlinecloud.amazonaws.com.
    Empty for none. A Region has at most one monitor, and it needs identity_center_instance_arn.
  EOT
  type        = string
  default     = ""
}

variable "identity_center_instance_arn" {
  description = "IAM Identity Center instance for the monitor (aws sso-admin list-instances)"
  type        = string
  default     = ""
}
