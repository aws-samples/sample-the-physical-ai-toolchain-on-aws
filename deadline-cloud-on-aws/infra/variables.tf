variable "aws_region" {
  description = "AWS Region (must offer AWS Deadline Cloud)"
  type        = string
  default     = "us-west-2"
}

variable "environment" {
  description = "Environment name, used in resource names"
  type        = string
  default     = "dev"
}

variable "project_name" {
  description = "Project name, used in resource names"
  type        = string
  default     = "physical-ai"
}

variable "job_attachments_bucket" {
  description = "Existing S3 bucket for job attachments. Empty creates one named <project>-<environment>-deadline-<account-id>"
  type        = string
  default     = ""
}

variable "fleet_min_workers" {
  description = "Minimum GPU workers. 0 scales to zero when idle"
  type        = number
  default     = 0
}

variable "fleet_max_workers" {
  description = "Maximum GPU workers. Limited by the Deadline Cloud quotas in ../README.md#prerequisites"
  type        = number
  default     = 4
}

variable "fleet_accelerators" {
  description = "NVIDIA GPUs the fleet may use. Isaac Sim needs RT cores, so data-center GPUs without them (A100, H100) don't work"
  type        = list(string)
  default     = ["l4", "a10g", "l40s"]
}

variable "fleet_gpu_runtime" {
  description = "NVIDIA driver for the GPU workers. Isaac Sim 6.2 needs the 595 series or later, which latest provides (grid:r580 is too old)"
  type        = string
  default     = "latest"
}

variable "fleet_root_volume_gib" {
  description = "Root EBS volume per worker. Holds the isaaclab conda environment, the Python venvs, the model and the step outputs"
  type        = number
  default     = 300
}

variable "create_hf_token_secret" {
  description = "Create an empty Secrets Manager secret for a Hugging Face token that the queue role may read. Set its value with the hf_token_set_command output. Can't be combined with hf_token_secret_arn"
  type        = bool
  default     = false
}

variable "hf_token_secret_arn" {
  description = "Optional existing Secrets Manager secret ARN holding a Hugging Face token. The queue role may read it. Empty grants nothing. Can't be combined with create_hf_token_secret"
  type        = string
  default     = ""

  validation {
    condition     = var.hf_token_secret_arn == "" || can(regex("^arn:aws[a-z-]*:secretsmanager:", var.hf_token_secret_arn))
    error_message = "hf_token_secret_arn must be a Secrets Manager secret ARN, or empty."
  }
}

variable "monitor_name" {
  description = "Optional Deadline Cloud monitor subdomain (one monitor per Region). Needs identity_center_instance_arn"
  type        = string
  default     = ""
}

variable "identity_center_instance_arn" {
  description = "IAM Identity Center instance ARN, for the optional monitor"
  type        = string
  default     = ""
}
