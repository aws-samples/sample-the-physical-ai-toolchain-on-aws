variable "name_prefix" {
  description = "Prefix for resource names, for example <project>-<environment>"
  type        = string

  validation {
    condition     = can(regex("^[a-z0-9-]{1,40}$", var.name_prefix))
    error_message = "name_prefix must be 1-40 lowercase letters, digits or hyphens (it is part of the bucket name)."
  }
}

variable "farm_description" {
  description = "Farm description"
  type        = string
  default     = "Physical AI jobs on AWS Deadline Cloud"
}

variable "job_attachments_bucket" {
  description = "Existing S3 bucket for job attachments. Empty creates one named <name_prefix>-deadline-<account-id>"
  type        = string
  default     = ""
}

variable "queue_environment_templates" {
  description = "Queue environments as name => OpenJD environment template (YAML text, at most 15,000 characters). Priority follows the sorted keys, starting at 1"
  type        = map(string)
  default     = {}

  validation {
    condition     = alltrue([for t in values(var.queue_environment_templates) : length(t) <= 15000])
    error_message = "CreateQueueEnvironment rejects templates over 15,000 characters."
  }
}

variable "queue_role_bucket_names" {
  description = "More S3 buckets the queue role may read and write, for example the foundation checkpoints bucket"
  type        = list(string)
  default     = []
}

variable "queue_role_read_only_bucket_names" {
  description = "More S3 buckets the queue role may only read, for example the foundation datasets bucket"
  type        = list(string)
  default     = []
}

variable "queue_role_secret_arns" {
  description = "Secrets Manager secret ARNs the queue role may read, for example a Hugging Face token"
  type        = list(string)
  default     = []

  validation {
    condition     = alltrue([for a in var.queue_role_secret_arns : can(regex("^arn:aws[a-z-]*:secretsmanager:", a))])
    error_message = "queue_role_secret_arns must hold Secrets Manager secret ARNs."
  }
}

variable "create_hf_token_secret" {
  description = "Create an empty Secrets Manager secret <name_prefix>/hf-token for a Hugging Face token and let the queue role read it. Set its value out of band with the hf_token_set_command output"
  type        = bool
  default     = false
}

variable "fleet_min_workers" {
  description = "Minimum GPU workers. 0 scales to zero when idle"
  type        = number
  default     = 0
}

variable "fleet_max_workers" {
  description = "Maximum GPU workers. Limited by the Deadline Cloud OnDemand GPU, vCPU and gp3 storage quotas, summed over every fleet's maximum"
  type        = number
  default     = 4
}

variable "fleet_accelerators" {
  description = "NVIDIA GPUs the fleet may use (for example l4, a10g, l40s, l40, t4)"
  type        = list(string)
  default     = ["l4", "a10g", "l40s"]
}

variable "fleet_gpu_count" {
  description = "GPUs per worker"
  type        = object({ min = number, max = number })
  default     = { min = 1, max = 1 }
}

variable "fleet_gpu_runtime" {
  description = "NVIDIA driver for the GPU workers: latest or a pinned branch such as grid:r580"
  type        = string
  default     = "latest"
}

variable "fleet_vcpu_min" {
  description = "Minimum vCPUs per GPU worker"
  type        = number
  default     = 8
}

variable "fleet_vcpu_max" {
  description = "Maximum vCPUs per GPU worker"
  type        = number
  default     = 32
}

variable "fleet_memory_min_mib" {
  description = "Minimum memory per GPU worker"
  type        = number
  default     = 65536
}

variable "fleet_memory_max_mib" {
  description = "Maximum memory per GPU worker"
  type        = number
  default     = 131072
}

variable "fleet_root_volume_gib" {
  description = "Root EBS volume per worker"
  type        = number
  default     = 300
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
