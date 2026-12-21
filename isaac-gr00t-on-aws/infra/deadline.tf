# =============================================================================
# AWS DEADLINE CLOUD: GR00T Fine-Tuning (optional alternative to AWS Batch)
# =============================================================================
#
# compute_backend = "deadline" deploys a Deadline Cloud farm, queue, conda queue environment and GPU fleet from the
# shared module (foundation/infra/modules/deadline-cloud) for the job bundle in ../deadline/gr00t_finetune_n17. It runs
# the same training as the AWS Batch job definition in batch.tf.

variable "compute_backend" {
  description = "Compute backend for GR00T N1.7 fine-tuning: batch (the AWS Batch resources in batch.tf, enabled with enable_batch) or deadline (AWS Deadline Cloud)"
  type        = string
  default     = "batch"

  validation {
    condition     = contains(["batch", "deadline"], var.compute_backend)
    error_message = "compute_backend must be batch or deadline."
  }
}

variable "deadline_fleet_max_workers" {
  description = "Maximum Deadline Cloud GPU workers (one fine-tune per worker)"
  type        = number
  default     = 1
}

variable "deadline_fleet_accelerators" {
  description = "GPUs the Deadline Cloud fleet may use. GR00T N1.7 at TUNE_VISUAL=0 needs a 48 GB-class GPU, so the default is L40S only (same as the Batch g6e.4xlarge default)"
  type        = list(string)
  default     = ["l40s"]
}

variable "deadline_datasets_bucket_name" {
  description = "Dataset bucket the Deadline Cloud queue role may read. Empty reads /<project_name>/datasets-bucket from foundation"
  type        = string
  default     = ""
}

variable "deadline_checkpoints_bucket_name" {
  description = "Checkpoint bucket the Deadline Cloud queue role may write. Empty reads /<project_name>/checkpoints-bucket from foundation"
  type        = string
  default     = ""
}

variable "deadline_hf_token_secret_name" {
  description = "Existing Hugging Face token secret the Deadline Cloud queue role may read. Empty uses <project_name>/hf-token. Can't be combined with deadline_create_hf_token_secret"
  type        = string
  default     = ""
}

variable "deadline_create_hf_token_secret" {
  description = "Create an empty Hugging Face token secret for the Deadline Cloud queue instead of reading an existing one. Set its value with the deadline_hf_token_set_command output; never put the token in tfvars"
  type        = bool
  default     = false
}

locals {
  use_deadline = var.compute_backend == "deadline"

  deadline_hf_token_secret_name = var.deadline_hf_token_secret_name != "" ? var.deadline_hf_token_secret_name : "${var.project_name}/hf-token"

  deadline_datasets_bucket = !local.use_deadline ? null : (
    var.deadline_datasets_bucket_name != "" ? var.deadline_datasets_bucket_name : data.aws_ssm_parameter.deadline_datasets_bucket[0].value
  )
  deadline_checkpoints_bucket = !local.use_deadline ? null : (
    var.deadline_checkpoints_bucket_name != "" ? var.deadline_checkpoints_bucket_name : data.aws_ssm_parameter.deadline_checkpoints_bucket[0].value
  )
}

data "aws_ssm_parameter" "deadline_datasets_bucket" {
  count = local.use_deadline && var.deadline_datasets_bucket_name == "" ? 1 : 0
  name  = "/${var.project_name}/datasets-bucket"
}

data "aws_ssm_parameter" "deadline_checkpoints_bucket" {
  count = local.use_deadline && var.deadline_checkpoints_bucket_name == "" ? 1 : 0
  name  = "/${var.project_name}/checkpoints-bucket"
}

# The same pre-existing Hugging Face token secret the Batch job reads. Only its ARN is used.
data "aws_secretsmanager_secret" "deadline_hf_token" {
  count = local.use_deadline && !var.deadline_create_hf_token_secret ? 1 : 0
  name  = local.deadline_hf_token_secret_name
}

module "deadline" {
  count  = local.use_deadline ? 1 : 0
  source = "../../foundation/infra/modules/deadline-cloud"

  name_prefix      = "${local.prefix}-gr00t"
  farm_description = "GR00T N1.7 fine-tuning"

  queue_environment_templates = {
    conda = file("${path.module}/../../deadline-cloud-on-aws/queue_environments/conda_queue_env_improved_caching.yaml")
  }

  # Same S3 and secret access as the Batch instance role: read the dataset, write checkpoints, read the token.
  queue_role_bucket_names           = [local.deadline_checkpoints_bucket]
  queue_role_read_only_bucket_names = [local.deadline_datasets_bucket]
  queue_role_secret_arns            = data.aws_secretsmanager_secret.deadline_hf_token[*].arn
  create_hf_token_secret            = var.deadline_create_hf_token_secret

  # One L40S per worker, like the Batch default (g6e.4xlarge). The ranges also allow larger sizes when it's scarce.
  fleet_min_workers     = 0
  fleet_max_workers     = var.deadline_fleet_max_workers
  fleet_accelerators    = var.deadline_fleet_accelerators
  fleet_gpu_count       = { min = 1, max = 1 }
  fleet_vcpu_min        = 16
  fleet_vcpu_max        = 48
  fleet_memory_min_mib  = 65536
  fleet_memory_max_mib  = 262144
  fleet_root_volume_gib = 300
}

# Batch resources exist only with enable_batch = true. Refuse both at once, so one backend is deployed.
resource "terraform_data" "compute_backend_guard" {
  count = local.use_deadline ? 1 : 0

  lifecycle {
    precondition {
      condition     = !var.enable_batch
      error_message = "compute_backend = \"deadline\" replaces AWS Batch. Set enable_batch = false (the default)."
    }

    precondition {
      condition     = !(var.deadline_create_hf_token_secret && var.deadline_hf_token_secret_name != "")
      error_message = "Set either deadline_create_hf_token_secret or deadline_hf_token_secret_name, not both."
    }
  }
}

# --- Outputs ---

output "deadline_farm_id" {
  description = "Deadline Cloud farm ID for GR00T fine-tuning (compute_backend = deadline)"
  value       = local.use_deadline ? module.deadline[0].farm_id : null
}

output "deadline_queue_id" {
  description = "Deadline Cloud queue ID for GR00T fine-tuning (compute_backend = deadline)"
  value       = local.use_deadline ? module.deadline[0].queue_id : null
}

output "deadline_fleet_id" {
  description = "Deadline Cloud GPU fleet ID (compute_backend = deadline)"
  value       = local.use_deadline ? module.deadline[0].fleet_id : null
}

output "deadline_datasets_bucket" {
  description = "Bucket the Deadline Cloud job reads datasets from (compute_backend = deadline)"
  value       = local.deadline_datasets_bucket
  sensitive   = true
}

output "deadline_checkpoints_bucket" {
  description = "Bucket the Deadline Cloud job writes checkpoints to (compute_backend = deadline)"
  value       = local.deadline_checkpoints_bucket
  sensitive   = true
}

output "deadline_hf_token_secret" {
  description = "Hugging Face token secret the Deadline Cloud job reads (ARN of the created secret, or the existing secret's name). The submit script defaults --hf-token-secret-id to it"
  value = !local.use_deadline ? null : (
    var.deadline_create_hf_token_secret ? module.deadline[0].hf_token_secret_arn : local.deadline_hf_token_secret_name
  )
}

output "deadline_hf_token_set_command" {
  description = "Command that stores $HF_TOKEN in the created secret (deadline_create_hf_token_secret = true)"
  value       = local.use_deadline ? module.deadline[0].hf_token_set_command : null
}
