# Farm, queue, conda queue environment, job attachments bucket and Linux GPU fleet, from the shared
# Deadline Cloud module. Every step of ../job_bundles/quest3_to_policy runs in a conda environment
# that the queue environment creates from the job's CondaPackages (isaaclab=3.0) and CondaChannels
# (deadline-cloud-v2). The CPU steps run on the same fleet.

module "deadline" {
  source = "../../foundation/infra/modules/deadline-cloud"

  name_prefix      = "${var.project_name}-${var.environment}"
  farm_description = "Physical AI pipelines on AWS Deadline Cloud: Quest 3 capture to evaluated GR00T policy"

  job_attachments_bucket = var.job_attachments_bucket
  queue_environment_templates = {
    conda = file("${path.module}/../queue_environments/conda_queue_env_improved_caching.yaml")
  }
  queue_role_secret_arns = var.hf_token_secret_arn == "" ? [] : [var.hf_token_secret_arn]
  create_hf_token_secret = var.create_hf_token_secret

  fleet_min_workers     = var.fleet_min_workers
  fleet_max_workers     = var.fleet_max_workers
  fleet_accelerators    = var.fleet_accelerators
  fleet_gpu_runtime     = var.fleet_gpu_runtime
  fleet_root_volume_gib = var.fleet_root_volume_gib
  # Fine-tune fails with a shared-memory bus error below 64 GiB.
  fleet_memory_min_mib = 65536

  monitor_name                 = var.monitor_name
  identity_center_instance_arn = var.identity_center_instance_arn
}
