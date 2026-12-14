# Deadline Cloud module

Reusable Terraform module for an [AWS Deadline Cloud](https://aws.amazon.com/deadline-cloud/) farm. Components use it to run their jobs on Deadline Cloud instead of, or alongside, AWS Batch, SageMaker or EKS.

It creates:

- A farm with one queue.
- One Linux service-managed GPU fleet (scales to 0 by default), associated with the queue.
- The queue environments you pass in, for example a conda environment.
- A private, encrypted, TLS-only job attachments bucket, unless you pass an existing one.
- A scoped queue role. It can read and write job attachments, read job logs and read the `deadline-cloud-v2` conda channel. It can also reach the extra buckets and secrets you list.
- A fleet worker role.
- An optional Deadline Cloud monitor (IAM Identity Center sign-in).
- An optional, empty Secrets Manager secret for a Hugging Face token, readable by the queue role.

Service-managed fleets run in an AWS-managed VPC, so the module takes no VPC inputs.

## Usage

```hcl
module "deadline" {
  source = "../../foundation/infra/modules/deadline-cloud"

  name_prefix = "${var.project_name}-${var.environment}"

  queue_environment_templates = {
    conda = file("${path.module}/../queue_environments/conda_queue_env_improved_caching.yaml")
  }

  # Optional: let jobs reach the foundation buckets and a Hugging Face token.
  queue_role_bucket_names           = ["physical-ai-dev-checkpoints-<account>"]
  queue_role_read_only_bucket_names = ["physical-ai-dev-datasets-<account>"]
  queue_role_secret_arns            = [var.hf_token_secret_arn]
}
```

The caller configures the `aws` and `awscc` providers. The module works with AWS provider 5.x and 6.x.

[`physical-ai-on-aws-deadline-cloud/infra`](../../../../physical-ai-on-aws-deadline-cloud/infra/) is a complete example.

## Hugging Face token

A job that downloads a gated Hugging Face model without a token fails with 401 `GatedRepoError`. To give jobs a
token:

1. Accept the model's terms on Hugging Face and create a read token.
2. Either set `create_hf_token_secret = true` and store the token with the `hf_token_set_command` output:

   ```bash
   read -rs HF_TOKEN && eval "$(terraform output -raw hf_token_set_command)"; unset HF_TOKEN
   ```

   Or pass an existing secret in `queue_role_secret_arns`. It can hold the bare token or JSON such as
   `{"HF_TOKEN": "hf_..."}`.
3. Pass the secret ARN to the job, for example as a job parameter.

The module never takes the token value, so it never reaches Terraform state. Don't put it in a
`.tfvars` file.

## Inputs

| Name | Default | Description |
|------|---------|-------------|
| `name_prefix` | required | Prefix for resource names, for example `<project>-<environment>`. Part of the bucket name. |
| `farm_description` | `Physical AI jobs on AWS Deadline Cloud` | Farm description |
| `job_attachments_bucket` | `""` | Existing bucket for job attachments. Empty creates `<name_prefix>-deadline-<account-id>`. |
| `queue_environment_templates` | `{}` | Map of name to OpenJD environment template (YAML text, at most 15,000 characters). Priority follows the sorted keys, starting at 1. |
| `queue_role_bucket_names` | `[]` | More buckets the queue role may read and write |
| `queue_role_read_only_bucket_names` | `[]` | More buckets the queue role may only read |
| `queue_role_secret_arns` | `[]` | Secrets Manager secrets the queue role may read |
| `create_hf_token_secret` | `false` | Create an empty `<name_prefix>/hf-token` secret (AWS-managed key) that the queue role may read |
| `fleet_min_workers` | `0` | Minimum GPU workers |
| `fleet_max_workers` | `4` | Maximum GPU workers. Limited by the Deadline Cloud OnDemand GPU, vCPU and gp3 storage quotas. |
| `fleet_accelerators` | `["l4", "a10g", "l40s"]` | NVIDIA GPUs the fleet may use |
| `fleet_gpu_count` | `{ min = 1, max = 1 }` | GPUs per worker |
| `fleet_gpu_runtime` | `latest` | NVIDIA driver: `latest` or a pinned branch such as `grid:r580` |
| `fleet_vcpu_min`, `fleet_vcpu_max` | `8`, `32` | vCPUs per worker |
| `fleet_memory_min_mib`, `fleet_memory_max_mib` | `65536`, `131072` | Memory per worker |
| `fleet_root_volume_gib` | `300` | Root EBS volume per worker |
| `monitor_name` | `""` | Optional monitor subdomain (one per Region). Needs `identity_center_instance_arn`. |
| `identity_center_instance_arn` | `""` | IAM Identity Center instance, for the monitor |

## Outputs

| Name | Description |
|------|-------------|
| `farm_id` | Farm |
| `queue_id` | Queue (`deadline config set defaults.queue_id`) |
| `fleet_id` | GPU fleet |
| `job_attachments_bucket` | Bucket for job attachments and outputs (under `DeadlineCloud/`) |
| `queue_role_arn`, `queue_role_name` | Queue role. Attach more policies to `queue_role_name` if jobs need other services. |
| `monitor_url` | Monitor URL, when `monitor_name` is set |
| `hf_token_secret_arn` | The created token secret, when `create_hf_token_secret` is true |
| `hf_token_set_command` | `aws secretsmanager put-secret-value` command that stores `$HF_TOKEN` in it |
