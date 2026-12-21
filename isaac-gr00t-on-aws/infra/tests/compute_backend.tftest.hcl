# compute_backend tests. Run with `terraform test` from isaac-gr00t-on-aws/infra. Every provider is mocked, so no AWS
# credentials are needed and no AWS API is called. These prove which backend's resources the configuration creates;
# they do not prove that AWS Deadline Cloud accepts the fleet or that capacity exists.

mock_provider "aws" {
  mock_data "aws_caller_identity" {
    defaults = {
      account_id = "123456789012"
    }
  }

  mock_data "aws_partition" {
    defaults = {
      partition = "aws"
    }
  }

  mock_data "aws_ssm_parameter" {
    defaults = {
      value = "physical-ai-dev-test-123456789012"
    }
  }

  mock_resource "aws_iam_role" {
    defaults = {
      arn = "arn:aws:iam::123456789012:role/test"
    }
  }

  mock_resource "aws_s3_bucket" {
    defaults = {
      arn = "arn:aws:s3:::test-bucket"
    }
  }

  mock_resource "aws_secretsmanager_secret" {
    defaults = {
      arn = "arn:aws:secretsmanager:us-east-2:123456789012:secret:physical-ai-dev-gr00t/hf-token-AbCdEf"
    }
  }

  mock_data "aws_secretsmanager_secret" {
    defaults = {
      arn = "arn:aws:secretsmanager:us-east-2:123456789012:secret:physical-ai/hf-token-AbCdEf"
    }
  }
}

mock_provider "awscc" {
  mock_resource "awscc_deadline_farm" {
    defaults = {
      arn     = "arn:aws:deadline:us-east-2:123456789012:farm/farm-0123456789abcdef0123456789abcdef"
      farm_id = "farm-0123456789abcdef0123456789abcdef"
    }
  }

  mock_resource "awscc_deadline_queue" {
    defaults = {
      queue_id = "queue-0123456789abcdef0123456789abcdef"
    }
  }

  mock_resource "awscc_deadline_fleet" {
    defaults = {
      fleet_id = "fleet-0123456789abcdef0123456789abcdef"
    }
  }
}

mock_provider "time" {}

variables {
  aws_region = "us-east-2"
}

run "batch_is_the_default" {
  command = apply

  assert {
    condition     = length(module.deadline) == 0
    error_message = "The default backend must not create Deadline Cloud resources."
  }

  assert {
    condition     = output.deadline_farm_id == null && output.deadline_queue_id == null
    error_message = "Deadline Cloud outputs must be null on the batch backend."
  }
}

run "deadline_creates_the_module" {
  command = apply

  variables {
    compute_backend = "deadline"
  }

  assert {
    condition     = length(module.deadline) == 1
    error_message = "compute_backend = deadline must create the shared Deadline Cloud module."
  }

  assert {
    condition     = output.deadline_farm_id == "farm-0123456789abcdef0123456789abcdef"
    error_message = "deadline_farm_id must come from the module."
  }

  assert {
    condition     = output.deadline_queue_id != null
    error_message = "deadline_queue_id must be set on the deadline backend."
  }

  assert {
    condition     = length(aws_batch_job_definition.groot_n17) == 0
    error_message = "The deadline backend must not create AWS Batch resources."
  }
}

run "deadline_bucket_overrides_skip_foundation_lookups" {
  command = apply

  variables {
    compute_backend                  = "deadline"
    deadline_datasets_bucket_name    = "shared-bucket"
    deadline_checkpoints_bucket_name = "shared-bucket"
  }

  assert {
    condition     = length(data.aws_ssm_parameter.deadline_datasets_bucket) == 0 && length(data.aws_ssm_parameter.deadline_checkpoints_bucket) == 0
    error_message = "Bucket overrides must skip the foundation SSM lookups."
  }

  assert {
    condition     = output.deadline_checkpoints_bucket == "shared-bucket"
    error_message = "deadline_checkpoints_bucket must report the override."
  }
}

run "queue_role_reads_datasets_and_writes_checkpoints" {
  command = apply

  module {
    source = "../../foundation/infra/modules/deadline-cloud"
  }

  variables {
    name_prefix                       = "physical-ai-dev-gr00t"
    queue_role_bucket_names           = ["checkpoints-bucket"]
    queue_role_read_only_bucket_names = ["datasets-bucket"]
  }

  assert {
    condition = alltrue([
      for s in jsondecode(aws_iam_role_policy.queue.policy).Statement :
      !contains(s.Action, "s3:PutObject") && !contains(s.Action, "s3:DeleteObject")
      if contains(flatten([s.Resource]), "arn:aws:s3:::datasets-bucket/*")
    ])
    error_message = "The queue role must not write to a read-only bucket."
  }

  assert {
    condition = anytrue([
      for s in jsondecode(aws_iam_role_policy.queue.policy).Statement :
      contains(s.Action, "s3:GetObject") && contains(flatten([s.Resource]), "arn:aws:s3:::datasets-bucket/*")
    ])
    error_message = "The queue role must read a read-only bucket."
  }

  assert {
    condition = anytrue([
      for s in jsondecode(aws_iam_role_policy.queue.policy).Statement :
      contains(s.Action, "s3:PutObject") && contains(flatten([s.Resource]), "arn:aws:s3:::checkpoints-bucket/*")
    ])
    error_message = "The queue role must write to a read/write bucket."
  }
}

run "deadline_creates_the_hf_token_secret" {
  command = apply

  variables {
    compute_backend                 = "deadline"
    deadline_create_hf_token_secret = true
  }

  assert {
    condition     = length(data.aws_secretsmanager_secret.deadline_hf_token) == 0
    error_message = "Creating the secret must skip the existing-secret lookup."
  }

  assert {
    condition     = output.deadline_hf_token_secret == "arn:aws:secretsmanager:us-east-2:123456789012:secret:physical-ai-dev-gr00t/hf-token-AbCdEf"
    error_message = "deadline_hf_token_secret must be the created secret's ARN."
  }

  assert {
    condition     = strcontains(output.deadline_hf_token_set_command, "put-secret-value") && strcontains(output.deadline_hf_token_set_command, "$HF_TOKEN")
    error_message = "deadline_hf_token_set_command must store $HF_TOKEN without the token itself."
  }
}

run "creating_and_naming_an_hf_token_secret_is_rejected" {
  command = plan

  variables {
    compute_backend                 = "deadline"
    deadline_create_hf_token_secret = true
    deadline_hf_token_secret_name   = "HuggingFaceToken"
  }

  expect_failures = [terraform_data.compute_backend_guard]
}

run "deadline_and_batch_together_is_rejected" {
  command = plan

  variables {
    compute_backend = "deadline"
    enable_batch    = true
  }

  expect_failures = [terraform_data.compute_backend_guard]
}

run "unknown_backend_is_rejected" {
  command = plan

  variables {
    compute_backend = "eks"
  }

  expect_failures = [var.compute_backend]
}
