# =============================================================================
# AWS DEADLINE CLOUD: FARM, QUEUE, GPU FLEET, QUEUE ENVIRONMENT
# =============================================================================
#
# One farm with one queue and one Linux service-managed GPU fleet (Docker software add-on). Every
# task runs inside the SimFoundry image through the queue environment in
# ../queue_environments/docker_bedrock.yaml. Job attachments go to <bucket>/deadline/simfoundry/.

locals {
  deadline_count = var.enable_deadline ? 1 : 0
  ja_root_prefix = "deadline/simfoundry"
  farm_arn       = var.enable_deadline ? awscc_deadline_farm.simfoundry[0].arn : ""
  farm_id        = var.enable_deadline ? awscc_deadline_farm.simfoundry[0].farm_id : ""
  # "us.anthropic.claude-opus-5-5" -> "anthropic.claude-opus-5-5"
  bedrock_foundation_models = [for m in var.bedrock_model_ids : regex("anthropic\\..*$", m)]
}

resource "awscc_deadline_farm" "simfoundry" {
  count        = local.deadline_count
  display_name = "${local.prefix}-simfoundry-farm"
  description  = "SimFoundry: phone video to Isaac Sim assets with SimFoundry"
}

# ----------------------------------------------------------------------------- queue

resource "aws_iam_role" "queue" {
  count = local.deadline_count
  name  = "${local.prefix}-simfoundry-queue-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = ["deadline.amazonaws.com", "credentials.deadline.amazonaws.com"] }
      Action    = "sts:AssumeRole"
      Condition = {
        StringEquals = { "aws:SourceAccount" = local.account_id }
        ArnEquals    = { "aws:SourceArn" = local.farm_arn }
      }
    }]
  })
}

resource "aws_iam_role_policy" "queue" {
  count = local.deadline_count
  name  = "${local.prefix}-simfoundry-queue-policy"
  role  = aws_iam_role.queue[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "JobAttachmentsReadWrite"
        Effect    = "Allow"
        Action    = ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:GetBucketLocation"]
        Resource  = ["arn:aws:s3:::${local.bucket}", "arn:aws:s3:::${local.bucket}/${local.ja_root_prefix}/*"]
        Condition = { StringEquals = { "aws:ResourceAccount" = local.account_id } }
      },
      {
        Sid      = "JobLogsReadOnly"
        Effect   = "Allow"
        Action   = ["logs:GetLogEvents"]
        Resource = ["arn:aws:logs:${local.region}:${local.account_id}:log-group:/aws/deadline/${local.farm_id}/*"]
      },
      {
        Sid      = "DeadlineServiceManagedFleetSoftwareAccess"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:ListBucket"]
        Resource = ["*"]
        Condition = {
          ArnLike      = { "s3:DataAccessPointArn" = "arn:aws:s3:*:*:accesspoint/deadline-software-*" }
          StringEquals = { "s3:AccessPointNetworkOrigin" = "VPC" }
        }
      },
      {
        Sid      = "EcrAuth"
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = ["*"]
      },
      {
        Sid      = "EcrPull"
        Effect   = "Allow"
        Action   = ["ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
        Resource = [local.ecr_repo_arn]
      },
      {
        Sid    = "BedrockClaude"
        Effect = "Allow"
        Action = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
        Resource = concat(
          [for m in var.bedrock_model_ids : "arn:aws:bedrock:${local.region}:${local.account_id}:inference-profile/${m}"],
          [for m in local.bedrock_foundation_models : "arn:aws:bedrock:*::foundation-model/${m}"]
        )
      },
      {
        Sid      = "HfTokenSecret"
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue"]
        Resource = ["arn:aws:secretsmanager:${local.region}:${local.account_id}:secret:${var.hf_secret_name}-*"]
      }
    ]
  })
}

# New IAM roles take a few seconds to propagate. Without this wait, Deadline Cloud rejects the
# queue and fleet with "Could not sts:AssumeRole ... check its trust policy" on a first apply.
resource "time_sleep" "iam_propagation" {
  count           = local.deadline_count
  create_duration = "30s"

  triggers = {
    queue_role = aws_iam_role.queue[0].arn
    fleet_role = aws_iam_role.fleet[0].arn
  }

  depends_on = [
    aws_iam_role_policy.queue,
    aws_iam_role_policy.fleet_logs,
    aws_iam_role_policy_attachment.fleet_worker,
  ]
}

resource "awscc_deadline_queue" "simfoundry" {
  count        = local.deadline_count
  farm_id      = local.farm_id
  display_name = "${local.prefix}-simfoundry-queue"
  description  = "SimFoundry jobs. Every task runs in the container passed as DockerImage."
  role_arn     = aws_iam_role.queue[0].arn

  job_attachment_settings = {
    s3_bucket_name = local.bucket
    root_prefix    = local.ja_root_prefix
  }

  depends_on = [time_sleep.iam_propagation]
}

resource "awscc_deadline_queue_environment" "docker_bedrock" {
  count         = local.deadline_count
  farm_id       = local.farm_id
  queue_id      = awscc_deadline_queue.simfoundry[0].queue_id
  priority      = 1
  template_type = "YAML"
  template      = file("${path.module}/../queue_environments/docker_bedrock.yaml")
}

# ----------------------------------------------------------------------------- fleet

resource "aws_iam_role" "fleet" {
  count = local.deadline_count
  name  = "${local.prefix}-simfoundry-fleet-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "credentials.deadline.amazonaws.com" }
      Action    = "sts:AssumeRole"
      Condition = {
        StringEquals = { "aws:SourceAccount" = local.account_id }
        ArnEquals    = { "aws:SourceArn" = local.farm_arn }
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "fleet_worker" {
  count      = local.deadline_count
  role       = aws_iam_role.fleet[0].name
  policy_arn = "arn:aws:iam::aws:policy/AWSDeadlineCloud-FleetWorker"
}

resource "aws_iam_role_policy" "fleet_logs" {
  count = local.deadline_count
  name  = "${local.prefix}-simfoundry-fleet-logs"
  role  = aws_iam_role.fleet[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Action    = ["logs:CreateLogStream"]
        Resource  = ["arn:aws:logs:${local.region}:${local.account_id}:*:/aws/deadline/${local.farm_id}/*"]
        Condition = { "ForAnyValue:StringEquals" = { "aws:CalledVia" = ["deadline.amazonaws.com"] } }
      },
      {
        Effect   = "Allow"
        Action   = ["logs:PutLogEvents", "logs:GetLogEvents"]
        Resource = ["arn:aws:logs:${local.region}:${local.account_id}:*:/aws/deadline/${local.farm_id}/*"]
      }
    ]
  })
}

# Tested settings: 16-32 vCPU and 120-128 GiB select gr6.4xlarge, g6.8xlarge or g5.8xlarge (and
# g6e.4xlarge for L40S). The Reconstruct step asks for 120,000 MiB.
resource "awscc_deadline_fleet" "gpu" {
  count            = local.deadline_count
  farm_id          = local.farm_id
  display_name     = "${local.prefix}-simfoundry-gpu-fleet"
  description      = "Linux GPU fleet (Docker add-on, ${var.fleet_gpu_runtime} driver) for SimFoundry"
  role_arn         = aws_iam_role.fleet[0].arn
  min_worker_count = 0
  max_worker_count = var.fleet_max_workers

  configuration = {
    service_managed_ec_2 = {
      instance_capabilities = {
        os_family             = "LINUX"
        cpu_architecture_type = "x86_64"
        v_cpu_count           = { min = 16, max = 32 }
        memory_mi_b           = { min = 122880, max = 131072 }
        root_ebs_volume       = { size_gi_b = var.fleet_root_volume_gib, iops = 6000, throughput_mi_b = 500 }
        accelerator_capabilities = {
          count      = { min = 1, max = 1 }
          selections = [for a in var.fleet_accelerators : { name = a, runtime = var.fleet_gpu_runtime }]
        }
        software_add_ons = [{ name = "docker" }]
      }
      instance_market_options = {
        type = "on-demand"
      }
    }
  }

  depends_on = [time_sleep.iam_propagation]
}

resource "awscc_deadline_queue_fleet_association" "simfoundry" {
  count    = local.deadline_count
  farm_id  = local.farm_id
  queue_id = awscc_deadline_queue.simfoundry[0].queue_id
  fleet_id = awscc_deadline_fleet.gpu[0].fleet_id
}
