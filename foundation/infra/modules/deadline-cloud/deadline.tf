# =============================================================================
# AWS DEADLINE CLOUD: FARM, QUEUE, QUEUE ENVIRONMENTS, GPU FLEET
# =============================================================================
#
# One farm with one queue and one Linux service-managed GPU fleet. The caller passes the queue
# environments (for example a conda environment built from the job's CondaPackages). Job
# attachments go to <bucket>/DeadlineCloud/.

locals {
  ja_root_prefix = "DeadlineCloud"
  farm_arn       = awscc_deadline_farm.this.arn
  farm_id        = awscc_deadline_farm.this.farm_id
  log_group_arn  = "arn:${local.partition}:logs:${local.region}:${local.account_id}:log-group:/aws/deadline/${local.farm_id}/*"
}

resource "awscc_deadline_farm" "this" {
  display_name = "${local.prefix}-farm"
  description  = var.farm_description
}

# ----------------------------------------------------------------------------- queue

resource "aws_iam_role" "queue" {
  name = "${local.prefix}-deadline-queue-role"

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
  name = "${local.prefix}-deadline-queue-policy"
  role = aws_iam_role.queue.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = concat(
      [
        {
          Sid    = "JobAttachmentsReadWrite"
          Effect = "Allow"
          Action = ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:GetBucketLocation"]
          Resource = [
            "arn:${local.partition}:s3:::${local.bucket}",
            "arn:${local.partition}:s3:::${local.bucket}/${local.ja_root_prefix}/*",
          ]
          Condition = { StringEquals = { "aws:ResourceAccount" = local.account_id } }
        },
        {
          # The deadline-cloud-v2 conda channel that service-managed fleets install packages from.
          Sid      = "DeadlineServiceManagedFleetSoftwareAccess"
          Effect   = "Allow"
          Action   = ["s3:GetObject", "s3:ListBucket"]
          Resource = ["*"]
          Condition = {
            ArnLike      = { "s3:DataAccessPointArn" = "arn:${local.partition}:s3:*:*:accesspoint/deadline-software-*" }
            StringEquals = { "s3:AccessPointNetworkOrigin" = "VPC" }
          }
        },
        {
          Sid      = "JobLogsReadOnly"
          Effect   = "Allow"
          Action   = ["logs:GetLogEvents"]
          Resource = [local.log_group_arn]
        },
      ],
      length(var.queue_role_bucket_names) == 0 ? [] : [{
        Sid       = "ExtraBucketsReadWrite"
        Effect    = "Allow"
        Action    = ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:GetBucketLocation"]
        Resource  = flatten([for b in var.queue_role_bucket_names : ["arn:${local.partition}:s3:::${b}", "arn:${local.partition}:s3:::${b}/*"]])
        Condition = { StringEquals = { "aws:ResourceAccount" = local.account_id } }
      }],
      length(var.queue_role_read_only_bucket_names) == 0 ? [] : [{
        Sid       = "ExtraBucketsReadOnly"
        Effect    = "Allow"
        Action    = ["s3:GetObject", "s3:ListBucket", "s3:GetBucketLocation"]
        Resource  = flatten([for b in var.queue_role_read_only_bucket_names : ["arn:${local.partition}:s3:::${b}", "arn:${local.partition}:s3:::${b}/*"]])
        Condition = { StringEquals = { "aws:ResourceAccount" = local.account_id } }
      }],
      length(local.readable_secret_arns) == 0 ? [] : [{
        Sid    = "ReadSecrets"
        Effect = "Allow"
        Action = ["secretsmanager:GetSecretValue"]
        # A full secret ARN ends in a random 6-character suffix; a partial one doesn't.
        Resource = flatten([for a in local.readable_secret_arns : [a, "${a}-??????"]])
      }]
    )
  })
}

# New IAM roles take a few seconds to propagate. Without this wait, Deadline Cloud rejects the
# queue and fleet with "Could not sts:AssumeRole ... check its trust policy" on a first apply.
resource "time_sleep" "iam_propagation" {
  create_duration = "30s"

  triggers = {
    queue_role = aws_iam_role.queue.arn
    fleet_role = aws_iam_role.fleet.arn
  }

  depends_on = [
    aws_iam_role_policy.queue,
    aws_iam_role_policy.fleet_logs,
    aws_iam_role_policy_attachment.fleet_worker,
  ]
}

resource "awscc_deadline_queue" "this" {
  farm_id      = local.farm_id
  display_name = "${local.prefix}-queue"
  role_arn     = aws_iam_role.queue.arn

  job_attachment_settings = {
    s3_bucket_name = local.bucket
    root_prefix    = local.ja_root_prefix
  }

  depends_on = [time_sleep.iam_propagation]
}

resource "awscc_deadline_queue_environment" "this" {
  for_each      = var.queue_environment_templates
  farm_id       = local.farm_id
  queue_id      = awscc_deadline_queue.this.queue_id
  priority      = index(keys(var.queue_environment_templates), each.key) + 1
  template_type = "YAML"
  template      = each.value
}

# ----------------------------------------------------------------------------- fleet

resource "aws_iam_role" "fleet" {
  name = "${local.prefix}-deadline-fleet-role"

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
  role       = aws_iam_role.fleet.name
  policy_arn = "arn:${local.partition}:iam::aws:policy/AWSDeadlineCloud-FleetWorker"
}

resource "aws_iam_role_policy" "fleet_logs" {
  name = "${local.prefix}-deadline-fleet-logs"
  role = aws_iam_role.fleet.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Action    = ["logs:CreateLogStream"]
        Resource  = ["arn:${local.partition}:logs:${local.region}:${local.account_id}:*:/aws/deadline/${local.farm_id}/*"]
        Condition = { "ForAnyValue:StringEquals" = { "aws:CalledVia" = ["deadline.amazonaws.com"] } }
      },
      {
        Effect   = "Allow"
        Action   = ["logs:PutLogEvents", "logs:GetLogEvents"]
        Resource = ["arn:${local.partition}:logs:${local.region}:${local.account_id}:*:/aws/deadline/${local.farm_id}/*"]
      }
    ]
  })
}

# With the defaults (8-32 vCPU, 64-128 GiB, one L4, A10G or L40S) this selects instances such as
# g6.4xlarge, g5.4xlarge, g6e.2xlarge and gr6.4xlarge.
resource "awscc_deadline_fleet" "gpu" {
  farm_id          = local.farm_id
  display_name     = "${local.prefix}-gpu-fleet"
  description      = "Linux GPU fleet (${var.fleet_gpu_runtime} driver)"
  role_arn         = aws_iam_role.fleet.arn
  min_worker_count = var.fleet_min_workers
  max_worker_count = var.fleet_max_workers

  configuration = {
    service_managed_ec_2 = {
      instance_capabilities = {
        os_family             = "LINUX"
        cpu_architecture_type = "x86_64"
        v_cpu_count           = { min = var.fleet_vcpu_min, max = var.fleet_vcpu_max }
        memory_mi_b           = { min = var.fleet_memory_min_mib, max = var.fleet_memory_max_mib }
        root_ebs_volume       = { size_gi_b = var.fleet_root_volume_gib, iops = 6000, throughput_mi_b = 500 }
        accelerator_capabilities = {
          count      = var.fleet_gpu_count
          selections = [for a in var.fleet_accelerators : { name = a, runtime = var.fleet_gpu_runtime }]
        }
      }
      instance_market_options = {
        type = "on-demand"
      }
    }
  }

  depends_on = [time_sleep.iam_propagation]
}

resource "awscc_deadline_queue_fleet_association" "this" {
  farm_id  = local.farm_id
  queue_id = awscc_deadline_queue.this.queue_id
  fleet_id = awscc_deadline_fleet.gpu.fleet_id
}
