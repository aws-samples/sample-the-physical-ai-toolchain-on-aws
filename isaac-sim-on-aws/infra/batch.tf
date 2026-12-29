# =============================================================================
# AWS BATCH: Isaac Sim parallel headless simulation (OPTIONAL)
# Folded from isaac-sim-on-aws/infra/batch/ per PR #17 review (F028 / F029).
# Mirrors the GR00T enable_batch + Foundation-SSM-VPC pattern; OFF by default
# (count = 0), so with enable_batch unset the plan is unchanged.
# Self-contained: relies only on the parent root's local.prefix and the shared
# var.project_name / var.environment / var.aws_region.
# =============================================================================

variable "enable_batch" {
  description = "Enable the Isaac Sim AWS Batch stack (compute env, queue, job def, S3, ECR, observability). Off by default."
  type        = bool
  default     = false
}

variable "batch_gpu_instance_types" {
  description = "GPU instance types the Batch compute environment may launch (Isaac Sim needs RT Cores - G family only)"
  type        = list(string)
  default     = ["g6e.2xlarge", "g6.2xlarge", "g5.2xlarge", "g5.4xlarge"]
}

variable "batch_max_vcpus" {
  description = "Maximum vCPUs for the GPU compute environment (an array of 4 jobs needs 32)"
  type        = number
  default     = 80
}

variable "batch_image_tag" {
  description = "ECR image tag the job definition runs (immutable; bump to release new code)"
  type        = string
  default     = "v1"
}

variable "batch_alert_email" {
  description = "Email to subscribe to job-failure alerts (optional - empty to skip)"
  type        = string
  default     = ""
}

variable "batch_vpc_id" {
  description = "VPC for Batch. Empty (default) reads /<project_name>/vpc-id from SSM (Foundation). Set together with batch_private_subnet_ids to override."
  type        = string
  default     = ""
  validation {
    condition     = var.batch_vpc_id == "" || can(regex("^vpc-[0-9a-f]{8,17}$", var.batch_vpc_id))
    error_message = "batch_vpc_id must be empty or a VPC ID (vpc-xxxxxxxx)."
  }
}

variable "batch_private_subnet_ids" {
  description = "Private subnets for Batch GPU instances. Empty (default) reads /<project_name>/private-subnet-ids from SSM. Must belong to batch_vpc_id."
  type        = list(string)
  default     = []
  validation {
    condition     = alltrue([for s in var.batch_private_subnet_ids : can(regex("^subnet-[0-9a-f]{8,17}$", s))])
    error_message = "batch_private_subnet_ids must contain only subnet IDs (subnet-xxxxxxxx)."
  }
}

# --- Foundation network (read from SSM when overrides not provided) ---

data "aws_ssm_parameter" "batch_vpc_id" {
  count = var.enable_batch && var.batch_vpc_id == "" ? 1 : 0
  name  = "/${var.project_name}/vpc-id"
}

data "aws_ssm_parameter" "batch_private_subnet_ids" {
  count = var.enable_batch && length(var.batch_private_subnet_ids) == 0 ? 1 : 0
  name  = "/${var.project_name}/private-subnet-ids"
}

locals {
  batch_vpc_id = var.enable_batch ? (
    var.batch_vpc_id != "" ? var.batch_vpc_id : data.aws_ssm_parameter.batch_vpc_id[0].value
  ) : ""
  batch_subnet_ids = var.enable_batch ? (
    length(var.batch_private_subnet_ids) > 0 ? var.batch_private_subnet_ids : split(",", data.aws_ssm_parameter.batch_private_subnet_ids[0].value)
  ) : []
}

# =============================================================================
# S3 BUCKET (configs, results - SSE-S3, TLS-only, results expire 30d)
# =============================================================================

resource "aws_s3_bucket" "sim" {
  count         = var.enable_batch ? 1 : 0
  bucket_prefix = "${local.prefix}-isaac-sim-"
  force_destroy = true

  tags = {
    Name        = "${local.prefix}-isaac-sim"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "sim" {
  count  = var.enable_batch ? 1 : 0
  bucket = aws_s3_bucket.sim[0].id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_versioning" "sim" {
  count  = var.enable_batch ? 1 : 0
  bucket = aws_s3_bucket.sim[0].id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "sim" {
  count                   = var.enable_batch ? 1 : 0
  bucket                  = aws_s3_bucket.sim[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "sim" {
  count  = var.enable_batch ? 1 : 0
  bucket = aws_s3_bucket.sim[0].id

  rule {
    id     = "CleanupResults"
    status = "Enabled"

    filter {
      prefix = "results/"
    }

    expiration {
      days = 30
    }

    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}

resource "aws_s3_bucket_policy" "sim" {
  count  = var.enable_batch ? 1 : 0
  bucket = aws_s3_bucket.sim[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource = [
        aws_s3_bucket.sim[0].arn,
        "${aws_s3_bucket.sim[0].arn}/*",
      ]
      Condition = {
        Bool = { "aws:SecureTransport" = "false" }
      }
    }]
  })
}

# =============================================================================
# ECR REPOSITORY (Isaac Sim container image - immutable tags, scan on push)
# =============================================================================

resource "aws_ecr_repository" "isaac_sim" {
  count                = var.enable_batch ? 1 : 0
  name                 = "${var.project_name}/isaac-sim-batch"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = {
    Name        = "${local.prefix}-isaac-sim-batch"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_ecr_lifecycle_policy" "isaac_sim" {
  count      = var.enable_batch ? 1 : 0
  repository = aws_ecr_repository.isaac_sim[0].name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      # Expire UNTAGGED images only (PR #17 F052). The repo is IMMUTABLE and the
      # job definition pins a specific tag; a "tagStatus = any, keep 5" rule could
      # expire that pinned release tag and break rollback. Untagged layers are the
      # churn worth reclaiming.
      description = "Expire untagged images after 14 days"
      selection = {
        tagStatus   = "untagged"
        countType   = "sinceImagePushed"
        countUnit   = "days"
        countNumber = 14
      }
      action = { type = "expire" }
    }]
  })
}

# =============================================================================
# IAM - JOB ROLE (container task role: scoped S3 + CloudWatch metrics)
# =============================================================================

resource "aws_iam_role" "job" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-job-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })

  tags = {
    Name        = "${local.prefix}-isaac-sim-job-role"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_iam_role_policy" "job" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-job"
  role  = aws_iam_role.job[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "ReadConfigs"
        Effect = "Allow"
        Action = ["s3:GetObject"]
        Resource = [
          "${aws_s3_bucket.sim[0].arn}/configs/*",
        ]
      },
      {
        Sid      = "WriteResults"
        Effect   = "Allow"
        Action   = ["s3:PutObject"]
        Resource = ["${aws_s3_bucket.sim[0].arn}/results/*"]
      },
      {
        Sid         = "DenyPutObjectOutsideResults"
        Effect      = "Deny"
        Action      = ["s3:PutObject"]
        NotResource = ["${aws_s3_bucket.sim[0].arn}/results/*"]
      },
      {
        Sid      = "ListBucket"
        Effect   = "Allow"
        Action   = ["s3:ListBucket"]
        Resource = [aws_s3_bucket.sim[0].arn]
      },
      {
        Sid      = "PublishMetrics"
        Effect   = "Allow"
        Action   = ["cloudwatch:PutMetricData"]
        Resource = "*"
        Condition = {
          StringEquals = { "cloudwatch:namespace" = "IsaacSim/Jobs" }
        }
      },
    ]
  })
}

# =============================================================================
# IAM - INSTANCE ROLE (EC2 hosts Batch launches: ECS + ECR pull + logs)
# =============================================================================

resource "aws_iam_role" "instance" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-instance-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })

  tags = {
    Name        = "${local.prefix}-isaac-sim-instance-role"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_iam_role_policy_attachment" "instance_ecs" {
  count      = var.enable_batch ? 1 : 0
  role       = aws_iam_role.instance[0].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role"
}

resource "aws_iam_instance_profile" "instance" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-instance-profile"
  role  = aws_iam_role.instance[0].name
}

# =============================================================================
# BATCH - EGRESS SECURITY GROUP, LAUNCH TEMPLATE, COMPUTE ENV, QUEUE, JOB DEF
# Network comes from the Foundation VPC via SSM (local.batch_vpc_id / subnets).
# =============================================================================

resource "aws_security_group" "batch" {
  count       = var.enable_batch ? 1 : 0
  name        = "${local.prefix}-isaac-sim-batch-sg"
  description = "Egress-only SG for Isaac Sim Batch GPU instances (NGC + asset pulls, ECR, S3)"
  vpc_id      = local.batch_vpc_id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
    description = "All outbound"
  }

  tags = {
    Name        = "${local.prefix}-isaac-sim-batch-sg"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

# Encrypted 100 GB gp3 root volume + IMDSv2 (device name matches the ECS GPU AMI)
resource "aws_launch_template" "gpu" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-gpu"

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size = 100
      volume_type = "gp3"
      encrypted   = true
    }
  }

  metadata_options {
    http_tokens = "required" # IMDSv2
  }

  tags = {
    Name        = "${local.prefix}-isaac-sim-gpu"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

# On-Demand GPU compute environment. See PR #17 review (F026/F023) re Spot.
# Batch uses the service-linked role AWSServiceRoleForBatch (auto-created).
resource "aws_batch_compute_environment" "ondemand" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-ondemand"
  type  = "MANAGED"

  compute_resources {
    type                = "EC2"
    allocation_strategy = "BEST_FIT_PROGRESSIVE"
    min_vcpus           = 0
    max_vcpus           = var.batch_max_vcpus
    instance_type       = var.batch_gpu_instance_types
    instance_role       = aws_iam_instance_profile.instance[0].arn
    subnets             = local.batch_subnet_ids
    security_group_ids  = [aws_security_group.batch[0].id]

    launch_template {
      launch_template_id = aws_launch_template.gpu[0].id
      version            = "$Latest"
    }

    ec2_configuration {
      image_type = "ECS_AL2023_NVIDIA"
    }
  }

  tags = {
    Name        = "${local.prefix}-isaac-sim-ondemand"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_batch_job_queue" "sim" {
  count    = var.enable_batch ? 1 : 0
  name     = "${local.prefix}-isaac-sim-queue"
  state    = "ENABLED"
  priority = 1

  compute_environment_order {
    order               = 1
    compute_environment = aws_batch_compute_environment.ondemand[0].arn
  }

  tags = {
    Name        = "${local.prefix}-isaac-sim-queue"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_cloudwatch_log_group" "sim" {
  count             = var.enable_batch ? 1 : 0
  name              = "/aws/batch/${local.prefix}-isaac-sim"
  retention_in_days = 14

  tags = {
    Name        = "${local.prefix}-isaac-sim-batch-logs"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_batch_job_definition" "sim" {
  count                 = var.enable_batch ? 1 : 0
  name                  = "${local.prefix}-isaac-sim-job-def"
  type                  = "container"
  platform_capabilities = ["EC2"]

  container_properties = jsonencode({
    image      = "${aws_ecr_repository.isaac_sim[0].repository_url}:${var.batch_image_tag}"
    jobRoleArn = aws_iam_role.job[0].arn

    resourceRequirements = [
      { type = "VCPU", value = "8" },
      { type = "MEMORY", value = "30720" },
      { type = "GPU", value = "1" },
    ]

    environment = [
      { name = "S3_BUCKET", value = aws_s3_bucket.sim[0].bucket },
      # Image URI the job actually runs, recorded into metadata.yaml for
      # provenance so a result can be traced back to its exact image (F024).
      { name = "IMAGE_URI", value = "${aws_ecr_repository.isaac_sim[0].repository_url}:${var.batch_image_tag}" },
      { name = "ENVIRONMENT", value = var.environment },
    ]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.sim[0].name
        "awslogs-region"        = var.aws_region
        "awslogs-stream-prefix" = "sim"
      }
    }
  })

  retry_strategy {
    attempts = 1
  }

  timeout {
    attempt_duration_seconds = 7200
  }

  tags = {
    Name        = "${local.prefix}-isaac-sim-job-def"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

# =============================================================================
# OBSERVABILITY - SNS TOPIC, DASHBOARD, FAILURE ALARM
# =============================================================================

resource "aws_sns_topic" "alerts" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-alerts"

  tags = {
    Name        = "${local.prefix}-isaac-sim-alerts"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_sns_topic_subscription" "alert_email" {
  count     = var.enable_batch && var.batch_alert_email != "" ? 1 : 0
  topic_arn = aws_sns_topic.alerts[0].arn
  protocol  = "email"
  endpoint  = var.batch_alert_email
}

resource "aws_cloudwatch_dashboard" "isaac_sim" {
  count          = var.enable_batch ? 1 : 0
  dashboard_name = "${local.prefix}-isaac-sim"

  dashboard_body = jsonencode({
    widgets = [
      {
        type   = "metric"
        x      = 0
        y      = 0
        width  = 12
        height = 6
        properties = {
          title   = "Jobs Started vs Succeeded vs Failed"
          region  = var.aws_region
          view    = "timeSeries"
          stacked = false
          metrics = [
            ["IsaacSim/Jobs", "JobStarted", "Environment", var.environment, { stat = "Sum", period = 300, label = "Started" }],
            ["IsaacSim/Jobs", "JobSucceeded", "Environment", var.environment, { stat = "Sum", period = 300, label = "Succeeded" }],
            ["IsaacSim/Jobs", "JobFailed", "Environment", var.environment, { stat = "Sum", period = 300, label = "Failed" }],
          ]
        }
      },
      {
        type   = "metric"
        x      = 12
        y      = 0
        width  = 12
        height = 6
        properties = {
          title   = "Job Duration (seconds)"
          region  = var.aws_region
          view    = "timeSeries"
          stacked = false
          metrics = [
            ["IsaacSim/Jobs", "JobDuration", "Environment", var.environment, { stat = "Average", period = 300, label = "Avg Duration" }],
            ["IsaacSim/Jobs", "JobDuration", "Environment", var.environment, { stat = "Maximum", period = 300, label = "Max Duration" }],
          ]
        }
      },
    ]
  })
}

resource "aws_cloudwatch_metric_alarm" "job_failures" {
  count               = var.enable_batch ? 1 : 0
  alarm_name          = "${local.prefix}-isaac-sim-job-failures"
  namespace           = "IsaacSim/Jobs"
  metric_name         = "JobFailed"
  dimensions          = { Environment = var.environment }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_description   = "Fires when one or more Isaac Sim Batch jobs report failure"
  alarm_actions       = [aws_sns_topic.alerts[0].arn]

  tags = {
    Name        = "${local.prefix}-isaac-sim-job-failures"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

# =============================================================================
# OUTPUTS (null when the Batch stack is disabled)
# =============================================================================

output "bucket_name" {
  description = "S3 bucket for configs and results (generate_configs.py / uploads)"
  value       = var.enable_batch ? aws_s3_bucket.sim[0].bucket : null
}

output "repo_uri" {
  description = "ECR repository URI for the Isaac Sim container image"
  value       = var.enable_batch ? aws_ecr_repository.isaac_sim[0].repository_url : null
}

output "job_queue" {
  description = "AWS Batch job queue name (submit_job.py / submit_array_job.py target this)"
  value       = var.enable_batch ? aws_batch_job_queue.sim[0].name : null
}

output "job_definition" {
  description = "AWS Batch job definition name"
  value       = var.enable_batch ? aws_batch_job_definition.sim[0].name : null
}

output "compute_environment" {
  description = "AWS Batch compute environment name"
  value       = var.enable_batch ? aws_batch_compute_environment.ondemand[0].name : null
}

output "log_group" {
  description = "CloudWatch log group for Batch job logs"
  value       = var.enable_batch ? aws_cloudwatch_log_group.sim[0].name : null
}

output "alerts_topic_arn" {
  description = "SNS topic ARN for job-failure alerts"
  value       = var.enable_batch ? aws_sns_topic.alerts[0].arn : null
}

output "dashboard_url" {
  description = "CloudWatch dashboard URL"
  # Derived from the dashboard resource name rather than a re-typed literal (PR #17 F054).
  value = var.enable_batch ? "https://${var.aws_region}.console.aws.amazon.com/cloudwatch/home?region=${var.aws_region}#dashboards/dashboard/${aws_cloudwatch_dashboard.isaac_sim[0].dashboard_name}" : null
}

# =============================================================================
# MOVED BLOCKS - migrate a previously-deployed standalone batch state to the
# count [0] addresses without destroy/recreate (per PR #17 F028 / Cosmos d9c53e1).
# No-ops when there is no prior state at the source address.
# =============================================================================

moved {
  from = aws_s3_bucket.sim
  to   = aws_s3_bucket.sim[0]
}
moved {
  from = aws_s3_bucket_server_side_encryption_configuration.sim
  to   = aws_s3_bucket_server_side_encryption_configuration.sim[0]
}
moved {
  from = aws_s3_bucket_versioning.sim
  to   = aws_s3_bucket_versioning.sim[0]
}
moved {
  from = aws_s3_bucket_public_access_block.sim
  to   = aws_s3_bucket_public_access_block.sim[0]
}
moved {
  from = aws_s3_bucket_lifecycle_configuration.sim
  to   = aws_s3_bucket_lifecycle_configuration.sim[0]
}
moved {
  from = aws_s3_bucket_policy.sim
  to   = aws_s3_bucket_policy.sim[0]
}
moved {
  from = aws_ecr_repository.isaac_sim
  to   = aws_ecr_repository.isaac_sim[0]
}
moved {
  from = aws_ecr_lifecycle_policy.isaac_sim
  to   = aws_ecr_lifecycle_policy.isaac_sim[0]
}
moved {
  from = aws_iam_role.job
  to   = aws_iam_role.job[0]
}
moved {
  from = aws_iam_role_policy.job
  to   = aws_iam_role_policy.job[0]
}
moved {
  from = aws_iam_role.instance
  to   = aws_iam_role.instance[0]
}
moved {
  from = aws_iam_role_policy_attachment.instance_ecs
  to   = aws_iam_role_policy_attachment.instance_ecs[0]
}
moved {
  from = aws_iam_instance_profile.instance
  to   = aws_iam_instance_profile.instance[0]
}
moved {
  from = aws_security_group.batch
  to   = aws_security_group.batch[0]
}
moved {
  from = aws_launch_template.gpu
  to   = aws_launch_template.gpu[0]
}
moved {
  from = aws_batch_compute_environment.ondemand
  to   = aws_batch_compute_environment.ondemand[0]
}
moved {
  from = aws_batch_job_queue.sim
  to   = aws_batch_job_queue.sim[0]
}
moved {
  from = aws_cloudwatch_log_group.sim
  to   = aws_cloudwatch_log_group.sim[0]
}
moved {
  from = aws_batch_job_definition.sim
  to   = aws_batch_job_definition.sim[0]
}
moved {
  from = aws_sns_topic.alerts
  to   = aws_sns_topic.alerts[0]
}
moved {
  from = aws_cloudwatch_dashboard.isaac_sim
  to   = aws_cloudwatch_dashboard.isaac_sim[0]
}
moved {
  from = aws_cloudwatch_metric_alarm.job_failures
  to   = aws_cloudwatch_metric_alarm.job_failures[0]
}
