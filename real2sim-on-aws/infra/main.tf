data "aws_caller_identity" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id
  region     = var.aws_region
  prefix     = "${var.project_name}-${var.environment}"

  ecr_repo_url = var.use_foundation ? data.aws_ssm_parameter.real2sim_ecr[0].value : aws_ecr_repository.real2sim[0].repository_url
  ecr_repo_arn = "arn:aws:ecr:${local.region}:${local.account_id}:repository/${var.project_name}/real2sim"
  bucket       = var.use_foundation ? data.aws_ssm_parameter.datasets_bucket[0].value : aws_s3_bucket.real2sim[0].bucket

  # CodeBuild reads the repo source zip from here (see scripts/build_image.sh).
  source_key = "real2sim/codebuild-source/source.zip"
  # Staged wheels the build can't download from AWS (see containers/real2sim/wheels/README.md).
  wheels_prefix = "real2sim/wheels/"
}

# =============================================================================
# SHARED RESOURCES: FROM FOUNDATION (SSM), OR STANDALONE
# =============================================================================

data "aws_ssm_parameter" "real2sim_ecr" {
  count = var.use_foundation ? 1 : 0
  name  = "/${var.project_name}/ecr/real2sim"
}

data "aws_ssm_parameter" "datasets_bucket" {
  count = var.use_foundation ? 1 : 0
  name  = "/${var.project_name}/datasets-bucket"
}

resource "aws_ecr_repository" "real2sim" {
  count                = var.use_foundation ? 0 : 1
  name                 = "${var.project_name}/real2sim"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration { scan_on_push = true }
  encryption_configuration { encryption_type = "AES256" }
}

resource "aws_ecr_lifecycle_policy" "real2sim" {
  count      = var.use_foundation ? 0 : 1
  repository = aws_ecr_repository.real2sim[0].name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Expire untagged images after 7 days (each image is about 50 GiB)"
      selection    = { tagStatus = "untagged", countType = "sinceImagePushed", countUnit = "days", countNumber = 7 }
      action       = { type = "expire" }
    }]
  })
}

resource "aws_s3_bucket" "real2sim" {
  count  = var.use_foundation ? 0 : 1
  bucket = "${local.prefix}-real2sim-${local.account_id}"
}

resource "aws_s3_bucket_public_access_block" "real2sim" {
  count                   = var.use_foundation ? 0 : 1
  bucket                  = aws_s3_bucket.real2sim[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "real2sim" {
  count  = var.use_foundation ? 0 : 1
  bucket = aws_s3_bucket.real2sim[0].id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_ownership_controls" "real2sim" {
  count  = var.use_foundation ? 0 : 1
  bucket = aws_s3_bucket.real2sim[0].id
  rule { object_ownership = "BucketOwnerEnforced" }
}

resource "aws_s3_bucket_policy" "real2sim_tls" {
  count  = var.use_foundation ? 0 : 1
  bucket = aws_s3_bucket.real2sim[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.real2sim[0].arn, "${aws_s3_bucket.real2sim[0].arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
}

# =============================================================================
# CODEBUILD: REAL2SIM CONTAINER (containers/real2sim)
# =============================================================================

resource "aws_cloudwatch_log_group" "codebuild" {
  name              = "/aws/codebuild/${local.prefix}-real2sim-build"
  retention_in_days = 30
}

resource "aws_codebuild_project" "real2sim" {
  name          = "${local.prefix}-real2sim-build"
  description   = "Build the Real2Sim (SimFoundry) container from containers/real2sim and push it to ECR"
  service_role  = aws_iam_role.codebuild.arn
  build_timeout = var.build_timeout_minutes

  artifacts {
    type = "NO_ARTIFACTS"
  }

  environment {
    # The base stage is 103 GB unpacked and needs about 250 GB of Docker storage; only
    # 2XLARGE (824 GB disk) has room.
    compute_type    = "BUILD_GENERAL1_2XLARGE"
    image           = "aws/codebuild/amazonlinux-x86_64-standard:5.0"
    type            = "LINUX_CONTAINER"
    privileged_mode = true

    environment_variable {
      name  = "ECR_REPO_URI"
      value = local.ecr_repo_url
    }
    environment_variable {
      name  = "IMAGE_TAG"
      value = var.image_tag
    }
    environment_variable {
      name  = "WHEELS_S3_URI"
      value = "s3://${local.bucket}/${local.wheels_prefix}"
    }
  }

  # This repo: a zip uploaded by scripts/build_image.sh (S3), or cloned from GitHub (GITHUB).
  source {
    type            = var.source_type
    location        = var.source_type == "GITHUB" ? var.github_repo_url : "${local.bucket}/${local.source_key}"
    git_clone_depth = var.source_type == "GITHUB" ? 1 : null
    buildspec       = "containers/real2sim/buildspec.yml"
  }
  source_version = var.source_type == "GITHUB" ? var.github_branch : null

  logs_config {
    cloudwatch_logs {
      group_name = aws_cloudwatch_log_group.codebuild.name
    }
  }
}

# =============================================================================
# IAM: CODEBUILD ROLE
# =============================================================================

resource "aws_iam_role" "codebuild" {
  name = "${local.prefix}-real2sim-codebuild-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "codebuild.amazonaws.com" }
      Action    = "sts:AssumeRole"
      Condition = { StringEquals = { "aws:SourceAccount" = local.account_id } }
    }]
  })
}

resource "aws_iam_role_policy" "codebuild" {
  name = "${local.prefix}-real2sim-codebuild-policy"
  role = aws_iam_role.codebuild.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ReadSourceZip"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:GetObjectVersion"]
        Resource = ["arn:aws:s3:::${local.bucket}/${local.source_key}"]
      },
      {
        Sid      = "ReadStagedWheels"
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = ["arn:aws:s3:::${local.bucket}/${local.wheels_prefix}*"]
      },
      {
        Sid       = "ListStagedWheels"
        Effect    = "Allow"
        Action    = ["s3:ListBucket"]
        Resource  = ["arn:aws:s3:::${local.bucket}"]
        Condition = { StringLike = { "s3:prefix" = ["${local.wheels_prefix}*"] } }
      },
      {
        Sid      = "SourceBucketLocation"
        Effect   = "Allow"
        Action   = ["s3:GetBucketLocation", "s3:GetBucketAcl"]
        Resource = ["arn:aws:s3:::${local.bucket}"]
      },
      {
        Sid      = "EcrAuth"
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = ["*"]
      },
      {
        Sid    = "EcrPushPull"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage",
          "ecr:DescribeImages",
          "ecr:PutImage",
          "ecr:InitiateLayerUpload",
          "ecr:UploadLayerPart",
          "ecr:CompleteLayerUpload"
        ]
        Resource = [local.ecr_repo_arn]
      },
      {
        Sid      = "Logs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = ["${aws_cloudwatch_log_group.codebuild.arn}:*"]
      }
    ]
  })
}
