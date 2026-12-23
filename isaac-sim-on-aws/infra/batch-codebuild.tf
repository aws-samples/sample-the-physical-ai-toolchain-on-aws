# =============================================================================
# CODEBUILD: Isaac Sim Batch container image (PR #17 F005 / F009)
# Builds containers/isaac-sim-batch/ in CodeBuild instead of local Docker, and
# reads the NGC key from Secrets Manager. Count-gated on enable_batch, so with
# the Batch stack disabled this adds nothing.
#
# ECR Option A: the image repo is the self-created, ${project_name}-namespaced
# aws_ecr_repository.isaac_sim defined in batch.tf (NOT Foundation-owned). This
# satisfies F064 ("namespace it ${project_name}/") without touching the shared
# Foundation root. Lives in a sibling .tf in the same infra root (Terraform merges
# all .tf files), consistent with isaac-lab-on-aws splitting batch.tf from main.tf.
#
# References data.aws_caller_identity.current (defined in the parent root main.tf)
# and var.aws_region / var.project_name (parent root variables).
# =============================================================================

resource "aws_codebuild_project" "isaac_sim_batch" {
  count        = var.enable_batch ? 1 : 0
  name         = "${local.prefix}-isaac-sim-batch-build"
  description  = "Build the Isaac Sim AWS Batch container from the NGC Isaac Sim base and push to ECR"
  service_role = aws_iam_role.codebuild[0].arn

  artifacts {
    type = "NO_ARTIFACTS"
  }

  environment {
    compute_type    = "BUILD_GENERAL1_LARGE"
    image           = "aws/codebuild/standard:7.0"
    type            = "LINUX_CONTAINER"
    privileged_mode = true

    environment_variable {
      name  = "ECR_REPO_URI"
      value = aws_ecr_repository.isaac_sim[0].repository_url
    }
    environment_variable {
      name  = "AWS_ACCOUNT_ID"
      value = data.aws_caller_identity.current.account_id
    }
    environment_variable {
      name  = "AWS_DEFAULT_REGION"
      value = var.aws_region
    }
    environment_variable {
      name  = "NGC_SECRET_NAME"
      value = "${var.project_name}/ngc-api-key"
    }
    environment_variable {
      name  = "IMAGE_TAG"
      value = var.batch_image_tag
    }
  }

  source {
    type      = "NO_SOURCE"
    buildspec = file("${path.module}/../../containers/isaac-sim-batch/buildspec.yml")
  }

  build_timeout = 60

  tags = {
    Name        = "${local.prefix}-isaac-sim-batch-build"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_iam_role" "codebuild" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-batch-codebuild-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "codebuild.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })

  tags = {
    Name        = "${local.prefix}-isaac-sim-batch-codebuild-role"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_iam_role_policy" "codebuild" {
  count = var.enable_batch ? 1 : 0
  name  = "${local.prefix}-isaac-sim-batch-codebuild-policy"
  role  = aws_iam_role.codebuild[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        # Returns a registry-wide token; IAM rejects any Resource other than "*".
        Sid      = "EcrAuthTokenRegistryWide"
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = ["*"]
      },
      {
        # Push/pull scoped to this component's own ECR repo only.
        Sid    = "PushPullIsaacSimBatchRepo"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage",
          "ecr:PutImage",
          "ecr:InitiateLayerUpload",
          "ecr:UploadLayerPart",
          "ecr:CompleteLayerUpload"
        ]
        Resource = [aws_ecr_repository.isaac_sim[0].arn]
      },
      {
        # Scoped to this project's own build log groups, not account-wide.
        Sid    = "WriteOwnBuildLogs"
        Effect = "Allow"
        Action = [
          "logs:CreateLogGroup",
          "logs:CreateLogStream",
          "logs:PutLogEvents"
        ]
        Resource = [
          "arn:aws:logs:${var.aws_region}:${data.aws_caller_identity.current.account_id}:log-group:/aws/codebuild/${local.prefix}-isaac-sim-batch-*",
          "arn:aws:logs:${var.aws_region}:${data.aws_caller_identity.current.account_id}:log-group:/aws/codebuild/${local.prefix}-isaac-sim-batch-*:*",
        ]
      },
      {
        # NGC API key for the nvcr.io base-image pull.
        Sid      = "ReadNgcApiKey"
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue"]
        Resource = ["arn:aws:secretsmanager:${var.aws_region}:${data.aws_caller_identity.current.account_id}:secret:${var.project_name}/ngc-api-key*"]
      },
      {
        # The project is NO_SOURCE and is started with an S3 source override that
        # points at a packaged source.zip under codebuild-source/ in this
        # component's own bucket (PR #17 F005 build flow). CodeBuild fetches that
        # archive under this role - scoped to that one prefix, not the whole bucket.
        Sid      = "ReadBuildSourceArchive"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:GetObjectVersion"]
        Resource = ["${aws_s3_bucket.sim[0].arn}/codebuild-source/*"]
      },
      {
        Sid      = "ListBuildSourceBucket"
        Effect   = "Allow"
        Action   = ["s3:GetBucketLocation", "s3:ListBucket"]
        Resource = [aws_s3_bucket.sim[0].arn]
        Condition = {
          StringLike = { "s3:prefix" = ["codebuild-source/*"] }
        }
      }
    ]
  })
}

output "batch_codebuild_project" {
  description = "CodeBuild project that builds the Isaac Sim Batch image (null when disabled)"
  value       = var.enable_batch ? aws_codebuild_project.isaac_sim_batch[0].name : null
}
