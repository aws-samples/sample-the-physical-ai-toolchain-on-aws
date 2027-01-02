# Annotation pipeline infrastructure.
# Follows the Physical AI Toolchain conventions: reads the shared Foundation stack via SSM
# (/physical-ai/*) and creates only annotation-specific resources. Deploy Foundation first.

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

locals {
  prefix = "${var.project_name}-${var.environment}"
}

# ---- Discover Foundation resources via SSM (no hardcoded ARNs) ------------------------------
data "aws_ssm_parameter" "datasets_bucket" {
  name = "/physical-ai/datasets-bucket"
}

data "aws_ssm_parameter" "sagemaker_role_arn" {
  name = "/physical-ai/sagemaker-role-arn"
}

data "aws_ssm_parameter" "vpc_id" {
  name = "/physical-ai/vpc-id"
}

data "aws_ssm_parameter" "private_subnet_ids" {
  name = "/physical-ai/private-subnet-ids"
}

# ---- Annotation-specific resources ----------------------------------------------------------

# ECR repo for the annotation container (built by CodeBuild).
resource "aws_ecr_repository" "annotation" {
  name         = "physical-ai/annotation"
  force_delete = true
}

# Run/episode state + current stage (Req 3, 10).
resource "aws_dynamodb_table" "runs" {
  name         = "${local.prefix}-annotation-runs"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "run_id"
  range_key    = "episode_id"

  attribute {
    name = "run_id"
    type = "S"
  }
  attribute {
    name = "episode_id"
    type = "S"
  }
}

# CodeBuild project that builds + pushes the container image to ECR.
resource "aws_codebuild_project" "build" {
  name         = "${local.prefix}-annotation-build"
  service_role = aws_iam_role.codebuild.arn

  artifacts { type = "NO_ARTIFACTS" }

  environment {
    compute_type                = "BUILD_GENERAL1_MEDIUM"
    image                       = "aws/codebuild/amazonlinux2-x86_64-standard:5.0"
    type                        = "LINUX_CONTAINER"
    privileged_mode             = true # docker build
    image_pull_credentials_type = "CODEBUILD"

    environment_variable {
      name  = "ECR_REPO_URL"
      value = aws_ecr_repository.annotation.repository_url
    }
  }

  source {
    type      = "GITHUB"
    location  = "https://github.com/your-org/robotics-data-annotation-pipeline.git"
    buildspec = "container/buildspec.yml"
  }
}

# Minimal roles. Tighten to least-privilege before any real deploy (see builder-security).
resource "aws_iam_role" "codebuild" {
  name               = "${local.prefix}-annotation-codebuild"
  assume_role_policy = data.aws_iam_policy_document.codebuild_assume.json
}

data "aws_iam_policy_document" "codebuild_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["codebuild.amazonaws.com"]
    }
  }
}

# Publish this component's outputs for downstream discovery.
resource "aws_ssm_parameter" "ecr_uri" {
  name  = "/physical-ai/annotation/ecr"
  type  = "String"
  value = aws_ecr_repository.annotation.repository_url
}

resource "aws_ssm_parameter" "runs_table" {
  name  = "/physical-ai/annotation/runs-table"
  type  = "String"
  value = aws_dynamodb_table.runs.name
}
