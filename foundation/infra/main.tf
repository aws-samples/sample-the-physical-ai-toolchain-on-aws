data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id
  region     = var.aws_region
  prefix     = "${var.project_name}-${var.environment}"
}

# =============================================================================
# S3 BUCKETS
# =============================================================================

resource "aws_s3_bucket" "datasets" {
  bucket = "${local.prefix}-datasets-${local.account_id}"

  tags = {
    Project     = var.project_name
    Environment = var.environment
    Purpose     = "Training datasets - LeRobot format"
  }
}

resource "aws_s3_bucket_versioning" "datasets" {
  bucket = aws_s3_bucket.datasets.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "datasets" {
  bucket                  = aws_s3_bucket.datasets.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket" "models" {
  bucket = "${local.prefix}-models-${local.account_id}"

  tags = {
    Project     = var.project_name
    Environment = var.environment
    Purpose     = "Trained models - ONNX TensorRT model.tar.gz"
  }
}

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket                  = aws_s3_bucket.models.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket" "checkpoints" {
  bucket = "${local.prefix}-checkpoints-${local.account_id}"

  tags = {
    Project     = var.project_name
    Environment = var.environment
    Purpose     = "Training checkpoints - auto-expire after 14 days"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "checkpoints" {
  bucket = aws_s3_bucket.checkpoints.id

  rule {
    id     = "expire-checkpoints"
    status = "Enabled"
    expiration {
      days = 14
    }
  }
}

resource "aws_s3_bucket_public_access_block" "checkpoints" {
  bucket                  = aws_s3_bucket.checkpoints.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# =============================================================================
# IAM: SAGEMAKER EXECUTION ROLE
# =============================================================================

resource "aws_iam_role" "sagemaker" {
  name = "${local.prefix}-sagemaker-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "sagemaker.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })

  tags = {
    Project     = var.project_name
    Environment = var.environment
  }
}

resource "aws_iam_role_policy_attachment" "sagemaker_full" {
  role       = aws_iam_role.sagemaker.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
}

resource "aws_iam_role_policy" "sagemaker_s3" {
  name = "${local.prefix}-sagemaker-s3"
  role = aws_iam_role.sagemaker.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "s3:GetObject",
        "s3:PutObject",
        "s3:DeleteObject",
        "s3:ListBucket"
      ]
      Resource = [
        aws_s3_bucket.datasets.arn,
        "${aws_s3_bucket.datasets.arn}/*",
        aws_s3_bucket.models.arn,
        "${aws_s3_bucket.models.arn}/*",
        aws_s3_bucket.checkpoints.arn,
        "${aws_s3_bucket.checkpoints.arn}/*",
      ]
    }]
  })
}

resource "aws_iam_role_policy" "sagemaker_ecr" {
  name = "${local.prefix}-sagemaker-ecr"
  role = aws_iam_role.sagemaker.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        # Returns a registry-wide token and does not support resource-level permissions:
        # IAM rejects any Resource other than "*". Isolated so the pull actions below stay
        # scoped, and so this exception is visible rather than buried in a broader grant.
        Sid      = "EcrAuthTokenRegistryWide"
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = ["*"]
      },
      {
        # Pull only, and only the images SageMaker jobs in this project actually start from:
        # this project's own repositories plus the AWS Deep Learning Container registry.
        # var.dlc_account_id rather than a literal because the DLC registry account differs
        # by Region - a deployment elsewhere needs the matching account or pulls fail with
        # AccessDenied.
        Sid    = "EcrPullProjectAndDlcImages"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage"
        ]
        Resource = [
          "arn:aws:ecr:${local.region}:${local.account_id}:repository/${var.project_name}/*",
          "arn:aws:ecr:${local.region}:${var.dlc_account_id}:repository/*",
        ]
      }
    ]
  })
}

# =============================================================================
# IAM: COSMOS EC2 INSTANCE ROLE
# =============================================================================

resource "aws_iam_role" "cosmos" {
  name = "${local.prefix}-cosmos-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })

  tags = {
    Project     = var.project_name
    Environment = var.environment
  }
}

resource "aws_iam_role_policy_attachment" "cosmos_ssm" {
  role       = aws_iam_role.cosmos.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy_attachment" "cosmos_ecr" {
  role       = aws_iam_role.cosmos.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
}

resource "aws_iam_role_policy" "cosmos_secrets" {
  name = "${local.prefix}-cosmos-secrets"
  role = aws_iam_role.cosmos.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = ["secretsmanager:GetSecretValue"]
      Resource = [
        "arn:aws:secretsmanager:${local.region}:${local.account_id}:secret:${var.project_name}/ngc-api-key*",
        "arn:aws:secretsmanager:${local.region}:${local.account_id}:secret:${var.project_name}/hf-token*",
        "arn:aws:secretsmanager:${local.region}:${local.account_id}:secret:${var.project_name}/nim-api-key*",
      ]
    }]
  })
}

resource "aws_iam_role_policy" "cosmos_s3" {
  name = "${local.prefix}-cosmos-s3"
  role = aws_iam_role.cosmos.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "s3:GetObject",
        "s3:PutObject",
        "s3:DeleteObject",
        "s3:ListBucket"
      ]
      Resource = [
        aws_s3_bucket.datasets.arn,
        "${aws_s3_bucket.datasets.arn}/*",
        aws_s3_bucket.models.arn,
        "${aws_s3_bucket.models.arn}/*",
      ]
    }]
  })
}

resource "aws_iam_instance_profile" "cosmos" {
  name = "${local.prefix}-cosmos-profile"
  role = aws_iam_role.cosmos.name
}

# =============================================================================
# SSM PARAMETERS (shared outputs for other components to reference)
# =============================================================================

resource "aws_ssm_parameter" "datasets_bucket" {
  name  = "/${var.project_name}/datasets-bucket"
  type  = "String"
  value = aws_s3_bucket.datasets.bucket
}

resource "aws_ssm_parameter" "models_bucket" {
  name  = "/${var.project_name}/models-bucket"
  type  = "String"
  value = aws_s3_bucket.models.bucket
}

resource "aws_ssm_parameter" "checkpoints_bucket" {
  name  = "/${var.project_name}/checkpoints-bucket"
  type  = "String"
  value = aws_s3_bucket.checkpoints.bucket
}

resource "aws_ssm_parameter" "sagemaker_role_arn" {
  name  = "/${var.project_name}/sagemaker-role-arn"
  type  = "String"
  value = aws_iam_role.sagemaker.arn
}

resource "aws_ssm_parameter" "cosmos_instance_profile" {
  name  = "/${var.project_name}/cosmos-instance-profile"
  type  = "String"
  value = aws_iam_instance_profile.cosmos.name
}

# =============================================================================
# ECR REPOSITORIES (shared — created once, used by per-component CodeBuild)
# =============================================================================

resource "aws_ecr_repository" "gr00t_training" {
  name                 = "${var.project_name}/gr00t-training"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_repository" "gr00t_inference" {
  name                 = "${var.project_name}/gr00t-inference"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_repository" "isaac_lab" {
  name                 = "${var.project_name}/isaac-lab"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_repository" "isaac_lab_arena" {
  name                 = "${var.project_name}/isaac-lab-arena"
  image_tag_mutability = "IMMUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ssm_parameter" "isaac_lab_arena_ecr" {
  name  = "/${var.project_name}/ecr/isaac-lab-arena"
  type  = "String"
  value = aws_ecr_repository.isaac_lab_arena.repository_url
}

# SimFoundry (SimFoundry video -> USD assets, run on AWS Deadline Cloud). See simfoundry-on-aws/.
resource "aws_ecr_repository" "simfoundry" {
  name                 = "${var.project_name}/simfoundry"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ssm_parameter" "simfoundry_ecr" {
  name  = "/${var.project_name}/ecr/simfoundry"
  type  = "String"
  value = aws_ecr_repository.simfoundry.repository_url
}

resource "aws_ecr_repository" "cosmos_transfer" {
  name                 = "${var.project_name}/cosmos-transfer"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_repository" "cosmos3" {
  name                 = "${var.project_name}/cosmos3"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

# ECR URIs in SSM (so component CodeBuild projects can discover them)
resource "aws_ssm_parameter" "gr00t_training_ecr" {
  name  = "/${var.project_name}/ecr/gr00t-training"
  type  = "String"
  value = aws_ecr_repository.gr00t_training.repository_url
}

resource "aws_ssm_parameter" "gr00t_inference_ecr" {
  name  = "/${var.project_name}/ecr/gr00t-inference"
  type  = "String"
  value = aws_ecr_repository.gr00t_inference.repository_url
}

resource "aws_ssm_parameter" "isaac_lab_ecr" {
  name  = "/${var.project_name}/ecr/isaac-lab"
  type  = "String"
  value = aws_ecr_repository.isaac_lab.repository_url
}

resource "aws_ssm_parameter" "cosmos_transfer_ecr" {
  name  = "/${var.project_name}/ecr/cosmos-transfer"
  type  = "String"
  value = aws_ecr_repository.cosmos_transfer.repository_url
}

resource "aws_ssm_parameter" "cosmos3_ecr" {
  name  = "/${var.project_name}/ecr/cosmos3"
  type  = "String"
  value = aws_ecr_repository.cosmos3.repository_url
}
