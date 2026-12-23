data "aws_caller_identity" "current" {}

locals {
  prefix = "${var.project_name}-${var.environment}"
}

# =============================================================================
# SECURITY GROUP
# =============================================================================

resource "aws_security_group" "workstation" {
  count       = var.enable_workstation ? 1 : 0
  name        = "${local.prefix}-isaac-sim-sg"
  description = "Security group for Isaac Sim workstation (DCV + SSH)"

  # DCV (remote desktop via browser)
  ingress {
    from_port   = 8443
    to_port     = 8443
    protocol    = "tcp"
    cidr_blocks = var.allowed_cidrs
    description = "NICE DCV (HTTPS)"
  }

  # SSH (optional)
  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = var.allowed_cidrs
    description = "SSH"
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
    description = "All outbound"
  }

  tags = {
    Name        = "${local.prefix}-isaac-sim-sg"
    Project     = var.project_name
    Environment = var.environment
  }
}

# =============================================================================
# IAM ROLE (SSM + ECR access)
# =============================================================================

resource "aws_iam_role" "workstation" {
  count = var.enable_workstation ? 1 : 0
  name  = "${local.prefix}-isaac-sim-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "workstation_ssm" {
  count      = var.enable_workstation ? 1 : 0
  role       = aws_iam_role.workstation[0].name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy_attachment" "workstation_ecr" {
  count      = var.enable_workstation ? 1 : 0
  role       = aws_iam_role.workstation[0].name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
}

resource "aws_iam_role_policy" "workstation_s3" {
  count = var.enable_workstation ? 1 : 0
  name  = "${local.prefix}-isaac-sim-s3"
  role  = aws_iam_role.workstation[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = ["s3:GetObject", "s3:ListBucket"]
      Resource = [
        "arn:aws:s3:::physical-ai-*",
        "arn:aws:s3:::physical-ai-*/*"
      ]
    }]
  })
}

resource "aws_iam_instance_profile" "workstation" {
  count = var.enable_workstation ? 1 : 0
  name  = "${local.prefix}-isaac-sim-profile"
  role  = aws_iam_role.workstation[0].name
}

# =============================================================================
# EC2 INSTANCE
# =============================================================================

resource "aws_instance" "workstation" {
  count                  = var.enable_workstation ? 1 : 0
  ami                    = var.ami_id
  instance_type          = var.instance_type
  key_name               = var.key_name != "" ? var.key_name : null
  vpc_security_group_ids = [aws_security_group.workstation[0].id]
  iam_instance_profile   = aws_iam_instance_profile.workstation[0].name
  subnet_id              = var.subnet_id != "" ? var.subnet_id : null

  root_block_device {
    volume_size = var.volume_size
    volume_type = "gp3"
    encrypted   = true
  }

  metadata_options {
    http_tokens = "required" # IMDSv2
  }

  # ami_id is only required when the workstation is enabled; a Batch-only deploy
  # (enable_workstation = false) needs no AMI. This precondition is evaluated
  # only for the count=1 workstation instance.
  lifecycle {
    precondition {
      condition     = var.ami_id != ""
      error_message = "ami_id is required when enable_workstation = true (set it to the Isaac Sim Marketplace AMI for your region)."
    }
  }

  tags = {
    Name        = "${local.prefix}-isaac-sim"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-workstation"
  }
}

# =============================================================================
# MOVED BLOCKS - migrate existing un-counted workstation state to the [0]
# addresses without destroy/recreate (enable_workstation default true).
# =============================================================================

moved {
  from = aws_security_group.workstation
  to   = aws_security_group.workstation[0]
}
moved {
  from = aws_iam_role.workstation
  to   = aws_iam_role.workstation[0]
}
moved {
  from = aws_iam_role_policy_attachment.workstation_ssm
  to   = aws_iam_role_policy_attachment.workstation_ssm[0]
}
moved {
  from = aws_iam_role_policy_attachment.workstation_ecr
  to   = aws_iam_role_policy_attachment.workstation_ecr[0]
}
moved {
  from = aws_iam_role_policy.workstation_s3
  to   = aws_iam_role_policy.workstation_s3[0]
}
moved {
  from = aws_iam_instance_profile.workstation
  to   = aws_iam_instance_profile.workstation[0]
}
moved {
  from = aws_instance.workstation
  to   = aws_instance.workstation[0]
}
