terraform {
  required_version = ">= 1.5"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
    # The Deadline Cloud farm, queue, fleet and queue environment use the Cloud Control
    # provider's awscc_deadline_* resources.
    awscc = {
      source  = "hashicorp/awscc"
      version = ">= 1.30.0"
    }
    time = {
      source  = "hashicorp/time"
      version = ">= 0.9"
    }
  }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = var.project_name
      Environment = var.environment
      Component   = "simfoundry"
    }
  }
}

provider "awscc" {
  region = var.aws_region
}
