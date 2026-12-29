terraform {
  required_version = ">= 1.5"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
    # Used only by the optional AWS Deadline Cloud backend (deadline.tf).
    awscc = {
      source  = "hashicorp/awscc"
      version = ">= 1.30.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

provider "awscc" {
  region = var.aws_region
}
