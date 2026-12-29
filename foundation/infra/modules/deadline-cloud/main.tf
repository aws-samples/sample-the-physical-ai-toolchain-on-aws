data "aws_caller_identity" "current" {}
data "aws_partition" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id
  partition  = data.aws_partition.current.partition
  # From the farm ARN: data.aws_region changed its attribute names between AWS provider 5 and 6.
  region = split(":", awscc_deadline_farm.this.arn)[3]
  prefix = var.name_prefix

  create_bucket = var.job_attachments_bucket == ""
  bucket        = local.create_bucket ? aws_s3_bucket.job_attachments[0].bucket : var.job_attachments_bucket
}

# =============================================================================
# JOB ATTACHMENTS BUCKET (unless job_attachments_bucket names an existing one)
# =============================================================================

resource "aws_s3_bucket" "job_attachments" {
  count  = local.create_bucket ? 1 : 0
  bucket = "${local.prefix}-deadline-${local.account_id}"
}

resource "aws_s3_bucket_public_access_block" "job_attachments" {
  count                   = local.create_bucket ? 1 : 0
  bucket                  = aws_s3_bucket.job_attachments[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "job_attachments" {
  count  = local.create_bucket ? 1 : 0
  bucket = aws_s3_bucket.job_attachments[0].id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_ownership_controls" "job_attachments" {
  count  = local.create_bucket ? 1 : 0
  bucket = aws_s3_bucket.job_attachments[0].id
  rule { object_ownership = "BucketOwnerEnforced" }
}

resource "aws_s3_bucket_policy" "job_attachments_tls" {
  count  = local.create_bucket ? 1 : 0
  bucket = aws_s3_bucket.job_attachments[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.job_attachments[0].arn, "${aws_s3_bucket.job_attachments[0].arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.job_attachments]
}
