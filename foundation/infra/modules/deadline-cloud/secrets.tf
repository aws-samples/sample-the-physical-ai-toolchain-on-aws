# =============================================================================
# OPTIONAL: HUGGING FACE TOKEN SECRET
# =============================================================================
#
# Creates an empty secret only. The token value is set out of band (see the hf_token_set_command
# output), so it never reaches Terraform state. The secret uses the AWS-managed Secrets Manager key.

resource "aws_secretsmanager_secret" "hf_token" {
  count       = var.create_hf_token_secret ? 1 : 0
  name        = "${local.prefix}/hf-token"
  description = "Hugging Face read token for Deadline Cloud jobs. The value is set out of band, not by Terraform."
}

locals {
  hf_token_secret_arn = var.create_hf_token_secret ? aws_secretsmanager_secret.hf_token[0].arn : null
  readable_secret_arns = concat(
    var.queue_role_secret_arns,
    var.create_hf_token_secret ? [local.hf_token_secret_arn] : [],
  )
}
