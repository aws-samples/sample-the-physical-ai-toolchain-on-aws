# =============================================================================
# OPTIONAL: DEADLINE CLOUD MONITOR
# =============================================================================
#
# Users sign in with IAM Identity Center and get this role's credentials; what they see is limited by
# their farm, queue and fleet memberships. Add a user to the farm with
#   aws deadline associate-member-to-farm --farm-id <farm_id> --principal-type USER \
#     --principal-id <identity-store user id> --identity-store-id <d-...> --membership-level OWNER

locals {
  monitor_count = var.enable_deadline && var.monitor_name != "" ? 1 : 0
}

resource "aws_iam_role" "monitor" {
  count = local.monitor_count
  name  = "${local.prefix}-simfoundry-monitor-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "credentials.deadline.amazonaws.com" }
      Action    = "sts:AssumeRole"
      Condition = { StringEquals = { "aws:SourceAccount" = local.account_id } }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "monitor" {
  for_each   = local.monitor_count == 1 ? toset(["Farms", "Fleets", "Jobs", "Queues"]) : toset([])
  role       = aws_iam_role.monitor[0].name
  policy_arn = "arn:aws:iam::aws:policy/AWSDeadlineCloud-UserAccess${each.key}"
}

resource "time_sleep" "monitor_role_propagation" {
  count           = local.monitor_count
  create_duration = "30s"
  triggers        = { role = aws_iam_role.monitor[0].arn }
  depends_on      = [aws_iam_role_policy_attachment.monitor]
}

resource "awscc_deadline_monitor" "simfoundry" {
  count                        = local.monitor_count
  display_name                 = var.monitor_name
  subdomain                    = var.monitor_name
  identity_center_instance_arn = var.identity_center_instance_arn
  role_arn                     = aws_iam_role.monitor[0].arn
  depends_on                   = [time_sleep.monitor_role_propagation]

  lifecycle {
    precondition {
      condition     = var.identity_center_instance_arn != ""
      error_message = "monitor_name needs identity_center_instance_arn."
    }
  }
}
