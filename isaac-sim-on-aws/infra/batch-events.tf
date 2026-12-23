# =============================================================================
# EVENTBRIDGE: Batch job FAILED -> SNS (PR #17 F019)
# The in-container metric alarm (aws_cloudwatch_metric_alarm.job_failures in
# batch.tf) only fires when the entrypoint runs and emits JobFailed. Failures
# that never run the entrypoint - image-pull errors, the attempt timeout, a lost
# EC2 host - would otherwise never alert. This rule consumes Batch's own job
# state-change events and publishes FAILED jobs to the existing alerts topic.
# Count-gated on enable_batch; references aws_batch_job_queue.sim and
# aws_sns_topic.alerts defined in batch.tf.
# =============================================================================

resource "aws_cloudwatch_event_rule" "job_failed" {
  count       = var.enable_batch ? 1 : 0
  name        = "${local.prefix}-isaac-sim-job-failed"
  description = "Isaac Sim Batch jobs that transition to FAILED (catches failures the in-container metric misses)"

  event_pattern = jsonencode({
    source      = ["aws.batch"]
    detail-type = ["Batch Job State Change"]
    detail = {
      status   = ["FAILED"]
      jobQueue = [aws_batch_job_queue.sim[0].arn]
    }
  })

  tags = {
    Name        = "${local.prefix}-isaac-sim-job-failed"
    Project     = var.project_name
    Environment = var.environment
    Component   = "isaac-sim-batch"
  }
}

resource "aws_cloudwatch_event_target" "job_failed_sns" {
  count     = var.enable_batch ? 1 : 0
  rule      = aws_cloudwatch_event_rule.job_failed[0].name
  target_id = "isaac-sim-job-failed-sns"
  arn       = aws_sns_topic.alerts[0].arn

  # Readable alert body instead of the raw event JSON.
  input_transformer {
    input_paths = {
      job    = "$.detail.jobName"
      id     = "$.detail.jobId"
      reason = "$.detail.statusReason"
    }
    input_template = "\"Isaac Sim Batch job FAILED: <job> (<id>). Reason: <reason>\""
  }
}

# Allow EventBridge to publish to the alerts topic, scoped to this rule only.
resource "aws_sns_topic_policy" "alerts_events" {
  count = var.enable_batch ? 1 : 0
  arn   = aws_sns_topic.alerts[0].arn

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "AllowEventBridgePublishFromJobFailedRule"
      Effect    = "Allow"
      Principal = { Service = "events.amazonaws.com" }
      Action    = "SNS:Publish"
      Resource  = aws_sns_topic.alerts[0].arn
      Condition = {
        ArnEquals = { "aws:SourceArn" = aws_cloudwatch_event_rule.job_failed[0].arn }
      }
    }]
  })
}
