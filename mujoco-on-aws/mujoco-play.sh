#!/usr/bin/env bash
# Download a MuJoCo training run from Amazon S3 and play the policy in the MuJoCo viewer.
# Usage: ./mujoco-play.sh <AWS_BATCH_JOB_ID> [seconds]
set -euo pipefail

JOB_ID="${1:?usage: mujoco-play.sh <AWS_BATCH_JOB_ID> [seconds]}"
SECONDS_TO_RUN="${2:-60}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MUJOCO_HOME="${MUJOCO_HOME:-$HOME/mujoco}"
STACK="${STACK_NAME:-physical-ai-toolchain}"
REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null || true)}"
REGION="${REGION:-us-east-2}"

BUCKET=$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='DataBucketName'].OutputValue" --output text)
RUN_DIR="$MUJOCO_HOME/runs/$JOB_ID"

aws s3 cp --recursive --only-show-errors "s3://${BUCKET}/mujoco/checkpoints/${JOB_ID}/" "$RUN_DIR/"
ls "$RUN_DIR"/model_*.pt >/dev/null

source "$MUJOCO_HOME/.venv/bin/activate"
cd "$SCRIPT_DIR"
python g1_play.py --log-dir "$RUN_DIR" --seconds "$SECONDS_TO_RUN"
