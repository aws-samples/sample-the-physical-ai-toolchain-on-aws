#!/usr/bin/env bash
# AWS Batch entrypoint: train the G1 walking policy on MuJoCo Warp, then upload the run to Amazon S3.
#
# Environment:
#   CHECKPOINT_BUCKET  (required) data bucket name, without s3://
#   CHECKPOINT_PREFIX  (optional) default mujoco/checkpoints/<AWS_BATCH_JOB_ID>
#   NUM_ENVS           (optional) default 4096
#   MAX_ITERATIONS     (optional) default 101
#   EXP_NAME           (optional) default g1-walking
set -euo pipefail

: "${CHECKPOINT_BUCKET:?Set CHECKPOINT_BUCKET to the data bucket name}"
JOB_ID="${AWS_BATCH_JOB_ID:-local-$(date +%Y%m%d%H%M%S)}"
PREFIX="${CHECKPOINT_PREFIX:-mujoco/checkpoints/${JOB_ID}}"
LOG_DIR="/tmp/mujoco-runs/${JOB_ID}"

cd /opt/mujoco
python check_mujoco.py
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

python g1_train.py --log-dir "$LOG_DIR"

aws s3 cp --recursive --only-show-errors "$LOG_DIR" "s3://${CHECKPOINT_BUCKET}/${PREFIX}/"
COUNT=$(find "$LOG_DIR" -type f | wc -l)
echo "Done. Uploaded ${COUNT} files to s3://${CHECKPOINT_BUCKET}/${PREFIX}/"
