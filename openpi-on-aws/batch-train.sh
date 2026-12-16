#!/usr/bin/env bash
# AWS Batch entrypoint: fine-tune pi0.5 on the LIBERO Franka dataset with LoRA.
#
# Reads the pi0.5 base checkpoint, the PaliGemma tokenizer and the LIBERO dataset from Amazon S3
# (staged by stage-openpi-assets.sh), computes normalization statistics, trains, and uploads each
# saved checkpoint to Amazon S3 as soon as it is written.
#
# Environment:
#   CHECKPOINT_BUCKET  (required) data bucket name, without s3://
#   CHECKPOINT_PREFIX  (optional) default openpi/checkpoints/<AWS_BATCH_JOB_ID>
#   ASSETS_PREFIX      (optional) default openpi/assets
#   CONFIG_NAME        (optional) default pi05_libero_lora
#   NUM_TRAIN_STEPS    (optional) default 30000
#   BATCH_SIZE         (optional) default 32
#   SAVE_INTERVAL      (optional) default 5000
#   EXP_NAME           (optional) default libero
set -euo pipefail

: "${CHECKPOINT_BUCKET:?Set CHECKPOINT_BUCKET to the data bucket name}"
JOB_ID="${AWS_BATCH_JOB_ID:-local-$(date +%Y%m%d%H%M%S)}"
PREFIX="${CHECKPOINT_PREFIX:-openpi/checkpoints/${JOB_ID}}"
ASSETS_PREFIX="${ASSETS_PREFIX:-openpi/assets}"
CONFIG="${CONFIG_NAME:-pi05_libero_lora}"
STEPS="${NUM_TRAIN_STEPS:-30000}"
EXP="${EXP_NAME:-libero}"
DEST="s3://${CHECKPOINT_BUCKET}/${PREFIX}"

export OPENPI_DATA_HOME=/data/openpi HF_LEROBOT_HOME=/data/lerobot
export ASSETS_DIR=/data/work/assets CHECKPOINT_DIR=/data/work/checkpoints
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
mkdir -p "$OPENPI_DATA_HOME" "$HF_LEROBOT_HOME" "$ASSETS_DIR" "$CHECKPOINT_DIR"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
echo "Config:          ${CONFIG}"
echo "Train steps:     ${STEPS}"
echo "Batch size:      ${BATCH_SIZE:-32}"
echo "Checkpoints to:  ${DEST}/"

T0=$(date +%s)
aws s3 sync --only-show-errors "s3://${CHECKPOINT_BUCKET}/${ASSETS_PREFIX}/openpi/" "$OPENPI_DATA_HOME/"
aws s3 sync --only-show-errors "s3://${CHECKPOINT_BUCKET}/${ASSETS_PREFIX}/lerobot/" "$HF_LEROBOT_HOME/"
echo "Assets downloaded in $(( $(date +%s) - T0 )) s"

cd /opt/openpi
python /opt/openpi-on-aws/pi_train.py norm-stats "$CONFIG"

RUN_DIR="${CHECKPOINT_DIR}/${CONFIG}/${EXP}"
upload_finished_steps() {
  # Orbax writes each step to a temporary directory and renames it to the bare step number
  # when the save is complete, so only all-digit directory names are finished checkpoints.
  for d in "$RUN_DIR"/*; do
    [[ -d "$d" && "$(basename "$d")" =~ ^[0-9]+$ && ! -e "$d.uploaded" ]] || continue
    aws s3 sync --only-show-errors "$d" "${DEST}/$(basename "$d")/" && touch "$d.uploaded" \
      && echo "Uploaded checkpoint $(basename "$d") to ${DEST}/$(basename "$d")/"
  done
}
( while sleep 120; do upload_finished_steps || true; done ) &
UPLOADER=$!

python /opt/openpi-on-aws/pi_train.py train "$CONFIG" --exp-name "$EXP" \
  --num-train-steps "$STEPS" --overwrite

kill "$UPLOADER" 2>/dev/null || true
upload_finished_steps
aws s3 sync --only-show-errors "$ASSETS_DIR/${CONFIG}/" "${DEST}/assets/"
echo "Done. Checkpoints in ${DEST}/"
