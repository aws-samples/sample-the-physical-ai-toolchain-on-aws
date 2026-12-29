#!/usr/bin/env bash
# Runs the AWS Batch GR00T N1.7 training on a Deadline Cloud worker.
#
# Mirrors containers/gr00t-training/batch-train-entrypoint-n17.sh, the AWS Batch entrypoint, with the same environment
# variables (set by the job template), and runs the same train_entrypoint_n17.py. Differences from the container:
#   - Isaac-GR00T is cloned at GROOT_COMMIT and installed with `uv sync`, as Dockerfile.n17 does, into a cache in the
#     worker's home directory (reused by later tasks on the same worker). uv, git, the AWS CLI and FFmpeg come from the
#     conda queue environment.
#   - The dataset and the model output live in the session directory instead of /opt/ml.
#   - Checkpoints go to the same S3 layout, s3://$CHECKPOINT_BUCKET/${CHECKPOINT_PREFIX:-checkpoints/groot-n17/<job ID>}/,
#     with the Deadline Cloud job ID in place of the AWS Batch job ID.
#   - The participant-S3 model archives (GROOT_BASE_MODEL_ARCHIVE_S3_URI and the rest) are not supported: the model
#     downloads from Hugging Face.
set -euo pipefail

log() { echo "[gr00t-deadline] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

[ "${PAI_ACCEPT_NVIDIA_GR00T_LICENSE:-false}" = "true" ] \
  || die "AcceptNvidiaGr00tModelLicense is not true. Accept the NVIDIA GR00T model license to download and fine-tune the model."

for v in DATASET_S3_URI CHECKPOINT_BUCKET MAX_STEPS EMBODIMENT_CONFIG BATCH_SIZE GRAD_ACCUM_STEPS TUNE_VISUAL \
         LEARNING_RATE BASE_MODEL AWS_DEFAULT_REGION GROOT_COMMIT MIN_GPU_MEMORY_MIB STEP_TIMEOUT_SECONDS \
         TRAINING_CODE_DIR SESSION_DIR; do
  [ -n "${!v:-}" ] || die "$v is not set (the job template sets it)"
done
for tool in git git-lfs uv aws nvidia-smi flock timeout; do
  command -v "$tool" >/dev/null 2>&1 || die "$tool not found. The conda queue environment provides uv, git, git-lfs and aws (CondaPackages)."
done
ENTRYPOINT="$TRAINING_CODE_DIR/train_entrypoint_n17.py"
[ -f "$ENTRYPOINT" ] || die "no train_entrypoint_n17.py in TrainingCodeDir ($TRAINING_CODE_DIR)"

# --- GPU check: fail before any download on a GPU too small for the model ---
gpu_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')"
log "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${gpu_mib} MiB"
[ "${gpu_mib:-0}" -ge "$MIN_GPU_MEMORY_MIB" ] \
  || die "GPU has ${gpu_mib} MiB, below MinGpuMemoryMib ${MIN_GPU_MEMORY_MIB}. Use a fleet with a 48 GB-class GPU (L40S)."

# --- Caches on the root volume, not the 16 GiB /tmp tmpfs ---
CACHE="${HOME}/.cache/pai-gr00t"
mkdir -p "$CACHE/tmp"
export UV_CACHE_DIR="$CACHE/uv" UV_PYTHON_INSTALL_DIR="$CACHE/python" HF_HOME="$CACHE/hf" \
       XDG_CACHE_HOME="$CACHE/xdg" TMPDIR="$CACHE/tmp"

# --- Isaac-GR00T at GROOT_COMMIT, installed once per worker ---
SDK="$CACHE/Isaac-GR00T-$GROOT_COMMIT"
exec 9>"$CACHE/setup.lock"
flock 9
if [ ! -f "$SDK/.pai-ready" ]; then
  log "installing Isaac-GR00T $GROOT_COMMIT (first task on this worker)"
  rm -rf "$SDK"
  # uv sync reads every wheel the lock file names, and some are Git LFS objects (the image gets them from apt git-lfs).
  GIT_LFS_SKIP_SMUDGE=1 git clone --quiet https://github.com/NVIDIA/Isaac-GR00T.git "$SDK"
  git -C "$SDK" checkout --quiet "$GROOT_COMMIT"
  git -C "$SDK" lfs install --local >/dev/null
  git -C "$SDK" lfs pull
  (cd "$SDK" && { uv sync || { sleep 10; uv sync; } || { sleep 30; uv sync; }; })
  touch "$SDK/.pai-ready"
fi
flock -u 9
PY="$SDK/.venv/bin/python"
log "Isaac-GR00T: $(git -C "$SDK" log -1 --format='%H %ai')"

# --- Dataset ---
DATASET_PATH="$SESSION_DIR/data/training"
OUTPUT_DIR="$SESSION_DIR/model"
mkdir -p "$DATASET_PATH" "$OUTPUT_DIR"
log "downloading dataset from $DATASET_S3_URI"
aws s3 sync "$DATASET_S3_URI" "$DATASET_PATH/" --region "$AWS_DEFAULT_REGION" --only-show-errors
ls "$DATASET_PATH/meta/" >/dev/null 2>&1 || log "WARNING: no meta/ directory in the dataset"

# --- Hugging Face token from Secrets Manager (value is never printed) ---
if [ -z "${HF_TOKEN:-}" ] && [ -n "${HF_TOKEN_SECRET_ID:-}" ]; then
  HF_TOKEN="$(aws secretsmanager get-secret-value --secret-id "$HF_TOKEN_SECRET_ID" --region "$AWS_DEFAULT_REGION" \
    --query SecretString --output text)" || HF_TOKEN=""
  # Accept a plain token or a JSON object such as {"hf_token": "hf_..."}. The value goes through stdin, not argv.
  HF_TOKEN="$(printf '%s' "$HF_TOKEN" | "$PY" -c '
import json, sys
v = sys.stdin.read().strip()
try:
    d = json.loads(v)
except ValueError:
    d = None
if isinstance(d, dict):
    v = next((str(d[k]) for k in ("hf_token", "HF_TOKEN", "token") if d.get(k)), "")
print(v, end="")
')"
  if [ -n "$HF_TOKEN" ]; then
    log "Hugging Face credential: resolved from Secrets Manager"
    export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
  else
    log "WARNING: Hugging Face credential not resolved. The gated Cosmos Reason2 backbone download will fail."
  fi
fi

# --- Environment that train_entrypoint_n17.py reads (the SageMaker-style names the Batch entrypoint sets) ---
export SM_MODEL_DIR="$OUTPUT_DIR" SM_CHANNEL_TRAINING="$DATASET_PATH" \
       SM_HP_base_model="$BASE_MODEL" SM_HP_max_steps="$MAX_STEPS" SM_HP_batch_size="$BATCH_SIZE" \
       SM_HP_learning_rate="$LEARNING_RATE" SM_HP_gradient_accumulation_steps="$GRAD_ACCUM_STEPS" \
       GROOT_SDK_DIR="$SDK" PYTHONPATH="$SDK" PYTHONUNBUFFERED=1 EMBODIMENT_CONFIG TUNE_VISUAL
# The entrypoint looks for the g1_dex3 config in the image's /opt/ml/code. Point it at the uploaded copy instead.
if [ "$EMBODIMENT_CONFIG" = "g1_dex3" ] && [ -z "${MODALITY_CONFIG_PATH:-}" ]; then
  export MODALITY_CONFIG_PATH="$TRAINING_CODE_DIR/g1_dex3_modality_config.py"
fi
# torchcodec loads the FFmpeg libraries from the conda environment.
export LD_LIBRARY_PATH="${CONDA_PREFIX:?conda queue environment not active}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# DeepSpeed (imported by the trainer) reads the CUDA version from $CUDA_HOME/bin/nvcc. The image has the toolkit in
# /usr/local/cuda; here conda's cuda-nvcc provides it.
if [ -z "${CUDA_HOME:-}" ] && [ -x "$CONDA_PREFIX/bin/nvcc" ]; then
  export CUDA_HOME="$CONDA_PREFIX"
fi
[ -n "${CUDA_HOME:-}" ] || die "CUDA_HOME is not set and no nvcc is in the conda environment (add cuda-nvcc to CondaPackages)."

log "launching GR00T N1.7 training (time limit ${STEP_TIMEOUT_SECONDS}s)"
# Sample GPU memory every 5 s so the log records the peak (the trainer prints none).
GPU_MEM_LOG="$SESSION_DIR/gpu-memory-mib.log"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 >"$GPU_MEM_LOG" 2>/dev/null &
GPU_MEM_PID=$!
report_gpu_peak() {
  kill "$GPU_MEM_PID" 2>/dev/null || true
  log "peak GPU memory used: $(sort -n "$GPU_MEM_LOG" 2>/dev/null | tail -1) MiB (5 s samples)"
}
trap report_gpu_peak EXIT
timeout --signal=TERM --kill-after=60 "$STEP_TIMEOUT_SECONDS" "$PY" "$ENTRYPOINT"
report_gpu_peak
trap - EXIT
log "training complete"

# --- Checkpoints, same S3 layout as the AWS Batch path ---
S3_PREFIX="${CHECKPOINT_PREFIX:-checkpoints/groot-n17/${DEADLINE_JOB_ID:-local}}"
log "uploading checkpoints to s3://${CHECKPOINT_BUCKET}/${S3_PREFIX}/"
aws s3 sync "$OUTPUT_DIR" "s3://${CHECKPOINT_BUCKET}/${S3_PREFIX}/" --region "$AWS_DEFAULT_REGION" --only-show-errors
log "done: s3://${CHECKPOINT_BUCKET}/${S3_PREFIX}/"
rm -rf "$DATASET_PATH" "$OUTPUT_DIR"
