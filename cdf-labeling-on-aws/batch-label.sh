#!/usr/bin/env bash
# AWS Batch entrypoint: auto-label LeRobot episodes with NVIDIA Cosmos Data Factory (CDF)
# Auto-Labeling v1.1.0.
#
# 1. Checks that stage-labeling-assets.sh has staged the models and cookbook.
# 2. Lists the episode videos for one camera of a LeRobot v2 dataset in Amazon S3.
# 3. Converts each video from AV1 to H.264 (CDF decodes H.264, VP9 and MPEG-4 Part 2).
# 4. Pulls the CDF stage images from NGC, and the SAM 3.1 detection image (NGC's plus Meta's native
#    sam3, built by build-cdf-labeling-image.sh) from Amazon ECR, and tags them with the local names
#    the runner expects.
# 5. Runs SAM 3.1 detection and tracking with the CDF workflow runner, with the GPU to itself.
# 6. Serves Cosmos Reason 2 8B with vLLM (OpenAI-compatible, localhost:8000), then runs captioning,
#    visual QA, reasoning and the training export against it.
# 7. Uploads inputs, labels, export and logs to s3://<DATA_BUCKET>/<RUNS_PREFIX>/<JOB_ID>/.
#
# By default everything uses GPU 0 (one NVIDIA L40S 48 GB on a g6e.4xlarge). vLLM starts only after
# detection finishes and takes VLLM_GPU_MEMORY of the GPU; the VLM stages, which only call vLLM,
# use the rest. On a multi-GPU instance set STAGE_GPU=1 and VLLM_GPU_MEMORY=0.90.
#
# The runner starts every stage with `docker run` against the host Docker daemon (the job
# definition mounts /var/run/docker.sock). The runner bind-mounts host paths at the same path in
# each stage container, so WORK_ROOT must be a host directory mounted at the same path in this
# container.
#
# Environment:
#   DATA_BUCKET     (required) data bucket name, without s3://
#   SOURCE_PREFIX   (optional) default teleoperation-data/pick_place_data
#   CAMERA          (optional) default observation.images.cam_high
#   MAX_EPISODES    (optional) default 20; 0 labels every episode
#   ASSETS_PREFIX   (optional) default labeling/assets
#   RUNS_PREFIX     (optional) default labeling/runs
#   COOKBOOK        (optional) default robot-video-v1
#   EXPORT_FORMAT   (optional) default cosmos-reason-v1.0 (or tao-vl-reason-v1.0; "none" skips)
#   POLICY          (optional) default fail; "warn" keeps going after a failed stage
#   WORK_ROOT       (optional) default /var/lib/cdf-labeling
#   VLLM_IMAGE      (optional) default vllm/vllm-openai:v0.11.0
#   VLLM_GPU        (optional) default 0
#   STAGE_GPU       (optional) default 0
#   VLLM_GPU_MEMORY (optional) default 0.60; fraction of VLLM_GPU's memory vLLM may use
#   CDF_REGISTRY    (optional) default nvcr.io/nvidia
#   CDF_TAG         (optional) default 1.1.0
#   DETECTION_IMAGE (optional) default <account>.dkr.ecr.<region>.amazonaws.com/physical-ai/cdf-labeling:sam3-detection-<CDF_TAG>
set -euo pipefail

: "${DATA_BUCKET:?Set DATA_BUCKET to the data bucket name}"
JOB_ID="${AWS_BATCH_JOB_ID:-local-$(date +%Y%m%d%H%M%S)}"
JOB_ID="${JOB_ID%%#*}"  # array/multi-node suffixes are not valid in paths
SOURCE_PREFIX="${SOURCE_PREFIX:-teleoperation-data/pick_place_data}"
CAMERA="${CAMERA:-observation.images.cam_high}"
MAX_EPISODES="${MAX_EPISODES:-20}"
ASSETS_PREFIX="${ASSETS_PREFIX:-labeling/assets}"
RUNS_PREFIX="${RUNS_PREFIX:-labeling/runs}"
COOKBOOK="${COOKBOOK:-robot-video-v1}"
EXPORT_FORMAT="${EXPORT_FORMAT:-cosmos-reason-v1.0}"
POLICY="${POLICY:-fail}"
WORK_ROOT="${WORK_ROOT:-/var/lib/cdf-labeling}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.11.0}"
VLLM_GPU="${VLLM_GPU:-0}"
STAGE_GPU="${STAGE_GPU:-0}"
VLLM_GPU_MEMORY="${VLLM_GPU_MEMORY:-0.60}"
CDF_REGISTRY="${CDF_REGISTRY:-nvcr.io/nvidia}"
CDF_TAG="${CDF_TAG:-1.1.0}"
SERVED_MODEL="nvidia/Cosmos-Reason2-8B"
VLLM_PORT=8000

ASSETS="s3://${DATA_BUCKET}/${ASSETS_PREFIX}"
DEST="s3://${DATA_BUCKET}/${RUNS_PREFIX}/${JOB_ID}"
MODELS="${WORK_ROOT}/models"
WORK="${WORK_ROOT}/runs/${JOB_ID}"
VLLM_NAME="cdf-vllm-${JOB_ID}"
STAGE_IMAGES=(cdf-captioning-service cdf-visual-qa-service cdf-reasoning-service
  cdf-training-export-service)
REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-2}}"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
STARTED="$(date -u +%FT%TZ)"
T0=$(date +%s)
STATUS=failed

cleanup() {
  docker rm -f "$VLLM_NAME" >/dev/null 2>&1 || true
  if [[ -d "$WORK" ]]; then
    write_run_json || true
    aws s3 sync --only-show-errors "$WORK/" "$DEST/" --exclude "raw/*" --exclude "tmp/*" --exclude "cookbook/*" || true
    aws s3 cp --only-show-errors "$WORK/cookbook/configs/pipeline.run.yaml" "$DEST/cookbook.yaml" 2>/dev/null || true
    log "Uploaded run to ${DEST}/ (status ${STATUS})"
    rm -rf "$WORK"
  fi
}
trap cleanup EXIT

write_run_json() {
  local labeled=0
  [[ -d "$WORK/data" ]] && labeled=$(find "$WORK/data" -mindepth 2 -maxdepth 2 -type d -name task | wc -l)
  jq -n --arg job "$JOB_ID" --arg status "$STATUS" --arg started "$STARTED" \
    --arg finished "$(date -u +%FT%TZ)" --argjson seconds "$(( $(date +%s) - T0 ))" \
    --arg source "s3://${DATA_BUCKET}/${SOURCE_PREFIX}" --arg camera "$CAMERA" \
    --argjson episodes "${#EPISODES[@]}" --argjson labeled "$labeled" \
    --arg cookbook "$COOKBOOK" --arg export "$EXPORT_FORMAT" --arg vllm "$VLLM_IMAGE" \
    --arg model "$SERVED_MODEL" --arg cdf "${CDF_REGISTRY}/*:${CDF_TAG}" \
    --arg instance "$(curl -fs -m 2 -H "X-aws-ec2-metadata-token: $(curl -fs -m 2 -X PUT \
      -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)" \
      http://169.254.169.254/latest/meta-data/instance-type || echo unknown)" \
    '{job_id:$job, status:$status, started:$started, finished:$finished, seconds:$seconds,
      source:$source, camera:$camera, episodes:$episodes, episodes_labeled:$labeled,
      cookbook:$cookbook, export_format:$export, vlm:{image:$vllm, model:$model},
      cdf_images:$cdf, instance_type:$instance}' > "$WORK/run.json"
}

EPISODES=()
mkdir -p "$WORK"/{raw,source,data,export,logs} "$MODELS"
docker version --format 'Docker server {{.Server.Version}}' \
  || { echo "Cannot reach the Docker daemon. Mount /var/run/docker.sock in the job definition."; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true

# 1. Assets.
aws s3api head-object --bucket "$DATA_BUCKET" --key "${ASSETS_PREFIX}/STAGED" >/dev/null 2>&1 \
  || { echo "Labeling assets are not staged in ${ASSETS}/. Run stage-labeling-assets.sh first."; exit 1; }
log "Syncing models and cookbook from ${ASSETS}/"
aws s3 sync --only-show-errors "${ASSETS}/models/" "$MODELS/"
aws s3 sync --only-show-errors "${ASSETS}/cookbooks/${COOKBOOK}/" "$WORK/cookbook/"
SAM3_CKPT="${MODELS}/sam3.1/sam3.1_multiplex.pt"
test -s "$SAM3_CKPT" && test -s "${MODELS}/Cosmos-Reason2-8B/config.json"
log "Assets ready in $(( $(date +%s) - T0 )) s"

# 2. Episodes. LeRobot v2: videos/chunk-NNN/<camera>/episode_NNNNNN.mp4
mapfile -t KEYS < <(aws s3api list-objects-v2 --bucket "$DATA_BUCKET" --prefix "${SOURCE_PREFIX}/videos/" \
  --query 'Contents[].Key' --output text | tr '\t' '\n' | grep -E "/${CAMERA//./\\.}/episode_[0-9]+\.mp4$" | sort)
(( ${#KEYS[@]} > 0 )) || { echo "No ${CAMERA} episode videos under s3://${DATA_BUCKET}/${SOURCE_PREFIX}/videos/"; exit 1; }
(( MAX_EPISODES > 0 && ${#KEYS[@]} > MAX_EPISODES )) && KEYS=("${KEYS[@]:0:MAX_EPISODES}")
for k in "${KEYS[@]}"; do EPISODES+=("$(basename "$k" .mp4)"); done
log "Labeling ${#EPISODES[@]} episodes from s3://${DATA_BUCKET}/${SOURCE_PREFIX}/ (${CAMERA})"

# 3. AV1 -> H.264, in parallel. The entry ID is the LeRobot episode ID.
: > "$WORK/input.jsonl"
for k in "${KEYS[@]}"; do
  ep="$(basename "$k" .mp4)"
  jq -cn --arg id "$ep" --arg src "s3://${DATA_BUCKET}/${k}" \
    --arg h264 "${DEST}/source/${ep}.mp4" '{entry_id:$id, source_uri:$src, media_uri:$h264}' >> "$WORK/input.jsonl"
done
export DATA_BUCKET WORK
printf '%s\n' "${KEYS[@]}" | xargs -P 8 -I{} bash -c '
  set -euo pipefail
  ep="$(basename "{}" .mp4)"
  aws s3api get-object --bucket "$DATA_BUCKET" --key "{}" "$WORK/raw/$ep.mp4" >/dev/null
  ffmpeg -nostdin -loglevel error -y -i "$WORK/raw/$ep.mp4" -map 0:v:0 -an \
    -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -movflags +faststart "$WORK/source/$ep.mp4"
  rm -f "$WORK/raw/$ep.mp4"'
log "Converted ${#KEYS[@]} videos to H.264 in $(( $(date +%s) - T0 )) s"

# 4. Stage images. The runner starts stages by their bare local names.
for img in "${STAGE_IMAGES[@]}"; do
  docker pull -q "${CDF_REGISTRY}/${img}:${CDF_TAG}" >/dev/null
  docker tag "${CDF_REGISTRY}/${img}:${CDF_TAG}" "$img"
done
if [[ -z "${DETECTION_IMAGE:-}" ]]; then
  ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
  DETECTION_IMAGE="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/physical-ai/cdf-labeling:sam3-detection-${CDF_TAG}"
fi
aws ecr get-login-password --region "$REGION" | docker login -u AWS --password-stdin "${DETECTION_IMAGE%%/*}" >/dev/null
docker pull -q "$DETECTION_IMAGE" >/dev/null
docker tag "$DETECTION_IMAGE" cdf-detection-and-tracking-sam3-service
docker pull -q "$VLLM_IMAGE" >/dev/null
log "Images ready in $(( $(date +%s) - T0 )) s"

# 5. CDF workflow, in two passes so SAM 3.1 and vLLM never hold the GPU at the same time: on one
#    48 GB L40S, SAM 3.1 runs out of memory next to a vLLM that holds 60% of it.
CB_DIR="$WORK/cookbook/configs"
render() {  # <output> <nodes>; written next to pipeline.yaml so relative prompt paths resolve
  python /opt/cdf-labeling-on-aws/render_cookbook.py "$CB_DIR/pipeline.yaml" "$CB_DIR/$1" \
    "$WORK/source" "$WORK/data" "$MODELS" "$SAM3_CKPT" "http://localhost:${VLLM_PORT}/v1" "$SERVED_MODEL" "$2"
}
render pipeline.run.yaml ""   # the full cookbook, kept with the run for reference
render pipeline.detect.yaml detection_and_tracking
render pipeline.vlm.yaml captioning,visual_qa,reasoning
export NVIDIA_API_KEY=EMPTY
# The runner writes its JSONL manifest to a temp dir and bind-mounts it into each stage, so the
# temp dir must be on the host-mounted WORK_ROOT too.
mkdir -p "$WORK/tmp" && export TMPDIR="$WORK/tmp"
EXPORT_ARGS=()
[[ "$EXPORT_FORMAT" != "none" ]] && EXPORT_ARGS=(--training-export-format "$EXPORT_FORMAT" --training-export-dir "$WORK/export")
RUNNER=(main --log-level INFO --container-user auto --container-env NVIDIA_API_KEY
  --container-gpus "device=${STAGE_GPU}" --policy "$POLICY")
# The detection pass gets no export flags, or the runner would append the training export to it.
DETECT=("${RUNNER[@]}" --cookbook-file "$CB_DIR/pipeline.detect.yaml")
VLM=("${RUNNER[@]}" --cookbook-file "$CB_DIR/pipeline.vlm.yaml" "${EXPORT_ARGS[@]}")
{ "${DETECT[@]}" --container-dry-run && "${VLM[@]}" --container-dry-run; } > "$WORK/logs/dry-run.txt" 2>&1 \
  || { cat "$WORK/logs/dry-run.txt"; exit 1; }

# 5a. SAM 3.1 detection and tracking, with the whole GPU.
log "Running SAM 3.1 detection and tracking (GPU ${STAGE_GPU})"
"${DETECT[@]}" 2>&1 | tee "$WORK/logs/workflow-runner-detection.log"
log "Detection and tracking done after $(( $(date +%s) - T0 )) s"

vllm_failed() {
  # Keep the whole vLLM log (the root cause is usually far above the final traceback) and print
  # its error lines, then stop.
  docker logs "$VLLM_NAME" > "$WORK/logs/vllm.log" 2>&1 || true
  grep -n -E "Error|error:|CUDA out of memory|KV cache|No available memory|ValueError" "$WORK/logs/vllm.log" | tail -20 || true
  echo "$1. Full log: ${DEST}/logs/vllm.log"
  exit 1
}

# 5b. Cosmos Reason 2 8B on GPU ${VLLM_GPU}, host network, so stage containers reach localhost:8000.
docker rm -f "$VLLM_NAME" >/dev/null 2>&1 || true
docker run -d --name "$VLLM_NAME" --gpus "device=${VLLM_GPU}" --network host --ipc host \
  -v "${MODELS}/Cosmos-Reason2-8B:/models/Cosmos-Reason2-8B:ro" \
  --entrypoint vllm "$VLLM_IMAGE" serve /models/Cosmos-Reason2-8B \
  --served-model-name "$SERVED_MODEL" --port "$VLLM_PORT" --max-model-len 16384 \
  --gpu-memory-utilization "$VLLM_GPU_MEMORY" --reasoning-parser qwen3 \
  --max-num-seqs 8 --limit-mm-per-prompt '{"image": 24, "video": 0}' >/dev/null
for _ in $(seq 1 180); do
  docker logs "$VLLM_NAME" 2>&1 | grep -q "Application startup complete" && break
  [[ "$(docker inspect -f '{{.State.Running}}' "$VLLM_NAME")" == "true" ]] \
    || { vllm_failed "vLLM exited"; }
  sleep 5
done
docker logs "$VLLM_NAME" 2>&1 | grep -q "Application startup complete" \
  || { vllm_failed "vLLM did not start in 15 minutes"; }
log "vLLM serving ${SERVED_MODEL} on :${VLLM_PORT} after $(( $(date +%s) - T0 )) s"

# 5c. Captioning, visual QA, reasoning and the training export, all calling vLLM.
log "Running captioning, visual QA, reasoning and the training export (GPU ${STAGE_GPU})"
"${VLM[@]}" 2>&1 | tee "$WORK/logs/workflow-runner.log"
docker logs "$VLLM_NAME" > "$WORK/logs/vllm.log" 2>&1 || true

STATUS=succeeded
log "Done in $(( $(date +%s) - T0 )) s. Labels in ${DEST}/data/"
