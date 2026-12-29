#!/usr/bin/env bash
# Stage everything the openpi Batch job reads into the stack's Amazon S3 data bucket:
#   - the pi0.5 base checkpoint (Physical Intelligence's public openpi-assets bucket, 12.4 GB)
#   - the PaliGemma tokenizer (public big_vision bucket)
#   - the LIBERO Franka Panda dataset in LeRobot format (Hugging Face physical-intelligence/libero,
#     CC-BY-4.0, about 35 GB)
# The S3 layout mirrors openpi's and LeRobot's local caches, so the job syncs it straight into
# OPENPI_DATA_HOME and HF_LEROBOT_HOME. Run once per account, on the DCV workstation.
set -euo pipefail

STACK="${STACK_NAME:-physical-ai-toolchain}"
REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null || true)}"
REGION="${REGION:-us-east-2}"
BUCKET="${DATA_BUCKET:-$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='DataBucketName'].OutputValue" --output text)}"
PREFIX="${ASSETS_PREFIX:-openpi/assets}"
LIBERO_REVISION="${LIBERO_REVISION:-a4336d589d589045d1c56423ffdf3b88a0e19b1f}"
WORK="${WORK_DIR:-$HOME/openpi-stage}"
DEST="s3://${BUCKET}/${PREFIX}"

UV="$(command -v uv || true)"
if [[ -z "$UV" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi

MARKER="${PREFIX}/STAGED"
if aws s3api head-object --bucket "$BUCKET" --key "$MARKER" >/dev/null 2>&1 \
   && [[ "${FORCE_STAGE:-false}" != "true" && "${FORCE_STAGE:-0}" != "1" ]]; then
  echo "SKIP: openpi assets already staged in ${DEST}/ (set FORCE_STAGE=true to restage)"
  exit 0
fi

echo "Staging openpi assets in ${DEST}/ (work dir ${WORK})"
mkdir -p "$WORK/openpi/big_vision" "$WORK/lerobot"

# 1. pi0.5 base checkpoint, listed and downloaded over the public Cloud Storage JSON API.
python3 - "$WORK/openpi" <<'PY'
import json, os, sys, urllib.parse, urllib.request
root, bucket, prefix = sys.argv[1], "openpi-assets", "checkpoints/pi05_base/"
token, objects = None, []
while True:
    q = {"prefix": prefix, "fields": "items(name,size),nextPageToken"}
    if token:
        q["pageToken"] = token
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?" + urllib.parse.urlencode(q)
    page = json.load(urllib.request.urlopen(url))
    objects += page.get("items", [])
    token = page.get("nextPageToken")
    if not token:
        break
for o in objects:
    path = os.path.join(root, bucket, o["name"])
    if os.path.exists(path) and os.path.getsize(path) == int(o["size"]):
        continue
    os.makedirs(os.path.dirname(path), exist_ok=True)
    src = f"https://storage.googleapis.com/{bucket}/" + urllib.parse.quote(o["name"])
    urllib.request.urlretrieve(src, path + ".partial")
    os.replace(path + ".partial", path)
print(f"pi05_base: {len(objects)} files, {sum(int(o['size']) for o in objects) / 1e9:.2f} GB")
PY

# 2. PaliGemma tokenizer used by the pi0.5 prompt tokenizer.
curl -fsSL -o "$WORK/openpi/big_vision/paligemma_tokenizer.model" \
  https://storage.googleapis.com/big_vision/paligemma_tokenizer.model

# 3. LIBERO dataset from Hugging Face, pinned to the revision the measured runs used.
"$UV" tool run --from huggingface_hub hf download physical-intelligence/libero \
  --repo-type dataset --revision "$LIBERO_REVISION" \
  --local-dir "$WORK/lerobot/physical-intelligence/libero"
rm -rf "$WORK/lerobot/physical-intelligence/libero/.cache"

# 4. Upload.
aws s3 sync --only-show-errors "$WORK/openpi/" "${DEST}/openpi/"
aws s3 sync --only-show-errors "$WORK/lerobot/" "${DEST}/lerobot/"
SIZE="$(du -sh "$WORK" | cut -f1)"
# Written last, so a partial run is never mistaken for a complete one.
echo "staged $(date -u +%FT%TZ) ${SIZE}" > "$WORK/STAGED"
aws s3api put-object --bucket "$BUCKET" --key "$MARKER" --body "$WORK/STAGED" >/dev/null
echo "Staged ${SIZE} in ${DEST}/"
