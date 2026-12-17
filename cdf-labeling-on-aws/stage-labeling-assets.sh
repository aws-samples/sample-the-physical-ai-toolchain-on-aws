#!/usr/bin/env bash
# Stage everything the CDF labeling Batch job reads into the stack's Amazon S3 data bucket:
#   - SAM 3.1 Object Multiplex checkpoint (Hugging Face facebook/sam3.1, gated, SAM License)
#   - Cosmos Reason 2 8B (Hugging Face nvidia/Cosmos-Reason2-8B, gated, NVIDIA Open Model License)
#   - the robot-video-v1 cookbook (configs, prompts, question bank) from this folder
# Layout: s3://<DataBucketName>/labeling/assets/{models/sam3.1/,models/Cosmos-Reason2-8B/,
#         cookbooks/robot-video-v1/,STAGED}
#
# Both models are gated: accept their terms on Hugging Face with the account that owns the token.
# The token is read from HF_TOKEN, or from the AWS Secrets Manager secret HF_TOKEN_SECRET_ID
# (default physical-ai/huggingface-token; plain-text value, or JSON with an HF_TOKEN key).
# Runs on the DCV workstation or in the <stack>-cdf-labeling-assets CodeBuild project.
# Skips the models when labeling/assets/STAGED exists, unless FORCE_STAGE=true; the cookbook is
# always uploaded, so prompt edits only need a re-run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STACK="${STACK_NAME:-physical-ai-toolchain}"
REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null || true)}"
REGION="${REGION:-us-east-2}"
BUCKET="${DATA_BUCKET:-$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='DataBucketName'].OutputValue" --output text)}"
PREFIX="${ASSETS_PREFIX:-labeling/assets}"
WORK="${WORK_DIR:-$HOME/cdf-labeling-stage}"
DEST="s3://${BUCKET}/${PREFIX}"
MARKER="${PREFIX}/STAGED"

aws s3 sync --only-show-errors --delete "$SCRIPT_DIR/cookbooks/" "${DEST}/cookbooks/"
echo "Uploaded cookbooks to ${DEST}/cookbooks/"

if aws s3api head-object --bucket "$BUCKET" --key "$MARKER" >/dev/null 2>&1 \
   && [[ "${FORCE_STAGE:-false}" != "true" && "${FORCE_STAGE:-0}" != "1" ]]; then
  echo "SKIP: labeling models already staged in ${DEST}/models/ (set FORCE_STAGE=true to restage)"
  exit 0
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  SECRET_ID="${HF_TOKEN_SECRET_ID:-physical-ai/huggingface-token}"
  SECRET="$(aws secretsmanager get-secret-value --region "$REGION" --secret-id "$SECRET_ID" \
    --query SecretString --output text)" \
    || { echo "Set HF_TOKEN or store a Hugging Face read token in Secrets Manager as ${SECRET_ID}"; exit 1; }
  HF_TOKEN="$(python3 -c 'import json,sys; s=sys.stdin.read().strip()
try: print(json.loads(s)["HF_TOKEN"])
except Exception: print(s)' <<<"$SECRET")"
fi
export HF_TOKEN HF_HUB_DISABLE_TELEMETRY=1

UV="$(command -v uv || true)"
if [[ -z "$UV" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi
hf() { "$UV" tool run --from 'huggingface_hub[hf_xet]' hf "$@"; }

echo "Staging labeling models in ${DEST}/models/ (work dir ${WORK})"
mkdir -p "$WORK/models/sam3.1" "$WORK/models/Cosmos-Reason2-8B"
hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir "$WORK/models/sam3.1" \
  || { echo "Download of facebook/sam3.1 failed. Is access granted for this token's account?"; exit 1; }
hf download nvidia/Cosmos-Reason2-8B --local-dir "$WORK/models/Cosmos-Reason2-8B" \
  || { echo "Download of nvidia/Cosmos-Reason2-8B failed. Accept its license on Hugging Face first."; exit 1; }
rm -rf "$WORK/models/sam3.1/.cache" "$WORK/models/Cosmos-Reason2-8B/.cache"
test -s "$WORK/models/sam3.1/sam3.1_multiplex.pt"
test -s "$WORK/models/Cosmos-Reason2-8B/config.json"

aws s3 sync --only-show-errors "$WORK/models/" "${DEST}/models/"
SIZE="$(du -sh "$WORK/models" | cut -f1)"
# Written last, so a partial run is never mistaken for a complete one.
echo "staged $(date -u +%FT%TZ) ${SIZE}" > "$WORK/STAGED"
aws s3api put-object --bucket "$BUCKET" --key "$MARKER" --body "$WORK/STAGED" >/dev/null
echo "Staged ${SIZE} in ${DEST}/models/"
