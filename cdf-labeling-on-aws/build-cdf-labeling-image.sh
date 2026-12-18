#!/usr/bin/env bash
# Build the CDF labeling images and push them to Amazon ECR:
#   <repo>:<TAG>                 the AWS Batch job image (this folder's Dockerfile)
#   <repo>:sam3-detection-<TAG>  the detection stage with Meta's native sam3 (sam3-detection/)
#
# Runs on the DCV workstation (the repository is created if it does not exist) or in CodeBuild
# with CDF_LABELING_ECR_REPO_URI set. Prints the image URI for the AWS Batch job definition.
# Skips an image whose tag exists, unless FORCE_BUILD=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null || true)}"
REGION="${REGION:-us-east-2}"
TAG="${CDF_LABELING_IMAGE_TAG:-1.1.0}"

if [[ -n "${CDF_LABELING_ECR_REPO_URI:-}" ]]; then
  REPO_URI="$CDF_LABELING_ECR_REPO_URI"
  REPO="${REPO_URI#*/}"
else
  REPO="${CDF_LABELING_ECR_REPO:-physical-ai/cdf-labeling}"
  ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
  REPO_URI="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${REPO}"
  if ! aws ecr describe-repositories --region "$REGION" --repository-names "$REPO" >/dev/null 2>&1; then
    aws ecr create-repository --region "$REGION" --repository-name "$REPO" \
      --image-scanning-configuration scanOnPush=true --encryption-configuration encryptionType=AES256 >/dev/null
    echo "Created ECR repository $REPO"
  fi
fi
REGISTRY="${REPO_URI%%/*}"
IMAGE_URI="${REPO_URI}:${TAG}"
LOGGED_IN=0

build_push() {  # <tag> <context dir>
  local tag="$1" ctx="$2" uri="${REPO_URI}:$1"
  if aws ecr describe-images --region "$REGION" --repository-name "$REPO" --image-ids imageTag="$tag" >/dev/null 2>&1 \
     && [[ "${FORCE_BUILD:-0}" != "1" && "${FORCE_BUILD:-false}" != "true" ]]; then
    echo "SKIP: $uri already exists (set FORCE_BUILD=1 to rebuild)"
    return
  fi
  if [[ "$LOGGED_IN" != 1 ]]; then
    aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"
    LOGGED_IN=1
  fi
  docker build --platform linux/amd64 --build-arg "CDF_TAG=${TAG}" -t "$uri" "$ctx"
  docker push "$uri"
}

build_push "$TAG" "$SCRIPT_DIR"
build_push "sam3-detection-${TAG}" "$SCRIPT_DIR/sam3-detection"

echo
echo "CDF_LABELING_IMAGE_URI=$IMAGE_URI"
echo "CDF_DETECTION_IMAGE_URI=${REPO_URI}:sam3-detection-${TAG}"
