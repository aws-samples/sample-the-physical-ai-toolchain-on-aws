#!/usr/bin/env bash
# Build the Genesis training image on the DCV workstation and push it to Amazon ECR.
# Prints the image URI for the AWS Batch job definition.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null || true)}"
REGION="${REGION:-us-east-2}"
REPO="${GENESIS_ECR_REPO:-physical-ai/genesis}"
TAG="${GENESIS_IMAGE_TAG:-1.5.0-g1}"

ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
IMAGE_URI="${REGISTRY}/${REPO}:${TAG}"

if ! aws ecr describe-repositories --region "$REGION" --repository-names "$REPO" >/dev/null 2>&1; then
  aws ecr create-repository --region "$REGION" --repository-name "$REPO" \
    --image-scanning-configuration scanOnPush=true --encryption-configuration encryptionType=AES256 >/dev/null
  echo "Created ECR repository $REPO"
fi

if aws ecr describe-images --region "$REGION" --repository-name "$REPO" --image-ids imageTag="$TAG" >/dev/null 2>&1 \
   && [[ "${FORCE_BUILD:-0}" != "1" ]]; then
  echo "SKIP: $IMAGE_URI already exists (set FORCE_BUILD=1 to rebuild)"
else
  aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"
  docker build -t "$IMAGE_URI" "$SCRIPT_DIR"
  docker push "$IMAGE_URI"
fi

echo
echo "GENESIS_IMAGE_URI=$IMAGE_URI"
