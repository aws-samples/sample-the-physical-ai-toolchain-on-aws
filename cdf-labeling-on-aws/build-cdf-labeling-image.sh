#!/usr/bin/env bash
# Build the CDF labeling job image and push it to Amazon ECR.
#
# Runs on the DCV workstation (the repository is created if it does not exist) or in CodeBuild
# with CDF_LABELING_ECR_REPO_URI set. Prints the image URI for the AWS Batch job definition.
# Skips the build when the tag exists, unless FORCE_BUILD=1.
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

if aws ecr describe-images --region "$REGION" --repository-name "$REPO" --image-ids imageTag="$TAG" >/dev/null 2>&1 \
   && [[ "${FORCE_BUILD:-0}" != "1" && "${FORCE_BUILD:-false}" != "true" ]]; then
  echo "SKIP: $IMAGE_URI already exists (set FORCE_BUILD=1 to rebuild)"
else
  aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"
  docker build --platform linux/amd64 -t "$IMAGE_URI" "$SCRIPT_DIR"
  docker push "$IMAGE_URI"
fi

echo
echo "CDF_LABELING_IMAGE_URI=$IMAGE_URI"
