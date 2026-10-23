#!/bin/bash
# Local fallback build/push for the Isaac Sim Batch image.
#
# The documented path is CodeBuild (containers/isaac-sim-batch/buildspec.yml); this
# script is the optional local alternative. The ECR repo is IMMUTABLE, so a tag can
# be pushed only once - re-pushing :v1 fails with ImageTagAlreadyExistsException
# (PR #17 F021). This takes a UNIQUE tag (default: dev-<git-sha>-<utc>), resolves the
# ${project}-namespaced repo (F064), and anchors the build context on this script's
# location so it works from any directory (F048).
#
# Usage:
#   ./push_image.sh [TAG]
#   AWS_REGION, PROJECT_NAME, ECR_REPO_URI may override the defaults.
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
PROJECT="${PROJECT_NAME:-physical-ai}"

# Resolve the ECR repo URI: explicit override, else construct the namespaced name.
if [ -n "${ECR_REPO_URI:-}" ]; then
    REPO_URI="${ECR_REPO_URI}"
else
    ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
    REPO_URI="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${PROJECT}/isaac-sim-batch"
fi

# Unique, immutable-safe tag. Pass one explicitly, or default to a per-build tag.
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo nogit)"
TAG="${1:-dev-${GIT_SHA}-$(date -u +%Y%m%dT%H%M%SZ)}"

# Build context is the image directory, resolved relative to THIS script (F048).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CTX="$(cd "${SCRIPT_DIR}/../../containers/isaac-sim-batch" && pwd)"

echo "=== Building Isaac Sim Batch container ==="
echo "Repo:    ${REPO_URI}"
echo "Tag:     ${TAG}"
echo "Context: ${CTX}"

# Login to NGC (password via stdin to avoid exposure in the process list)
echo "${NGC_API_KEY:?NGC_API_KEY must be set}" | docker login nvcr.io -u '$oauthtoken' --password-stdin

# Login to ECR
REGISTRY="$(echo "${REPO_URI}" | cut -d/ -f1)"
aws ecr get-login-password --region "${REGION}" | docker login --username AWS --password-stdin "${REGISTRY}"

# Build and push (target linux/amd64 for EC2)
docker build --platform linux/amd64 -t "isaac-sim-batch:${TAG}" -f "${CTX}/container/Dockerfile" "${CTX}"
docker tag "isaac-sim-batch:${TAG}" "${REPO_URI}:${TAG}"
docker push "${REPO_URI}:${TAG}"

echo "=== Pushed: ${REPO_URI}:${TAG} ==="
echo "Next: set batch_image_tag=\"${TAG}\" in Terraform and apply to run this image."
