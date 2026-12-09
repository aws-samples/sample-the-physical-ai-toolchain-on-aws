#!/usr/bin/env bash
# Zip this repo, upload it as the CodeBuild source, and start the SimFoundry image build.
#
#   AWS_REGION=us-west-2 simfoundry-on-aws/scripts/build_image.sh [--wait] [IMAGE_TAG]
#
# Reads the project, bucket and log group from `terraform output` in simfoundry-on-aws/infra.
set -euo pipefail

WAIT=false
[[ "${1:-}" == "--wait" ]] && { WAIT=true; shift; }
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
INFRA="${REPO_ROOT}/simfoundry-on-aws/infra"
: "${AWS_REGION:?set AWS_REGION to the region simfoundry-on-aws/infra was applied in}"

tf() { terraform -chdir="${INFRA}" output -raw "$1"; }
PROJECT=$(tf codebuild_project)
SOURCE=$(tf codebuild_source_location)
LOG_GROUP=$(tf codebuild_log_group)
TAG_ARGS=()
[[ -n "${1:-}" ]] && TAG_ARGS=(--environment-variables-override "name=IMAGE_TAG,value=$1,type=PLAINTEXT")

ZIP=$(mktemp -d)/source.zip
echo "Packaging ${REPO_ROOT} -> ${ZIP}"
( cd "${REPO_ROOT}" && zip -qr "${ZIP}" . \
    -x '.git/*' '*/.git/*' '*/node_modules/*' '*/.terraform/*' '*.tfstate*' '*/cdk.out/*' \
       '*/__pycache__/*' '*/.venv/*' '*/output/*' '*.mp4' '*.MOV' '*.mov' )
ls -lh "${ZIP}" | awk '{print "  " $5}'
aws s3 cp --only-show-errors "${ZIP}" "${SOURCE}"
rm -f "${ZIP}"

BUILD_ID=$(aws codebuild start-build --project-name "${PROJECT}" ${TAG_ARGS[@]+"${TAG_ARGS[@]}"} --query build.id --output text)
echo "Started ${BUILD_ID}"
echo "  logs:   aws logs tail ${LOG_GROUP} --follow --region ${AWS_REGION}"
echo "  status: aws codebuild batch-get-builds --ids ${BUILD_ID} --query 'builds[0].[buildStatus,currentPhase]' --region ${AWS_REGION}"

if [[ "${WAIT}" == true ]]; then
  while :; do
    s=$(aws codebuild batch-get-builds --ids "${BUILD_ID}" --query 'builds[0].buildStatus' --output text 2>/dev/null || echo UNKNOWN)
    [[ "$s" == IN_PROGRESS || "$s" == UNKNOWN ]] || break
    sleep 120
  done
  echo "Build ${s}"
  [[ "$s" == SUCCEEDED ]]
fi
