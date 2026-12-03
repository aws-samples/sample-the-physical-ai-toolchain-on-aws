#!/usr/bin/env bash
# Deploys the Real2Sim stack (ECR, CodeBuild, S3, Deadline Cloud farm/queue/fleet), adds the
# SimFoundry queue environment to the queue, and optionally starts the image build.
#
#   ./deploy.sh <path-to-deadline-cloud-samples-checkout> [--build]
#
# Environment: AWS_REGION (default us-west-2), STACK_NAME (default real2sim),
# MAX_WORKERS (default 4). The fleet can't be created while MAX_WORKERS exceeds the account's
# Deadline Cloud "OnDemand G instance GPUs per region" quota (L-5D6BA491), which is 0 in new
# accounts. Deploy with MAX_WORKERS=0 while the increase is pending, then rerun with 4.
#
# Optional Deadline Cloud monitor: IDC_INSTANCE_ARN (IAM Identity Center instance ARN) creates the
# monitor (name MONITOR_NAME, default real2sim); MONITOR_USER (an Identity Center user name) is added
# to the farm as Owner so the farm shows up in the monitor. Later runs without IDC_INSTANCE_ARN keep
# the monitor, because `cloudformation deploy` reuses parameter values that aren't overridden.
set -euo pipefail
MAX_WORKERS=${MAX_WORKERS:-4}
OVERRIDES=("MaxWorkerCount=$MAX_WORKERS")
[ -n "${IDC_INSTANCE_ARN:-}" ] && OVERRIDES+=("IdentityCenterInstanceArn=$IDC_INSTANCE_ARN" "MonitorName=${MONITOR_NAME:-real2sim}")

SAMPLES=${1:?usage: deploy.sh <deadline-cloud-samples checkout at PR 347> [--build]}
START_BUILD=${2:-}
export AWS_REGION=${AWS_REGION:-us-west-2}
STACK_NAME=${STACK_NAME:-real2sim}
HERE=$(cd "$(dirname "$0")" && pwd)
QUEUE_ENV="$SAMPLES/containers/simfoundry/full_pipeline/queue_environment.yaml"
[ -f "$QUEUE_ENV" ] || { echo "not found: $QUEUE_ENV (check out PR 347 first)"; exit 1; }

echo "Account: $(aws sts get-caller-identity --query Account --output text)  Region: $AWS_REGION  Stack: $STACK_NAME"

aws cloudformation deploy \
  --stack-name "$STACK_NAME" \
  --template-file "$HERE/real2sim-stack.yaml" \
  --capabilities CAPABILITY_IAM \
  --tags project=real2sim \
  --parameter-overrides "${OVERRIDES[@]}" \
  --disable-rollback \
  --no-fail-on-empty-changeset

out() {
  aws cloudformation describe-stacks --stack-name "$STACK_NAME" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}
FARM_ID=$(out FarmId); QUEUE_ID=$(out QueueId); FLEET_ID=$(out FleetId)

# Queue environment: create it once, update it on later runs.
QE_ID=$(aws deadline list-queue-environments --farm-id "$FARM_ID" --queue-id "$QUEUE_ID" \
  --query "environments[?name=='DockerContainer'].queueEnvironmentId | [0]" --output text)
if [ "$QE_ID" = "None" ] || [ -z "$QE_ID" ]; then
  aws deadline create-queue-environment --farm-id "$FARM_ID" --queue-id "$QUEUE_ID" \
    --priority 1 --template-type YAML --template "file://$QUEUE_ENV" >/dev/null
  echo "Created queue environment DockerContainer"
else
  aws deadline update-queue-environment --farm-id "$FARM_ID" --queue-id "$QUEUE_ID" \
    --queue-environment-id "$QE_ID" --template-type YAML --template "file://$QUEUE_ENV" >/dev/null
  echo "Updated queue environment $QE_ID"
fi

# Monitor user: add them to the farm as Owner (skipped if they already are a member).
if [ -n "${MONITOR_USER:-}" ]; then
  IDC_ARN=$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" \
    --query "Stacks[0].Parameters[?ParameterKey=='IdentityCenterInstanceArn'].ParameterValue" --output text)
  STORE_ID=$(aws sso-admin list-instances --query "Instances[?InstanceArn=='$IDC_ARN'].IdentityStoreId | [0]" --output text)
  USER_ID=$(aws identitystore get-user-id --identity-store-id "$STORE_ID" \
    --alternate-identifier "{\"UniqueAttribute\":{\"AttributePath\":\"userName\",\"AttributeValue\":\"$MONITOR_USER\"}}" \
    --query UserId --output text)
  if aws deadline list-farm-members --farm-id "$FARM_ID" --query "members[?principalId=='$USER_ID'] | [0]" --output text | grep -q "$USER_ID"; then
    echo "$MONITOR_USER is already a member of $FARM_ID"
  else
    aws deadline associate-member-to-farm --farm-id "$FARM_ID" --principal-id "$USER_ID" \
      --principal-type USER --identity-store-id "$STORE_ID" --membership-level OWNER
    echo "Added $MONITOR_USER to $FARM_ID as OWNER"
  fi
fi

if [ "$START_BUILD" = "--build" ]; then
  BUILD_ID=$(aws codebuild start-build --project-name "$(out BuildProject)" --query build.id --output text)
  echo "Started image build: $BUILD_ID"
  echo "  logs: aws logs tail $(out BuildLogGroup) --follow"
fi

cat <<EOF

FARM_ID=$FARM_ID
QUEUE_ID=$QUEUE_ID
FLEET_ID=$FLEET_ID
REGISTRY=$(out Registry)
REPO=$(out RepositoryUri | cut -d/ -f2)
MONITOR_URL=$(out MonitorUrl)

deadline config set defaults.farm_id  $FARM_ID
deadline config set defaults.queue_id $QUEUE_ID
deadline config set defaults.farm_region $AWS_REGION
${MONITOR_URL:+
Monitor: $MONITOR_URL}
EOF
