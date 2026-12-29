#!/bin/bash
# NOTE: intentionally NOT `set -e`. Under errexit the simulation or upload failing
# would exit the script before the failure metric is emitted, so JobFailed could
# never fire (PR #17 F001). Critical steps below handle their own exit codes.
set -uo pipefail

# Validate required environment variables
if [ -z "${S3_BUCKET:-}" ]; then
    echo "ERROR: S3_BUCKET environment variable is not set" >&2
    exit 1
fi

JOB_INDEX=${AWS_BATCH_JOB_ARRAY_INDEX:-0}
# Validate JOB_INDEX is a non-negative integer before it is used in S3 paths
# and the run ID, closing off shell-metacharacter / path-traversal injection.
if ! [[ "${JOB_INDEX}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: JOB_INDEX is not a valid integer: ${JOB_INDEX}" >&2
    exit 1
fi

# Results are keyed by the Batch job id, not a wall-clock second (PR #17 F024).
# Two runs that start in the same second previously shared a RUN_ID and
# interleaved/overwrote each other's results. An array child's id is
# "<arrayJobId>:<index>"; strip the ":index" so a sweep groups under one prefix.
JOB_ID="${AWS_BATCH_JOB_ID:-local}"
JOB_ID_BASE="${JOB_ID%%:*}"
if ! [[ "${JOB_ID_BASE}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "ERROR: unexpected AWS_BATCH_JOB_ID: ${JOB_ID}" >&2
    exit 1
fi

IS_ARRAY=0
[ -n "${AWS_BATCH_JOB_ARRAY_INDEX:-}" ] && IS_ARRAY=1

RUN_ID="${JOB_ID_BASE}/${JOB_INDEX}"
RESULT_DIR="/tmp/results/${JOB_ID_BASE}-${JOB_INDEX}"
S3_RESULT_PREFIX="results/${JOB_ID_BASE}/${JOB_INDEX}"
START_TIME=$(date +%s)

echo "=== Isaac Sim Batch Job ==="
echo "Run ID: ${RUN_ID}"
echo "S3 Bucket: ${S3_BUCKET}"

# Report job started (metric failures must never fail the run)
aws cloudwatch put-metric-data \
    --namespace "IsaacSim/Jobs" \
    --metric-name "JobStarted" \
    --dimensions "Environment=${ENVIRONMENT:-unknown}" \
    --value 1 \
    --unit Count 2>/dev/null || true

mkdir -p "${RESULT_DIR}"

# Select the config EXPLICITLY (PR #17 F010). No silent fall-through to a stale
# default: a single job uses default.yaml by design; an array child uses its
# per-sweep config. The chosen source is echoed and a fetch failure fails the run.
#   CONFIG_KEY     - exact key override (takes precedence)
#   CONFIG_PREFIX  - per-sweep prefix for array children (config_<index>.yaml)
if [ -n "${CONFIG_KEY:-}" ]; then
    CONFIG_SRC="s3://${S3_BUCKET}/${CONFIG_KEY}"
elif [ "${IS_ARRAY}" -eq 1 ] && [ -n "${CONFIG_PREFIX:-}" ]; then
    CONFIG_SRC="s3://${S3_BUCKET}/${CONFIG_PREFIX%/}/config_${JOB_INDEX}.yaml"
elif [ "${IS_ARRAY}" -eq 1 ]; then
    CONFIG_SRC="s3://${S3_BUCKET}/configs/config_${JOB_INDEX}.yaml"
else
    CONFIG_SRC="s3://${S3_BUCKET}/configs/default.yaml"
fi
echo "Config source: ${CONFIG_SRC}"
export CONFIG_SOURCE="${CONFIG_SRC}"

CONFIG_RC=0
aws s3 cp "${CONFIG_SRC}" /tmp/config.yaml || CONFIG_RC=$?

EXIT_CODE=0
if [ "${CONFIG_RC}" -ne 0 ]; then
    echo "ERROR: could not fetch config ${CONFIG_SRC} (rc=${CONFIG_RC})" >&2
    EXIT_CODE=${CONFIG_RC}
else
    # Run simulation using Isaac Sim's Python launcher.
    # Capture the exit code WITHOUT errexit so the failure path below is reachable.
    /isaac-sim/python.sh /app/simulation/run_simulation.py \
        --config /tmp/config.yaml \
        --output-dir "${RESULT_DIR}" \
        || EXIT_CODE=$?

    # Belt-and-suspenders for Isaac Sim 6.0's exit-0-on-uncaught-exception (F002):
    # the runner writes _SUCCESS only when it finishes cleanly. A missing marker
    # means the run failed even if the process reported 0.
    if [ ! -f "${RESULT_DIR}/_SUCCESS" ]; then
        echo "ERROR: success marker missing - treating run as FAILED" >&2
        [ "${EXIT_CODE}" -eq 0 ] && EXIT_CODE=1
    fi
fi

# Always attempt to upload whatever results/logs exist (partial results aid triage).
UPLOAD_RC=0
aws s3 cp "${RESULT_DIR}/" "s3://${S3_BUCKET}/${S3_RESULT_PREFIX}/" --recursive || UPLOAD_RC=$?
if [ "${UPLOAD_RC}" -ne 0 ]; then
    echo "ERROR: results upload failed (rc=${UPLOAD_RC})" >&2
    # A run whose results never reached S3 is a failure, not a success.
    [ "${EXIT_CODE}" -eq 0 ] && EXIT_CODE=${UPLOAD_RC}
fi

# Report completion metrics from the real exit code.
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

if [ "${EXIT_CODE}" -eq 0 ]; then
    aws cloudwatch put-metric-data \
        --namespace "IsaacSim/Jobs" \
        --metric-name "JobSucceeded" \
        --dimensions "Environment=${ENVIRONMENT:-unknown}" \
        --value 1 \
        --unit Count 2>/dev/null || true
else
    aws cloudwatch put-metric-data \
        --namespace "IsaacSim/Jobs" \
        --metric-name "JobFailed" \
        --dimensions "Environment=${ENVIRONMENT:-unknown}" \
        --value 1 \
        --unit Count 2>/dev/null || true
fi

# JobDuration is always published, success or failure.
aws cloudwatch put-metric-data \
    --namespace "IsaacSim/Jobs" \
    --metric-name "JobDuration" \
    --dimensions "Environment=${ENVIRONMENT:-unknown}" \
    --value ${DURATION} \
    --unit Seconds 2>/dev/null || true

echo "=== Done: ${RUN_ID} (${DURATION}s) exit=${EXIT_CODE} ==="
exit ${EXIT_CODE}
