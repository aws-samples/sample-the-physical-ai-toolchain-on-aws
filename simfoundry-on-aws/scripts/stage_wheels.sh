#!/usr/bin/env bash
# Stage the wheels the image build can't download from AWS (bpy 4.0; see
# containers/simfoundry/wheels/README.md): download each one listed in SHA256SUMS from its upstream URL,
# check it, and upload it to the component bucket. Run it once per bucket, from a workstation.
#
#   AWS_REGION=us-west-2 simfoundry-on-aws/scripts/stage_wheels.sh
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WHEELS="${REPO_ROOT}/containers/simfoundry/wheels"
: "${AWS_REGION:?set AWS_REGION to the region simfoundry-on-aws/infra was applied in}"
DEST=$(terraform -chdir="${REPO_ROOT}/simfoundry-on-aws/infra" output -raw wheels_s3_uri)

# Upstream URL of each wheel in SHA256SUMS (a case, not an associative array: macOS bash is 3.2).
url_for() {
  case "$1" in
    bpy-4.0.0-cp310-cp310-manylinux_2_28_x86_64.whl) echo "https://download.blender.org/pypi/bpy/$1" ;;
    *) echo "no URL for $1" >&2; return 1 ;;
  esac
}
sha() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

cd "${WHEELS}"
while read -r want file; do
  [[ -z "${file:-}" ]] && continue
  if [[ ! -f "${file}" ]]; then
    echo "Downloading ${file}"
    curl -fSL --retry 3 -o "${file}.part" "$(url_for "${file}")" && mv "${file}.part" "${file}"
  fi
  got=$(sha "${file}" | cut -d' ' -f1)
  [[ "${got}" == "${want}" ]] || { echo "sha256 mismatch for ${file}: ${got}" >&2; exit 1; }
  echo "OK ${file}"
done < SHA256SUMS
aws s3 cp --recursive --only-show-errors . "${DEST}" --exclude "*" --include "*.whl"
aws s3 ls "${DEST}"
