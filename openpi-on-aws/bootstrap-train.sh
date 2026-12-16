#!/usr/bin/env bash
# Run the openpi Batch job on a plain Ubuntu image: install openpi, then run batch-train.sh.
# Use it when the physical-ai/openpi image is not built yet; the job then takes about 10 minutes longer.
# Job command: ["bash","-c","apt-get update -qq && apt-get install -y -qq git ca-certificates >/dev/null &&
#   git clone -q --depth 1 --branch development <toolchain repo URL> /opt/toolchain &&
#   bash /opt/toolchain/openpi-on-aws/bootstrap-train.sh"]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T0=$(date +%s)
bash "$HERE/install-openpi.sh"
mkdir -p /opt/openpi-on-aws
cp "$HERE/pi_config.py" "$HERE/pi_train.py" "$HERE/batch-train.sh" /opt/openpi-on-aws/
echo "Bootstrap complete in $(( $(date +%s) - T0 )) s"

export PATH="/opt/openpi/.venv/bin:$PATH" OPENPI_HOME=/opt/openpi
exec bash /opt/openpi-on-aws/batch-train.sh
