#!/usr/bin/env bash
# Install openpi at a pinned commit into /opt/openpi with uv, plus the AWS CLI.
# Used by the Dockerfile, and by bootstrap-train.sh when a job runs on a plain Ubuntu image.
set -euo pipefail

OPENPI_COMMIT="${OPENPI_COMMIT:-215abfb217dbac7d5f1273282331b9b1866c0479}"
export DEBIAN_FRONTEND=noninteractive
export PATH="/root/.local/bin:$PATH" UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/openpi/.venv

apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  ca-certificates curl git git-lfs build-essential clang linux-headers-generic libgl1 libglib2.0-0 >/dev/null
rm -rf /var/lib/apt/lists/*

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

[[ -d /opt/openpi/.git ]] || git clone -q https://github.com/Physical-Intelligence/openpi.git /opt/openpi
git -C /opt/openpi checkout -q "$OPENPI_COMMIT"
cd /opt/openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11.9 --frozen --no-dev
uv pip install --python /opt/openpi/.venv/bin/python awscli
echo "openpi $(git -C /opt/openpi rev-parse --short HEAD) installed in /opt/openpi/.venv"
