#!/usr/bin/env bash
# Install MuJoCo and MuJoCo Warp on the Amazon DCV workstation.
# Creates ~/mujoco/.venv (Python 3.12, uv), installs PyTorch cu128 and the pinned packages,
# and downloads the Unitree G1 model. Safe to run again: finished steps are skipped.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MUJOCO_HOME="${MUJOCO_HOME:-$HOME/mujoco}"
VENV="$MUJOCO_HOME/.venv"
TORCH_VERSION="2.11.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

mkdir -p "$MUJOCO_HOME"

# uv installs Python environments without sudo; the workstation has no python3.12-venv package.
if ! command -v uv >/dev/null 2>&1; then
  if [[ ! -x "$HOME/.local/bin/uv" ]]; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  uv venv --python 3.12 "$VENV"
fi

if "$VENV/bin/python" -c "import mujoco, mujoco_warp, rsl_rl, torch" >/dev/null 2>&1; then
  echo "MuJoCo packages already installed in $VENV"
else
  echo "Installing PyTorch ${TORCH_VERSION} (CUDA 12.8), MuJoCo and MuJoCo Warp. This takes a few minutes..."
  uv pip install --python "$VENV/bin/python" "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX"
  uv pip install --python "$VENV/bin/python" -r "$SCRIPT_DIR/requirements.txt"
fi

bash "$SCRIPT_DIR/fetch-g1-assets.sh" "$MUJOCO_HOME/assets"

echo
echo "MuJoCo setup complete."
echo "  Activate:  source $VENV/bin/activate"
echo "  G1 scene:  $MUJOCO_HOME/assets/unitree_g1/scene_mjx.xml"
