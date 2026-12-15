#!/usr/bin/env bash
# Download the Unitree G1 MJCF model and meshes from MuJoCo Menagerie at a pinned commit.
# Usage: fetch-g1-assets.sh <destination-directory>
# Result: <destination-directory>/unitree_g1/g1.xml
set -euo pipefail

DEST="${1:?usage: fetch-g1-assets.sh <destination-directory>}"
MENAGERIE_URL="https://github.com/google-deepmind/mujoco_menagerie.git"
MENAGERIE_COMMIT="526cc497b73413ecd990200b926be9357c6e6b26"

if [[ -f "$DEST/unitree_g1/g1.xml" ]]; then
  echo "G1 assets already present: $DEST/unitree_g1/g1.xml"
  exit 0
fi

mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" remote add origin "$MENAGERIE_URL" 2>/dev/null || true
git -C "$DEST" sparse-checkout set unitree_g1
git -C "$DEST" fetch -q --depth 1 --filter=blob:none origin "$MENAGERIE_COMMIT"
git -C "$DEST" checkout -q FETCH_HEAD

test -f "$DEST/unitree_g1/g1.xml"
echo "G1 assets ready: $DEST/unitree_g1/g1.xml"
