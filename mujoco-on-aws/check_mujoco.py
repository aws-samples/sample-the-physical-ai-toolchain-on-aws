"""Print MuJoCo environment versions and confirm the GPU, MuJoCo Warp and the G1 model are usable."""

import os
from importlib import metadata

import torch

G1_SCENE = os.environ.get("G1_SCENE", os.path.expanduser("~/mujoco/assets/unitree_g1/scene_mjx.xml"))

for package in ("mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "torch"):
    print(f"{package:14} {metadata.version(package)}")
print(f"{'CUDA':14} {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU'})")

import contextlib  # noqa: E402
import io  # noqa: E402

import warp as wp  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):  # hide Warp's startup banner
    wp.init()
print(f"{'Warp GPU':14} {wp.is_cuda_available()} ({', '.join(str(d) for d in wp.get_cuda_devices()) or 'none'})")
print(f"{'G1 model':14} {'found' if os.path.isfile(G1_SCENE) else 'MISSING'} ({G1_SCENE})")
