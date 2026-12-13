"""Print the Genesis environment versions and confirm the GPU and G1 model are usable."""

import os
from importlib import metadata

import torch

G1_MJCF = os.environ.get("G1_MJCF", os.path.expanduser("~/genesis/assets/unitree_g1/g1.xml"))

for package in ("genesis-world", "rsl-rl-lib", "torch"):
    print(f"{package:14} {metadata.version(package)}")
print(f"{'CUDA':14} {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU'})")
print(f"{'G1 model':14} {'found' if os.path.isfile(G1_MJCF) else 'MISSING'} ({G1_MJCF})")
