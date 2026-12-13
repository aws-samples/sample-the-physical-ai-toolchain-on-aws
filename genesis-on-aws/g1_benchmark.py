"""Measure headless Genesis simulation throughput for N parallel Unitree G1 environments.

Usage: python g1_benchmark.py <num_envs> [--steps 200]
"""

import argparse
import time

import torch

import genesis as gs

from g1_env import G1_MJCF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("num_envs", type=int)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    gs.init(backend=gs.gpu, logging_level="warning")
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.02, substeps=2), show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    g1 = scene.add_entity(gs.morphs.MJCF(file=G1_MJCF, pos=(0.0, 0.0, 0.78)))

    start = time.time()
    scene.build(n_envs=args.num_envs)
    print(f"BUILD  n_envs={args.num_envs} dofs={g1.n_dofs} {time.time() - start:.1f} s", flush=True)

    for _ in range(20):  # warm-up
        scene.step()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(args.steps):
        scene.step()
    torch.cuda.synchronize()
    elapsed = time.time() - start
    print(f"STEP   n_envs={args.num_envs} {args.steps / elapsed:.1f} steps/s  "
          f"{args.steps * args.num_envs / elapsed:,.0f} env-steps/s", flush=True)


if __name__ == "__main__":
    main()
