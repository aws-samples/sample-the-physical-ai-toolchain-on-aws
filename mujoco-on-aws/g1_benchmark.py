"""Measure headless MuJoCo Warp throughput for N parallel Unitree G1 worlds.

Usage: python g1_benchmark.py <num_envs> [--steps 200]
"""

import argparse
import time

import mujoco_warp as mjw
import warp as wp

from g1_env import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("num_envs", type=int)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    wp.config.quiet = True
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    mjm, mjd = load_model()

    start = time.time()
    with wp.ScopedDevice(device):
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=args.num_envs, nconmax=32, njmax=256)
        m.opt.warn_overflow = 0
        mjw.step(m, d)  # compile the kernels
        wp.synchronize()
        print(f"BUILD  n_envs={args.num_envs} dofs={mjm.nv} {time.time() - start:.1f} s", flush=True)

        graph = None
        if device != "cpu":
            with wp.ScopedCapture() as capture:
                mjw.step(m, d)
            graph = capture.graph
        start = time.time()
        for _ in range(args.steps):
            if graph is not None:
                wp.capture_launch(graph)
            else:
                mjw.step(m, d)
        wp.synchronize()
    elapsed = time.time() - start
    print(f"STEP   n_envs={args.num_envs} {args.steps / elapsed:.1f} steps/s  "
          f"{args.steps * args.num_envs / elapsed:,.0f} env-steps/s", flush=True)


if __name__ == "__main__":
    main()
