"""Record a trained G1 walking policy headlessly to an animated GIF with the MuJoCo renderer.

Usage: python g1_record.py --log-dir <run-directory> --out <file.gif> [--seconds 8] [--fps 25]
"""

import argparse
import os

import mujoco
import torch
from PIL import Image

from g1_play import load_env_and_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seconds", type=float, default=8.0, help="simulated time to record")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    env, policy = load_env_and_policy(args.log_dir)
    model, data = env.mjm, mujoco.MjData(env.mjm)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = model.body("pelvis").id
    cam.distance, cam.elevation, cam.azimuth = 3.0, -15.0, 135.0

    every = max(1, round(1.0 / (args.fps * env.dt)))
    frames = []
    obs = env.reset()
    with torch.no_grad():
        for i in range(int(args.seconds / env.dt)):
            obs, _, _, _ = env.step(policy(obs))
            if i % every:
                continue
            data.qpos[:] = env.qpos[0].cpu().numpy()
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(1000 * every * env.dt), optimize=True)
    print(f"Saved {len(frames)} frames to {args.out}", flush=True)


if __name__ == "__main__":
    main()
