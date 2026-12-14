"""Record a trained G1 policy (walk or pick) headlessly to an animated GIF.

Usage: python g1_record.py --log-dir <run-directory> --out <file.gif> [--seconds 8] [--fps 25]
For walking, the camera follows the robot from the side and front.
"""

import argparse
import os
import pickle

import numpy as np
import torch
from PIL import Image
from rsl_rl.runners import OnPolicyRunner

import genesis as gs

import g1_env
import g1_pick_env
from g1_play import latest_checkpoint

ENV_CLASSES = {"walk": g1_env.G1Env, "pick": g1_pick_env.G1PickEnv}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seconds", type=float, default=8.0, help="simulated time to record")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    with open(os.path.join(args.log_dir, "cfgs.pkl"), "rb") as f:
        saved = pickle.load(f)
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = saved[:5]
    task = saved[5] if len(saved) > 5 else "walk"
    reward_cfg["reward_scales"] = {}
    if task == "walk":
        command_cfg["lin_vel_x_range"] = [0.5, 0.5]
        command_cfg["lin_vel_y_range"] = [0.0, 0.0]
        command_cfg["ang_vel_range"] = [0.0, 0.0]

    # The env classes build their scene in __init__; add the recording camera just before build.
    cams = []
    original_build = gs.Scene.build

    def build_with_camera(scene, *a, **k):
        cams.append(scene.add_camera(res=(args.width, args.height), pos=(2.5, -2.5, 1.5),
                                     lookat=(0.0, 0.0, 0.7), fov=40, GUI=False))
        return original_build(scene, *a, **k)

    gs.Scene.build = build_with_camera
    gs.init(backend=gs.gpu, logging_level="warning")
    env = ENV_CLASSES[task](num_envs=1, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg,
                            command_cfg=command_cfg, show_viewer=False)
    gs.Scene.build = original_build
    cam = cams[0]
    if task == "pick":
        cam.set_pose(pos=(1.1, -1.1, 1.3), lookat=(0.35, -0.12, 0.8))  # in front of the wall at x=1.25

    ckpt = latest_checkpoint(args.log_dir)
    print(f"Task: {task}  checkpoint: {ckpt}", flush=True)
    runner = OnPolicyRunner(env, train_cfg, args.log_dir, device=gs.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=gs.device)

    steps = int(args.seconds / env.dt)
    every = max(1, round(1.0 / (args.fps * env.dt)))
    frames = []
    obs = env.reset()
    with torch.no_grad():
        for i in range(steps):
            obs, _, _, _ = env.step(policy(obs))
            if i % every:
                continue
            if task == "walk":
                p = env.base_pos[0].cpu().numpy()
                cam.set_pose(pos=(p[0] + 1.6, p[1] - 2.4, 1.3), lookat=(p[0], p[1], 0.6))
            rgb = cam.render(rgb=True)[0]
            frames.append(Image.fromarray(np.asarray(rgb, np.uint8)[..., :3]))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(1000 * every * env.dt), optimize=True)
    print(f"Saved {len(frames)} frames to {args.out}", flush=True)


if __name__ == "__main__":
    main()
