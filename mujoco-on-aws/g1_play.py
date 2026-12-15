"""Play a trained G1 walking policy in the MuJoCo viewer.

Usage: python g1_play.py --log-dir <run-directory> [--ckpt N] [--seconds 60]
The policy runs on one MuJoCo Warp world; the viewer shows that world and its camera follows the robot.
"""

import argparse
import glob
import os
import pickle
import re
import time

import mujoco
import mujoco.viewer
import torch
from rsl_rl.runners import OnPolicyRunner

from g1_env import G1Env


def latest_checkpoint(log_dir):
    paths = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if not paths:
        raise SystemExit(f"No model_*.pt checkpoint found in {log_dir}")
    return max(paths, key=lambda p: int(re.search(r"model_(\d+)\.pt$", p).group(1)))


def load_env_and_policy(log_dir, ckpt=None):
    with open(os.path.join(log_dir, "cfgs.pkl"), "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)[:5]
    reward_cfg["reward_scales"] = {}
    # Walk straight ahead at a fixed speed so the gait is easy to judge.
    command_cfg["lin_vel_x_range"] = [0.5, 0.5]
    command_cfg["lin_vel_y_range"] = [0.0, 0.0]
    command_cfg["ang_vel_range"] = [0.0, 0.0]
    env = G1Env(num_envs=1, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg, command_cfg=command_cfg)
    path = os.path.join(log_dir, f"model_{ckpt}.pt") if ckpt is not None else latest_checkpoint(log_dir)
    print(f"Loading {path}", flush=True)
    runner = OnPolicyRunner(env, train_cfg, log_dir, device=str(env.device))
    runner.load(path)
    return env, runner.get_inference_policy(device=str(env.device))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--ckpt", type=int, default=None, help="Checkpoint iteration; default is the latest")
    parser.add_argument("--seconds", type=float, default=60.0, help="Wall-clock run time")
    args = parser.parse_args()

    env, policy = load_env_and_policy(args.log_dir, args.ckpt)
    model, data = env.mjm, mujoco.MjData(env.mjm)
    obs = env.reset()
    end = time.time() + args.seconds
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("pelvis").id
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -15.0, 135.0
        with torch.no_grad():
            while viewer.is_running() and time.time() < end:
                tick = time.time()
                obs, _, _, _ = env.step(policy(obs))
                data.qpos[:] = env.qpos[0].cpu().numpy()
                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(max(0.0, env.dt - (time.time() - tick)))  # real time


if __name__ == "__main__":
    main()
