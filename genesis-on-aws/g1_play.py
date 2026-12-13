"""Play a trained G1 policy (walk or pick) in the Genesis viewer.

Usage: python g1_play.py --log-dir <run-directory> [--ckpt N] [--seconds 60]
The run directory holds cfgs.pkl and model_<N>.pt files written by g1_train.py.
"""

import argparse
import glob
import os
import pickle
import re
import time

import torch
from rsl_rl.runners import OnPolicyRunner

import genesis as gs

import g1_env
import g1_pick_env

ENV_CLASSES = {"walk": g1_env.G1Env, "pick": g1_pick_env.G1PickEnv}


def latest_checkpoint(log_dir):
    paths = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if not paths:
        raise SystemExit(f"No model_*.pt checkpoint found in {log_dir}")
    return max(paths, key=lambda p: int(re.search(r"model_(\d+)\.pt$", p).group(1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--ckpt", type=int, default=None, help="Checkpoint iteration; default is the latest")
    parser.add_argument("--seconds", type=float, default=60.0, help="Wall-clock run time")
    args = parser.parse_args()

    with open(os.path.join(args.log_dir, "cfgs.pkl"), "rb") as f:
        saved = pickle.load(f)
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = saved[:5]
    task = saved[5] if len(saved) > 5 else "walk"
    reward_cfg["reward_scales"] = {}
    if task == "walk":
        # Walk straight ahead at a fixed speed so the gait is easy to judge.
        command_cfg["lin_vel_x_range"] = [0.5, 0.5]
        command_cfg["lin_vel_y_range"] = [0.0, 0.0]
        command_cfg["ang_vel_range"] = [0.0, 0.0]
    print(f"Task: {task}", flush=True)

    gs.init(backend=gs.gpu, logging_level="warning")
    env = ENV_CLASSES[task](num_envs=1, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg,
                command_cfg=command_cfg, show_viewer=True)

    ckpt = os.path.join(args.log_dir, f"model_{args.ckpt}.pt") if args.ckpt is not None else latest_checkpoint(args.log_dir)
    print(f"Loading {ckpt}", flush=True)
    runner = OnPolicyRunner(env, train_cfg, args.log_dir, device=gs.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=gs.device)

    obs = env.reset()
    end = time.time() + args.seconds
    try:
        with torch.no_grad():
            while time.time() < end:
                obs, _, _, _ = env.step(policy(obs))
    except Exception as exc:  # closing the viewer window ends the loop
        print("Viewer closed:", exc)


if __name__ == "__main__":
    main()
