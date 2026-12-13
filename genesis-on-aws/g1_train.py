"""Train a Unitree G1 policy headlessly with Genesis World and RSL-RL PPO.

Tasks: walk (flat-terrain velocity tracking) and pick (fixed-base right-arm pick and lift).

Adapted from the Genesis Go2 locomotion example (examples/locomotion/go2_train.py, Apache 2.0).
Writes cfgs.pkl, model_<N>.pt checkpoints and TensorBoard events to --log-dir.
"""

import argparse
import os
import pickle
import shutil
import time

from rsl_rl.runners import OnPolicyRunner

import genesis as gs

import g1_env
import g1_pick_env

TASKS = {
    "walk": ("G1 flat-terrain walking (Genesis)", g1_env.G1Env, g1_env.get_cfgs, "g1-walking"),
    "pick": ("G1 fixed-base pick and lift (Genesis)", g1_pick_env.G1PickEnv, g1_pick_env.get_cfgs, "g1-pick"),
}


def get_train_cfg(exp_name):
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu"},
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "num_steps_per_env": 24,
        "save_interval": 100,
        "run_name": exp_name,
        "logger": "tensorboard",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), default=os.environ.get("TASK", "walk"))
    parser.add_argument("-e", "--exp-name", default=os.environ.get("EXP_NAME"))
    parser.add_argument("-b", "--num-envs", type=int, default=int(os.environ.get("NUM_ENVS", 4096)))
    parser.add_argument("--max-iterations", type=int, default=int(os.environ.get("MAX_ITERATIONS", 101)))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", 1)))
    parser.add_argument("--log-dir", default=None, help="Default: logs/<exp-name>")
    args = parser.parse_args()

    title, env_class, get_cfgs, default_exp = TASKS[args.task]
    args.exp_name = args.exp_name or default_exp
    log_dir = args.log_dir or f"logs/{args.exp_name}"
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name)

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    with open(f"{log_dir}/cfgs.pkl", "wb") as f:
        pickle.dump([env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg, args.task], f)

    print(f"Task:           {title}", flush=True)
    print(f"Num envs:       {args.num_envs}", flush=True)
    print(f"Max iterations: {args.max_iterations}", flush=True)
    print(f"Log dir:        {log_dir}", flush=True)

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=args.seed, performance_mode=True)

    start = time.time()
    env = env_class(num_envs=args.num_envs, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg, command_cfg=command_cfg)
    print(f"Scene build:    {time.time() - start:.1f} s", flush=True)

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    start = time.time()
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    print(f"Training complete in {time.time() - start:.1f} s. Checkpoints saved to {log_dir}", flush=True)


if __name__ == "__main__":
    main()
