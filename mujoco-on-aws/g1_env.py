"""Unitree G1 flat-terrain velocity-tracking environment on MuJoCo Warp, for RSL-RL.

Same task as genesis-on-aws/g1_env.py (observations, actions, rewards), simulated with
MuJoCo Warp: thousands of MuJoCo worlds stepped in parallel on the GPU. The model is
MuJoCo Menagerie's unitree_g1/scene_mjx.xml, which uses simplified collision geometry and
position actuators tuned for GPU simulation. The policy drives the 12 leg joints; the
waist and arms hold the 'knees_bent' keyframe pose.
"""

import math
import os

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp
from tensordict import TensorDict

G1_SCENE = os.environ.get("G1_SCENE", os.path.expanduser("~/mujoco/assets/unitree_g1/scene_mjx.xml"))
KEYFRAME = "knees_bent"

LEG_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]


def get_cfgs():
    env_cfg = {
        "num_actions": len(LEG_JOINTS),
        "termination_if_tilt_greater_than": 30,  # degree, roll or pitch
        "termination_if_base_below": 0.45,  # m
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
        "control_dt": 0.02,  # 50 Hz policy; the model steps at 0.004 s
    }
    obs_cfg = {"obs_scales": {"lin_vel": 2.0, "ang_vel": 0.25, "dof_pos": 1.0, "dof_vel": 0.05}}
    reward_cfg = {
        "tracking_sigma": 0.25,
        "base_height_target": 0.74,
        "reward_scales": {
            "tracking_lin_vel": 1.0,
            "tracking_ang_vel": 0.5,
            "lin_vel_z": -2.0,
            "base_height": -10.0,
            "orientation": -1.0,
            "action_rate": -0.01,
            "similar_to_default": -0.1,
            "alive": 0.5,
        },
    }
    command_cfg = {
        "num_commands": 3,
        "lin_vel_x_range": [0.0, 0.8],
        "lin_vel_y_range": [0.0, 0.0],
        "ang_vel_range": [-0.5, 0.5],
    }
    return env_cfg, obs_cfg, reward_cfg, command_cfg


def quat_rotate_inverse(q, v):
    """Rotate vectors v (N,3) by the inverse of unit quaternions q (N,4) in (w, x, y, z) order."""
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=1)
    return v - w * t + torch.cross(xyz, t, dim=1)


def load_model():
    mjm = mujoco.MjModel.from_xml_path(G1_SCENE)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_resetDataKeyframe(mjm, mjd, mjm.key(KEYFRAME).id)
    mujoco.mj_forward(mjm, mjd)
    return mjm, mjd


class G1Env:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, device=None):
        self.num_envs = num_envs
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.cfg = env_cfg
        self.env_cfg, self.obs_cfg, self.reward_cfg, self.command_cfg = env_cfg, obs_cfg, reward_cfg, command_cfg
        self.simulate_action_latency = env_cfg["simulate_action_latency"]
        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]

        wp.init()
        self.wp_device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.mjm, self.mjd = load_model()
        self.dt = env_cfg["control_dt"]
        self.decimation = max(1, round(self.dt / self.mjm.opt.timestep))
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        with wp.ScopedDevice(self.wp_device):
            self.m = mjw.put_model(self.mjm)
            self.d = mjw.put_data(self.mjm, self.mjd, nworld=num_envs, nconmax=32, njmax=256)
            self.m.opt.warn_overflow = 0
        # Torch views share memory with the MuJoCo Warp state, so writes go straight to the simulator.
        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.device = self.qpos.device

        # On the GPU, record the physics substeps once as a CUDA graph and replay it each step.
        self.graph = None
        if self.device.type == "cuda":
            with wp.ScopedDevice(self.wp_device):
                mjw.step(self.m, self.d)  # compile kernels outside the capture
                with wp.ScopedCapture() as capture:
                    for _ in range(self.decimation):
                        mjw.step(self.m, self.d)
                self.graph = capture.graph

        mjm = self.mjm
        f = dict(dtype=torch.float32, device=self.device)
        jnt = [mjm.joint(n) for n in LEG_JOINTS]
        self.leg_qpos_idx = torch.tensor([int(j.qposadr[0]) for j in jnt], device=self.device)
        self.leg_qvel_idx = torch.tensor([int(j.dofadr[0]) for j in jnt], device=self.device)
        self.leg_ctrl_idx = torch.tensor([mjm.actuator(n).id for n in LEG_JOINTS], device=self.device)
        key = mjm.key(KEYFRAME)
        self.init_qpos = torch.tensor(key.qpos, **f)
        self.init_ctrl = torch.tensor(key.ctrl, **f)
        self.default_dof_pos = self.init_qpos[self.leg_qpos_idx]
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], **f)

        n, a = num_envs, self.num_actions
        self.base_pos = torch.zeros((n, 3), **f)
        self.base_quat = torch.zeros((n, 4), **f)
        self.base_lin_vel = torch.zeros((n, 3), **f)
        self.base_ang_vel = torch.zeros((n, 3), **f)
        self.projected_gravity = torch.zeros((n, 3), **f)
        self.dof_pos = torch.zeros((n, a), **f)
        self.dof_vel = torch.zeros((n, a), **f)
        self.actions = torch.zeros((n, a), **f)
        self.last_actions = torch.zeros((n, a), **f)
        self.rew_buf = torch.zeros((n,), **f)
        self.reset_buf = torch.ones((n,), dtype=torch.bool, device=self.device)
        self.episode_length_buf = torch.zeros((n,), dtype=torch.int32, device=self.device)
        self.commands = torch.zeros((n, self.num_commands), **f)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]], **f
        )
        self.commands_limits = tuple(
            torch.tensor(v, **f)
            for v in zip(command_cfg["lin_vel_x_range"], command_cfg["lin_vel_y_range"], command_cfg["ang_vel_range"])
        )
        self.extras = dict()

        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((n,), **f)

        self.reset()

    # Simulation
    def _physics_step(self):
        with wp.ScopedDevice(self.wp_device):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                for _ in range(self.decimation):
                    mjw.step(self.m, self.d)

    def _read_state(self):
        self.base_pos = self.qpos[:, 0:3].clone()
        self.base_quat = self.qpos[:, 3:7].clone()
        # Free-joint linear velocity is in the world frame; angular velocity is in the body frame.
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.qvel[:, 0:3])
        self.base_ang_vel = self.qvel[:, 3:6].clone()
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.global_gravity.expand(self.num_envs, 3))
        self.dof_pos = self.qpos[:, self.leg_qpos_idx]
        self.dof_vel = self.qvel[:, self.leg_qvel_idx]

    def _resample_commands(self, envs_idx):
        lower, upper = self.commands_limits
        commands = (upper - lower) * torch.rand((self.num_envs, self.num_commands), device=self.device) + lower
        if envs_idx is None:
            self.commands.copy_(commands)
        else:
            torch.where(envs_idx[:, None], commands, self.commands, out=self.commands)

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        self.ctrl[:, self.leg_ctrl_idx] = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self._physics_step()

        self.episode_length_buf += 1
        self._read_state()

        self.rew_buf.zero_()
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        self._resample_commands(self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0)

        max_tilt = math.sin(math.radians(self.env_cfg["termination_if_tilt_greater_than"]))
        self.reset_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= torch.abs(self.projected_gravity[:, 0]) > max_tilt
        self.reset_buf |= torch.abs(self.projected_gravity[:, 1]) > max_tilt
        self.reset_buf |= self.base_pos[:, 2] < self.env_cfg["termination_if_base_below"]
        self.reset_buf |= ~torch.isfinite(self.qpos).all(dim=1)
        self.extras["time_outs"] = (self.episode_length_buf > self.max_episode_length).to(torch.float32)

        self._reset_idx(self.reset_buf)
        self._update_observation()
        self.last_actions.copy_(self.actions)
        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    def _reset_idx(self, envs_idx=None):
        if envs_idx is None:
            self.qpos.copy_(self.init_qpos.expand_as(self.qpos))
            self.qvel.zero_()
            self.ctrl.copy_(self.init_ctrl.expand_as(self.ctrl))
            for buf in (self.actions, self.last_actions):
                buf.zero_()
            self.episode_length_buf.zero_()
            self.reset_buf.fill_(True)
        else:
            mask = envs_idx[:, None]
            torch.where(mask, self.init_qpos, self.qpos, out=self.qpos)
            self.qvel.masked_fill_(mask, 0.0)
            torch.where(mask, self.init_ctrl, self.ctrl, out=self.ctrl)
            for buf in (self.actions, self.last_actions):
                buf.masked_fill_(mask, 0.0)
            self.episode_length_buf.masked_fill_(envs_idx, 0)

        n_reset = self.num_envs if envs_idx is None else envs_idx.sum()
        self.extras["episode"] = {}
        for key, value in self.episode_sums.items():
            if envs_idx is None:
                mean = value.mean()
                value.zero_()
            else:
                mean = torch.where(n_reset > 0, value[envs_idx].sum() / n_reset, 0.0)
                value.masked_fill_(envs_idx, 0.0)
            self.extras["episode"]["rew_" + key] = mean / self.env_cfg["episode_length_s"]
        self._resample_commands(envs_idx)

    def _update_observation(self):
        self.obs_buf = torch.cat(
            (
                self.base_ang_vel * self.obs_scales["ang_vel"],  # 3
                self.projected_gravity,  # 3
                self.commands * self.commands_scale,  # 3
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],  # 12
                self.dof_vel * self.obs_scales["dof_vel"],  # 12
                self.actions,  # 12
            ),
            dim=-1,
        )

    def reset(self):
        self._reset_idx()
        self._read_state()
        self._update_observation()
        return self.get_observations()

    # Rewards (same terms as the Genesis G1 task)
    def _reward_tracking_lin_vel(self):
        error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-error / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-error / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_base_height(self):
        return torch.square(self.base_pos[:, 2] - self.reward_cfg["base_height_target"])

    def _reward_orientation(self):
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self):
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_alive(self):
        return torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
