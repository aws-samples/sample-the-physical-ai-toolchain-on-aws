"""Unitree G1 flat-terrain velocity-tracking environment for Genesis World and RSL-RL.

Adapted from the Genesis Go2 locomotion example (examples/locomotion/go2_env.py, Apache 2.0).
The policy drives the 12 leg joints; waist and arm joints are held at the default pose by PD control.
"""

import math
import os

import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat

G1_MJCF = os.environ.get("G1_MJCF", os.path.expanduser("~/genesis/assets/unitree_g1/g1.xml"))

LEG_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]

# Slightly bent knees for walking; arms follow the Menagerie "stand" keyframe. Unlisted joints use 0.
DEFAULT_JOINT_ANGLES = {
    "left_hip_pitch_joint": -0.20, "right_hip_pitch_joint": -0.20,
    "left_knee_joint": 0.42, "right_knee_joint": 0.42,
    "left_ankle_pitch_joint": -0.23, "right_ankle_pitch_joint": -0.23,
    "left_shoulder_pitch_joint": 0.20, "right_shoulder_pitch_joint": 0.20,
    "left_shoulder_roll_joint": 0.20, "right_shoulder_roll_joint": -0.20,
    "left_elbow_joint": 1.28, "right_elbow_joint": 1.28,
}

# PD gains (kp, kd) by joint-name keyword; first match wins.
PD_GAINS = [
    ("knee", 200.0, 5.0),
    ("hip", 150.0, 5.0),
    ("ankle", 40.0, 2.0),
    ("waist", 200.0, 5.0),
    ("wrist", 20.0, 1.0),
    ("", 40.0, 2.0),
]


def pd_gains(joint_name):
    for keyword, kp, kd in PD_GAINS:
        if keyword in joint_name:
            return kp, kd
    raise ValueError(joint_name)


def get_cfgs():
    env_cfg = {
        "num_actions": len(LEG_JOINTS),
        "base_init_pos": [0.0, 0.0, 0.78],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "termination_if_roll_greater_than": 30,  # degree
        "termination_if_pitch_greater_than": 30,
        "termination_if_base_below": 0.45,  # m
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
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


def gs_rand(lower, upper, batch_shape):
    return (upper - lower) * torch.rand(size=(*batch_shape, *lower.shape), dtype=gs.tc_float, device=gs.device) + lower


class G1Env:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        self.num_envs = num_envs
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.device = gs.device
        self.cfg = env_cfg
        self.env_cfg, self.obs_cfg, self.reward_cfg, self.command_cfg = env_cfg, obs_cfg, reward_cfg, command_cfg

        self.simulate_action_latency = env_cfg["simulate_action_latency"]
        self.dt = 0.02  # 50 Hz policy
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)
        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False, max_collision_pairs=60, tolerance=1e-5),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(3.0, -2.0, 1.6), camera_lookat=(0.0, 0.0, 0.7), camera_fov=40
            ),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(file=G1_MJCF, pos=env_cfg["base_init_pos"], quat=env_cfg["base_init_quat"])
        )
        self.scene.build(n_envs=num_envs)

        # All actuated joints (one DOF each) after the 6-DOF floating base.
        joints = [j for j in self.robot.joints if j.n_dofs == 1]
        self.motor_names = [j.name for j in joints]
        self.motor_dof_idx = torch.tensor([j.dof_start for j in joints], dtype=gs.tc_int, device=gs.device)
        self.num_motors = len(joints)
        self.leg_local_idx = torch.tensor(
            [self.motor_names.index(name) for name in LEG_JOINTS], dtype=gs.tc_int, device=gs.device
        )

        gains = [pd_gains(name) for name in self.motor_names]
        self.robot.set_dofs_kp([kp for kp, _ in gains], self.motor_dof_idx)
        self.robot.set_dofs_kv([kd for _, kd in gains], self.motor_dof_idx)

        self.default_motor_pos = torch.tensor(
            [DEFAULT_JOINT_ANGLES.get(name, 0.0) for name in self.motor_names], dtype=gs.tc_float, device=gs.device
        )
        self.default_dof_pos = self.default_motor_pos[self.leg_local_idx]

        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], dtype=gs.tc_float, device=gs.device)
        self.init_base_pos = torch.tensor(env_cfg["base_init_pos"], dtype=gs.tc_float, device=gs.device)
        self.init_base_quat = torch.tensor(env_cfg["base_init_quat"], dtype=gs.tc_float, device=gs.device)
        self.inv_base_init_quat = inv_quat(self.init_base_quat)
        self.init_qpos = torch.cat((self.init_base_pos, self.init_base_quat, self.default_motor_pos))
        self.init_projected_gravity = transform_by_quat(self.global_gravity, self.inv_base_init_quat)

        n, a = self.num_envs, self.num_actions
        self.base_lin_vel = torch.zeros((n, 3), dtype=gs.tc_float, device=gs.device)
        self.base_ang_vel = torch.zeros((n, 3), dtype=gs.tc_float, device=gs.device)
        self.projected_gravity = torch.zeros((n, 3), dtype=gs.tc_float, device=gs.device)
        self.rew_buf = torch.zeros((n,), dtype=gs.tc_float, device=gs.device)
        self.reset_buf = torch.ones((n,), dtype=gs.tc_bool, device=gs.device)
        self.episode_length_buf = torch.zeros((n,), dtype=gs.tc_int, device=gs.device)
        self.commands = torch.zeros((n, self.num_commands), dtype=gs.tc_float, device=gs.device)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            dtype=gs.tc_float, device=gs.device,
        )
        self.commands_limits = tuple(
            torch.tensor(values, dtype=gs.tc_float, device=gs.device)
            for values in zip(command_cfg["lin_vel_x_range"], command_cfg["lin_vel_y_range"], command_cfg["ang_vel_range"])
        )
        self.actions = torch.zeros((n, a), dtype=gs.tc_float, device=gs.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((n, 3), dtype=gs.tc_float, device=gs.device)
        self.base_quat = torch.zeros((n, 4), dtype=gs.tc_float, device=gs.device)
        self.base_euler = torch.zeros((n, 3), dtype=gs.tc_float, device=gs.device)
        self.motor_targets = self.default_motor_pos.repeat(n, 1)
        self.extras = dict()

        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((n,), dtype=gs.tc_float, device=gs.device)

        self.reset()

    def _resample_commands(self, envs_idx):
        commands = gs_rand(*self.commands_limits, (self.num_envs,))
        if envs_idx is None:
            self.commands.copy_(commands)
        else:
            torch.where(envs_idx[:, None], commands, self.commands, out=self.commands)

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        self.motor_targets[:, self.leg_local_idx] = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(self.motor_targets, self.motor_dof_idx)
        self.scene.step()

        self.episode_length_buf += 1
        self.base_pos = self.robot.get_pos()
        self.base_quat = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(self.inv_base_init_quat, self.base_quat), rpy=True, degrees=True
        )
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos = self.robot.get_dofs_position(self.motor_dof_idx)[:, self.leg_local_idx]
        self.dof_vel = self.robot.get_dofs_velocity(self.motor_dof_idx)[:, self.leg_local_idx]

        self.rew_buf.zero_()
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        self._resample_commands(self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0)

        self.reset_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"]
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"]
        self.reset_buf |= self.base_pos[:, 2] < self.env_cfg["termination_if_base_below"]
        self.reset_buf |= self.scene.get_error_envs_mask()
        self.extras["time_outs"] = (self.episode_length_buf > self.max_episode_length).to(dtype=gs.tc_float)

        self._reset_idx(self.reset_buf)
        self._update_observation()
        self.last_actions.copy_(self.actions)
        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    def _reset_idx(self, envs_idx=None):
        self.robot.set_qpos(self.init_qpos, envs_idx=envs_idx, zero_velocity=True)

        if envs_idx is None:
            self.base_pos.copy_(self.init_base_pos)
            self.base_quat.copy_(self.init_base_quat)
            self.projected_gravity.copy_(self.init_projected_gravity)
            self.dof_pos.copy_(self.default_dof_pos)
            for buf in (self.base_lin_vel, self.base_ang_vel, self.dof_vel, self.actions, self.last_actions):
                buf.zero_()
            self.episode_length_buf.zero_()
            self.reset_buf.fill_(True)
        else:
            torch.where(envs_idx[:, None], self.init_base_pos, self.base_pos, out=self.base_pos)
            torch.where(envs_idx[:, None], self.init_base_quat, self.base_quat, out=self.base_quat)
            torch.where(envs_idx[:, None], self.init_projected_gravity, self.projected_gravity, out=self.projected_gravity)
            torch.where(envs_idx[:, None], self.default_dof_pos, self.dof_pos, out=self.dof_pos)
            for buf in (self.base_lin_vel, self.base_ang_vel, self.dof_vel, self.actions, self.last_actions):
                buf.masked_fill_(envs_idx[:, None], 0.0)
            self.episode_length_buf.masked_fill_(envs_idx, 0)
            self.reset_buf.masked_fill_(envs_idx, True)

        n_envs = envs_idx.sum() if envs_idx is not None else self.num_envs
        self.extras["episode"] = {}
        for key, value in self.episode_sums.items():
            if envs_idx is None:
                mean = value.mean()
                value.zero_()
            else:
                mean = torch.where(n_envs > 0, value[envs_idx].sum() / n_envs, 0.0)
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
        self._update_observation()
        return self.get_observations()

    # Rewards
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
        return torch.ones((self.num_envs,), dtype=gs.tc_float, device=gs.device)
