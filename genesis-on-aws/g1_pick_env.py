"""Fixed-base Unitree G1 pick-and-lift environment for Genesis World and RSL-RL.

The pelvis is welded to the world, so the robot does not balance. The policy drives the right
arm (7 joints) and the right Dex3 hand (7 joints) from state observations (joint angles, hand
and box positions; no cameras) to reach a box on a table, grasp it, and lift it 10 cm.
All other joints hold their default pose with PD control.
"""

import math
import os
import re

import torch
from tensordict import TensorDict

import genesis as gs

G1_HANDS_MJCF = os.environ.get(
    "G1_HANDS_MJCF", os.path.expanduser("~/genesis/assets/unitree_g1/g1_with_hands.xml")
)

ARM_JOINTS = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
HAND_JOINTS = [
    "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
    "right_hand_middle_0_joint", "right_hand_middle_1_joint",
    "right_hand_index_0_joint", "right_hand_index_1_joint",
]
POLICY_JOINTS = ARM_JOINTS + HAND_JOINTS
# Links whose mean position is used as the grasp point between thumb and fingers.
GRASP_LINKS = ["right_hand_thumb_1_link", "right_hand_middle_0_link", "right_hand_index_0_link"]

# Right arm raised forward over the table, hand open. Unlisted joints use 0.
DEFAULT_JOINT_ANGLES = {
    "right_shoulder_pitch_joint": -0.6, "right_shoulder_roll_joint": -0.1,
    "right_elbow_joint": 1.2,
    "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2, "left_elbow_joint": 1.28,
}
# Fully closed right-hand angles (each joint range end that curls the finger toward the palm).
HAND_CLOSED = {
    "right_hand_thumb_0_joint": 0.0, "right_hand_thumb_1_joint": 0.72, "right_hand_thumb_2_joint": -1.2,
    "right_hand_middle_0_joint": 1.2, "right_hand_middle_1_joint": 1.2,
    "right_hand_index_0_joint": 1.2, "right_hand_index_1_joint": 1.2,
}

PD_GAINS = [  # (keyword, kp, kd); first match wins
    ("hand", 10.0, 0.5),
    ("wrist", 20.0, 1.0),
    ("shoulder", 80.0, 4.0),
    ("elbow", 80.0, 4.0),
    ("", 200.0, 5.0),
]


def pd_gains(joint_name):
    for keyword, kp, kd in PD_GAINS:
        if keyword in joint_name:
            return kp, kd
    raise ValueError(joint_name)


def fixed_base_mjcf(path):
    """Write a copy of the MJCF without the pelvis free joint, next to the original so mesh paths resolve."""
    out = os.path.join(os.path.dirname(path), "g1_with_hands_fixed_base.xml")
    if not os.path.exists(out):
        with open(path) as f:
            text = f.read()
        text, count = re.subn(r"\s*<freejoint[^>]*/>", "", text)
        if count != 1:
            raise RuntimeError(f"expected one <freejoint> in {path}, found {count}")
        # Keyframes list qpos with the 7 free-joint values, which no longer exist.
        text = re.sub(r"\s*<keyframe>.*?</keyframe>", "", text, flags=re.S)
        with open(out, "w") as f:
            f.write(text)
    return out


def get_cfgs():
    env_cfg = {
        "num_actions": len(POLICY_JOINTS),
        "table_top_z": 0.67,
        "table_size": [0.6, 1.0, 0.04],
        "table_center_xy": [0.48, -0.1],
        "box_size": [0.05, 0.05, 0.08],
        "box_density": 500.0,  # 0.1 kg
        "box_friction": 1.5,
        "box_init_xy": [0.36, -0.15],
        "box_init_jitter": 0.03,
        "lift_target": 0.10,  # m above the resting height
        "episode_length_s": 6.0,
        "action_scale": 0.5,
        "clip_actions": 10.0,
        "sim_dt": 0.01,
        "decimation": 2,  # 50 Hz policy
    }
    obs_cfg = {"obs_scales": {"dof_vel": 0.1}}
    reward_cfg = {
        "reach_sigma": 0.08,
        "grasp_distance": 0.05,
        "reward_scales": {
            "reach": 1.0,
            "close_near_box": 0.5,
            "lift": 4.0,
            "success": 2.0,
            "action_rate": -0.01,
        },
    }
    command_cfg = {"num_commands": 0}
    return env_cfg, obs_cfg, reward_cfg, command_cfg


class G1PickEnv:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        self.num_envs = num_envs
        self.num_actions = env_cfg["num_actions"]
        self.device = gs.device
        self.cfg = env_cfg
        self.env_cfg, self.obs_cfg, self.reward_cfg, self.command_cfg = env_cfg, obs_cfg, reward_cfg, command_cfg
        self.dt = env_cfg["sim_dt"] * env_cfg["decimation"]
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)
        self.reward_scales = reward_cfg["reward_scales"]

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=env_cfg["sim_dt"], substeps=1),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False, tolerance=1e-5),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.6, -1.4, 1.4), camera_lookat=(0.35, -0.15, 0.75), camera_fov=40
            ),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.Plane())
        tx, ty = env_cfg["table_center_xy"]
        tsx, tsy, tsz = env_cfg["table_size"]
        self.scene.add_entity(
            gs.morphs.Box(size=(tsx, tsy, tsz), pos=(tx, ty, env_cfg["table_top_z"] - tsz / 2), fixed=True)
        )
        self.robot = self.scene.add_entity(
            # The MJCF already places the pelvis 0.793 m above the origin.
            gs.morphs.MJCF(file=fixed_base_mjcf(G1_HANDS_MJCF))
        )
        bsx, bsy, bsz = env_cfg["box_size"]
        self.box_rest_z = env_cfg["table_top_z"] + bsz / 2
        self.box = self.scene.add_entity(
            gs.morphs.Box(size=(bsx, bsy, bsz), pos=(*env_cfg["box_init_xy"], self.box_rest_z)),
            material=gs.materials.Rigid(rho=env_cfg["box_density"], friction=env_cfg["box_friction"]),
        )
        self.scene.build(n_envs=num_envs)

        joints = [j for j in self.robot.joints if j.n_dofs == 1]
        self.motor_names = [j.name for j in joints]
        self.motor_dof_idx = torch.tensor([j.dof_start for j in joints], dtype=gs.tc_int, device=gs.device)
        self.policy_local_idx = torch.tensor(
            [self.motor_names.index(n) for n in POLICY_JOINTS], dtype=gs.tc_int, device=gs.device
        )
        gains = [pd_gains(n) for n in self.motor_names]
        self.robot.set_dofs_kp([kp for kp, _ in gains], self.motor_dof_idx)
        self.robot.set_dofs_kv([kd for _, kd in gains], self.motor_dof_idx)

        self.default_motor_pos = torch.tensor(
            [DEFAULT_JOINT_ANGLES.get(n, 0.0) for n in self.motor_names], dtype=gs.tc_float, device=gs.device
        )
        self.default_dof_pos = self.default_motor_pos[self.policy_local_idx]
        hand_open = torch.zeros(len(HAND_JOINTS), dtype=gs.tc_float, device=gs.device)
        hand_closed = torch.tensor([HAND_CLOSED[n] for n in HAND_JOINTS], dtype=gs.tc_float, device=gs.device)
        self.hand_span = hand_closed - hand_open
        self.grasp_links = [self.robot.get_link(n) for n in GRASP_LINKS]

        n, a = num_envs, self.num_actions
        self.box_init = torch.tensor(
            [*env_cfg["box_init_xy"], self.box_rest_z, 1.0, 0.0, 0.0, 0.0], dtype=gs.tc_float, device=gs.device
        )
        self.box_qpos = self.box_init.repeat(n, 1)
        self.motor_targets = self.default_motor_pos.repeat(n, 1)
        self.actions = torch.zeros((n, a), dtype=gs.tc_float, device=gs.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = self.default_dof_pos.repeat(n, 1)
        self.dof_vel = torch.zeros_like(self.actions)
        self.grasp_pos = torch.zeros((n, 3), dtype=gs.tc_float, device=gs.device)
        self.box_pos = self.box_init[:3].repeat(n, 1)
        self.rew_buf = torch.zeros((n,), dtype=gs.tc_float, device=gs.device)
        self.reset_buf = torch.ones((n,), dtype=gs.tc_bool, device=gs.device)
        self.episode_length_buf = torch.zeros((n,), dtype=gs.tc_int, device=gs.device)
        self.success_buf = torch.zeros((n,), dtype=gs.tc_bool, device=gs.device)
        self.extras = dict()

        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((n,), dtype=gs.tc_float, device=gs.device)
        self.episode_success = torch.zeros((n,), dtype=gs.tc_float, device=gs.device)

        self.reset()

    # State helpers
    def _read_state(self):
        self.dof_pos = self.robot.get_dofs_position(self.motor_dof_idx)[:, self.policy_local_idx]
        self.dof_vel = self.robot.get_dofs_velocity(self.motor_dof_idx)[:, self.policy_local_idx]
        self.grasp_pos = torch.stack([link.get_pos() for link in self.grasp_links], dim=0).mean(dim=0)
        self.box_pos = self.box.get_pos()

    def _hand_closure(self):
        hand = self.dof_pos[:, len(ARM_JOINTS):]
        return torch.clamp((hand / self.hand_span).mean(dim=1), 0.0, 1.0)

    def _lift_height(self):
        return torch.clamp(self.box_pos[:, 2] - self.box_rest_z, min=0.0)

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        targets = self.actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.motor_targets[:, self.policy_local_idx] = targets
        self.robot.control_dofs_position(self.motor_targets, self.motor_dof_idx)
        for _ in range(self.env_cfg["decimation"]):
            self.scene.step()

        self.episode_length_buf += 1
        self._read_state()

        self.rew_buf.zero_()
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        self.success_buf = self._lift_height() > self.env_cfg["lift_target"]
        self.episode_success = torch.maximum(self.episode_success, self.success_buf.to(gs.tc_float))

        time_out = self.episode_length_buf > self.max_episode_length
        fell = self.box_pos[:, 2] < self.env_cfg["table_top_z"] - 0.05
        self.reset_buf = time_out | fell | self.scene.get_error_envs_mask()
        self.extras["time_outs"] = time_out.to(dtype=gs.tc_float)

        self._reset_idx(self.reset_buf)
        self._update_observation()
        self.last_actions.copy_(self.actions)
        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    def _reset_idx(self, envs_idx=None):
        n_reset = self.num_envs if envs_idx is None else envs_idx.sum()
        # Box start position with xy jitter.
        jitter = (torch.rand((self.num_envs, 2), dtype=gs.tc_float, device=gs.device) * 2 - 1) * self.env_cfg["box_init_jitter"]
        new_box = self.box_init.repeat(self.num_envs, 1)
        new_box[:, :2] += jitter
        robot_qpos = self.default_motor_pos.repeat(self.num_envs, 1)
        if envs_idx is None:
            self.box_qpos.copy_(new_box)
        else:
            torch.where(envs_idx[:, None], new_box, self.box_qpos, out=self.box_qpos)
        self.robot.set_qpos(robot_qpos, envs_idx=envs_idx, zero_velocity=True)
        self.box.set_qpos(self.box_qpos, envs_idx=envs_idx, zero_velocity=True)

        self.extras["episode"] = {}
        for key, value in self.episode_sums.items():
            if envs_idx is None:
                mean = value.mean()
                value.zero_()
            else:
                mean = torch.where(n_reset > 0, value[envs_idx].sum() / n_reset, 0.0)
                value.masked_fill_(envs_idx, 0.0)
            self.extras["episode"]["rew_" + key] = mean / self.env_cfg["episode_length_s"]
        if envs_idx is None:
            self.extras["episode"]["success_rate"] = self.episode_success.mean()
            self.episode_success.zero_()
            for buf in (self.actions, self.last_actions):
                buf.zero_()
            self.episode_length_buf.zero_()
        else:
            self.extras["episode"]["success_rate"] = torch.where(
                n_reset > 0, self.episode_success[envs_idx].sum() / n_reset, 0.0
            )
            self.episode_success.masked_fill_(envs_idx, 0.0)
            for buf in (self.actions, self.last_actions):
                buf.masked_fill_(envs_idx[:, None], 0.0)
            self.episode_length_buf.masked_fill_(envs_idx, 0)

    def _update_observation(self):
        to_box = self.box_pos - self.grasp_pos
        self.obs_buf = torch.cat(
            (
                self.dof_pos - self.default_dof_pos,  # 14
                self.dof_vel * self.obs_cfg["obs_scales"]["dof_vel"],  # 14
                self.grasp_pos,  # 3
                self.box_pos,  # 3
                to_box,  # 3
                self._lift_height()[:, None],  # 1
                self.last_actions,  # 14
            ),
            dim=-1,
        )

    def reset(self):
        self._reset_idx()
        self._read_state()
        self._update_observation()
        return self.get_observations()

    # Rewards
    def _reach_dist(self):
        return torch.norm(self.box_pos - self.grasp_pos, dim=1)

    def _reward_reach(self):
        return torch.exp(-self._reach_dist() / self.reward_cfg["reach_sigma"])

    def _reward_close_near_box(self):
        near = (self._reach_dist() < self.reward_cfg["grasp_distance"]).to(gs.tc_float)
        return near * self._hand_closure()

    def _reward_lift(self):
        near = (self._reach_dist() < 2 * self.reward_cfg["grasp_distance"]).to(gs.tc_float)
        return near * torch.clamp(self._lift_height() / self.env_cfg["lift_target"], max=1.0)

    def _reward_success(self):
        return (self._lift_height() > self.env_cfg["lift_target"]).to(gs.tc_float)

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
