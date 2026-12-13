"""Closed-loop test of the GR00T N1.7 g1_dex3 policy on a Unitree G1 in Genesis World.

The Genesis counterpart of isaac-sim-on-aws/closedloop/isaacsim_closedloop.py. It reuses that
lab's setup: ~/groot-eval/out/trace_ep0.json (joint names and episode-0 start pose) and the
policy bridge container on 127.0.0.1:5568. Every action chunk it:
  1. renders the robot's head camera (cam_high pose, 640x480 RGB) in Genesis,
  2. reads the 28 arm and hand joint angles,
  3. sends both to the GR00T policy bridge,
  4. drives the arm and hand joints with the returned chunk, then asks again.
The pelvis is pinned, as in the Isaac Sim test, because the policy drives only arms and hands.

Modes:
  camcheck  build the scene, put the robot in the start pose, save one head-camera frame, exit.
  run       run --episodes closed-loop episodes in the Genesis viewer and write a JSON report.
"""

import argparse
import json
import math
import os
import time
from multiprocessing.connection import Client

import numpy as np

import genesis as gs

from g1_pick_env import G1_HANDS_MJCF, fixed_base_mjcf

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=("camcheck", "run"), default="run")
parser.add_argument("--trace", default=os.path.expanduser("~/groot-eval/out/trace_ep0.json"))
parser.add_argument("--out", default=os.path.expanduser("~/groot-eval/genesis/out"))
parser.add_argument("--headless", action="store_true", help="no viewer window")
parser.add_argument("--bridge-port", type=int, default=5568)
parser.add_argument("--task", default="pick the blue box")
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--episode-frames", type=int, default=300, help="control frames per episode at 30 Hz")
parser.add_argument("--replan-every", type=int, default=8, help="execute N chunk steps, then re-query")
parser.add_argument("--smooth-alpha", type=float, default=0.4, help="causal EMA on targets; 1.0 = off")
parser.add_argument("--samples", type=int, default=4, help="diffusion samples per query; 0 = bridge default")
parser.add_argument("--box-jitter", type=float, default=0.02, help="+/- m of box xy jitter after episode 0")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--record", action="store_true", help="save spectator frames with the head-camera inset")
# Head camera on torso_link: Unitree G1 d435 mount, same defaults as the Isaac Sim test.
parser.add_argument("--cam-offset", type=float, nargs=3, default=(0.0576235, 0.01753, 0.48987))
parser.add_argument("--cam-pitch-deg", type=float, default=46.0)
parser.add_argument("--cam-yaw-deg", type=float, default=4.0)
parser.add_argument("--fx", type=float, default=560.0, help="focal length in pixels at 640 wide")
# Scene matching the real episode-0 frame: white table, grey wall, cyan-blue box.
parser.add_argument("--box-center", type=float, nargs=3, default=(0.38, -0.045, 0.715))
parser.add_argument("--box-size", type=float, nargs=3, default=(0.08, 0.14, 0.09))
parser.add_argument("--box-color", type=float, nargs=3, default=(0.10, 0.60, 0.82))
parser.add_argument("--box-mass", type=float, default=0.15)
parser.add_argument("--box-friction", type=float, default=1.5)
parser.add_argument("--table-near-x", type=float, default=0.18)
parser.add_argument("--wall-x", type=float, default=1.25)
args = parser.parse_args()

CAM_W, CAM_H = 640, 480
TABLE_DEPTH, TABLE_WIDTH, TABLE_THICKNESS = 0.6, 1.2, 0.04
CONTROL_DT = 1.0 / 30.0
PHYSICS_SUBSTEPS = 2  # 60 Hz physics

with open(args.trace) as fh:
    trace = json.load(fh)
JOINT_NAMES = trace["sim_joint_names"]
START = np.asarray(trace["state"][0], np.float32)
os.makedirs(args.out, exist_ok=True)
report = {"mode": args.mode, "simulator": "genesis", "args": vars(args), "ok": False, "error": None}


def log(msg):
    print(msg, flush=True)


def color_surface(rgb):
    return gs.surfaces.Default(color=(*rgb, 1.0))


def rot_y(t):
    return np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])


def rot_z(t):
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])


def quat_to_mat(q):  # (w, x, y, z)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


gs.init(backend=gs.gpu, logging_level="warning")
scene = gs.Scene(
    sim_options=gs.options.SimOptions(dt=CONTROL_DT / PHYSICS_SUBSTEPS, substeps=1),
    rigid_options=gs.options.RigidOptions(enable_self_collision=False),
    viewer_options=gs.options.ViewerOptions(
        camera_pos=(1.15, -1.25, 1.55), camera_lookat=(0.38, 0.0, 0.92), camera_fov=45
    ),
    vis_options=gs.options.VisOptions(ambient_light=(0.45, 0.45, 0.45)),
    show_viewer=not args.headless,
)
scene.add_entity(gs.morphs.Plane())
bx, by, bz = args.box_center
dx, dy, dz = args.box_size
top_z = bz - dz / 2.0
tcx = args.table_near_x + TABLE_DEPTH / 2.0
scene.add_entity(
    gs.morphs.Box(size=(TABLE_DEPTH, TABLE_WIDTH, TABLE_THICKNESS), pos=(tcx, 0.0, top_z - TABLE_THICKNESS / 2), fixed=True),
    surface=color_surface((0.93, 0.93, 0.92)),
)
if args.wall_x > 0:
    scene.add_entity(
        gs.morphs.Box(size=(0.05, 4.0, 3.0), pos=(args.wall_x, 0.0, 1.5), fixed=True, collision=False),
        surface=color_surface((0.78, 0.79, 0.80)),
    )
robot = scene.add_entity(gs.morphs.MJCF(file=fixed_base_mjcf(G1_HANDS_MJCF)))
box = scene.add_entity(
    gs.morphs.Box(size=(dx, dy, dz), pos=(bx, by, bz)),
    material=gs.materials.Rigid(rho=args.box_mass / (dx * dy * dz), friction=args.box_friction),
    surface=color_surface(tuple(args.box_color)),
)
vfov = math.degrees(2 * math.atan((CAM_H / 2) / args.fx))
head_cam = scene.add_camera(res=(CAM_W, CAM_H), pos=(0.5, 0, 1.3), lookat=(0.4, 0, 0.7), fov=vfov, GUI=False)
spec_cam = scene.add_camera(res=(CAM_W, CAM_H), pos=(1.15, -1.25, 1.55), lookat=(0.38, 0.0, 0.92), fov=50, GUI=False)
scene.build()

# Map the 28 policy joints to robot DOFs; hold every other joint at 0.
joints = {j.name: j for j in robot.joints if j.n_dofs == 1}
missing = [n for n in JOINT_NAMES if n not in joints]
if missing:
    raise SystemExit(f"Joints in trace_ep0.json not found in {G1_HANDS_MJCF}: {missing}")
policy_dofs = [joints[n].dof_start for n in JOINT_NAMES]
held_dofs = [j.dof_start for n, j in joints.items() if n not in JOINT_NAMES]
all_dofs = policy_dofs + held_dofs
kp = [10.0 if "hand" in n else 80.0 for n in JOINT_NAMES] + [300.0] * len(held_dofs)
kv = [0.5 if "hand" in n else 4.0 for n in JOINT_NAMES] + [10.0] * len(held_dofs)
robot.set_dofs_kp(kp, all_dofs)
robot.set_dofs_kv(kv, all_dofs)
torso = robot.get_link("torso_link")
held_zero = np.zeros(len(held_dofs), np.float32)

cam_rot_link = rot_z(math.radians(args.cam_yaw_deg)) @ rot_y(math.radians(args.cam_pitch_deg))
cam_offset = np.asarray(args.cam_offset)


def update_head_camera():
    p = torso.get_pos().cpu().numpy().reshape(-1)
    r = quat_to_mat(torso.get_quat().cpu().numpy().reshape(-1))
    pos = p + r @ cam_offset
    forward = r @ cam_rot_link @ np.array([1.0, 0.0, 0.0])
    up = r @ cam_rot_link @ np.array([0.0, 0.0, 1.0])
    head_cam.set_pose(pos=pos, lookat=pos + forward, up=up)


def grab(cam):
    rgb = cam.render(rgb=True)[0]
    return np.ascontiguousarray(np.asarray(rgb, np.uint8)[..., :3])


def joint_state():
    return robot.get_dofs_position(policy_dofs).cpu().numpy().reshape(-1).astype(np.float32)


def box_pos():
    return box.get_pos().cpu().numpy().reshape(-1).astype(float)


def step_frame(target):
    robot.control_dofs_position(np.concatenate([target, held_zero]), all_dofs)
    for _ in range(PHYSICS_SUBSTEPS):
        scene.step()


def reset(offset=(0.0, 0.0)):
    robot.set_dofs_position(np.concatenate([START, held_zero]), all_dofs, zero_velocity=True)
    box.set_pos(np.array([bx + offset[0], by + offset[1], bz]))
    box.set_quat(np.array([1.0, 0.0, 0.0, 0.0]))
    box.zero_all_dofs_velocity()
    for _ in range(20):
        step_frame(START)


def save_png(arr, path):
    from PIL import Image

    Image.fromarray(arr).save(path)


try:
    reset()
    update_head_camera()
    if args.mode == "camcheck":
        img = grab(head_cam)
        save_png(img, os.path.join(args.out, "genesis_cam_frame0.png"))
        report["frame_mean_rgb"] = [round(float(v), 1) for v in img.reshape(-1, 3).mean(0)]
        report["ok"] = True
        raise SystemExit(0)

    conn = Client(("127.0.0.1", args.bridge_port), authkey=b"groot-closedloop")
    conn.send({"cmd": "config"})
    report["bridge"] = {k: v for k, v in conn.recv().items() if k != "modality_config_repr"}
    log(f"bridge: {report['bridge']}")

    def query(img, state):
        req = {"cmd": "act", "image": img.tobytes(), "shape": list(img.shape), "state": list(map(float, state)),
               "task": args.task}
        if args.samples:
            req["samples"] = args.samples
        conn.send(req)
        resp = conn.recv()
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return np.asarray(resp["action"], np.float32)

    rng = np.random.default_rng(args.seed)
    frame_dir = os.path.join(args.out, "frames")
    if args.record:
        os.makedirs(frame_dir, exist_ok=True)
    episodes, frame_no = [], 0
    for ep in range(args.episodes):
        off = (0.0, 0.0) if ep == 0 else tuple(rng.uniform(-args.box_jitter, args.box_jitter, 2))
        reset(off)
        rest = box_pos()
        z, xy, lat = [], [], []
        target = START.copy()
        chunk = None
        t_ep = time.time()
        for fi in range(args.episode_frames):
            k = fi % args.replan_every
            if k == 0:
                update_head_camera()
                img = grab(head_cam)
                if ep == 0 and fi == 0:
                    save_png(img, os.path.join(args.out, "genesis_cam_ep0_f0.png"))
                t_q = time.time()
                chunk = query(img, joint_state())
                lat.append(time.time() - t_q)
            target = args.smooth_alpha * chunk[k] + (1.0 - args.smooth_alpha) * target
            step_frame(target)
            p = box_pos()
            z.append(p[2] - rest[2])
            xy.append(float(np.linalg.norm(p[:2] - rest[:2])))
            if args.record and fi % 2 == 0:
                spec = grab(spec_cam).copy()
                inset = grab(head_cam)[::2, ::2]
                h, w = inset.shape[:2]
                spec[8:8 + h + 4, CAM_W - w - 12:CAM_W - 8] = 255
                spec[10:10 + h, CAM_W - w - 10:CAM_W - 10] = inset
                save_png(spec, os.path.join(frame_dir, f"ep{ep:02d}_{frame_no:05d}.png"))
                frame_no += 1
        z = np.asarray(z)
        best_run = run = 0
        for v in z > 0.05:
            run = run + 1 if v else 0
            best_run = max(best_run, run)
        res = {
            "episode": ep,
            "box_offset_xy": [round(float(v), 3) for v in off],
            "lift_max_m": round(float(z.max()), 4),
            "xy_travel_max_m": round(float(max(xy)), 4),
            "touched": bool(max(xy) > 0.01 or z.max() > 0.01),
            "success": bool(best_run >= 15),
            "policy_queries": len(lat),
            "latency_mean_s": round(float(np.mean(lat)), 3),
            "wall_s": round(time.time() - t_ep, 1),
        }
        episodes.append(res)
        log(f"EPISODE {json.dumps(res)}")
    conn.send({"cmd": "close"})
    report["episodes"] = episodes
    report["success_rate"] = round(sum(e["success"] for e in episodes) / max(1, len(episodes)), 3)
    report["touched_rate"] = round(sum(e["touched"] for e in episodes) / max(1, len(episodes)), 3)
    report["lift_max_m"] = round(max(e["lift_max_m"] for e in episodes), 4) if episodes else None
    report["ok"] = True
except SystemExit:
    pass
except Exception as exc:  # noqa: BLE001
    import traceback

    report["error"] = f"{type(exc).__name__}: {exc}"
    report["traceback"] = traceback.format_exc()
    print(report["traceback"], flush=True)

with open(os.path.join(args.out, f"report_{args.mode}.json"), "w") as fh:
    json.dump(report, fh, indent=2)
print("GENESIS_CLOSEDLOOP_REPORT " + json.dumps({k: v for k, v in report.items() if k not in ("args", "traceback", "episodes")}), flush=True)
