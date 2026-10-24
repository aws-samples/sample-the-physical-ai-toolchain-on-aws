"""Run Isaac Sim headless. Load scene, robot, camera, run physics loop, save outputs."""

import argparse
import math
import os
import sys
import traceback

import numpy as np
import yaml
from isaacsim import SimulationApp


def parse_args():
    p = argparse.ArgumentParser(description="Isaac Sim Batch Simulation")
    p.add_argument("--config", required=True, help="Path to config YAML")
    p.add_argument("--output-dir", required=True, help="Output directory for results")
    return p.parse_args()


# Franka Panda (Emika) arm joint limits in radians, per the asset spec. Several
# joints are asymmetric and do NOT straddle zero (j4 and j6 especially), so a
# trajectory centered on 0 drives them out of range. See PR #17 F046.
FRANKA_JOINT_LIMITS = [
    (-2.8973, 2.8973),   # j1
    (-1.7628, 1.7628),   # j2
    (-2.8973, 2.8973),   # j3
    (-3.0718, -0.0698),  # j4 (never reaches 0)
    (-2.8973, 2.8973),   # j5
    (-0.0175, 3.7525),   # j6 (never goes much below 0)
    (-2.8973, 2.8973),   # j7
]
# Neutral "ready" pose, within limits for every joint.
FRANKA_READY_POSE = [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4]


def compute_trajectory(step: int, config: dict, num_dof: int = 9) -> list:
    """Sinusoidal demo trajectory about the Franka ready pose, clamped to the
    asset joint limits (PR #17 F046). Centering on 0 (the previous behavior)
    drove joints 4 and 6 past their limits; centering on the ready pose and
    clamping keeps every commanded target physically valid."""
    # Trajectory advances at the render-step rate (one render step per loop iteration)
    t = step / config["render_hz"]
    num_arm_joints = 7
    arm_targets = []
    for i in range(num_arm_joints):
        delta = 0.3 * math.sin(2 * math.pi * 0.2 * t + i * math.pi / 3)
        q = FRANKA_READY_POSE[i] + delta
        lo, hi = FRANKA_JOINT_LIMITS[i]
        arm_targets.append(max(lo, min(hi, q)))  # clamp to the joint limit
    # Pad with gripper joints (0.04 = open position for Franka fingers)
    gripper_targets = [0.04] * (num_dof - num_arm_joints)
    return arm_targets + gripper_targets


def validate_config(config: dict) -> None:
    """Validate the simulation config before use (threat T5).

    Rejects malformed or malicious configs: wrong types, out-of-range values, or
    an environment_usd that escapes the Isaac asset tree (it is concatenated onto
    the asset root and loaded). Unknown keys are ignored (e.g. domain_randomization
    added by generate_configs.py) since they are never interpolated into paths.
    """
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")

    def _num(key, lo, hi, required=False, default=None):
        if key not in config:
            if required:
                raise ValueError(f"config missing required key: {key}")
            return default
        v = config[key]
        # bool is a subclass of int — reject it explicitly.
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"config[{key!r}] must be a number")
        if not (lo <= v <= hi):
            raise ValueError(f"config[{key!r}]={v} out of range [{lo}, {hi}]")
        return v

    _num("physics_hz", 1, 10000, required=True)
    _num("render_hz", 1, 10000, required=True)
    _num("num_steps", 1, 1_000_000, required=True)
    _num("render_width", 16, 7680)
    _num("render_height", 16, 7680)
    _num("num_joints", 1, 64)
    _num("capture_interval", 1, 1_000_000)

    # require_camera (default true): when true a camera failure fails the run;
    # set false for an intentional physics-only run (PR #17 F012).
    if "require_camera" in config and not isinstance(config["require_camera"], bool):
        raise ValueError("config['require_camera'] must be a boolean")

    env = config.get("environment_usd", "/Isaac/Environments/Simple_Room/simple_room.usd")
    if not isinstance(env, str):
        raise ValueError("config['environment_usd'] must be a string")
    if not env.startswith("/Isaac/") or ".." in env or "://" in env:
        raise ValueError(
            "config['environment_usd'] must be an /Isaac/... asset path "
            "(no '..' traversal, no URL scheme)"
        )

    # F018: reject configs whose captured-frame memory cannot fit the Batch job.
    # Peak is ~3x the raw frame bytes (frame list + np.stack + astype on save), so
    # keep it under half the job's 30,720 MiB, leaving headroom for Kit/CUDA. The
    # single-camera default (640x480, ~50 frames) is ~0.1 GiB and passes comfortably.
    if config.get("require_camera", True):
        _w = int(config.get("render_width", 640))
        _h = int(config.get("render_height", 480))
        _steps = int(config["num_steps"])
        _interval = int(config.get("capture_interval", 10))
        _frames = -(-_steps // _interval)  # ceil(steps / interval)
        _peak = _frames * _w * _h * 3 * 3
        _budget = int(30720 * 1024 * 1024 * 0.5)
        if _peak > _budget:
            raise ValueError(
                f"capture budget too large: {_frames} frames x {_w}x{_h}x3 "
                f"~= {_peak // (1024 * 1024)} MiB peak (3x), exceeds the "
                f"{_budget // (1024 * 1024)} MiB frame budget (half of the 30,720 MiB job). "
                "Lower render_width/height or num_steps, raise capture_interval, "
                "or set require_camera=false for a physics-only run."
            )


def run(sim_app, config, args):
    """Body of a single simulation run. Raises on any failure so main() can
    report it correctly (PR #17 F002/F012). Required components (robot,
    articulation) fail the run; the camera is required unless require_camera
    is explicitly false. Must NOT swallow failures of required components."""
    # Import after SimulationApp init (Isaac Sim 6.0 namespace)
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.storage.native import get_assets_root_path
    from pxr import UsdGeom, Gf

    require_camera = bool(config.get("require_camera", True))

    assets_root = get_assets_root_path()

    # Create world
    world = World(
        physics_dt=1.0 / config["physics_hz"],
        rendering_dt=1.0 / config["render_hz"],
        stage_units_in_meters=1.0,
    )

    # Load the NVIDIA environment layer; assets stream from NVIDIA's public asset host at runtime (via assets_root)
    env_usd = config.get("environment_usd", "/Isaac/Environments/Simple_Room/simple_room.usd")
    env_path = assets_root + env_usd
    add_reference_to_stage(usd_path=env_path, prim_path="/World/Environment")
    print(f"Loaded environment: {env_path}")

    # Load Franka Panda robot from NVIDIA asset server
    franka_path = assets_root + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
    add_reference_to_stage(usd_path=franka_path, prim_path="/World/Robot")
    print(f"Loaded robot: {franka_path}")

    # Setup camera with look-at targeting the robot
    stage = world.stage
    camera_path = "/World/ObservationCamera"
    camera_prim = stage.DefinePrim(camera_path, "Camera")
    UsdGeom.Camera(camera_prim).GetFocalLengthAttr().Set(24.0)
    UsdGeom.Camera(camera_prim).GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 100.0))

    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(
        eye=np.array([1.2, 1.2, 0.8]),
        target=np.array([0.0, 0.0, 0.4]),
        camera_prim_path=camera_path,
    )

    # Setup camera sensor. Required unless require_camera is false (F012).
    camera = None
    try:
        from isaacsim.sensors.camera import Camera
        camera = Camera(
            prim_path=camera_path,
            resolution=(config.get("render_width", 640), config.get("render_height", 480)),
            frequency=30,
        )
        print("Camera sensor configured (fixed viewpoint)")
    except Exception as e:
        if require_camera:
            raise RuntimeError(
                f"Camera setup failed and require_camera=true: {e}"
            ) from e
        print(f"Warning: camera setup failed; continuing physics-only (require_camera=false): {e}")

    # Add robot to scene BEFORE world.reset() so physics initializes it.
    # The robot is a REQUIRED component - a failure here fails the run (F012).
    from isaacsim.core.api.robots import Robot
    try:
        from isaacsim.core.api.controllers import ArticulationAction
    except ImportError:
        from isaacsim.core.api.controllers.articulation_controller import ArticulationAction
    try:
        robot_obj = world.scene.add(Robot(prim_path="/World/Robot", name="franka"))
    except Exception as e:
        raise RuntimeError(f"Robot scene setup failed: {e}") from e

    # Reset world (initializes physics for all prims including robot)
    world.reset()

    if camera:
        try:
            camera.initialize()
        except Exception as e:
            if require_camera:
                raise RuntimeError(
                    f"Camera initialize failed and require_camera=true: {e}"
                ) from e
            print(f"Warning: camera initialize failed; disabling camera: {e}")
            camera = None

    # Get articulation controller AFTER reset (REQUIRED component, F012).
    num_dof = config.get("num_joints", 7)
    try:
        robot_obj.initialize()
        articulation = robot_obj.get_articulation_controller()
        num_dof = robot_obj.num_dof
        print(f"Robot articulation ready: {num_dof} DOF")
    except Exception as e:
        raise RuntimeError(f"Articulation setup failed: {e}") from e

    os.makedirs(args.output_dir, exist_ok=True)

    observations = []
    measured_states = []
    commanded_states = []
    measured_read_failures = 0
    num_steps = config["num_steps"]
    capture_interval = config.get("capture_interval", 10)
    actuation_failures = 0
    capture_failures = 0

    print(f"Running {num_steps} steps at {config['physics_hz']} Hz...")

    # Warm up renderer. In headless mode the camera annotator needs many
    # render frames before it produces valid data.
    print("Warming up renderer...")
    for _ in range(150):
        world.step(render=True)

    # Verify camera is producing data before main loop
    if camera:
        camera_ready = False
        for _ in range(50):
            world.step(render=True)
            rgb = camera.get_rgba()
            if rgb is not None and rgb.size > 0:
                camera_ready = True
                break
        if camera_ready:
            print(f"Camera ready after warm-up (producing {rgb.shape} frames)")
        elif require_camera:
            raise RuntimeError(
                "Camera produced no data after warm-up and require_camera=true"
            )
        else:
            print("Warning: camera not producing data after warm-up; disabling captures.")
            camera = None

    # Simulation loop
    for step in range(num_steps):
        # Compute and apply joint targets
        targets = compute_trajectory(step, config, num_dof)

        try:
            action = ArticulationAction(
                joint_positions=np.array(targets)
            )
            articulation.apply_action(action)
        except Exception as e:
            actuation_failures += 1
            if actuation_failures == 1:
                print(f"Warning: joint control failed (step {step}): {e}")

        # Step physics + render
        world.step(render=(camera is not None))

        # Record commanded targets AND measured joint state separately (PR #17 F003).
        # The measured state lives on the Robot/SingleArticulation, NOT on the
        # ArticulationController - reading it off the controller always raised
        # AttributeError, which the old bare-except swallowed, silently writing the
        # commanded input as if it were measured. On a read failure we record NaN
        # and count it rather than masquerading the command as the measurement.
        commanded_states.append(list(targets))
        try:
            measured = robot_obj.get_joint_positions()
            if measured is None:
                raise RuntimeError("get_joint_positions returned None")
            measured_states.append(np.asarray(measured, dtype=float).tolist())
        except Exception as e:
            measured_read_failures += 1
            if measured_read_failures == 1:
                print(f"Warning: measured joint read failed (step {step}): {e}")
            measured_states.append([float("nan")] * num_dof)

        # Capture sensor data at intervals
        if camera and step % capture_interval == 0:
            try:
                rgb = camera.get_rgba()
                if rgb is not None and rgb.any():
                    obs = {
                        "step": step,
                        "camera_rgb": rgb[:, :, :3].copy(),
                    }
                    observations.append(obs)
            except Exception as e:
                capture_failures += 1
                if capture_failures == 1:
                    print(f"Warning: sensor capture failed (step {step}): {e}")

        if step % 100 == 0:
            print(f"  Step {step}/{num_steps}")

    print(f"  Step {num_steps}/{num_steps} - Complete")

    # Decide the run outcome from REAL state before writing anything (F012).
    camera_required_no_frames = require_camera and camera is not None and not observations
    all_measured_failed = measured_read_failures >= num_steps
    will_fail = (
        actuation_failures > 0
        or (require_camera and capture_failures > 0)
        or camera_required_no_frames
        or all_measured_failed
    )
    if will_fail:
        status = "failed"
    elif actuation_failures or capture_failures or measured_read_failures:
        status = "degraded"
    else:
        status = "ok"

    # Save outputs.
    # Store plain numeric arrays (not Python objects) so the reader can load
    # with allow_pickle=False. Saving a list of dicts here would force numpy to
    # pickle them, and np.load(allow_pickle=True) on a tampered file is a remote
    # code-execution vector (see threat T20).
    if observations:
        steps = np.array([o["step"] for o in observations], dtype=np.int64)
        camera_rgb = np.stack([o["camera_rgb"] for o in observations]).astype(np.uint8)
        np.savez_compressed(
            os.path.join(args.output_dir, "sensor_data.npz"),
            camera_rgb=camera_rgb,
            steps=steps,
        )
        print(f"Saved {len(observations)} sensor observations")

    # joint_trajectory.csv now carries BOTH the measured state and the commanded
    # targets, in clearly labeled columns, so tracking error and clamping are
    # visible (PR #17 F003).
    measured_arr = np.array(measured_states, dtype=float)
    commanded_arr = np.array(commanded_states, dtype=float)
    combined = np.hstack([measured_arr, commanded_arr])
    header = ",".join(
        [f"measured_joint_{i}" for i in range(measured_arr.shape[1])]
        + [f"cmd_joint_{i}" for i in range(commanded_arr.shape[1])]
    )
    np.savetxt(
        os.path.join(args.output_dir, "joint_trajectory.csv"),
        combined,
        delimiter=",",
        header=header,
    )

    # Metadata reflects the REAL run state, not hard-coded values (F012).
    with open(os.path.join(args.output_dir, "metadata.yaml"), "w") as f:
        yaml.dump({
            "config": config,
            "num_steps": num_steps,
            "observations_captured": len(observations),
            "robot_ready": True,
            "camera_enabled": camera is not None,
            "require_camera": require_camera,
            "articulation_enabled": articulation is not None,
            "actuation_failures": actuation_failures,
            "capture_failures": capture_failures,
            "measured_read_failures": measured_read_failures,
            "status": status,
            # Job provenance so a result set traces back to the exact job,
            # attempt, image, and config that produced it (PR #17 F024).
            "job_id": os.environ.get("AWS_BATCH_JOB_ID"),
            "job_array_index": os.environ.get("AWS_BATCH_JOB_ARRAY_INDEX"),
            "job_attempt": os.environ.get("AWS_BATCH_JOB_ATTEMPT"),
            "image_uri": os.environ.get("IMAGE_URI"),
            "config_source": os.environ.get("CONFIG_SOURCE"),
        }, f)

    print(f"Results saved to {args.output_dir} (status={status})")

    # Fail closed AFTER metadata is written, so a failed run still records state.
    if will_fail:
        raise RuntimeError(
            f"run failed: actuation_failures={actuation_failures}, "
            f"capture_failures={capture_failures}, "
            f"measured_read_failures={measured_read_failures}, "
            f"camera_required_no_frames={camera_required_no_frames}"
        )


def main():
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    validate_config(config)

    # Launch headless
    sim_app = SimulationApp({
        "headless": True,
        "width": config.get("render_width", 640),
        "height": config.get("render_height", 480),
    })

    # PR #17 F002: Isaac Sim 6.0's atexit hook turns an uncaught exception into
    # exit code 0, so a crashed run would otherwise be reported SUCCEEDED. Run the
    # body under try/except, close the app with the REAL exit code, and write a
    # _SUCCESS marker only on a clean finish. The entrypoint treats a missing
    # marker as failure.
    rc = 1
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        run(sim_app, config, args)
        with open(os.path.join(args.output_dir, "_SUCCESS"), "w") as f:
            f.write("ok\n")
        rc = 0
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        try:
            sim_app.close(exit_code=rc)
        except TypeError:
            # Older SimulationApp.close signatures take no exit_code.
            sim_app.close()

    print("Done." if rc == 0 else "Failed.")
    sys.exit(rc)


if __name__ == "__main__":
    main()
