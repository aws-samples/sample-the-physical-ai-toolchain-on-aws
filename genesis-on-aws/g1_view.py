"""Open the Unitree G1 in the Genesis viewer and hold its default pose with PD control.

Usage: python g1_view.py [--seconds 120]
Without a balance policy the robot can sway or fall; walking comes from the trained policy.
"""

import argparse
import time

import genesis as gs

from g1_env import DEFAULT_JOINT_ANGLES, G1_MJCF, pd_gains


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=120.0, help="Wall-clock run time")
    args = parser.parse_args()

    gs.init(backend=gs.gpu, logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, -2.5, 1.5), camera_lookat=(0.0, 0.0, 0.7), camera_fov=40
        ),
        show_viewer=True,
    )
    scene.add_entity(gs.morphs.Plane())
    g1 = scene.add_entity(gs.morphs.MJCF(file=G1_MJCF, pos=(0.0, 0.0, 0.78)))
    scene.build()

    joints = [j for j in g1.joints if j.n_dofs == 1]
    dofs = [j.dof_start for j in joints]
    gains = [pd_gains(j.name) for j in joints]
    g1.set_dofs_kp([kp for kp, _ in gains], dofs)
    g1.set_dofs_kv([kd for _, kd in gains], dofs)
    targets = [DEFAULT_JOINT_ANGLES.get(j.name, 0.0) for j in joints]
    print(f"G1 loaded: {g1.n_dofs} DOFs ({len(joints)} joints + 6-DOF floating base)", flush=True)

    end = time.time() + args.seconds
    try:
        while time.time() < end:
            g1.control_dofs_position(targets, dofs)
            scene.step()
    except Exception as exc:  # closing the viewer window ends the loop
        print("Viewer closed:", exc)


if __name__ == "__main__":
    main()
