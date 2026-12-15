"""Open the Unitree G1 in the interactive MuJoCo viewer.

Usage: python g1_view.py
The robot starts in the 'knees_bent' pose with its position actuators holding that pose.
Nothing balances it, so it falls; walking comes from the trained policy.
Viewer controls: Space pauses, Backspace resets, double-click a body then Ctrl+right-drag to push it.
"""

import mujoco
import mujoco.viewer

from g1_env import G1_SCENE, KEYFRAME


def main():
    model = mujoco.MjModel.from_xml_path(G1_SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(KEYFRAME).id)
    print(f"G1 loaded: {model.nv} DOFs ({model.nu} actuated joints + 6-DOF floating base), "
          f"timestep {model.opt.timestep} s", flush=True)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
