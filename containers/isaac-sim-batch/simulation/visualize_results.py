"""Download and visualize simulation results."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def visualize_sensors(data_path: str, output_dir: str):
    """Render the mid-run camera RGB frame.

    The runner only ever produces camera RGB (see run_simulation.py). Depth and
    LiDAR panels were removed because no sensor of that kind is simulated
    (PR #17 F015).
    """
    # allow_pickle=False: results are plain numeric arrays, never Python objects.
    # This refuses any tampered .npz that smuggles a pickle payload (threat T20).
    data = np.load(data_path, allow_pickle=False)

    steps = data["steps"]
    camera_rgb = data["camera_rgb"]
    if camera_rgb.ndim != 4 or len(steps) != len(camera_rgb):
        raise ValueError("Unexpected sensor_data.npz shape; refusing to render")

    mid = len(steps) // 2
    step = int(steps[mid])
    rgb = camera_rgb[mid]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(rgb)
    ax.set_title(f"Camera RGB (step {step})")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sensor_visualization.png"), dpi=150)
    plt.close()
    print("Saved: sensor_visualization.png")


def visualize_trajectory(csv_path: str, output_dir: str):
    """Plot joint trajectory over time."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    num_joints = data.shape[1]
    time = np.arange(len(data)) / 240.0

    fig, ax = plt.subplots(figsize=(12, 5))
    for j in range(num_joints):
        ax.plot(time, data[:, j], label=f"Joint {j+1}")

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Joint Angle (radians)")
    ax.set_title("Robot Joint Trajectory")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "joint_trajectory.png"), dpi=150)
    plt.close()
    print("Saved: joint_trajectory.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Results directory")
    parser.add_argument("--output", default=None, help="Output directory for plots")
    args = parser.parse_args()

    output_dir = args.output or args.input
    os.makedirs(output_dir, exist_ok=True)

    sensor_path = os.path.join(args.input, "sensor_data.npz")
    traj_path = os.path.join(args.input, "joint_trajectory.csv")

    if os.path.exists(sensor_path):
        visualize_sensors(sensor_path, output_dir)

    if os.path.exists(traj_path):
        visualize_trajectory(traj_path, output_dir)

    print(f"\nVisualizations saved to {output_dir}/")


if __name__ == "__main__":
    main()
