# MuJoCo on AWS

Run [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (Apache 2.0) on AWS in two ways:

- **GUI on Amazon EC2:** open the Unitree G1 in the interactive MuJoCo viewer on the Amazon DCV workstation, and measure headless MuJoCo Warp throughput with thousands of parallel worlds.
- **Headless at scale on AWS Batch:** train a G1 flat-terrain walking policy with RSL-RL PPO on MuJoCo Warp, store the run in Amazon S3, then play it back in the viewer.

MuJoCo is the physics engine; MuJoCo Warp runs many MuJoCo worlds in parallel on an NVIDIA GPU. RSL-RL does the reinforcement learning. The task (observations, actions, rewards) matches `genesis-on-aws`, so the two simulators can be compared on the same robot and algorithm.

## Versions

| Component | Version |
|---|---|
| Python | 3.12 (uv virtual environment) |
| PyTorch | 2.11.0, CUDA 12.8 wheel |
| MuJoCo / MuJoCo Warp | 4.1.0 / 4.1.0 |
| NVIDIA Warp | 1.18.0 |
| RSL-RL | `rsl-rl-lib` 5.5.2 |
| Unitree G1 model | MuJoCo Menagerie `unitree_g1/scene_mjx.xml`, commit `526cc497` |

`scene_mjx.xml` is Menagerie's G1 variant for GPU simulation: simplified collision geometry, position actuators, a 4 ms timestep, and a `knees_bent` start pose.

## Files

| File | Purpose |
|---|---|
| `setup-mujoco-workstation.sh` | Installs uv, creates `~/mujoco/.venv`, installs PyTorch, MuJoCo and MuJoCo Warp, downloads the G1 model |
| `requirements.txt` | Pinned Python packages, shared by the workstation and the image |
| `fetch-g1-assets.sh` | Downloads only `unitree_g1` from MuJoCo Menagerie at a pinned commit |
| `check_mujoco.py` | Prints package versions, PyTorch and Warp GPU status, and whether the G1 model is present |
| `g1_view.py` | Opens the G1 in the interactive MuJoCo viewer |
| `g1_benchmark.py` | Measures headless env-steps per second for N parallel G1 worlds on MuJoCo Warp |
| `g1_env.py` | G1 flat-terrain velocity-tracking environment on MuJoCo Warp (12 leg joints controlled by the policy) |
| `g1_train.py` | RSL-RL PPO training; writes `cfgs.pkl`, `model_<N>.pt`, and TensorBoard events |
| `g1_play.py` | Plays a trained checkpoint in the MuJoCo viewer with a camera that follows the robot |
| `g1_record.py` | Records a trained checkpoint to an animated GIF |
| `Dockerfile` | AWS Batch training image |
| `batch-train.sh` | Batch entrypoint: train, then upload the run to `s3://<CHECKPOINT_BUCKET>/mujoco/checkpoints/<JOB_ID>/` |
| `build-mujoco-image.sh` | Builds the image and pushes it to `physical-ai/mujoco:4.1.0-g1` in Amazon ECR |
| `mujoco-play.sh` | Downloads a Batch run from Amazon S3 and plays it in the viewer |

## Workstation quick start

```bash
cd ~/sample-aws-physical-ai-toolchain/mujoco-on-aws
./setup-mujoco-workstation.sh
source ~/mujoco/.venv/bin/activate
python check_mujoco.py
python g1_view.py              # GUI
python g1_benchmark.py 4096    # headless throughput
```

## AWS Batch quick start

```bash
./build-mujoco-image.sh        # prints MUJOCO_IMAGE_URI
```

Create a job definition with the image, command `["/opt/mujoco/batch-train.sh"]`, 16 vCPUs, 65536 MiB, 1 GPU, 8192 MiB shared memory, and `CHECKPOINT_BUCKET=<DataBucketName>`. Submit it to a GPU job queue. When the job succeeds:

```bash
./mujoco-play.sh <AWS_BATCH_JOB_ID>
```

## Notes

- Warp compiles its CUDA kernels on first use and caches them under `~/.cache/warp`; the first run on a new machine or container takes longer.
- The physics substeps of each policy step are recorded once as a CUDA graph and replayed, which removes most kernel-launch overhead.
