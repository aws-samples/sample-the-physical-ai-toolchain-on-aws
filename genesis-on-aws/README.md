# Genesis on AWS

Run [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world) (Apache 2.0) on AWS in two ways:

- **GUI on Amazon EC2:** open the Unitree G1 in the Genesis viewer on the Amazon DCV workstation, and measure headless throughput with thousands of parallel environments.
- **Headless at scale on AWS Batch:** train a G1 flat-terrain walking policy with RSL-RL PPO on a GPU instance, store the run in Amazon S3, then play it back in the viewer.

Genesis is the simulator. RSL-RL does the reinforcement learning.

## Versions

| Component | Version |
|---|---|
| Python | 3.12 (uv virtual environment) |
| PyTorch | 2.11.0, CUDA 12.8 wheel |
| Genesis World | 1.5.0 |
| RSL-RL | `rsl-rl-lib` 5.5.2 |
| Unitree G1 model | MuJoCo Menagerie `unitree_g1/g1.xml`, commit `526cc497` |

## Files

| File | Purpose |
|---|---|
| `setup-genesis-workstation.sh` | Installs uv, creates `~/genesis/.venv`, installs PyTorch and Genesis, downloads the G1 model |
| `requirements.txt` | Pinned Python packages, shared by the workstation and the image |
| `fetch-g1-assets.sh` | Downloads only `unitree_g1` from MuJoCo Menagerie at a pinned commit |
| `check_genesis.py` | Prints package versions, GPU status, and whether the G1 model is present |
| `g1_view.py` | Opens the G1 in the Genesis viewer and holds its default pose |
| `g1_benchmark.py` | Measures headless env-steps per second for N parallel G1 environments |
| `g1_env.py` | G1 flat-terrain velocity-tracking environment (12 leg joints controlled by the policy) |
| `g1_train.py` | RSL-RL PPO training; writes `cfgs.pkl`, `model_<N>.pt`, and TensorBoard events |
| `g1_play.py` | Plays a trained checkpoint in the viewer |
| `Dockerfile` | AWS Batch training image |
| `batch-train.sh` | Batch entrypoint: train, then upload the run to `s3://<CHECKPOINT_BUCKET>/genesis/checkpoints/<JOB_ID>/` |
| `build-genesis-image.sh` | Builds the image on the workstation and pushes it to `physical-ai/genesis:1.5.0-g1` in Amazon ECR |
| `genesis-play.sh` | Downloads a Batch run from Amazon S3 and plays it in the viewer |

`g1_env.py` and `g1_train.py` are adapted from the Genesis Go2 locomotion example (`examples/locomotion`, v1.5.0).

## Workstation quick start

```bash
cd ~/sample-aws-physical-ai-toolchain/genesis-on-aws
./setup-genesis-workstation.sh
source ~/genesis/.venv/bin/activate
python check_genesis.py
python g1_view.py              # GUI
python g1_benchmark.py 4096    # headless throughput
```

Measured on a `g7.12xlarge` workstation (NVIDIA RTX PRO 4500 Blackwell, driver 595.71.05): 4,096 G1 environments built in 52.9 s and ran at 473,292 env-steps/s.

## AWS Batch quick start

```bash
./build-genesis-image.sh       # prints GENESIS_IMAGE_URI
```

Create a job definition with the image, command `["/opt/genesis/batch-train.sh"]`, 16 vCPUs, 65536 MiB, 1 GPU, 8192 MiB shared memory, and `CHECKPOINT_BUCKET=<DataBucketName>`. Submit it to the existing `isaac-lab-g1-queue`. When the job succeeds:

```bash
./genesis-play.sh <AWS_BATCH_JOB_ID>
```

## Notes

- Genesis 1.5.0 rejects `ViewerOptions(max_FPS=...)`; use `refresh_rate` or leave it unset.
- The Nyx path-traced camera (`gs-nyx-plugin`) is not used. Nyx documents support for Genesis 1.4.x only, and its quickstart light API fails validation on 1.5.0.
- Walking: set `MAX_ITERATIONS=1500`. On one `g6e.4xlarge` (NVIDIA L40S), training took 585.5 s, episodes reached the full 20 s, and the robot walks without falling. The 101-iteration default only checks the pipeline.
