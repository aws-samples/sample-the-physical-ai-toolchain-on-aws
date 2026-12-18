# CDF Auto-Labeling on AWS

Auto-label robot manipulation episodes with NVIDIA [Cosmos Data Factory (CDF) Auto-Labeling](https://github.com/NVIDIA/cdf-auto-labeling) on AWS Batch. The job reads a LeRobot v2 dataset from Amazon S3 and writes per-episode object tracks, dense captions, visual QA, reasoning labels (events, summaries, QA) and a Cosmos Reason training export back to the same bucket.

- **One GPU instance per job:** a `g6e.4xlarge` (one NVIDIA L40S, 48 GB). SAM 3.1 detection runs first with the GPU to itself; then vLLM serves Cosmos Reason 2 8B in 60% of the GPU memory for the captioning, visual QA and reasoning stages.
- **Nothing leaves the account:** the vision-language model runs on the instance, and the models are staged once into the data bucket.
- **Source data is read-only:** results go under `labeling/` in the data bucket.

## Versions

| Component | Version |
|---|---|
| CDF Auto-Labeling | v1.1.0 (`nvcr.io/nvidia/cdf-*:1.1.0`, Apache-2.0) |
| Detection and tracking | SAM 3.1 Object Multiplex, `facebook/sam3.1` (gated) |
| Vision-language model | Cosmos Reason 2 8B, `nvidia/Cosmos-Reason2-8B` (gated) |
| Model server | vLLM `v0.11.0` (`vllm/vllm-openai`) |

## How a job runs

`batch-label.sh` is the job entrypoint. It:

1. Checks that `labeling/assets/STAGED` exists, then syncs the models and the cookbook to the instance.
2. Lists `videos/chunk-*/<CAMERA>/episode_NNNNNN.mp4` under `SOURCE_PREFIX` and keeps the first `MAX_EPISODES`.
3. Converts each video from AV1 to H.264. CDF decodes H.264, VP9 and MPEG-4 Part 2, not AV1.
4. Pulls the CDF stage images from NGC, and the SAM 3.1 detection image from Amazon ECR, and tags them with the local names the workflow runner uses.
5. Starts vLLM with Cosmos Reason 2 8B at `http://localhost:8000/v1`, limited to `VLLM_GPU_MEMORY` (default `0.60`) of the GPU.
6. Runs the CDF workflow runner with `cookbooks/robot-video-v1`: SAM 3.1 detection and tracking → captioning → visual QA → reasoning → training export, on the same GPU.
7. Uploads everything to `s3://<DataBucketName>/labeling/runs/<JOB_ID>/`, including on failure.

The CDF workflow runner starts each stage with `docker run`. The job definition therefore mounts the host's `/var/run/docker.sock`, and the stage containers run next to the job container on the same instance. The runner bind-mounts host paths at the same path inside each stage, so the job also mounts the host directory `/var/lib/cdf-labeling` at `/var/lib/cdf-labeling`. Give the job a dedicated compute environment: a container with the Docker socket controls the instance's Docker daemon.

## S3 layout

```text
s3://<DataBucketName>/
├── teleoperation-data/pick_place_data/      # source LeRobot v2 dataset (read only)
└── labeling/
    ├── assets/
    │   ├── models/sam3.1/sam3.1_multiplex.pt
    │   ├── models/Cosmos-Reason2-8B/
    │   ├── cookbooks/robot-video-v1/
    │   └── STAGED
    └── runs/<JOB_ID>/
        ├── input.jsonl                      # one line per episode: entry_id, source_uri, media_uri
        ├── run.json                         # status, timings, counts, versions, instance type
        ├── cookbook.yaml                    # the rendered cookbook this run used
        ├── source/episode_NNNNNN.mp4        # H.264 copies
        ├── data/episode_NNNNNN/{raw,contextual,task,sidecars,logs}/
        ├── export/                          # Cosmos Reason training export
        └── logs/{dry-run.txt,workflow-runner.log,vllm.log}
```

## Files

| File | Purpose |
|---|---|
| `stage-labeling-assets.sh` | Downloads SAM 3.1 and Cosmos Reason 2 8B from Hugging Face with a token from AWS Secrets Manager (`physical-ai/hf-token`) and uploads them, plus the cookbooks, to `labeling/assets/`. Provisioning runs it in the `<stack>-cdf-labeling-assets` CodeBuild project; it skips the models when `STAGED` exists |
| `cookbooks/robot-video-v1/` | CDF cookbook: SAM 3.1 prompts (`a robot arm`, `a robot hand`, `a blue box`, `a table`), robot-manipulation caption, evidence, MCQ and events prompts, and the question bank |
| `Dockerfile` | Job image: `nvcr.io/nvidia/cdf-workflow-runner:1.1.0` plus the Docker CLI, FFmpeg and the AWS CLI |
| `batch-label.sh` | Batch entrypoint (above) |
| `render_cookbook.py` | Writes the per-run cookbook: one data entry per episode, model paths and the vLLM endpoint |
| `sam3-detection/Dockerfile` | Detection stage image: NVIDIA's `cdf-detection-and-tracking-sam3-service:1.1.0` plus Meta's native `sam3` package, which SAM 3.1 needs and the NGC image does not include |
| `build-cdf-labeling-image.sh` | Builds both images and pushes them to `physical-ai/cdf-labeling:1.1.0` and `physical-ai/cdf-labeling:sam3-detection-1.1.0` in Amazon ECR |

## Job settings

| Setting | Value |
|---|---|
| Instance type | `g6e.4xlarge`, one job per instance |
| Resources | 16 vCPUs, 122880 MiB memory, 1 GPU |
| Command | `["/opt/cdf-labeling-on-aws/batch-label.sh"]` |
| Volumes | host `/var/run/docker.sock` → `/var/run/docker.sock`; host `/var/lib/cdf-labeling` → `/var/lib/cdf-labeling` |
| Environment | `DATA_BUCKET=<DataBucketName>`, `MAX_EPISODES=20` |
| Job role | read `teleoperation-data/*` and `labeling/assets/*`, write `labeling/runs/*` |

Optional environment variables: `SOURCE_PREFIX`, `CAMERA`, `COOKBOOK`, `EXPORT_FORMAT` (`cosmos-reason-v1.0`, `tao-vl-reason-v1.0` or `none`), `POLICY` (`fail` or `warn`), `VLLM_IMAGE`, `VLLM_GPU`, `STAGE_GPU`, `VLLM_GPU_MEMORY`, `CDF_TAG`. On an instance with two or more GPUs, set `STAGE_GPU=1` and `VLLM_GPU_MEMORY=0.90` to give vLLM and the stages a GPU each.

## Quick start

```bash
./stage-labeling-assets.sh        # once per account, after Hugging Face access is granted
./build-cdf-labeling-image.sh     # prints CDF_LABELING_IMAGE_URI
```

Then create the job definition with the settings above and submit it to the `g6e.4xlarge` job queue.

## Licenses

CDF Auto-Labeling is Apache-2.0. SAM 3.1 and Cosmos Reason 2 have their own model licenses; accept them on Hugging Face before staging. The training export's default `license` field is `CC BY-NC-ND 4.0`; set `--training-export-license` in `batch-label.sh` if your data has a different license.
