# Real2Sim on AWS

Turn a short phone video of objects on a table into physics-ready simulation assets for Isaac Sim:
textured USD meshes with rigid bodies, estimated masses and convex-hull colliders. It runs
[NVlabs SimFoundry](https://github.com/NVlabs/SimFoundry) pipeline A on **AWS Deadline Cloud** GPU
workers, with **Claude on Amazon Bedrock** for SimFoundry's language-model calls.

```text
video.mp4 ─► Reconstruct (SimFoundry pipeline A, GPU) ─► Export (USDA package) ─► Validate (Isaac Sim settle check)
```

> **Status.** Phases 1–2 of [the plan](../real2sim/PLAN-real2sim-on-aws.md) are in progress.
> Infrastructure, the image and the `verify` / `smoke_test` bundles are in this folder. The
> uploaded-video and settle-check bundles are still in [`../real2sim/`](../real2sim/) (`video_to_sim/`,
> `isaac_check/`), and they move here next. Everything here is self-contained: the image build clones
> only upstream SimFoundry.

## What's here

| Path | Contents |
|---|---|
| [`../containers/real2sim/`](../containers/real2sim/) | `Dockerfile` (stages `base`, `app`), `buildspec.yml`, Bedrock and SAM 2.1 modules (`simfoundry_ext/`), `patches/simfoundry-hooks.patch`, build `scripts/`, unit `tests/` |
| [`infra/`](infra/) | Terraform (`aws` + `awscc`): CodeBuild project; Deadline Cloud farm, queue, GPU fleet, queue environment (`deadline.tf`); IAM; optional standalone ECR repository and bucket |
| [`queue_environments/docker_bedrock.yaml`](queue_environments/docker_bedrock.yaml) | Runs every task inside the Real2Sim image, passes the queue role's credentials (Bedrock), and injects a Secrets Manager secret as environment variables |
| [`job_bundles/verify/`](job_bundles/verify/) | Checks an image on a GPU worker: CUDA in each env, FAISS GPU, Isaac Sim render, Bedrock and SAM 2.1 hooks, OpenUSD |
| [`job_bundles/smoke_test/`](job_bundles/smoke_test/) | SimFoundry depth reconstruction of the bundled Fruits video, plus 5 OmniGibson rollouts. Needs no credentials |
| [`scripts/build_image.sh`](scripts/build_image.sh) | Zips this repo to S3 and starts the build, for when you aren't building from GitHub |
| [`NOTICE`](NOTICE) | SimFoundry and third-party licences; the adapted MIT-0 code |

---

## Set up in a new AWS account

The steps below create everything from scratch: image build, Deadline Cloud farm, queue and GPU fleet.
They take about 3 hours, almost all of it the image build.

### 1. Choose a Region and check quotas

Use an AWS Deadline Cloud Region. `us-west-2` and `us-east-1` are tested. Deadline Cloud checks three
of **its own** service quotas (Service Quotas → AWS Deadline Cloud) when it creates the fleet. The
fleet isn't created if any of them is too low:

| Quota | Code | New-account value | For 4 workers |
|---|---|---|---|
| OnDemand G instance GPUs per region | `L-5D6BA491` | 0 | 4 |
| OnDemand vCPUs per region | `L-3ED8FD3C` | 50 | 128 (4 × 32) |
| Storage for General Purpose SSD (gp3) volumes, in TiB | `L-711C7611` | 1 | 2 (4 × 500 GiB) |

```bash
export AWS_REGION=us-west-2
for q in L-5D6BA491:4 L-3ED8FD3C:128 L-711C7611:2; do
  aws service-quotas request-service-quota-increase \
    --service-code deadline --quota-code ${q%%:*} --desired-value ${q##*:}
done
```

Until they're approved, `fleet_max_workers = 1` fits the defaults (1 GPU, 32 vCPU, 500 GiB).

### 2. Prerequisites

- **Tools:** Terraform 1.5+, AWS CLI v2, and `pip install deadline openjd-cli` (Deadline Cloud CLI and
  OpenJD CLI). Docker and a GPU are **not** needed locally.
- **Bedrock:** access to Claude Opus 5.5 and Sonnet 5.5 in the Region. Check with
  `aws bedrock get-foundation-model-availability --model-id anthropic.claude-opus-5-5`.
- **Hugging Face (for real videos, not the smoke test):** a read-only token from an account that has
  accepted [FLUX.1 Kontext dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) and, for the
  default segmenter, [SAM 3](https://huggingface.co/facebook/sam3). Store it as a **JSON object**, which
  the queue environment requires:
  ```bash
  read -rs HF_TOKEN; printf '{"HF_TOKEN":"%s"}' "$HF_TOKEN" > /tmp/hf.json
  aws secretsmanager create-secret --name real2sim/hf-token --secret-string file:///tmp/hf.json
  rm /tmp/hf.json; unset HF_TOKEN
  ```

### 3. Deploy the infrastructure

```bash
cd real2sim-on-aws/infra
terraform init
terraform apply \
  -var aws_region=$AWS_REGION \
  -var use_foundation=false \
  -var source_type=GITHUB \
  -var github_repo_url=https://github.com/<owner>/sample-the-physical-ai-toolchain-on-aws.git \
  -var github_branch=<branch> \
  -var fleet_max_workers=4
terraform output
```

| Variable | Default | Notes |
|---|---|---|
| `use_foundation` | `true` | `true` reads `/physical-ai/ecr/real2sim` and `/physical-ai/datasets-bucket` from the [foundation](../foundation/) component (deploy it first). `false` creates a standalone ECR repository and bucket here |
| `source_type` | `S3` | `GITHUB`: CodeBuild clones the repo itself (a public repo needs no credentials). `S3`: `scripts/build_image.sh` uploads a zip, which works with uncommitted changes |
| `enable_deadline` | `true` | Creates the farm, queue, GPU fleet (A10G/L4/L40S, `grid:r580`, Docker add-on, 16–32 vCPU, 120–128 GiB, 500 GiB root) and the queue environment |
| `fleet_max_workers` | `4` | Limited by the quotas in step 1 |
| `hf_secret_name` | `real2sim/hf-token` | The secret the queue role may read |
| `monitor_name`, `identity_center_instance_arn` | empty | Optional Deadline Cloud monitor at `https://<monitor_name>.<region>.deadlinecloud.amazonaws.com` (one per Region; needs an IAM Identity Center instance). Then add your Identity Center user to the farm, as `infra/monitor.tf` describes |
| `environment`, `project_name` | `dev`, `physical-ai` | Name prefix: `physical-ai-dev-real2sim-*` |

It creates the ECR repository, the bucket, the CodeBuild project and its role, the Deadline Cloud farm,
queue, fleet and association, the queue environment, and the queue and fleet roles. With
`enable_deadline=true` that's 21 resources. The fleet scales from 0, so it costs nothing while idle.

### 4. Build the image

First stage the wheels the build can't download from AWS. SimFoundry pins `bpy==4.0`, which PyPI no
longer has, and `download.blender.org` blocks AWS build hosts. Run this once per bucket, from your
workstation:

```bash
AWS_REGION=$AWS_REGION real2sim-on-aws/scripts/stage_wheels.sh   # downloads 390 MB, checks SHA256SUMS, uploads
```

Then start the build:

```bash
aws codebuild start-build --project-name "$(terraform output -raw codebuild_project)"     # source_type=GITHUB
# or, from the repo root, with source_type=S3:
real2sim-on-aws/scripts/build_image.sh --wait
```

The build takes about 2 h 15 min on `BUILD_GENERAL1_2XLARGE` and pushes `terraform output -raw image_uri`
(about 50 GiB compressed). Follow it with `aws logs tail "$(terraform output -raw codebuild_log_group)" --follow`.

### 5. Point the Deadline CLI at the farm

```bash
deadline config set defaults.farm_id     "$(terraform output -raw farm_id)"
deadline config set defaults.queue_id    "$(terraform output -raw queue_id)"
deadline config set defaults.farm_region "$AWS_REGION"
IMAGE="$(terraform output -raw image_uri)"
```

If you sign in to Deadline Cloud Monitor desktop, it can change the CLI's default AWS profile. If
submissions then fail with `Resource of type farm … does not exist`, add `--profile <aws-profile>
--region $AWS_REGION` to each `deadline` command.

### 6. Verify: run these in order

| # | Job | Command (from `real2sim-on-aws/`) | Passes when | Time |
|---|---|---|---|---|
| 1 | Image check | `deadline bundle submit job_bundles/verify -p DockerImage=$IMAGE` | Log ends with `Real2Sim image verified`; Isaac Sim renders a lit frame | about 20 min cold, 5 min warm |
| 2 | Smoke test | `deadline bundle submit job_bundles/smoke_test -p DockerImage=$IMAGE` | 6/6 tasks; `point_cloud.ply` about 1.2 M points, median depth about 1 m; five 3840×720 rollout videos | about 35 min |
| 3 | Your video → USDA | `deadline bundle submit ../real2sim/video_to_sim -p DockerImage=$IMAGE -p SecretId=real2sim/hf-token -p Video=$PWD/my.mp4 -p SceneName=my` | `run_status.json` all 0; then `export_for_isaac.py` writes `<object>.usda` | 35–100 min |
| 4 | Settle check | `deadline bundle submit ../real2sim/isaac_check --max-retries-per-task 1 -p DockerImage=$IMAGE -p ReconstructedScene=… -p AstraScriptDir=$PWD/../isaac-sim-on-aws/astra-scene` | Every object: fell 3 cm, pose offset < 1 cm, slide < 1 cm | about 25 s per object warm |

Wait with `deadline job wait --job-id <id>`, and fetch results with `deadline job download-output --job-id <id>`.
Steps 3 and 4 are described in detail, with the Fruits, bottle and Rubik's cube results, in
[`../real2sim/Real2Sim on Deadline Cloud — README.md`](../real2sim/Real2Sim%20on%20Deadline%20Cloud%20—%20README.md).

### 7. Tear down

```bash
terraform destroy -var aws_region=$AWS_REGION -var use_foundation=false   # same -var values as apply
aws secretsmanager delete-secret --secret-id real2sim/hf-token   # and rotate the token
```

With `use_foundation=false`, empty the bucket and the ECR repository first: Terraform won't delete them
while they hold objects or images. The `/aws/deadline/<farm-id>/…` log groups that Deadline Cloud creates
remain; delete them if you don't need the logs.

### Verified results

Both regions ran the steps above with Fruits, SimFoundry's example video:

| Step | us-west-2 (2026-12-04) | us-east-1, a fresh deployment (2026-12-07) |
|---|---|---|
| Infrastructure | Image build only (`enable_deadline=false`); the farm was a CloudFormation prototype | Everything from this Terraform: 21 resources. Also torn down and re-applied from scratch |
| Image build | ✅ from an S3 zip, 2 h 1 min, 50.3 GiB | ✅ **from GitHub**, 2 h 2 min (96 min build + 26 min push), with the staged `bpy` wheel |
| 1. `verify` | ✅ L4, driver 580.178.04 | ✅ L4, driver 580.196.07: CUDA in all 4 envs, FAISS GPU, Isaac Sim 5.1.0 render fully lit, Bedrock hooks, usd-core 0.26.8 |
| 2. `smoke_test` | ✅ 6/6; 1,185,793 points, median depth 1.0496 m | ✅ 6/6; 1,185,793 points, median depth 1.0494 m |
| 3. Fruits → `video_to_sim` → export | ✅ 1 h 45 min on L4; 7 objects | ✅ 1 h 46 min on **A10G (g5.8xlarge, 32 vCPU)**; 7 objects; Bedrock (Claude Opus 5.5) and the replicated Hugging Face secret |
| 4. Settle check | 6/6 free-standing objects ✅ | 6/6 free-standing objects ✅ |

Both runs reconstructed the 7 objects that are on the table: two plates, banana, apple, pear, an orange
(also named `tangerine` or `orange_tangerine`), and a **thin black square mat under the teal plate**. That
mat is real; the earlier prototype run missed it. Its settle check fails (it slid 19.5 cm in us-west-2)
because the check **drops the target 3 cm while another object rests on it**: the mat is pushed into the
plate above and squeezed out sideways. For objects that support others, check stability without the drop
(planned: a support-aware mode). Estimated masses vary between runs (the mat was 0.62 kg, then 1.95 kg),
because Claude picks the reference frame and estimates the properties: check them before you rely on them.

Bugs this validation found and fixed:
- **The IAM roles weren't ready yet.** Terraform now waits for them to propagate before it creates the queue and fleet.
- **`bpy` 4.0 can't be downloaded from AWS.** PyPI deleted it, and Blender's index blocks AWS hosts, so
  it's staged in S3 (`scripts/stage_wheels.sh`).
- **A buildspec command wasn't a string.** It had a YAML type error.
- **Stage 13 failed with `ENOMEM` on 32-vCPU workers.** Torch inductor forked one compile worker per
  vCPU, which strict memory accounting refused. Fixed with `TORCHINDUCTOR_COMPILE_THREADS=1`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `terraform apply` fails on the fleet: `Limit exceeded … on-demand-g-instance-gpu`, vCPUs or `ebs-volume` | Raise the quotas in step 1, or lower `fleet_max_workers` |
| A job stays `READY` with no worker for a long time | EC2 capacity for the allowed GPU types; wait, or add types to `fleet_accelerators` |
| `Crash detected` in `librtx.scenedb.plugin.so` | The workers have a 595-series driver: keep `fleet_gpu_runtime = "grid:r580"` |
| `could not read secret … into the container environment` | The secret is missing, not readable by the queue role, or not a JSON object |
| `AccessDeniedException` on `bedrock:InvokeModel` | Enable the models in Bedrock in this Region; check `bedrock_model_ids` |
| Build fails in `install_hunyuan.sh`: `No matching distribution found for bpy==4.0`, or `Staged wheels missing or wrong` | Run `scripts/stage_wheels.sh` for this region's bucket (step 4). See [`containers/real2sim/wheels/README.md`](../containers/real2sim/wheels/README.md) |
| Build fails pulling `nvidia/cuda` with `toomanyrequests` | Docker Hub's anonymous rate limit on shared CodeBuild IPs: start the build again |

## Licences

Building the image accepts the NVIDIA Omniverse License Agreement and the BEHAVIOR-1K dataset terms.
Some weights baked into the image (Hunyuan3D-2.1, FoundationPose, FoundationStereo) are licensed for
research or non-commercial use only, and Hunyuan3D-2.1 grants no rights in the EU, the UK or South
Korea. FLUX.1 Kontext dev, which jobs download at run time, is non-commercial. **Use this for
evaluation, and keep the image in a private ECR repository.** See [`NOTICE`](NOTICE).

## Cost (us-west-2, on-demand, measured on the prototype)

| Item | Cost |
|---|---|
| Image build (CodeBuild 2XLARGE, about 2 h 15 min) | about $27 |
| Verify + smoke test | about $5–6 |
| One video, 1–2 objects (gr6.4xlarge at $1.85/h, cold worker included) | about $1.50–4 plus Bedrock |
| Idle | $0 compute; ECR about $5 a month |

## Unit tests

```bash
uv run --no-project --with pytest --with pillow pytest containers/real2sim/tests -q
```
