# SimFoundry on AWS

**Real-to-sim:** turn a short phone video of objects on a table into physics-ready simulation assets for Isaac Sim:
textured USD meshes with rigid bodies, estimated masses and convex-hull colliders, packaged as text USDA
and checked for stability in Isaac Sim. It runs [NVlabs SimFoundry](https://github.com/NVlabs/SimFoundry)
pipeline A on **AWS Deadline Cloud** GPU workers, with **Claude on Amazon Bedrock** for SimFoundry's
language-model calls.

```text
video.mp4 ─► Reconstruct (SimFoundry pipeline A) ─► Export (Isaac Sim USDA package) ─► Validate (settle check of every object)
             └──────────────────── one Deadline Cloud job: job_bundles/video_to_usda ───────────────────┘
```

Everything the build and the jobs use is in this repo. The image build clones only upstream SimFoundry, at
a pinned commit.

## What's here

| Path | Contents |
|---|---|
| [`../containers/simfoundry/`](../containers/simfoundry/) | `Dockerfile` (stages `base`, `app`), `buildspec.yml`, Bedrock and SAM 2.1 modules (`simfoundry_ext/`), `patches/`, build `scripts/`, the staged-wheel checksums (`wheels/`), the job tools (`tools/`), unit `tests/` |
| [`infra/`](infra/) | Terraform (`aws` + `awscc`): CodeBuild project, Deadline Cloud farm, queue, GPU fleet and queue environment, optional monitor, IAM, and (with `use_foundation=false`) the ECR repository and bucket |
| [`queue_environments/docker_bedrock.yaml`](queue_environments/docker_bedrock.yaml) | Runs every task inside the SimFoundry image, passes the queue role's credentials (Bedrock), and injects a Secrets Manager secret as environment variables |
| [`job_bundles/`](job_bundles/) | `video_to_usda`, `reconstruct`, `validate_assets`, `verify`, `smoke_test` (table below) |
| [`scripts/stage_wheels.sh`](scripts/stage_wheels.sh) | Stages the `bpy` wheel the build can't download from AWS |
| [`scripts/build_image.sh`](scripts/build_image.sh) | Zips this repo to S3 and starts the build, when you aren't building from GitHub |
| [`NOTICE`](NOTICE) | SimFoundry and third-party licences, and the adapted MIT-0 code |

### Job bundles

| Bundle | Does | Inputs | Outputs |
|---|---|---|---|
| **`video_to_usda`** | Reconstruct → export → validate, in one task on one GPU worker | `Video` (uploaded), `SceneName`, `SecretId`, `Segmenter`, `MinPassRate` | `output/<scene>/`, `output/<scene>_isaac/`, `output/<scene>_validation/` |
| `reconstruct` | SimFoundry pipeline A (+ C's random-action smoke test) only | `Video`, `SceneName`, `SecretId`, `Segmenter` | `output/<scene>/` |
| `validate_assets` | Export (optional) and settle-check an existing reconstruction | `ReconstructedScene` (a `reconstruct` output folder) | `output/<scene>_isaac/`, `output/<scene>_validation/` |
| `verify` | Checks an image on a GPU: CUDA in each env, FAISS GPU, Isaac Sim render, Bedrock and SAM 2.1 hooks, OpenUSD, the tools | `DockerImage` | log |
| `smoke_test` | Depth reconstruction of SimFoundry's bundled Fruits video + 5 OmniGibson rollouts. Needs no credentials | `DockerImage` | `output/fruits/`, `output/simulate/*.mp4` |

### What `video_to_usda` produces

| Path | Contents |
|---|---|
| `<scene>_isaac/<object>.usda` | One object at the origin. Drag it into an Isaac Sim stage, add a ground plane, press Play |
| `<scene>_isaac/scene.usda` | Every object at its reconstructed pose on a static floor |
| `<scene>_isaac/objects/<category>/<model>/` | The asset: `usd/<model>.usda` (rigid body, estimated mass, convex-hull colliders, OmniPBR material), textures, URDF |
| `<scene>_validation/summary.json` | `objects`, `passed`, `pass_rate`, `ok`, `failed`, and `supports` (objects with others resting on them) |
| `<scene>_validation/reports/<object>.json` | Per object: fell (m), pose offset (m), slide (m), mass, and the pose source (live PhysX) |
| `<scene>/` | SimFoundry's stage outputs, `run_status.json`, `application_smoke/random_action_smoke.mp4` |

All paths in `<scene>_isaac/` are relative, so the folder can be zipped and moved. The settle check raises
each object 3 cm, and it must land back within 1 cm of its reconstructed pose and slide less than 1 cm. An
object that another object rests on is checked in place instead, without the drop.

---

## Set up in a new AWS account

These steps create everything from scratch: the image build, and the Deadline Cloud farm, queue and GPU
fleet. They take about 3 hours, most of it the image build.

### 1. Choose a Region and check quotas

Use an AWS Deadline Cloud Region (`us-west-2` and `us-east-1` are tested). When Deadline Cloud creates the
fleet, it checks three of **its own** service quotas (Service Quotas → AWS Deadline Cloud). The fleet isn't
created if any of them is too low:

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
- **Hugging Face (for your own videos, not the smoke test):** a read-only token from an account that has
  accepted [FLUX.1 Kontext dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) and, for the
  default segmenter, [SAM 3](https://huggingface.co/facebook/sam3). Store it as a **JSON object**, which
  the queue environment requires:
  ```bash
  read -rs HF_TOKEN; printf '{"HF_TOKEN":"%s"}' "$HF_TOKEN" > /tmp/hf.json
  aws secretsmanager create-secret --name simfoundry/hf-token --secret-string file:///tmp/hf.json
  rm /tmp/hf.json; unset HF_TOKEN
  ```

### 3. Deploy the infrastructure

```bash
cd simfoundry-on-aws/infra
terraform init
terraform apply \
  -var aws_region=$AWS_REGION \
  -var use_foundation=false \
  -var source_type=GITHUB \
  -var github_repo_url=https://github.com/<owner>/sample-the-physical-ai-toolchain-on-aws.git \
  -var github_branch=<branch>
terraform output
```

| Variable | Default | Notes |
|---|---|---|
| `use_foundation` | `true` | `true` reads `/physical-ai/ecr/simfoundry` and `/physical-ai/datasets-bucket` from the [foundation](../foundation/) component (deploy it first). `false` creates a standalone ECR repository and bucket here |
| `source_type` | `S3` | `GITHUB`: CodeBuild clones the repo itself (a public repo needs no credentials). `S3`: `scripts/build_image.sh` uploads a zip, which works with uncommitted changes |
| `fleet_accelerators` | `["a10g", "l4", "l40s"]` | GPUs the fleet may use. With 16–32 vCPU and 120–128 GiB this selects g5.8xlarge, gr6.4xlarge, g6.8xlarge or g6e.4xlarge |
| `fleet_max_workers` | `4` | Limited by the quotas in step 1. The fleet scales from 0, so it costs nothing while idle |
| `fleet_gpu_runtime` | `grid:r580` | Isaac Sim 5.1 crashes at startup on 595-series drivers |
| `monitor_name`, `identity_center_instance_arn` | empty | Optional Deadline Cloud monitor at `https://<monitor_name>.<region>.deadlinecloud.amazonaws.com` (one per Region; needs an IAM Identity Center instance). Then add your Identity Center user to the farm, as `infra/monitor.tf` describes |
| `hf_secret_name` | `simfoundry/hf-token` | The secret the queue role may read |
| `environment`, `project_name` | `dev`, `physical-ai` | Name prefix: `physical-ai-dev-simfoundry-*` |

With `use_foundation=false` it creates 22 resources, or 29 with the monitor.

### 4. Build the image

Stage the wheels the build can't download from AWS, once per bucket, from your workstation. SimFoundry pins
`bpy==4.0`, which PyPI no longer has, and `download.blender.org` blocks AWS build hosts. See
[`containers/simfoundry/wheels/README.md`](../containers/simfoundry/wheels/README.md).

```bash
cd ../..   # repo root
AWS_REGION=$AWS_REGION simfoundry-on-aws/scripts/stage_wheels.sh   # downloads 390 MB, checks SHA256SUMS, uploads
aws codebuild start-build --project-name "$(terraform -chdir=simfoundry-on-aws/infra output -raw codebuild_project)"
```

The build takes about 2 hours on `BUILD_GENERAL1_2XLARGE` and pushes
`terraform -chdir=simfoundry-on-aws/infra output -raw image_uri` (about 50 GiB compressed). With
`source_type=S3`, run `simfoundry-on-aws/scripts/build_image.sh --wait` instead.

### 5. Point the Deadline CLI at the farm

```bash
cd simfoundry-on-aws
deadline config set defaults.farm_id     "$(terraform -chdir=infra output -raw farm_id)"
deadline config set defaults.queue_id    "$(terraform -chdir=infra output -raw queue_id)"
deadline config set defaults.farm_region "$AWS_REGION"
IMAGE="$(terraform -chdir=infra output -raw image_uri)"
```

If you sign in to Deadline Cloud Monitor desktop, it can change the CLI's default AWS profile. If
submissions then fail with `Resource of type farm … does not exist`, add `--profile <aws-profile>
--region $AWS_REGION` to each `deadline` command.

### 6. Verify, then run your own video

| # | Job | Command (from `simfoundry-on-aws/`) | Passes when |
|---|---|---|---|
| 1 | Image check | `deadline bundle submit job_bundles/verify -p DockerImage=$IMAGE` | The log ends with `SimFoundry image verified` |
| 2 | Smoke test | `deadline bundle submit job_bundles/smoke_test -p DockerImage=$IMAGE` | 6/6 tasks; `output/fruits/s2_da/point_cloud.ply` about 1.2 M points; five rollout videos |
| 3 | Video → USDA | `deadline bundle submit job_bundles/video_to_usda -p DockerImage=$IMAGE -p SecretId=simfoundry/hf-token -p SceneName=my -p Video=$PWD/my.mp4` | `output/my/run_status.json` all `0`; `output/my_validation/summary.json` has `"ok": true` |

Wait with `deadline job wait --job-id <id>`, and fetch the results with
`deadline job download-output --job-id <id>`. Use `-p Segmenter=sam2-bedrock` if your Hugging Face account
has no SAM 3 access. To re-check a reconstruction, submit `job_bundles/validate_assets` with
`-p ReconstructedScene=<path to output/my>`.

**Capturing a video.** Film 10–30 s with a phone at 1280×720 or more, about 1 m from the table, circling
slowly in even light. Convert it to MP4 without re-encoding:
`ffmpeg -i my.MOV -map 0:v:0 -c copy -an -movflags +faststart my.mp4`.

**Check the results before you use them.** The pipeline estimates each object's shape from a single
reference frame, and a language model names the objects and estimates their masses. So:
- **Object lists vary between runs, and can include objects that aren't there.** For example, the table
  itself, or a block under an object. The settle check confirms objects are physically **stable**, not
  that they exist. Delete extra objects from `scene.usda`, or use the per-object `.usda` files.
- **Scale can be off**, especially with short clips. If you know an object's size, set `xformOp:scale`.
- **Masses are estimates.** Set `physics:mass` on the object's `link_textured_mesh` if it matters.
- **Transparent objects** (clear plastic, glass) pick up a generated background in their texture. Give
  them a glass material, such as `OmniGlass`, in Isaac Sim.

### 7. Tear down

```bash
B=$(terraform -chdir=infra output -raw bucket)
aws ecr batch-delete-image --repository-name physical-ai/simfoundry \
  --image-ids "$(aws ecr list-images --repository-name physical-ai/simfoundry --query imageIds --output json)"
aws s3 rm "s3://$B" --recursive
terraform -chdir=infra destroy -var aws_region=$AWS_REGION -var use_foundation=false   # same -var values as apply
aws secretsmanager delete-secret --secret-id simfoundry/hf-token   # and rotate the token
```

Terraform won't delete a non-empty ECR repository or bucket, which is why they're emptied first (with
`use_foundation=false`). The `/aws/deadline/<farm-id>/…` log groups that Deadline Cloud creates remain:
delete them if you don't need the logs.

---

## Validated

A cold deployment in **us-west-2**, 2026-12-08: the steps above from a fresh clone of this repo, with
`fleet_accelerators = ["l40s"]` (g6e.4xlarge: NVIDIA L40S 46 GB, 16 vCPU, 128 GiB, driver 580.196.07).

| Step | Result |
|---|---|
| 3. `terraform apply` | ✅ 29 resources (with the monitor), first apply |
| 4. `stage_wheels.sh` + build from GitHub | ✅ 1 h 33 min build + 26 min push; 50.3 GiB |
| 6.1 `verify` | ✅ 20 min, cold worker |
| 6.2 `smoke_test` | ✅ 6/6 tasks, 22 min |
| 6.3 `video_to_usda`, Fruits (SimFoundry's example) | ✅ 1 h 20 min; 6 objects, **6/6** pass (two plates, banana, apple, orange, pear) |
| 6.3 `video_to_usda`, a clear water bottle (15.8 s phone video) | ✅ 36 min; **1/1** (8.3 × 8.3 × 29.3 cm) |
| 6.3 `video_to_usda`, a Rubik's cube (7.8 s phone video) | ✅ 1 h 12 min; 3 objects, **3/3**. Two of them aren't in the video: a wood block, probably the table, under the cube and a second cube, checked as a support |
| `validate_assets` on the Fruits result | ✅ 6/6, 19 min |

The image is built for compute capability 8.6 (A10G) and 8.9 (L4, L40S); with this image, `verify` also passed on A10G.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `terraform apply` fails on the fleet: `Limit exceeded … on-demand-g-instance-gpu`, vCPUs or `ebs-volume` | Raise the quotas in step 1, or lower `fleet_max_workers` |
| A job stays `READY` with no worker for a long time | No EC2 capacity for the allowed GPU types. Wait, or allow more types in `fleet_accelerators` |
| `Crash detected` in `librtx.scenedb.plugin.so` | The workers have a 595-series driver: keep `fleet_gpu_runtime = "grid:r580"` |
| `could not read secret … into the container environment` | The secret is missing, the queue role can't read it, or it isn't a JSON object |
| `AccessDeniedException` on `bedrock:InvokeModel` | Enable the models in Bedrock in this Region, or check `bedrock_model_ids` |
| Build fails in `install_hunyuan.sh` with `No matching distribution found for bpy==4.0`, or with `Staged wheels missing or wrong` | Run `scripts/stage_wheels.sh` for this Region's bucket (step 4) |
| Build fails pulling `nvidia/cuda` with `toomanyrequests` | Docker Hub's anonymous rate limit on shared CodeBuild IPs: start the build again |
| A stage fails with `OSError: [Errno 12] Cannot allocate memory` | Strict memory accounting on service-managed workers. The image sets `TORCHINDUCTOR_COMPILE_THREADS=1`. Keep the fleet's memory at 120–128 GiB |
| `<scene>_validation/summary.json` says `"ok": false` | Read the failed objects' `reports/<object>.json`. Extra objects the pipeline invented often fail. Remove them, or lower `-p MinPassRate` |

## Licences

Building the image accepts the NVIDIA Omniverse License Agreement and the BEHAVIOR-1K dataset terms.
Some weights baked into the image (Hunyuan3D-2.1, FoundationPose, FoundationStereo) are licensed for
research or non-commercial use only, and Hunyuan3D-2.1 grants no rights in the EU, the UK or South
Korea. FLUX.1 Kontext dev, which jobs download at run time, is non-commercial. **Use this for
evaluation, and keep the image in a private ECR repository.** See [`NOTICE`](NOTICE).

## Cost (us-west-2, on-demand)

| Item | Cost |
|---|---|
| Image build (CodeBuild 2XLARGE, about 2 h) | about $27 |
| GPU workers on Deadline Cloud | $1.85/h (gr6.4xlarge, L4) to $3.61/h (g6e.4xlarge, L40S), per worker, from start-up to scale-in |
| One `video_to_usda` job (35–80 min, plus about 15 min of start-up on a cold worker) | about $1.50–5, plus Bedrock |
| `verify` + `smoke_test` | about $2–4 |
| Idle | $0 compute; ECR about $5 a month for the image |

## Unit tests

```bash
uv run --no-project --python 3.12 --with pytest --with pillow --with usd-core \
  pytest containers/simfoundry/tests -q
```
