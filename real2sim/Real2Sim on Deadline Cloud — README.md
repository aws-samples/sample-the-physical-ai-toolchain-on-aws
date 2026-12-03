# Real2Sim Foundry on AWS Deadline Cloud: step-by-step test guide

This guide runs the Real2Sim Foundry workflow end to end on **AWS Deadline Cloud**: a tabletop video becomes a physics-ready simulation scene, which is then tested with a robot pick-and-place. It is built on the SimFoundry samples in
[aws-deadline/deadline-cloud-samples PR #347](https://github.com/aws-deadline/deadline-cloud-samples/pull/347)
(commit `23724d0`, not merged yet). It follows the repo's
[`skills/deadline-cloud-job`](https://github.com/aws-deadline/deadline-cloud-samples/tree/mainline/skills/deadline-cloud-job)
guide for writing, testing and submitting job bundles.

> **Status.** All four stages were run end to end on AWS Deadline Cloud in us-west-2 between
> 2026-11-27 and 2026-11-29, with the Fruits example video, and all passed. Each stage ends with the
> results of that run, and [Cost of the test run](#cost-of-the-test-run) lists what it cost.

---

## What you will run

| Stage | Job bundle | What it does | Image | Time measured in the PR |
|---|---|---|---|---|
| 1 Smoke test | `containers/simfoundry/job_bundle` | Depth reconstruction on an example video, plus OmniGibson rollouts in 5 published scenes | `simfoundry:9e34ebe-rocky10` | 25–35 min |
| 2 Real-to-sim | `containers/simfoundry/full_pipeline/job_bundle` | All of SimFoundry pipeline A, using **Claude on Bedrock** instead of Gemini and FLUX for image edits, producing a reconstructed OmniGibson scene | `…-rocky10-bedrock` | 96 min (6 objects, 1× L4) |
| 3 Robot test | `containers/simfoundry/pick_place_sweep/job_bundle` | Franka pick-and-place (a scripted planner and the π0.5 policy) in a published scene and in your reconstructed one | `…-rocky10-pick` | 17 min (8 tasks, 4 warm workers) |
| 4 Validation gate *(new)* | `real2sim/isaac_check` (this repo) | Runs `astra_scene_to_isaac.py` (settle check with the G1) on the reconstructed USD | `…-rocky10-pick` | — |

```
video ──► [2] full_pipeline ──► output/<scene>/ ──┬─► [3] pick_place_sweep ──► result.json + rollout.mp4
                                                  └─► [4] isaac_check      ──► ASTRA_ISAAC_REPORT
```

Files in this folder:

| Path | Contents |
|---|---|
| [`infra/real2sim-stack.yaml`](infra/real2sim-stack.yaml) | CloudFormation: ECR repository, CodeBuild image build, job attachments bucket, Deadline Cloud farm, queue, GPU fleet, IAM roles and an optional Deadline Cloud monitor |
| [`infra/deploy.sh`](infra/deploy.sh) | Deploys the stack, adds the SimFoundry queue environment, and optionally starts the image build |
| [`isaac_check/template.yaml`](isaac_check/template.yaml) | Stage 4 job bundle (settle check), with [`scripts/compose_simfoundry_scene.py`](isaac_check/scripts/compose_simfoundry_scene.py) |
| [`video_to_sim/template.yaml`](video_to_sim/template.yaml) | Stage 2 for your own uploaded video |
| [`video_to_sim/scripts/export_for_isaac.py`](video_to_sim/scripts/export_for_isaac.py) | Packages a reconstruction as Isaac Sim USDA files |

---

## Step 0 — Prerequisites

**On the machine you submit from.** Any OS, including an Apple-silicon Mac: the images build in
AWS CodeBuild (step 3), so you don't need Docker, a `linux/amd64` host or 250 GB of free disk.

```bash
# AWS CLI v2 and git: install them with your OS package manager
python3 -m venv ~/.venvs/deadline && . ~/.venvs/deadline/bin/activate
pip install deadline openjd-cli          # Deadline Cloud CLI + OpenJD CLI (for local checks)
deadline --version                       # PR tested with 0.60.11; 0.60.12 also works
aws sts get-caller-identity              # confirm the account
```

**Accounts and access**
- [ ] **Deadline Cloud quotas.** Deadline Cloud checks three of its own quotas (Service Quotas → AWS
      Deadline Cloud) when it creates or updates the fleet, multiplying each per-worker maximum by the
      fleet's maximum worker count. The fleet isn't created if any of them is too low:

      | Quota | Code | New-account value | Needed for 4 workers |
      |---|---|---|---|
      | OnDemand G instance GPUs per region | `L-5D6BA491` | 0 | 4 (4 × 1 GPU) |
      | OnDemand vCPUs per region | `L-3ED8FD3C` | 50 | 128 (4 × 32 vCPU maximum) |
      | Storage for General Purpose SSD (gp3) volumes, in TiB | `L-711C7611` | 1 | 2 (4 × 500 GiB) |

      ```bash
      for q in L-5D6BA491:4 L-3ED8FD3C:128 L-711C7611:2; do
        aws service-quotas request-service-quota-increase --region <region> \
          --service-code deadline --quota-code ${q%%:*} --desired-value ${q##*:}
      done
      ```
      With the default quotas, a fleet of `MAX_WORKERS=1` fits (32 vCPU, 500 GiB, 1 GPU). For Spot
      workers, the quotas are `L-2CCF07BF` (GPUs) and `L-F4A135EC` (vCPUs).
- [ ] **Bedrock:** Claude Opus 5.5 and Sonnet 5.5 enabled in the fleet's Region (used by stage 2).
- [ ] **Hugging Face:** a fine-grained, read-only token from an account that has accepted the
      [FLUX.1 Kontext dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) licence. Also
      request [SAM 3](https://huggingface.co/facebook/sam3) access, or use `Segmenter=sam2-bedrock`
      (see stage 2). Approval can take a while, so request access first.
- [ ] **Licences:** the images include non-commercial components (FLUX.1 Kontext dev, cuRobo under the
      NVIDIA License, π0.5 weights under the Gemma terms), and building the image accepts the NVIDIA Omniverse License Agreement.
      **Treat this as internal research or evaluation only, and keep the images in a private ECR repository.**

---

## Step 1 — Get the code (PR branch)

```bash
git clone https://github.com/aws-deadline/deadline-cloud-samples.git
cd deadline-cloud-samples
git fetch origin pull/347/head:simfoundry-pr
git checkout simfoundry-pr
git log -1 --format=%h          # write down the commit you tested (PR head was 23724d0)
python3 scripts/validate_repository.py   # repo's own static checks: 35 unit tests + Markdown links
```

The PR can still change before it merges, so stay on the commit you recorded. The CodeBuild
project in step 3 builds from the same commit (stack parameter `SamplesCommit`).

---

## Step 2 — Create the farm, queue and fleet

[`infra/deploy.sh`](infra/deploy.sh) deploys [`infra/real2sim-stack.yaml`](infra/real2sim-stack.yaml)
as the CloudFormation stack `real2sim`, then adds the queue environment from the PR checkout.

```bash
cd <this-repo>/real2sim/infra
AWS_REGION=us-west-2 ./deploy.sh <path-to>/deadline-cloud-samples          # add --build to also start step 3
# If the GPU quota increase is still pending, deploy with no workers and raise it later:
AWS_REGION=us-west-2 MAX_WORKERS=0 ./deploy.sh <path-to>/deadline-cloud-samples --build
```

The script prints the farm and queue IDs and the `deadline config` commands for step 2.6.

### 2.1 Farm
`real2sim-farm`.

### 2.2 Fleet: Linux, service-managed, GPU (`real2sim-gpu-fleet`)

| Setting | Value | Why |
|---|---|---|
| OS | Linux, x86_64 | |
| Software add-on | **Docker** | Every task runs inside the container |
| GPU | **1× NVIDIA A10G or L4 (24 GB)** per worker | The tested GPUs; the image is built for compute capability `8.6;8.9` |
| Memory | **122,880–131,072 MiB (128 GiB)** | The `Pipeline` step (stage 2) and the `PickPlace` step (stage 3) each ask for 120,000 MiB; Stage 2 offloads FLUX to CPU memory; Simulate fails at 32 GiB |
| vCPU | **16–32** | No A10G or L4 instance has 128 GiB with fewer than 16 vCPUs. This range selects gr6.4xlarge (L4, 16 vCPU), g6.8xlarge (L4, 32 vCPU) or g5.8xlarge (A10G, 32 vCPU) |
| Root volume | **500 GiB, 6,000 IOPS, 500 MiB/s** | The image is about 50 GiB compressed and about 100 GB unpacked |
| GPU runtime | **`grid:r580`** | Isaac Sim 5.1 crashes on the 595-series driver that `latest` gives |
| Market | On-demand to start; try Spot once the jobs are stable | |
| Min / max workers | 0 / 4 (`MAX_WORKERS`) | Scales to zero when idle. Needs the step 0 quotas for the maximum |

> T4 and L40S workers have **not** been tested. The image's `CUDA_ARCH_LIST` (`8.6;8.9`) already
> covers the L40S (compute capability 8.9), but you would need to add `l40s` to the fleet and test it.

### 2.3 Queue + queue environment
The stack creates `real2sim-queue`, with its job attachments bucket, and associates it with the fleet.
`deploy.sh` then adds **`containers/simfoundry/full_pipeline/queue_environment.yaml`** from the PR as
the queue environment `DockerContainer`. It is the default Docker environment plus code that passes the
queue role's AWS credentials into the container, which stage 2 needs to call Bedrock.

### 2.4 Queue role permissions
The stack gives the queue role a least-privilege version of what the PR asks for:
- Read and write in the job attachments bucket, under `DeadlineCloud/`.
- ECR pull on the `simfoundry` repository only, instead of `AmazonEC2ContainerRegistryReadOnly`.
- The Bedrock statement:
  ```json
  {
    "Effect": "Allow",
    "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
    "Resource": [
      "arn:aws:bedrock:<region>:<account-id>:inference-profile/us.anthropic.claude-opus-5-5",
      "arn:aws:bedrock:<region>:<account-id>:inference-profile/us.anthropic.claude-sonnet-5-5",
      "arn:aws:bedrock:*::foundation-model/anthropic.claude-opus-5-5",
      "arn:aws:bedrock:*::foundation-model/anthropic.claude-sonnet-5-5"
    ]
  }
  ```
- `secretsmanager:GetSecretValue` on the secret `real2sim/hf-token` (stack parameter `HfSecretName`).

### 2.5 Store the Hugging Face token in Secrets Manager (recommended)
Deadline Cloud stores job parameters in plain text, so don't pass the token as a parameter.
The queue environment reads the secret as a **JSON object of environment variables** and rejects
a plain string, so store it like this:

```bash
read -rs HF_TOKEN   # paste the token; it isn't echoed
aws secretsmanager create-secret --region <region> --name real2sim/hf-token \
  --secret-string "{\"HF_TOKEN\":\"$HF_TOKEN\"}"
unset HF_TOKEN
```
`SecretId` is a queue-environment parameter, so pass it when you submit (`-p SecretId=real2sim/hf-token`,
stage 2), and leave the `HfToken` job parameter empty.

### 2.6 Point the CLI at the farm
```bash
deadline config set defaults.farm_id  <farm-id>
deadline config set defaults.queue_id <queue-id>
deadline config set defaults.farm_region <region>
```
Set `farm_region` when your AWS profile's default Region differs from the farm's. Otherwise the CLI
can fail with `Resource of type queue with id … does not exist` even though the queue exists.
The CLI uses your AWS credentials. To use the Deadline Cloud monitor instead, see 2.7.

### 2.7 Deadline Cloud monitor (optional)
The monitor is the web and desktop app for watching jobs and logs. It signs users in with IAM Identity
Center, so you need an Identity Center instance and a user in it. A Region can have only one monitor.

```bash
aws sso-admin list-instances --query 'Instances[].[InstanceArn,IdentityStoreId]'   # find the instance
AWS_REGION=us-west-2 \
IDC_INSTANCE_ARN=arn:aws:sso:::instance/ssoins-… \
MONITOR_NAME=real2sim \
MONITOR_USER=<identity-center-user-name> \
  ./deploy.sh <path-to>/deadline-cloud-samples
```

This adds a monitor role (with the four `AWSDeadlineCloud-UserAccess*` managed policies) and the monitor
`https://<MONITOR_NAME>.<region>.deadlinecloud.amazonaws.com` to the stack. It also adds `MONITOR_USER`
to the farm as **Owner**: a monitor shows only the farms its user is a member of. Sign in with that user,
then use **Deadline Cloud monitor desktop** if you also want its credentials profile for the CLI.

---

## Step 3 — Build and push the three images in CodeBuild

The stack's CodeBuild project, `real2sim-images`, clones the PR at `SamplesCommit` and builds the
three images in order: each one builds `FROM` the one before. It pushes each image as soon as it is
built, so a later failure keeps the earlier images. It uses the `BUILD_GENERAL1_2XLARGE` compute type
(72 vCPU, 145 GB memory, 824 GB disk), which is the only one with room for the 103 GB base image,
and a 480-minute timeout.

| Tag | Built from | Time measured in the PR |
|---|---|---|
| `simfoundry:9e34ebe-rocky10` | `containers/simfoundry/simfoundry-rocky10` (about 103 GB, 49 GiB compressed) | about 2 h with `MAX_JOBS=4`; the project uses 16 |
| `simfoundry:9e34ebe-rocky10-bedrock` | `full_pipeline` (Bedrock + FLUX + SAM 2.1) | |
| `simfoundry:9e34ebe-rocky10-pick` | `pick_place_sweep` (cuRobo + OpenPI) | about 8 min |

```bash
# Start a build (deploy.sh --build does the same)
BUILD_ID=$(aws codebuild start-build --project-name real2sim-images --query build.id --output text)
aws logs tail /aws/codebuild/real2sim-images --follow
aws codebuild batch-get-builds --ids "$BUILD_ID" --query 'builds[0].[buildStatus,currentPhase]'

# Rebuild only the layers on top of the base: the base is pulled from ECR instead
aws codebuild start-build --project-name real2sim-images \
  --environment-variables-override name=IMAGES,value="bedrock pick"

aws ecr describe-images --repository-name simfoundry --query 'imageDetails[].[imageTags[0],imageSizeInBytes]'
REGISTRY=<account-id>.dkr.ecr.<region>.amazonaws.com; REPO=simfoundry
```

> Use version tags in jobs, never `latest`. The optional `verify-simfoundry --isaac` check needs a
> GPU, so run it as part of stage 1 instead. The base image's `FROM nvidia/cuda:…` pull comes from
> Docker Hub, which rate-limits anonymous pulls; if the build fails there, start it again.

---

## Stage 1 — Smoke test (no credentials needed)

Proves that the farm, the images, the GPU driver and the Docker queue environment all work.

```bash
cd containers/simfoundry
openjd check job_bundle/template.yaml          # schema check, as the skill guide recommends

deadline bundle submit job_bundle \
  -p DockerImage=${REGISTRY}/${REPO}:9e34ebe-rocky10
deadline job wait --job-id <job-id> --timeout 3600
deadline job download-output --job-id <job-id>
```

**Pass criteria**
- [ ] 6 of 6 tasks succeed (1 Reconstruct + 5 Simulate).
- [ ] `job_bundle/output/fruits/s2_da/point_cloud.ply` exists (about 1.2 M points) and `depth_summary.json`
      shows a median depth of about 1 m.
- [ ] `job_bundle/output/simulate/*.mp4` contains five 3-camera clips.

**Result (2026-11-28):** passed. 6 of 6 tasks succeeded; 1,185,793 points with a median depth of 1.05 m
(0.67–3.55 m); five 3840×720 clips (three 1280×720 views side by side), 61 frames each. About 35 min
from submit to finish on 4 gr6.4xlarge (L4) workers: about 14 min for workers to start and pull the
49 GiB image, then about 7 min of tasks.

---

## Stage 2 — Real-to-sim: full SimFoundry pipeline on Bedrock

```bash
cd full_pipeline
openjd check job_bundle/template.yaml

deadline bundle submit job_bundle \
  -p DockerImage=${REGISTRY}/${REPO}:9e34ebe-rocky10-bedrock \
  -p SecretId=real2sim/hf-token \
  -p Segmenter=sam3            # or sam2-bedrock if you don't have SAM 3 access
  # -p ImgIdx=auto  (default: Claude picks the frame the scene is built from)
deadline job wait --job-id <job-id> --timeout 10800
deadline job download-output --job-id <job-id>
```

**Using your own video.** In this bundle, `Video` is a **path inside the image** (default: SimFoundry's
`Fruits.mp4`). To use your own capture, submit [`video_to_sim/`](video_to_sim/) instead: the same template
with `Video` as an uploaded file. See [Your own video to Isaac Sim USDA](#your-own-video-to-isaac-sim-usda).

Capture tips: film 20–30 s with a steady camera about 1 m from the table, slowly circling, in even
lighting, with no transparent or shiny objects for the first test.

**Pass criteria**
- [ ] `output/<scene>/s14_og/reconstructed_og_scene.json` and `reconstructed_scene.png` exist.
- [ ] `s7_mesh/textured_mesh/hunyuan/` has one `iter_<n>_mesh.glb` per object, and each
      `s7_mesh/manifest/iter_<n>.json` says `"status": "finished"`.
- [ ] `run_status.json` shows every pipeline exited with status 0. With `KeepOutputOnFailure=true` (the default),
      the job still uploads partial output if a stage fails.
- [ ] `application_smoke/random_action_smoke.mp4` shows the objects resting on the table, not falling or exploding.

**Result (2026-11-28):** passed, with `Segmenter=sam3` and `ImgIdx=auto`. The task ran 1 h 37 min on one
gr6.4xlarge (the PR measured 96 min); `run_status.json` shows `pipeline_a: 0`, `pipeline_c: 0`. It
reconstructed 6 objects (teal plate, orange plate, banana, apple, orange, pear) as `iter_0`–`iter_5`,
all `finished`, and they rest on a ground plane: there is no desk. Output: 562 files, 595 MB.

---

## Stage 3 — Robot test: pick-and-place sweep

```bash
cd ../pick_place_sweep
openjd check job_bundle/template.yaml

deadline bundle submit job_bundle \
  -p DockerImage=${REGISTRY}/${REPO}:9e34ebe-rocky10-pick \
  -p ReconstructedScene=../full_pipeline/job_bundle/output/fruits
  # for your own scene: point to output/<your-scene>, and pass -p PlateName=… -p PlateWord=…
  # and -p ReconstructedRobotPosition=… if objects are out of reach
deadline job wait --job-id <job-id> --timeout 3600
deadline job download-output --job-id <job-id>
```

`Target` is a **task parameter** (range `[banana, apple]`) combined with `Method` and `Scene`, not a
job parameter. For other objects, edit its `range` in `job_bundle/template.yaml`.

The workers need internet access: the job downloads published scenes from Hugging Face and a 12 GB policy checkpoint from Google Cloud Storage.

**Pass criteria and baseline.** In the PR's run, the scripted planner succeeded in 3 of 4 tasks; the π0.5 policy succeeded on the published desk but never grasped an object in the reconstructed scene, which has no desk or background.
- [ ] Every task writes `result.json` and `rollout.mp4`.
- [ ] `scripted` succeeds on the reconstructed scene for at least one object. This shows its meshes and physics can be grasped.
- [ ] Record `success`, `lifted` and `max_lift_m` for each task. **Note:** both methods use assisted grasping, so these success rates
      are optimistic compared with grasping by contact physics alone.

**Result (2026-11-29):** passed. All 8 tasks wrote their outputs, and `scripted` succeeded on the
reconstructed scene for both objects. The script matches `Target` and `PlateName` by substring, so the
defaults find `yellow_banana`, `red_apple` and `teal_plate` (`iter_2`, `iter_1`, `iter_5`).

| Method | Scene | Target | Success | Max lift |
|---|---|---|---|---|
| scripted | reconstructed | apple / banana | ✅ / ✅ | 0.47 / 0.45 m |
| scripted | published desk | apple / banana | ❌ / ❌ | 0.008 / 0.023 m |
| policy (π0.5) | published desk | apple / banana | ✅ / ✅ | 0.11 / 0.14 m |
| policy (π0.5) | reconstructed | apple / banana | ❌ / ❌ | 0 / 0 |

π0.5 matches the PR's baseline. `scripted` got 2 of 4, not the PR's 3 of 4: it barely lifted either
fruit on the published desk, which hasn't been investigated. The job took 31 min on 4 workers, about
16 of them for worker start-up.

---

## Stage 4 — Validation gate: Isaac Sim settle check

This connects this repo's [`isaac-sim-on-aws/astra-scene`](../isaac-sim-on-aws/astra-scene/) sample to the
SimFoundry output: it runs `astra_scene_to_isaac.py` (the settle check, with the G1 placed in front of the
objects) on the reconstructed scene, once per object. The bundle is
[`isaac_check/template.yaml`](isaac_check/template.yaml).

Each task (task parameter `Target`, one per object category in `s13_usd/objects`):
1. **Composes a scene.** SimFoundry's stage 13 writes one physics-ready USD per object
   (`s13_usd/objects/<category>/<model>/usd/<model>.usd`) and no scene file.
   [`compose_simfoundry_scene.py`](isaac_check/scripts/compose_simfoundry_scene.py) writes `scene.usda`,
   referencing each object at its settled pose from `s14_og/reconstructed_og_scene.json`, plus a static
   `Floor` quad at z = 0, because the reconstruction has no table.
2. **Runs the settle check** with the image's Isaac Sim (`mamba run -n simfoundry python …`; Isaac Sim 5.1
   is pip-installed in the `simfoundry` env, with no `/opt/IsaacSim/python.sh`):
   `--static-prefixes Floor --support-prefixes Floor`, and `--robot-xy` to keep the G1 clear of the objects.
3. **Writes `report.json`** and fails the task unless it has `"ok": true`, because Isaac Sim can exit 0
   after an error.

`astra_scene_to_isaac.py` options added for this (the defaults keep the Blender `scene.usdc` path unchanged):

| Option | Default | Purpose |
|---|---|---|
| `--static-prefixes` | `Floor,TableTop,TableLeg` | Top-level prims made static colliders |
| `--support-prefixes` | `TableTop` | The static surface the box must rest on |
| `--robot-xy` | `0,0` | Where the pinned G1 stands (facing +x) |
| `--drop-height` | `0` | Raise the box this far first, so it must fall and land. The task fails if it falls less than half of it |
| `--rest-check` | `bounds` | `bounds`: the box's bottom must be within 1 cm of the support. `pose`: the box must land back within 1 cm of its starting pose |
| `--camera-eye`, `--camera-target` | the original spectator view | Spectator camera |

The bundle uses `--drop-height=0.03 --rest-check=pose`: each object starts 3 cm above its reconstructed
pose and must fall, land back within 1 cm of that pose, and slide less than 1 cm. That tests that the
reconstructed pose is physically stable in Isaac Sim. `bounds` doesn't work for these assets: their
convex-decomposition pieces extend below the floor in their bounding boxes (the apple's by 2.2 cm) even
where the object lands exactly on its pose. The `bounds` gap is still in the report.

How the script handles a physics-ready asset (SimFoundry and OmniGibson assets have a `RigidBodyAPI` on
`<model>/link_textured_mesh`, with convex-hull colliders of purpose `guide`): it keeps the asset's rigid
body, mass and colliders instead of adding its own, and tracks that link. It reads poses from live PhysX
(`omni.physx`): Isaac Sim 5 keeps simulated poses in Fabric, so reading USD returns the starting pose.
It measures the fall from the authored drop position, because frames render, and the box falls, before
the first pose read.

Isaac Sim 5.1 doesn't have `Articulation.fetch_articulation_root_api_prim_paths`, so the script finds the
G1's articulation root with a plain USD lookup for `ArticulationRootAPI`.

Submit from `real2sim/`. `AstraScriptDir` has no default because the Deadline CLI only accepts PATH
defaults inside the bundle directory. Use `--max-retries-per-task 1`, so a failed check isn't retried 5 times:
```bash
cd <this-repo>/real2sim
openjd check isaac_check/template.yaml
deadline bundle submit isaac_check --max-retries-per-task 1 \
  -p DockerImage=${REGISTRY}/${REPO}:9e34ebe-rocky10-pick \
  -p ReconstructedScene=<path-to>/full_pipeline/job_bundle/output/fruits \
  -p AstraScriptDir=<this-repo>/isaac-sim-on-aws/astra-scene
```
For another scene, edit the `Target` range to its categories (`ls output/<scene>/s13_usd/objects`).

**Pass criteria:** each task's `report.json` shows `"ok": true` with `"pose_source": "omni.physx"`: the
object fell, landed within 1 cm of its reconstructed pose and slid less than 1 cm. The pass rate over all
objects is the "settle check pass rate" in [What to record](#what-to-record).

**Result (2026-11-29):** passed, 6 of 6 objects (job #5). Every object fell the full 3 cm, landed back on
its reconstructed pose (offset under 1 mm) and slid at most 0.6 mm.

| Object | Mass | Fell | Pose offset | Slide |
|---|---|---|---|---|
| yellow_banana | 0.36 kg | 3.0 cm | 0 | 0 |
| red_apple | 0.152 kg | 3.0 cm | 0 | 0 |
| orange | 0.18 kg | 3.0 cm | 0 | 0.06 cm |
| yellow_pear | 0.178 kg | 3.0 cm | 0 | 0 |
| teal_plate | 0.20 kg | 3.0 cm | 0 | 0 |
| orange_plate | 0.15 kg | 3.0 cm | 0 | 0 |

A task takes about 2 min 15 s on a fresh worker and about 25 s on a warm one. Objects render red in
`isaac_view.png`: Isaac Sim can't find OmniGibson's `omnigibson_vray_mtl` MDL material and uses its
fallback, which doesn't affect physics. Jobs #1–#4 failed on problems since fixed in the script and the
bundle: a negative `--robot-xy` value read as an option, the missing Articulation helper, and the
fall-measurement problems described above.

**Later:** add a SimReady validator step. The NVIDIA workflow uses Isaac Sim 6.1, which packages
`simready-foundation-tier-core`, so that step will likely need its own image.

---

## Your own video to Isaac Sim USDA

[`video_to_sim/template.yaml`](video_to_sim/template.yaml) is the stage 2 template with one change:
`Video` is a `PATH` parameter (`dataFlow: IN`), so job attachments upload your file and the Docker queue
environment mounts it at the same path inside the container. No image rebuild is needed.
[`video_to_sim/scripts/export_for_isaac.py`](video_to_sim/scripts/export_for_isaac.py) then turns the job
output into a folder you can copy to any Isaac Sim machine.

```bash
# 1. Remux the phone video to MP4 (H.264 copy, no audio). The pipeline was tested on MP4.
ffmpeg -i ~/Downloads/bottle.MOV -map 0:v:0 -c copy -an -movflags +faststart bottle.mp4

# 2. Run SimFoundry pipeline A on it (one GPU task)
cd <this-repo>/real2sim
deadline bundle submit video_to_sim --region us-west-2 \
  -p DockerImage=${REGISTRY}/${REPO}:9e34ebe-rocky10-bedrock \
  -p SecretId=real2sim/hf-token -p Segmenter=sam3 \
  -p SceneName=bottle -p Video=$PWD/bottle.mp4
deadline job download-output --job-id <job-id>            # -> video_to_sim/output/bottle/

# 3. Export for Isaac Sim (local; needs OpenUSD's Python bindings, no GPU)
cd video_to_sim/scripts
uv run --no-project --python 3.12 --with usd-core python export_for_isaac.py \
  --scene-dir ../output/bottle --out ~/bottle_isaac
```

The export writes:

| Path | Contents |
|---|---|
| `<category>.usda` | One object at the origin. Drag it into an Isaac Sim stage, add a ground plane, press Play |
| `scene.usda` | Every object at its reconstructed pose on a static `Floor` |
| `objects/<category>/<model>/` | The asset: `usd/<model>.usda` (converted from binary `.usd`), textures, URDF |
| `scene_objects.json` | Names, categories and poses |

Each object keeps SimFoundry's physics: one rigid body with an estimated mass, and convex-hull colliders.
The export makes three changes for Isaac Sim:
- **Text USDA:** it converts binary `.usd` to `.usda`.
- **Materials:** it rebinds the visual mesh from OmniGibson's `omnigibson_vray_mtl.mdl`, which Isaac Sim
  doesn't ship and renders red, to the asset's OmniPBR material on the same textures. It also fixes meshes
  bound to a `material_0` that doesn't exist.
- **Validation:** it checks that every reference and texture resolves inside the folder.

All paths are relative, so the folder can be zipped and moved.

**Results (2026-12-01).** Two phone videos, each 1280×720 H.264 at 30 fps, run in parallel with `Segmenter=sam3`:

| Video | Pipeline time | Objects found | Size and mass | Quality |
|---|---|---|---|---|
| `bottle.MOV`: 15.8 s, a clear 1 L smartwater bottle on a glossy dark table | 35 min | `clear_water_bottle` | 8.3 × 8.3 × 29.3 cm, 1.05 kg: both realistic | Shape and label are good. The clear plastic baked FLUX's generated background (grass) into the texture, so it looks opaque and tinted green |
| `rubikcube.MOV`: 7.8 s, a Rubik's cube on a matte wood table | 47 min | `rubik_s_cube` **and** `clear_frosted_cup` | Cube 7.9 × 8.5 × 8.5 cm, 0.17 kg | The cube's colors and layout are accurate, with one box collider. The cup doesn't exist: it was invented, and `scene.usda` puts the cube on top of it. The cube is about 1.5× a standard 5.7 cm cube, likely a scale error from the short clip |

Lessons:
- **Use the `<object>.usda` files.** Treat `scene.usda` as a draft, and delete any objects that weren't
  in the video.
- **Check the scale.** Rescale with `xformOp:scale` if you know the real size.
- **Check the mass.** The masses are estimates.
- **Transparent objects** need their material fixed in Isaac Sim, for example with `OmniGlass`.
- **Clip length:** an 8 s clip can still reconstruct. 20–30 s gives the depth and scale estimates more views.
- **Cost:** each job used about 1.5 GPU-hours or less, about $1.50–$4 plus Bedrock. The bottle waited
  2 h 40 min for a worker, probably for EC2 capacity. The cube job reused the bottle's warm worker.

---

## Step 5 — Run many scenes in parallel

Once stages 1–4 pass on one video:
1. Bake 5 tabletop videos into the `-bedrock` image, or upload them as job attachments.
2. Submit one stage 2 job per video: `for v in …; do deadline bundle submit … -p Video=$v -p SceneName=…; done`.
3. Raise the fleet's maximum workers (for example `MAX_WORKERS=8 ./deploy.sh …`, after raising the GPU
   quota to match). Each new worker takes about 20 min to start and pull the image the first time.
4. Run stages 3 and 4 against each output directory.

---

## What to record

| Metric | Where it comes from | Target | Fruits run (2026-11-29) |
|---|---|---|---|
| Time from video to reconstructed scene | Stage 2 job duration | Baseline: 96 min for 6 objects on one L4 | 1 h 37 min task, 1 h 52 min job, on one gr6.4xlarge (L4) |
| Settle check pass rate | Stage 4 report | ≥ 90% of objects | 100% (6 of 6) |
| Pick-and-place success (`scripted`) | Stage 3 `result.json` | Your own baseline | 2 of 2 on the reconstructed scene; 0 of 2 on the published desk |
| Bedrock tokens / cost per scene | CloudWatch / Bedrock invocation logs | Record it | Not yet in Cost Explorer |
| GPU hours per scene | Deadline Cloud usage explorer | Record it | About 2.2 worker-hours for stage 2 |
| Image build time and cost | CodeBuild build history | Record it | 2 h 11 min build phase, $26.80 |
| Visual match | Compare `reconstructed_scene.png` with the video frame | Rated by 2 reviewers | Not rated |

---

## Cost of the test run

These are the costs of the run described above, in us-west-2, on-demand. The CodeBuild figure is billed.
The GPU figures are estimates: each job's worker sessions, plus about 20 min per worker for start-up, image
pull and idle scale-in, at the Deadline Cloud rate of $1.847/h for Linux gr6.4xlarge (EC2 alone is $1.539/h),
plus about $0.10/h for each worker's 500 GiB, 6,000 IOPS root volume. Check them against Cost Explorer,
which shows Deadline Cloud charges 24–48 h later.

| Item | GPU worker-hours | Cost |
|---|---|---|
| Image build (CodeBuild `BUILD_GENERAL1_2XLARGE`, about 2.2 h) | — | $26.80 (billed) |
| Stage 1 smoke test (4 workers) | about 2.7 | about $5 |
| Stage 2 full pipeline (1 worker) | about 2.2 | about $4, plus Bedrock |
| Stage 3 pick-and-place (4 workers) | about 3.4 | about $6.50 |
| Stage 4 settle check, one clean run (4 workers, 6 tasks) | about 1.5 | about $3 |
| Stage 4 debugging runs #1–#4 | about 6.9 | about $13 |
| **Total** | **about 17** | **about $60–65**, plus Bedrock |

When idle, the fleet scales to 0 workers and costs nothing. What remains:

| Item | Cost |
|---|---|
| ECR: 3 tags sharing layers, about 55–60 GiB stored | about $6 a month |
| Secrets Manager secret | $0.40 a month |
| Job attachments bucket (under 1 GB) and CloudWatch logs | cents a month |
| Farm, queue, monitor, roles, CodeBuild project | $0 while unused |

A rerun of stages 1–4 costs about $20 of GPU time plus Bedrock, without the image build. Workers start
from 0 for each job unless jobs run back to back, so start-up and image pull add about 15 min per worker.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Stack fails on `Fleet` with `Limit exceeded …` (`on-demand-g-instance-gpu`, vCPUs or `ebs-volume`) | Request the quota increases in step 0, or deploy with a smaller `MAX_WORKERS` until they are approved. `deploy.sh` deploys with `--disable-rollback`, so the stack stays in `CREATE_FAILED` with everything else created: rerun `deploy.sh` once the quota is raised |
| CodeBuild fails pulling `nvidia/cuda` with `toomanyrequests` | Docker Hub rate limit on shared CodeBuild IPs: start the build again |
| CodeBuild runs out of disk | Check the `df -h` lines in the build log; the base build needs about 250 GB |
| `Crash detected` in `librtx.scenedb.plugin.so` | The fleet has a 595-series driver: set the GPU runtime to `grid:r580` and let running workers drain |
| Tasks stay `READY` | The queue isn't associated with a fleet that has the Docker add-on, or the fleet's maximum is 0 |
| Job is `NOT_COMPATIBLE` | The fleet has no GPU, or too little memory (Simulate needs 60,000 MiB; the `Pipeline` and `PickPlace` steps need 120,000 MiB) |
| `could not pull`, or no space left | Check the image tag and the queue role's ECR read access; use a root volume of at least 500 GiB |
| `could not read secret … into the container environment` | The secret is missing, the queue role can't read it, or its value isn't a JSON object such as `{"HF_TOKEN":"…"}` |
| `no kernel image is available` | The GPU isn't in the image's `CUDA_ARCH_LIST`: rebuild with its compute capability |
| `403` / `GatedRepo` (FLUX, SAM 3) | Accept the models' terms with the token's Hugging Face account |
| `AccessDeniedException` on `bedrock:InvokeModel` | Add the Bedrock statement to the queue role, and enable the models in Bedrock |
| `got tilted floor` in stage 3 | Use `ImgIdx=auto` |
| `Target out of reach of the fixed-base arm` | Change `ReconstructedRobotPosition` |
| `Policy server exited before it was ready` | The workers can't reach `storage.googleapis.com` |
| `no static support mesh named Floor* found` in stage 4 | The composed scene has no `Floor`: rerun the compose step, or pass `--support-prefixes` for your scene |
| Deadline CLI says `Resource of type farm … does not exist`, but it exists | The CLI's default profile changed. Signing in to Deadline Cloud Monitor desktop can set it to the monitor's profile. Pass `--profile default --region <region>`, or set `defaults.aws_profile_name` |
| A job stays `READY` for hours, with no worker and no fleet error | EC2 likely has no on-demand capacity for the allowed GPU instance types. Wait, or allow more types in the fleet (for example `l40s`, or larger g6 sizes) |
| You need logs | Jobs: CloudWatch `/aws/deadline/<farm-id>/<queue-id>`, or `deadline job logs`. Builds: `/aws/codebuild/real2sim-images` |

---

## Clean up

- Set the fleet's maximum workers to 0 when you're not testing (`MAX_WORKERS=0 ./deploy.sh …`). With a minimum of 0 it costs nothing while idle.
- Delete ECR tags you no longer need: each is about 50 GiB.
- `aws cloudformation delete-stack --stack-name real2sim` removes the farm (with its members, queue
  environment and jobs), queue, fleet, monitor, roles and CodeBuild project. The ECR repository and the
  job attachments bucket have `DeletionPolicy: Retain`, so empty and delete them yourself, along with the
  `/aws/deadline/<farm-id>/…` log groups that Deadline Cloud creates.
- Delete the Hugging Face secret and **rotate the token** when you finish.
