# Plan: `real2sim-on-aws`, a self-contained Real2Sim example on AWS Deadline Cloud

**Goal.** A Real2Sim example that lives entirely in this repo and follows its conventions: phone video →
physics-ready USDA assets → validated in Isaac Sim → usable by Isaac Lab and GR00T. Compute is
**AWS Deadline Cloud**. Every job bundle, queue environment, Dockerfile, buildspec, patch and IaC file is
in this repo. Nothing is cloned or fetched from
[deadline-cloud-samples PR #347](https://github.com/aws-deadline/deadline-cloud-samples/pull/347) at
build or run time.

**Decided (2026-12-02):**

| # | Decision | Choice |
|---|---|---|
| D1 | Compute | **AWS Deadline Cloud** (service-managed GPU fleet, Docker add-on), with self-contained code in this repo |
| D5 | Region | A Deadline Cloud region; **us-west-2** (the current deployment) or **us-east-1**. Both have the Deadline GPU, vCPU and gp3 quotas already raised (4 / 128 / 2 TiB) |

**Starting point.** `real2sim/` already ran end to end on Deadline Cloud in us-west-2 (2026-11-27..12-01):
Fruits stages 1–4, then the bottle and Rubik's cube videos to Isaac Sim USDA. But it still builds its
images and runs its first three stages from the PR checkout. Its results and costs, in
[`Real2Sim on Deadline Cloud — README.md`](Real2Sim%20on%20Deadline%20Cloud%20—%20README.md), are the
acceptance baseline for this plan.

---

## 1. What changes, and why

| Area | Today (`real2sim/`) | Repo convention | Plan |
|---|---|---|---|
| Code location | PR checkout for images and stage 1–3 bundles; this repo for infra, stage 4, video upload, export | Everything under `containers/` and `<component>-on-aws/` | **Everything in this repo** (§4) |
| Infrastructure as code | CloudFormation + `deploy.sh` | Terraform in `<component>/infra/` (`main.tf`, `variables.tf`, `outputs.tf`, `versions.tf`); `project_name` / `environment` naming; foundation read through SSM | Terraform `real2sim-on-aws/infra/`: `hashicorp/aws` for IAM, CodeBuild and the secret reference; `hashicorp/awscc` for `awscc_deadline_*` |
| Shared resources | Its own ECR repo `simfoundry` and job attachments bucket | `foundation`: ECR `physical-ai/<name>`, buckets `physical-ai-<env>-…-<acct>`, SSM `/physical-ai/*` | Add ECR `physical-ai/real2sim` + SSM `/physical-ai/ecr/real2sim` to foundation (Terraform and CDK). Job attachments in the foundation **datasets** bucket under `deadline/real2sim/`. Published assets under `real2sim/assets/<scene>/` |
| Images | Built in CodeBuild from the PR clone (3 Dockerfiles) | `containers/<name>/Dockerfile` + `buildspec.yml`, CodeBuild 2XLARGE | `containers/real2sim/`: one **multi-stage** Dockerfile (`base`, `app`), every file in repo |
| Language models | The PR's `simfoundry-bedrock-sam2.patch` | Bedrock with IAM roles | Our own `containers/real2sim/patches/simfoundry-bedrock.patch`, with tests and configurable model IDs |
| Queue environment | The PR's `queue_environment.yaml` | — | Our own `real2sim-on-aws/queue_environments/docker_bedrock.yaml`: Docker, queue-role credentials and Secrets Manager env |
| Job bundles | PR bundles (smoke, full pipeline, pick-place) + ours (`video_to_sim`, `isaac_check`) | — | Three bundles of our own (§3); the pick-place sweep is dropped (D2) |
| Docs | One long README | `README.md` + `*-guide.md` | `README.md` + `deadline-real2sim-guide.md` + `isaac-sim-import-guide.md` |
| Tests | None | `containers/*/tests`, `buildspec_tests.yml` | pytest for compose/export/fixups (no GPU), `openjd check` for every template, `terraform validate` |

## 2. Target layout

```text
containers/real2sim/
├── Dockerfile                      # stage base: CUDA + SimFoundry 9e34ebe + Isaac Sim 5.1 + OmniGibson; stage app: Bedrock adapter, FLUX, SAM 2.1, usd tools
├── buildspec.yml                   # CodeBuild: build both stages, tag <simfoundry-sha>-<git-sha>, push to physical-ai/real2sim
├── patches/simfoundry-bedrock.patch
├── scripts/                        # build helpers: pinned-PyPI proxy (cut-off date), faiss-gpu build, verify-real2sim
└── tests/                          # unit tests for the patch (Bedrock mocked)

real2sim-on-aws/
├── README.md                       # what it is, pipeline diagram, licences, cost, choosing options
├── deadline-real2sim-guide.md      # foundation -> infra -> build image -> smoke test -> your video -> teardown
├── isaac-sim-import-guide.md       # using the USDA on the isaac-sim-on-aws workstation; scale, mass, materials
├── NOTICE                          # credits SimFoundry (Apache-2.0) and the adapted MIT-0 deadline-cloud-samples code
├── infra/                          # Terraform (aws + awscc)
│   ├── main.tf                     # SSM reads, CodeBuild project, queue/fleet/build IAM roles
│   ├── deadline.tf                 # farm, queue (job attachments -> datasets bucket), fleet, association, queue env, optional monitor
│   ├── variables.tf  outputs.tf  versions.tf
├── queue_environments/docker_bedrock.yaml
├── job_bundles/
│   ├── smoke_test/                 # Fruits video baked in the image: Reconstruct -> Export -> Validate. No upload; acceptance test
│   ├── video_to_usda/              # uploaded video: Reconstruct (GPU) -> Export (USDA package) -> Validate (settle check, every object)
│   └── validate_assets/            # validate (or re-validate) an existing exported package
├── real2sim/                       # small Python package, used locally and inside the image
│   ├── compose.py                  # from real2sim/isaac_check/scripts/compose_simfoundry_scene.py
│   ├── export.py                   # from real2sim/video_to_sim/scripts/export_for_isaac.py
│   ├── fixups.py                   # --scale-to / --edge-length, --drop <category>, --mass <kg>; transparent-material option
│   └── settle_check.py             # SimFoundry-aware settle check (moved from isaac-sim-on-aws/astra-scene)
├── tests/                          # pytest with a tiny USD fixture; openjd check of every template
└── examples/README.md              # Fruits, bottle, Rubik's cube: expected outputs and known artifacts
```

Each job bundle's `Export` and `Validate` steps run inside the same image, on the same fleet and in the
same session as `Reconstruct`, through OpenJD step dependencies. Settled object lists are only known
after reconstruction, so `Validate` loops over them in a single task and writes one `report.json` each.

## 3. Pipeline

```text
video.mp4 ──(job attachment)──► [Reconstruct] GPU, 35–100 min
                                     │ output/<scene>/ (SimFoundry stages 1–14)
                                     ▼
                                [Export] CPU work, minutes ──► <scene>_isaac/{<object>.usda, scene.usda, objects/…}
                                     ▼
                                [Validate] GPU, about 25 s per object warm ──► reports/<object>.json (drop 3 cm, pose, slide)
                                     ▼
                     job output download  (+ optional publish to s3://…-datasets-…/real2sim/assets/<scene>/)
                                     ▼
        (phase 4) Isaac Lab pick-and-place task / GR00T data generation using the assets
```

**Fleet** (the settings that worked in us-west-2):
- Linux, Docker add-on, `grid:r580` (Isaac Sim 5.1 crashes on 595 drivers), 1 GPU.
- 16–32 vCPU and 120–128 GiB memory, so it selects gr6.4xlarge, g6.8xlarge or g5.8xlarge.
- 500 GiB / 6,000 IOPS / 500 MiB/s root volume. Min/max workers 0/4.
- New: add `l40s` to the accelerator list (more capacity; the image already covers compute capability 8.9).
- New and optional: **persistent storage** keeps Docker layers across workers, to cut the cold-start
  image pull (about 15 min for 50 GiB).

## 4. Porting: every PR artifact, and where it goes

The PR's code is MIT-0, like this repo, so it can be adapted. Each file below is rewritten or adapted
into this repo and credited in `NOTICE`. The image build clones only upstream **SimFoundry** (Apache-2.0,
pinned `9e34ebe`); nothing comes from the PR.

| PR artifact | Destination |
|---|---|
| `simfoundry-rocky10/Dockerfile` + `scripts/` (PyPI cut-off proxy, faiss build, `verify.sh`) | `containers/real2sim/Dockerfile` stage `base` + `scripts/`. Keep the pins (SimFoundry `9e34ebe`, CUDA arch `8.6;8.9`, PyPI cut-off) |
| `full_pipeline/Dockerfile` + `simfoundry-bedrock-sam2.patch` | Stage `app` + `patches/simfoundry-bedrock.patch` (rewritten, with tests) |
| `full_pipeline/queue_environment.yaml` | `queue_environments/docker_bedrock.yaml` (rewritten; same contract: `DockerImage`, `SecretId` as a JSON env object, credential refresh) |
| `full_pipeline/job_bundle/template.yaml` | `job_bundles/video_to_usda/` step `Reconstruct` (today's `real2sim/video_to_sim/` is the starting point) |
| `job_bundle/` (smoke test, `depth_preview.py`) | `job_bundles/smoke_test/` (Fruits baked in the image; depth summary kept as a check) |
| `pick_place_sweep/*` (cuRobo, π0.5-DROID, policy server) | **Dropped** (D2). Grasping moves to the phase 4 Isaac Lab task |
| CodeBuild `NO_SOURCE` + `git clone` of the PR (`real2sim/infra/real2sim-stack.yaml`) | `containers/real2sim/buildspec.yml` with repo source (zip to S3, as in `isaac-lab-on-aws`) |

Already ours and moved into `real2sim-on-aws/`: `isaac_check/` (settle check bundle and compose),
`video_to_sim/` (upload template and `export_for_isaac.py`), and the CloudFormation stack (→ Terraform).
The SimFoundry-specific options added to `isaac-sim-on-aws/astra-scene/astra_scene_to_isaac.py` move to
`real2sim/settle_check.py`, so the astra-scene sample goes back to Blender-only.

## 5. Phases and acceptance criteria

| Phase | Scope | Done when |
|---|---|---|
| **1. Image** | `containers/real2sim/`, foundation ECR/SSM, CodeBuild project in `infra/` | CodeBuild pushes `physical-ai/real2sim:<tag>` without cloning the PR, and `smoke_test` stage Reconstruct passes |
| **2. Deadline Cloud stack + bundles** | `infra/deadline.tf`, the queue environment, all three bundles, the guide | In **us-west-2**: `smoke_test` reproduces Fruits (6 objects, 6/6 settle), and bottle and Rubik's cube reproduce. `terraform apply` works in us-east-1 too |
| **3. Quality and fixups** | `fixups.py` (scale, drop, mass), materials, pytest | The cube exports at 5.7 cm without the invented cup; tests pass in CodeBuild |
| **4. Flywheel bridge** | Publish assets to the datasets bucket; Isaac Lab pick-and-place task with the repo's robots (UR3/G1); optional GR00T data generation | A reconstructed object can be grasped in Isaac Lab; GR00T can train on generated episodes |
| **5. Docs and cleanup** | Top-level README row; retire `real2sim/` and the CloudFormation stack `real2sim` | The Terraform deployment replaces the CloudFormation stack (D4) |

Rough effort: phase 1 about 2–3 days (each image build takes 2 hours); phase 2 about 2 days; phase 3
about 1–2 days; phase 4 about 1 week.

## 6. Open decisions (recommendations)

| # | Decision | Recommendation |
|---|---|---|
| D2 | The PR's cuRobo + π0.5-DROID sweep | **Drop it.** It uses a Franka (not a repo robot) and Gemma-licensed weights from GCS. Grasping is checked by the phase 4 Isaac Lab task |
| D3 | Default models | Claude on Bedrock + SAM 3 (needs a gated HF token), with `sam2-bedrock` as the no-gating option. FLUX.1 Kontext dev is non-commercial: document it, and evaluate an alternative in phase 3 |
| D4 | The running CloudFormation stack `real2sim` and the `real2sim/` folder | Keep both until phase 2 passes. Then destroy the stack, keeping or migrating the ECR images, and remove `real2sim/` |
| D6 | Infrastructure naming | `${project_name}-${environment}-real2sim-{farm,queue,gpu-fleet}`, as in other components. The monitor is optional (one per Region, needs IAM Identity Center) |

## 7. Risks

- **Image size.** The 103 GB image takes about 15 min per cold worker. Mitigations: fleet persistent
  storage, warm back-to-back jobs, splitting the 35.9 GB conda layer.
- **GPU capacity.** One job waited 2 h 40 min for a worker in us-west-2. More accelerator types (`l40s`)
  and a second region reduce this.
- **Licences.** Hunyuan3D-2.1, FoundationPose and FoundationStereo are research-only (Hunyuan3D grants no
  rights in the EU, UK or South Korea), and FLUX.1 Kontext dev is non-commercial: evaluation use only,
  private ECR. Put this up front in the README, as `isaac-lab-arena-on-aws` does.
- **Reconstruction quality.** Transparent textures pick up a generated background, objects can be
  invented, scale drifts on short clips, and masses are estimates. The fixups and capture guide handle
  these case by case.
- **Upstream drift.** SimFoundry is pinned; every upgrade must pass `smoke_test`.

## 8. Cost (measured on the current Deadline deployment)

| Item | Cost |
|---|---|
| Image build (CodeBuild 2XLARGE, about 2.2 h) | about $27 per full rebuild |
| One video, 1–2 objects (Reconstruct + Export + Validate, gr6.4xlarge at $1.85/h) | about $1.50–4 plus Bedrock (cold worker included) |
| `smoke_test` (Fruits, 6 objects) | about $4–5 plus Bedrock |
| Idle | $0 compute; ECR about $6/month |
