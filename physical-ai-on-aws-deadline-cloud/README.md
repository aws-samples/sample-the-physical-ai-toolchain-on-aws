# Physical AI on AWS Deadline Cloud

**Capture to policy:** turn Meta Quest 3 hand-tracking demonstrations into a humanoid robot policy
scored in simulation, in one **AWS Deadline Cloud** job. The job retargets the takes to a Fourier GR1T2
robot and verifies them in Isaac Lab 3.0, generates more episodes, fine-tunes
[NVIDIA Isaac GR00T N1.7](https://huggingface.co/nvidia/GR00T-N1.7-3B), evaluates the policy closed loop
in Isaac Sim 6.2, and writes an HTML report.

```text
Quest 3 takes ─► annotate ─► augment (retarget, verify, generate) ─► recovery (DART) ─► train (GR00T N1.7) ─► evaluate (Isaac Sim) ─► report
                 └──────────────────────────── one Deadline Cloud job: job_bundles/quest3_to_policy ─────────────────────────────┘
```

Isaac Lab 3.0 and Isaac Sim 6.2 come from the `isaaclab` conda package in Deadline Cloud's managed
`deadline-cloud-v2` channel, so there's no container image to build. By default the job writes synthetic
Quest takes, so a first run needs no headset.

| Quest 3 hand tracking | The GR1T2 robot in Isaac Sim | The fine-tuned policy, evaluated |
|---|---|---|
| ![A hand with tracked joints carries the cube toward the trophy base](job_bundles/quest3_to_policy/.readme_images/quest3-hand-tracking.jpg) | ![The GR1T2 humanoid at the table with the cube and trophy base](job_bundles/quest3_to_policy/.readme_images/gr1t2-in-isaac-sim.jpg) | ![The robot's view as the policy picks up the cube and places it in the base](job_bundles/quest3_to_policy/.readme_images/policy-evaluation.gif) |

The sample task: pick up a 46 mm cube from one of six spots and place it corner-down in the socket of a
hexagonal trophy base.

## What's here

| Path | Contents |
|---|---|
| [`job_bundles/quest3_to_policy/`](job_bundles/quest3_to_policy/) | The 16-step Open Job Description template, its scripts, the trophy scene, and a detailed [README](job_bundles/quest3_to_policy/README.md) |
| [`queue_environments/conda_queue_env_improved_caching.yaml`](queue_environments/conda_queue_env_improved_caching.yaml) | Creates and caches the conda environment from each job's `CondaPackages` and `CondaChannels` |
| [`infra/`](infra/) | Terraform (`aws` + `awscc`) that calls the shared [Deadline Cloud module](../foundation/infra/modules/deadline-cloud/): farm, queue, job attachments bucket, conda queue environment, Linux GPU fleet, IAM, optional monitor |
| [`tests/`](tests/) | Unit tests of the template: license gates, quick-run defaults, step dependencies, the annotate rules on synthetic takes |
| [`NOTICE`](NOTICE) | Where the bundle and queue environment come from |

The [bundle README](job_bundles/quest3_to_policy/README.md#how-it-works) describes all 16 steps.

---

## Prerequisites

- **Tools:** Terraform 1.5+, AWS CLI v2, and `pip install deadline` (Deadline Cloud CLI). No local GPU is needed.
- **Licenses:** read the [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html)
  and the license on the [GR00T N1.7 model card](https://huggingface.co/nvidia/GR00T-N1.7-3B). See [Licensing](#licensing).
- **Network:** workers need outbound access to PyPI, GitHub, Hugging Face and NVIDIA's Omniverse asset server.
  Service-managed fleets have it by default.
- **Hugging Face token (optional):** the default models aren't gated, so the job runs without one. For a gated
  model or higher Hub rate limits, see [Hugging Face token](../foundation/infra/modules/deadline-cloud/README.md#hugging-face-token).
- **Quotas:** when Deadline Cloud creates the fleet, it checks three of its own service quotas
  (Service Quotas → AWS Deadline Cloud), summed over every fleet's maximum worker count:

  | Quota | Code | New-account value | For 4 workers |
  |---|---|---|---|
  | OnDemand G instance GPUs per region | `L-5D6BA491` | 0 | 4 |
  | OnDemand vCPUs per region | `L-3ED8FD3C` | 50 | 128 (4 × 32) |
  | Storage for General Purpose SSD (gp3) volumes, in TiB | `L-711C7611` | 1 | 2 (4 × 300 GiB) |

  ```bash
  export AWS_REGION=us-west-2
  for q in L-5D6BA491:4 L-3ED8FD3C:128 L-711C7611:2; do
    aws service-quotas request-service-quota-increase \
      --service-code deadline --quota-code ${q%%:*} --desired-value ${q##*:}
  done
  ```

  Each deployment also creates a farm. The Farms per Region quota (`L-2DEF7E07`) is 2 for a new account.

  The GPU quota is 0 in new accounts, so raise it first. `fleet_max_workers = 1` fits the other two defaults.

## Deploy

```bash
cd physical-ai-on-aws-deadline-cloud/infra
terraform init
terraform apply -var aws_region=$AWS_REGION
# with a Hugging Face token: -var create_hf_token_secret=true, or -var hf_token_secret_arn=<existing secret ARN>
terraform output
```

| Variable | Default | Notes |
|---|---|---|
| `fleet_accelerators` | `["l4", "a10g", "l40s"]` | GPUs the fleet may use. Isaac Sim needs RT cores |
| `fleet_gpu_runtime` | `latest` | Isaac Sim 6.2 needs the 595 driver series or later, which `latest` provides. It doesn't run on `grid:r580` |
| `fleet_min_workers`, `fleet_max_workers` | `0`, `4` | The fleet scales from 0, so it costs nothing while idle. The maximum caps spend and parallelism |
| `fleet_root_volume_gib` | `300` | Holds the conda environment, the venvs, the model and step outputs |
| `job_attachments_bucket` | empty | Empty creates a bucket. Set it to use an existing one |
| `create_hf_token_secret` | `false` | Creates an empty `<project>-<environment>/hf-token` secret that the queue role may read. [Set its value](../foundation/infra/modules/deadline-cloud/README.md#hugging-face-token) after `apply` |
| `hf_token_secret_arn` | empty | An existing token secret the queue role may read. Can't be combined with `create_hf_token_secret` |
| `monitor_name`, `identity_center_instance_arn` | empty | Optional Deadline Cloud monitor (one per Region; needs IAM Identity Center). Then add your user to the farm, as [`monitor.tf`](../foundation/infra/modules/deadline-cloud/monitor.tf) describes |
| `environment`, `project_name` | `dev`, `physical-ai` | Name prefix: `physical-ai-dev-*` |

The CPU steps run on the same GPU fleet. To save GPU time, add a Linux CPU fleet (2–4 vCPU, up to 16 GiB)
to the same queue.

## Submit

Point the CLI at the farm, and create a new output folder **with one file in it**. Deadline Cloud doesn't
upload an empty folder, and later steps would then not receive earlier steps' outputs.

```bash
cd physical-ai-on-aws-deadline-cloud
deadline config set defaults.farm_id     "$(terraform -chdir=infra output -raw farm_id)"
deadline config set defaults.queue_id    "$(terraform -chdir=infra output -raw queue_id)"
deadline config set defaults.farm_region "$AWS_REGION"
mkdir -p ~/quest3-to-policy/run1 && touch ~/quest3-to-policy/run1/.keep
```

**Quick run** (the defaults: 4 synthetic takes, a 1,500-step fine-tune, 6 evaluation episodes). It shows
the whole pipeline working; a policy trained this briefly isn't expected to place the cube reliably.
Set each license parameter to `true` only after you read and accept the terms:

```bash
deadline bundle submit job_bundles/quest3_to_policy \
  -p OutputDir="$HOME/quest3-to-policy/run1" \
  -p AcceptNvidiaOmniverseLicense=true \
  -p AcceptNvidiaGr00tModelLicense=true
  # with a Hugging Face token: -p HuggingFaceTokenSecret="$(terraform -chdir=infra output -raw hf_token_secret_arn)"
```

**Full run** (48 takes, 30,000-step fine-tune, 56 evaluation episodes). Record your own takes as the
[bundle README](job_bundles/quest3_to_policy/README.md#use-your-own-quest-takes) describes, and add
`-p annotate_SessionsDir=<folder>` (without it, the job generates 48 synthetic takes):

```bash
deadline bundle submit job_bundles/quest3_to_policy \
  -p OutputDir="$HOME/quest3-to-policy/full1" \
  -p AcceptNvidiaOmniverseLicense=true \
  -p AcceptNvidiaGr00tModelLicense=true \
  -p NumClips=48 \
  -p augment_AugSamplesPerClip=28 \
  -p recovery_DartShards=40 -p recovery_DartReachPerSource=3 -p recovery_DartCarryPerSource=4 \
  -p recovery_DartAugPerClip=8 \
  -p train_MaxSteps=30000 -p train_StepTimeoutSeconds=57600 \
  -p evaluate_NumScenarioShards=28 -p evaluate_NumSeeds=2 -p evaluate_EpisodesPerShard=1
```

Wait with `deadline job wait --job-id <id>`, then fetch the results with
`deadline job download-output --job-id <id>`. The
[Deadline Cloud for Isaac Sim](https://github.com/aws-deadline/deadline-cloud-samples/tree/mainline/job_bundles/custom_submitters/isaac_sim)
app can also submit the bundle and replay its trajectories in Isaac Sim.

## Outputs

Results are under `OutputDir`. Start with `report/report/report.html` and `evaluate/eval_summary.json` (success
rate and 95% interval). The [bundle README](job_bundles/quest3_to_policy/README.md#parameters-and-outputs) lists every folder and parameter.

---

## Validated

These runs used Deadline Cloud service-managed GPU workers with 64 GiB or more. The fleet uses the `latest`
NVIDIA driver, validated on the 595 branch on 2026-12-21.

| Run | Result |
|---|---|
| Quick run on a stack deployed with [`infra/`](infra/) (2026-12-22) | ✅ all 16 steps succeeded, 82 min; 0/6 placed, as expected for a quick run |
| Full run, earlier bundle revision (2026-12-14): 48 recorded Quest 3 takes, 30,000 steps, 56 held-out episodes | ✅ about 12 h; **22/56** placed (39%, 95% interval 28–52%), 3/56 physics blow-ups |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `terraform apply` fails on the farm or fleet: `Limit exceeded …` | Raise the [quotas](#prerequisites). For the fleet, you can also lower `fleet_max_workers` |
| `AccessDeniedException` reading the token secret | Set `create_hf_token_secret` or `hf_token_secret_arn`, and pass that secret's ARN. For an existing secret with a customer managed KMS key, also allow `kms:Decrypt` on it |
| A model download fails with 401 `GatedRepoError` | The model is gated. Accept its terms on Hugging Face and pass a token secret, as [Hugging Face token](../foundation/infra/modules/deadline-cloud/README.md#hugging-face-token) describes |

For job failures, see the [bundle README](job_bundles/quest3_to_policy/README.md#troubleshooting).

## Clean up

```bash
B=$(terraform -chdir=infra output -raw job_attachments_bucket)
# Skip the next command if you set job_attachments_bucket: it deletes everything in the bucket.
aws s3 rm "s3://$B" --recursive
terraform -chdir=infra destroy -var aws_region=$AWS_REGION   # same -var values as apply
# destroy schedules a create_hf_token_secret secret for deletion (30-day recovery window). Rotate the token on Hugging Face.
```

Terraform won't delete a non-empty bucket, which is why it's emptied first. The `/aws/deadline/<farm-id>/…`
log groups that Deadline Cloud creates remain: delete them if you don't need the logs.

## Licensing

The job never accepts a license for you: the steps that start Isaac Sim or use the GR00T model fail until you set
their license parameters. See [Licenses you must accept](job_bundles/quest3_to_policy/README.md#licenses-you-must-accept) for the
terms and [`NOTICE`](NOTICE) for third-party sources. The fine-tuned checkpoint is a derivative of the GR00T model
and is subject to the same license.

## Unit tests

```bash
uv run --no-project --python 3.12 --with pytest --with pyyaml --with openjd-model --with numpy --with scipy \
  pytest physical-ai-on-aws-deadline-cloud/tests -q
```
