# The Physical AI Toolchain on AWS

The Physical AI Toolchain on AWS is open-source sample code that runs every stage of robot AI development in your own AWS account: generating and labeling robot data, training policies, and validating them in simulation, with NVIDIA tools (Isaac Sim, Isaac Lab, Isaac GR00T, Cosmos) and open-source tools (Genesis, MuJoCo, openpi). It saves teams the weeks it takes to wire simulators, models, data and GPU infrastructure together: one AWS CloudFormation stack sets up the environment, and each training, labeling or generation module runs as a tested job on AWS Batch or Amazon EKS GPU capacity that scales to zero when idle. Customers get a proven starting point, pay for GPUs only while jobs run, can compare tools on the same robot task, and keep all their data in their own Amazon S3 bucket.

## Workshop

Follow the hands-on lab guide **[The Physical AI Toolchain on AWS](https://catalog.workshops.aws/physical-ai-toolchain/en-US)** to deploy this toolchain and run each module step by step. The lab's workstation clones this repository, so the scripts it runs are the ones in this repo.

## Physical AI Development Flywheel

Physical AI development follows a continuous improvement cycle. Each stage feeds the next, accelerating model quality with every iteration:

<p align="center">
  <img src="flywheel.png" alt="Physical AI Development Flywheel" width="700"/>
</p>

The flywheel consists of four pillars with an **Agentic AI Orchestration Layer** at the center:

| Pillar 1 | Pillar 2 | Pillar 3 | Pillar 4 |
|----------|----------|----------|----------|
| **Synthetic Data Generation** | **Model Training** | **SIL Simulation** | **Sim-to-Real / HIL** |
| Scene composition, sim-ready assets, video augmentation, auto-labeling | Imitation learning, VLA fine-tuning, GPU-parallel RL, checkpoint promotion | Physics-accurate validation, closed-loop benchmarks, regression gating | Domain adaptation, safety monitoring, digital twin sync, deployment scoring |
| *[Isaac Sim](isaac-sim-on-aws/), [Cosmos](cosmos-on-aws/), [SimFoundry](simfoundry-on-aws/), [Cosmos Data Factory labeling](cdf-labeling-on-aws/)* | *[Isaac GR00T](isaac-gr00t-on-aws/), [DreamZero](dreamzero-on-aws/), [π0.5 (openpi)](openpi-on-aws/), [Isaac Lab](isaac-lab-on-aws/), [Genesis](genesis-on-aws/), [MuJoCo](mujoco-on-aws/)* | *[Isaac Sim](isaac-sim-on-aws/), [Isaac Lab-Arena](isaac-lab-arena-on-aws/)* | *[Jetson](https://developer.nvidia.com/embedded-computing) / RTX* |

**Data → Train → Validate → Deploy → Feedback → Generate** — a closed loop of continuous model improvement.

**Orchestration** spans the entire cycle — [NVIDIA OSMO](https://nvidia.github.io/OSMO/main/user_guide/index.html) coordinates task scheduling, data flow, dependency resolution, and resource allocation across heterogeneous compute. At the agentic layer, [**Strands Agents**](strands-agents-on-aws/) drive robots in natural language and close the loop — turning a trained policy into robot behavior, then deciding what to generate or train next — and the [**Physical AI Toolchain Agent**](physical-ai-toolchain-agent/) turns a robotics use case into the right modules, an AWS architecture and a deployed stack.

---

## Toolchain Components

| Component | Description | Deploy | Get Started | Status |
|-----------|-------------|-------------------|-------------|--------|
| [**Foundation**](foundation/) | Shared S3 buckets, ECR repos, IAM roles, VPC, SSM parameters | `foundation/infra/` | [README](foundation/) | Available |
| [**Cosmos**](cosmos-on-aws/) | [NVIDIA Cosmos](https://www.nvidia.com/en-us/ai/cosmos/) world generation (Predict V2V) + data augmentation (Transfer 2.5) | `cosmos-on-aws/infra/` | [README](cosmos-on-aws/) | Available |
| [**Isaac Lab**](isaac-lab-on-aws/) | [NVIDIA Isaac Lab](https://developer.nvidia.com/isaac/lab) RL training (4096 parallel envs) on SageMaker + Batch | `isaac-lab-on-aws/infra/` | [README](isaac-lab-on-aws/) | Available |
| [**Isaac GR00T**](isaac-gr00t-on-aws/) | Fine-tune [NVIDIA GR00T](https://developer.nvidia.com/isaac/gr00t) N1.6 VLA model on SageMaker + Batch | `isaac-gr00t-on-aws/infra/` | [README](isaac-gr00t-on-aws/) | Available |
| [**DreamZero**](dreamzero-on-aws/) | Fine-tune [NVIDIA DreamZero](https://github.com/dreamzero0/dreamzero), a 14B World Action Model, with LoRA on SageMaker; automatic merge to servable weights | CDK — [standalone repo](https://github.com/aws-samples/sample-dreamzero-finetuning-on-sagemaker) | [README](dreamzero-on-aws/) | Available |
| [**Isaac Sim**](isaac-sim-on-aws/) | [NVIDIA Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html) GPU workstation for physics simulation | `isaac-sim-on-aws/infra/` | [README](isaac-sim-on-aws/) | Available |
| [**OSMO**](osmo-on-aws/) | [NVIDIA OSMO](https://nvidia.github.io/OSMO/main/user_guide/index.html) 6.3 orchestration on EKS - control plane, compute, GPU scheduling | `osmo-on-aws/001-iac/` | [README](osmo-on-aws/) | Available |
| [**Strands Agents**](strands-agents-on-aws/) | Natural-language robot orchestration with [Strands Agents](https://strandsagents.com) SDK + [strands-robots](https://github.com/strands-labs/robots) (MuJoCo sim by default, real hardware opt-in); Amazon Bedrock AgentCore hosted runtime planned | (control plane) | [README](strands-agents-on-aws/) | Available |
| [**Isaac Lab Arena Evaluation**](isaac-lab-arena-on-aws/) | GR00T closed-loop evaluation, checkpoint integrity validation, and gated SageMaker registration | `isaac-lab-arena-on-aws/infra/` | [README](isaac-lab-arena-on-aws/) | Preview — see [validation status](isaac-lab-arena-on-aws/README.md#accepted-reference-runs) |
| [**SimFoundry**](simfoundry-on-aws/) | Phone video → physics-ready Isaac Sim USD assets with [NVlabs SimFoundry](https://github.com/NVlabs/SimFoundry) on AWS Deadline Cloud, Claude on Bedrock; one job reconstructs, exports and settle-checks every object | `simfoundry-on-aws/infra/` | [README](simfoundry-on-aws/) | Preview — see [validation](simfoundry-on-aws/README.md#validated) |
| [**Genesis**](genesis-on-aws/) | [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world) Unitree G1 walking policy with RSL-RL PPO on AWS Batch, plus the Genesis viewer on the DCV workstation | Workshop stack (`BuildGenesisImage`) | [README](genesis-on-aws/) | Available |
| [**MuJoCo**](mujoco-on-aws/) | [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) Unitree G1 walking policy with RSL-RL PPO on AWS Batch, same task as Genesis for a side-by-side comparison | Workshop stack (`BuildMujocoImage`) | [README](mujoco-on-aws/) | Available |
| [**π (openpi)**](openpi-on-aws/) | Fine-tune Physical Intelligence [π0.5](https://www.physicalintelligence.company/blog/pi05) with [openpi](https://github.com/Physical-Intelligence/openpi) LoRA on the LIBERO Franka dataset on AWS Batch | Workshop stack (`BuildOpenpiImage`, `StageOpenpiAssets`) | [README](openpi-on-aws/) | Available |
| [**Data labeling (CDF)**](cdf-labeling-on-aws/) | Auto-label LeRobot robot episodes with [NVIDIA Cosmos Data Factory Auto-Labeling](https://github.com/NVIDIA/cdf-auto-labeling) on AWS Batch: SAM 3.1 tracking, Cosmos Reason 2 captions, visual QA, events and a training export | Workshop stack (`BuildCdfLabelingImage`, `StageLabelingAssets`) | [README](cdf-labeling-on-aws/) | Preview — first run pending |
| [**Physical AI Toolchain Agent**](physical-ai-toolchain-agent/) | Agent skill that interviews for a robotics use case, recommends modules from a catalog, proposes the architecture and stack parameters, and deploys after approval | (agent skill) | [SKILL.md](physical-ai-toolchain-agent/SKILL.md) | Available |

---

## Physical AI Toolchain Agent

The [Physical AI Toolchain Agent](physical-ai-toolchain-agent/) is an agent skill that acts as a solutions architect for this toolchain. Describe a robotics goal in plain language, and the agent picks the modules, proposes an AWS architecture with the exact stack parameters, and deploys it in your account only after you approve the plan.

Its recommendations come from [references/catalog.yaml](physical-ai-toolchain-agent/references/catalog.yaml), which records each module's use cases, instance types, measured run times, licenses and stack parameters from validated workshop runs.

**Flow:** Interview → Recommend → Propose architecture (`physical-ai-plan.yaml`) → Approval gate → Deploy with a CloudFormation change set → Hand off stack outputs and lab pages.

**Install:** copy `physical-ai-toolchain-agent/` into your agent's skills directory (for example `~/.kiro/skills/` for Kiro or `.claude/skills/` for Claude Code), then describe your use case.

### Example: Humanoid walking with open-source tools only

**Input**

```text
I want to train a Unitree G1 to walk with reinforcement learning. We can only use
open-source tools. Headless training is fine, but I'd like to watch the policy afterwards.
```

**Output (abridged)**

```text
Spec: goal=locomotion RL, robot=Unitree G1, licensing=open source only, GUI=playback only

Recommendation
  Primary:     MuJoCo on AWS  - Apache 2.0, fastest measured run: 1,500 PPO iterations
                                in 483.7 s on one g6e.4xlarge (L40S), about 305,000 env-steps/s
  Alternative: Genesis on AWS - Apache 2.0, same G1 task and algorithm, 1,500 iterations
                                in 585.5 s; choose it for multi-material scenes

Architecture
  Review setup -> Train on AWS Batch (own queue mujoco-g1-queue) -> Play back on the DCV workstation
  Outputs: RSL-RL checkpoints in s3://<DataBucketName>/, logs in CloudWatch

Stack parameters
  BuildMujocoImage=true   BuildGenesisImage=false   BuildLabImages=false
  BuildGr00tImage=false   BuildOpenpiImage=false    BuildCdfLabelingImage=false

Saved physical-ai-plan.yaml. Approve it (stack, account, Region) to create the change set.
```

The agent creates billable resources only after the approval gate, deploys with a change set it shows you first, and waits for the provisioning CodeBuild builds to succeed before it reports the stack as ready.

---

## Architecture

![AWS Physical AI Toolkit Architecture](arch-diagram.png)

**Pipeline stages:**
1. **Ingest** — Convert teleoperation recordings (Zarr, ROS bags, CSV) to LeRobot v2 format and store in S3
2. **Train (Imitation Learning)** — Fine-tune GR00T on demonstrations via SageMaker
3. **World Generation** — Generate new synthetic demos with Cosmos 3 Predict, or restyle existing video with Cosmos Transfer 2.5
4. **Train (Reinforcement Learning)** — Train a policy from scratch in Isaac Lab (4096 parallel environments on one GPU)
5. **Deploy** — Export to TensorRT, deploy to robot fleet via Greengrass

---

## When to Use OSMO vs. Individual Tools

This toolchain supports two usage patterns depending on where you are in your Physical AI journey:

**Use OSMO (full orchestration)** when you need an end-to-end platform that manages the entire flywheel — scheduling tasks across heterogeneous compute, resolving data dependencies between stages, and routing workloads from cloud GPUs to edge devices. OSMO is the right choice when:
- You are building a new Physical AI pipeline from scratch
- You need a single control plane to coordinate SDG, training, simulation, and deployment
- You want declarative YAML-driven workflows with automatic dependency resolution
- You need multi-cluster orchestration (cloud + on-premises lab + edge)

**Use individual tools standalone** when you already have an established orchestration pipeline (e.g., Kubeflow, Airflow, Argo Workflows, or a custom CI/CD system) and want to integrate a specific NVIDIA capability into your existing infrastructure:

| Scenario | Recommended Approach |
|----------|---------------------|
| Greenfield Physical AI platform | Start with **osmo-on-aws** — it provides orchestration + compute for all stages |
| Existing pipeline, need RL training | Deploy **isaac-lab-on-aws**, submit jobs via SageMaker or Batch |
| Existing pipeline, need imitation learning | Deploy **isaac-gr00t-on-aws**, fine-tune GR00T on your data |
| Existing pipeline, need SDG only | Deploy **cosmos-on-aws** as a standalone service |
| Existing pipeline, need edge deployment | Use **jetson-edge-deployment** to package and push models |
| Migrating from scripts to managed orchestration | Start with **osmo-on-aws**, then migrate stages incrementally |

---

## Pick and Place Example Use Case Included

The toolkit is generic infrastructure for any robot, any task, any hardware. To demonstrate it working end-to-end, we provide a complete **pick-and-place** example — the most common industrial robot task (bin picking, kitting, palletizing).

The example uses a **UR3 arm** (a popular collaborative robot in the industry) with its standard **Robotiq 2F-85 gripper** and includes 27 real teleoperation episodes. You can swap in any robot by providing your own URDF and teleop data — the pipeline stays the same regardless of embodiment or task.

---

## Estimated Costs

| Component | Cost | Notes |
|-----------|------|-------|
| GR00T training (smoke test) | ~$2 | ml.g5.12xlarge for 15 min |
| GR00T training (full) | ~$79 | ml.g5.12xlarge for 11 hrs |
| DreamZero fine-tune (smoke gate) | ~$10 | ml.g7e.24xlarge for 25 min |
| DreamZero fine-tune (1000 steps) | ~$93 | ml.g7e.24xlarge for 4 h 11 m |
| Cosmos 3 Predict | ~$37/hr | p5.48xlarge (Capacity Block) |
| Cosmos Transfer 2.5 | ~$8/hr | g6e.12xlarge (Spot) |
| Isaac Sim workstation | ~$1.86/hr | g6e.4xlarge (stop when idle) |
| Isaac Lab RL training | ~$10-30 | ml.g5.xlarge for 2-4 hrs |
| OSMO (full deployment) | ~$5/hr | EKS + RDS + ElastiCache |

All resources tear down with `terraform destroy` or `aws cloudformation delete-stack`.

---

## Prerequisites

- AWS account with GPU quota (SageMaker + EC2)
- AWS CLI v2, Python 3.11+
- NVIDIA NGC API key (for container image pulls) — [generate here](https://ngc.nvidia.com/setup/api-key)
- HuggingFace token (for model weight downloads) — [create here](https://huggingface.co/settings/tokens)
- **Production path:** Terraform >= 1.5
- **Workshop path:** No Terraform needed
- No Docker required locally — containers build in AWS CodeBuild

---

## Who This Is For

- **Robotics engineers** building manipulation or locomotion policies
- **ML engineers** moving from cloud training to physical deployment
- **Solutions architects** designing Physical AI platforms for customers
- **Platform teams** deploying NVIDIA tools on AWS infrastructure
- **Anyone curious** about how robots learn from demonstrations and simulation

## Python environment

Use Python 3.11 or 3.12 for the shared CLI and Arena component. From the
repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -e ./isaac-lab-arena-on-aws
pai arena --help
pai arena cells --details
```

For Arena training and evaluation, follow the
[executable runbook](isaac-lab-arena-on-aws/notebooks/runbook.ipynb).
It reads the `arena` section of `config.json`, prepares infrastructure and
images, trains and evaluates on a GPU EC2 instance or in SageMaker, displays
results and recordings, then removes the resources it created. The notebook
lists the additional client tools, account permissions and model access needed
before deployment. The existing `vla` command remains available as an alias.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and development notes.

## License

Apache 2.0 — see [LICENSE](LICENSE).

## Authors
- **Abhishek Srivastav** — Principal Solutions Architect, AWS
- **Steven DeVries** - Principal Solutions Architect, AWS
- **Ignacio Salvar** — Solutions Architect, AWS
- **Adam Weber** — Senior Solutions Architect, AWS
- **Gopi Krishnamurthy** - Senior Solutions Architect, AWS
