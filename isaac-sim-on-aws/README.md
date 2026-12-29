# Isaac Sim on AWS

Deploy [NVIDIA Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html) on AWS for physics-accurate robot simulation. Isaac Sim provides photorealistic rendering, accurate physics, and sensor simulation for developing and testing robot policies before deploying to real hardware.

---

## Modes of Operation

| Mode | Use Case | Guide |
|------|----------|-------|
| **GUI Mode** | Visual development, debugging, scene building, watching policies run | [GUI Mode Guide →](gui-mode-guide.md) |
| **Headless Mode** | Single-workstation rendering/validation with no display | [Headless Mode Guide →](headless-mode-guide.md) |
| **Batch Mode** | Many headless runs in parallel on AWS Batch GPU instances that scale to zero between runs | [Batch Mode Guide →](batch-mode-guide.md) |

GUI and Headless share one GPU **workstation**. Batch is a separate, optional stack
(`enable_batch = true`) that runs headless simulations as AWS Batch array jobs; it does
not use the workstation. "Headless" means no display; "Batch" means headless at scale.

---

## When to Use Each Mode

**GUI Mode** — deploy a GPU workstation with NICE DCV remote desktop:
- Iterate on RL environments visually
- Debug physics issues (objects clipping, falling through surfaces)
- Watch trained policies execute in real-time
- Build and compose simulation scenes

**Headless Mode** — run simulation on the workstation without rendering to a display.

**Batch Mode** — run many headless simulations in parallel without managing servers:
- Parameter sweeps across GPU instances that scale to zero between runs
- Automated evaluation pipelines
- CI/CD simulation testing

---

## Infrastructure

**GUI / Headless** deploy one GPU workstation:

```bash
cd isaac-sim-on-aws/infra
terraform init
terraform apply -var="aws_region=us-east-2"
```

| Resource | Description |
|----------|-------------|
| EC2 Instance | g6e.4xlarge (L40S GPU, 48 GB VRAM) |
| AMI | NVIDIA Isaac Sim Marketplace AMI (pre-installed) |
| EBS | 512 GB gp3 |
| Security Group | DCV (8443) + SSH (22) |
| IAM Role | SSM + ECR access |

**Batch** is the same Terraform root with `enable_batch = true` (off by default). It adds
a CodeBuild project, an ECR repo, an AWS Batch compute environment + queue + job
definition, an S3 bucket, and CloudWatch observability, and consumes the Foundation VPC
via SSM. For a **Batch-only** deployment with no GPU workstation, also set
`enable_workstation = false` (then no `ami_id` is needed). See the
[Batch Mode Guide](batch-mode-guide.md).

---

## Prerequisites

- Foundation infrastructure deployed (Batch mode reads its VPC from SSM)
- [Isaac Sim Marketplace AMI subscription](https://aws.amazon.com/marketplace/pp/prodview-bl35herdyozhw) (free, one-time per account) — GUI/Headless only
- EC2 GPU quota (g6e.4xlarge for the workstation; G-family for Batch)
- NVIDIA NGC API key in Secrets Manager (`physical-ai/ngc-api-key`) for container image builds

---

## Cost

**GUI / Headless workstation:**

| Item | Cost | Notes |
|------|------|-------|
| g6e.4xlarge (running) | ~$1.86/hr | Stop when not in use |
| EBS 512 GB | ~$40/month | Persists when instance is stopped |

**Batch mode** (`enable_batch = true`):

| Item | Cost | Notes |
|------|------|-------|
| NAT gateway (standing) | ~$32.85/month + ~$3.65/month for the public IPv4 = ~$36.50/month | Billed while the stack is deployed, whether or not jobs run. "Scales to zero" refers to GPU compute, NOT the NAT. |
| NAT data processing | $0.045/GB | Every ECR layer pull, NVIDIA asset download, and S3 upload traverses the NAT |
| GPU per job | ~$0.98–$2.24/hr | g6.2xlarge → g6e.2xlarge on-demand (us-east-1); up to 2 h per attempt |
| Compute ceiling | ~$24.66/hr | Worst case at `max_vcpus = 80` (~11 × g6e.2xlarge) |
| CodeBuild, CloudWatch | minor | Dashboard, alarm, custom metrics, build minutes |

To stop the standing NAT cost, `terraform destroy` (or set `enable_batch = false` and apply).

---

## Teardown

**Workstation:** stop the instance when idle; `terraform destroy` to remove it.

**Batch mode** — deletion is permanent, so download results first:

1. Sync any results you want to keep:
   `aws s3 sync s3://<bucket>/results ./results-backup`
2. Confirm the queue has no active jobs.
3. `terraform destroy` — this permanently deletes the bucket (all config/result versions),
   the ECR repo (all images), and the observability resources. `force_destroy` /
   `force_delete` are enabled, so a plain `aws s3 rm` is neither required nor sufficient.

Retention while deployed: `results/` objects expire after 30 days (plus 30 days for
noncurrent versions); Batch job logs are kept 14 days; untagged ECR images expire after
14 days (tagged release images are retained).

An unconfirmed SNS email subscription cannot be deleted by AWS and survives `destroy` in
AWS even after it leaves Terraform state.

---

## Agentic Orchestration with Strands Agents

[**strands-robots**](https://github.com/strands-labs/robots) exposes a full **Isaac Sim
backend** (`strands_robots.simulation.isaac`) behind the same `Robot()` /
`Simulation()` interface as its default MuJoCo backend. A
[Strands Agent](https://strandsagents.com) can therefore build worlds, run a candidate
policy, and regression-gate it in Isaac Sim using natural language — the SIL validation
step of the flywheel — then promote the policy to hardware with the same code. See
[strands-agents-on-aws](../strands-agents-on-aws/) for the orchestration layer.

---

## License

Apache 2.0 — see [LICENSE](../LICENSE).
