# Isaac Sim on AWS Batch — Mode Guide

Run NVIDIA Isaac Sim headless simulations as parallel AWS Batch array jobs on GPU
instances that scale to zero between runs. This guide is the full path from nothing to a
completed run: deploy the stack, build the image in CodeBuild, submit jobs, monitor,
tear down.

> Batch mode is OFF by default. Everything here requires `enable_batch = true` on the
> `isaac-sim-on-aws/infra` root. For a Batch-only deployment (no GUI/Headless GPU
> workstation) also set `enable_workstation = false` — then no `ami_id` is needed.

---

## Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│ Foundation (separate Terraform root)                                        │
│   Shared VPC · private subnets · published to SSM (/physical-ai/vpc-id, …)  │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ read via SSM (or pass batch_vpc_id/subnets)
                              ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ isaac-sim-on-aws/infra  (enable_batch = true, enable_workstation = false)   │
│   CodeBuild ─build─► ECR (physical-ai/isaac-sim-batch, IMMUTABLE)           │
│   Batch compute env (G-family, min_vcpus 0) · job queue · job definition    │
│   S3 bucket (configs/ + results/ + codebuild-source/)                       │
│   CloudWatch dashboard + alarm + SNS · EventBridge: Batch FAILED ─► SNS     │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ submit
                              ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ GPU instances in the Foundation PRIVATE subnets, egress via the NAT         │
│   NVIDIA Isaac Sim 6.0 container (NGC base) · headless physics + render      │
│   config from s3://…/configs/…  →  results to s3://…/results/<job-id>/…      │
└───────────────────────────────────────────────────────────────────────────┘
```

Network posture: GPU instances run in the Foundation **private** subnets with **no
inbound internet access**; outbound egress is via the Foundation NAT (required — Isaac
Sim streams assets from NVIDIA's public asset host at run time). There are no VPC
interface endpoints in this stack.

---

## Prerequisites

| Requirement | How to verify |
|-------------|---------------|
| AWS CLI configured | `aws sts get-caller-identity` |
| Terraform >= 1.5 | `terraform version` |
| EC2 G-family vCPU quota | Service Quotas: "Running On-Demand G and VT instances" (L-DB2E81BA), default 0 — request an increase |
| NGC API key | Create at https://org.ngc.nvidia.com/setup/api-key (stored in Step 2) |

---

## Step 1 — Deploy Foundation (if not already deployed)

The Batch stack reads the shared VPC and private subnets from SSM, which Foundation
publishes. If Foundation is already deployed (e.g. for Isaac Lab or GR00T), skip this.

```bash
cd foundation/infra
terraform init
terraform apply -var="aws_region=us-east-1"
```

Verify:
```bash
aws ssm get-parameter --name /physical-ai/vpc-id --region us-east-1
```

Alternative (no Foundation): pass your own network to the Batch apply in Step 3 with
`-var="batch_vpc_id=vpc-…" -var='batch_private_subnet_ids=["subnet-…","subnet-…"]'`.

## Step 2 — Store the NGC API key

CodeBuild uses it to pull the Isaac Sim base image from `nvcr.io`.

```bash
aws secretsmanager create-secret \
  --name "physical-ai/ngc-api-key" \
  --secret-string "<YOUR_NGC_API_KEY>" \
  --region us-east-1 \
  --description "NVIDIA NGC API key for pulling container images from nvcr.io"
```

## Step 3 — Deploy the Batch stack

```bash
cd isaac-sim-on-aws/infra
terraform init

# Batch only, no GPU workstation (no ami_id required):
terraform apply -var="aws_region=us-east-1" \
  -var="enable_batch=true" -var="enable_workstation=false"
```

To ALSO keep the GUI/Headless workstation, drop `enable_workstation=false` and pass a
valid `-var="ami_id=<Isaac Sim Marketplace AMI>"`.

Verify:
```bash
terraform output
# job_queue, job_definition, compute_environment, bucket_name, repo_uri,
# batch_codebuild_project, dashboard_url, alerts_topic_arn
```

## Step 4 — Build the container in CodeBuild (no local Docker)

The image builds in CodeBuild. The project is `NO_SOURCE`; it is started with a packaged
copy of the repo as its source, uploaded to this stack's own bucket under
`codebuild-source/`.

```bash
cd isaac-sim-on-aws/infra
BUCKET="$(terraform output -raw bucket_name)"
PROJECT="$(terraform output -raw batch_codebuild_project)"

# 4a. Package the repo and upload it (run from the REPO ROOT)
cd ../..
zip -r /tmp/source.zip . \
  -x ".git/*" -x "*/.terraform/*" -x "*/terraform.tfstate*" -x "*/node_modules/*"
aws s3 cp /tmp/source.zip "s3://${BUCKET}/codebuild-source/source.zip" --region us-east-1

# 4b. Start the build with a UNIQUE tag (the ECR repo is IMMUTABLE)
aws codebuild start-build \
  --project-name "${PROJECT}" \
  --region us-east-1 \
  --source-type-override S3 \
  --source-location-override "${BUCKET}/codebuild-source/source.zip" \
  --environment-variables-override "name=IMAGE_TAG,value=v1"
```

Then set that tag for the job definition and re-apply:
```bash
cd isaac-sim-on-aws/infra
terraform apply -var="aws_region=us-east-1" -var="enable_batch=true" \
  -var="enable_workstation=false" -var="batch_image_tag=v1"
```

Local fallback (optional, needs Docker): `batch-scripts/push_image.sh <unique-tag>`.

## Step 5 — Generate configs and submit

```bash
cd isaac-sim-on-aws/batch-scripts
export ISAAC_SIM_JOB_QUEUE="$(cd ../infra && terraform output -raw job_queue)"
BUCKET="$(cd ../infra && terraform output -raw bucket_name)"

# single job (uses configs/default.yaml)
python submit_job.py

# a parameter sweep
python generate_configs.py "${BUCKET}"
python submit_array_job.py 4 --config-prefix configs/sweep-<id>
```

## Step 6 — Monitor and retrieve results

- Dashboard: `terraform output -raw dashboard_url`
- Logs: CloudWatch group `/isaac-sim/batch`
- Results: `aws s3 sync "s3://$(terraform output -raw bucket_name)/results/<job-id>" ./out`
- Failures page the SNS topic (`alerts_topic_arn`) via both the in-container metric alarm
  and an EventBridge rule on Batch `FAILED`.

---

## Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `enable_batch` | `false` | Turn the Batch stack on |
| `enable_workstation` | `true` | Set false for a Batch-only deploy (no workstation, no ami_id) |
| `batch_vpc_id` / `batch_private_subnet_ids` | `""` / `[]` | Override the Foundation VPC/subnets (else read from SSM) |
| `batch_gpu_instance_types` | g6e/g6/g5 2xlarge, g5.4xlarge | GPU types the compute env may launch |
| `batch_max_vcpus` | `80` | Compute-environment ceiling |
| `batch_image_tag` | `v1` | ECR tag the job definition runs |
| `batch_alert_email` | `""` | Optional SNS email subscription |

## Outputs

`job_queue`, `job_definition`, `compute_environment`, `log_group`, `bucket_name`,
`repo_uri`, `alerts_topic_arn`, `dashboard_url`, `batch_codebuild_project`.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Jobs stuck in `RUNNABLE` | G-family vCPU quota is 0 | Request a Service Quotas increase (L-DB2E81BA) |
| `CannotPullContainerError` in `STARTING` | `batch_image_tag` points at a tag never pushed | Build/push that tag (Step 4), set `batch_image_tag`, re-apply |
| `ImageTagAlreadyExistsException` on push | Reusing a tag on the IMMUTABLE repo | Use a new unique tag |
| CodeBuild `AccessDenied` fetching source | source.zip not under `codebuild-source/` in this stack's bucket | Upload to `s3://<bucket_name>/codebuild-source/source.zip` (Step 4a) |
| No results in S3 after a failure | Job failed before upload | Check the job's `statusReason` (the submit scripts print it) and CloudWatch logs |
| SSM "couldn't find resource" at plan | Foundation not deployed in this account/region | Deploy Foundation (Step 1), or pass `batch_vpc_id`/`batch_private_subnet_ids` |

---

## Cost

See the [Cost section of the component README](README.md#cost): a standing ~$36.50/month
NAT while the stack is deployed, plus ~$0.98–$2.24/hr per GPU job. `terraform destroy`
(or `enable_batch=false`) stops the standing cost.

## Teardown

See the [Teardown section of the component README](README.md#teardown). Download results
first — `terraform destroy` permanently deletes the bucket and ECR images.

---

## Validation Status

<!-- F036: fill in after a real end-to-end run on GPU. -->

| Step | Status | Notes |
|------|--------|-------|
| Foundation deployed | UNVALIDATED | region |
| NGC secret stored | UNVALIDATED | |
| `terraform apply` (enable_batch=true, enable_workstation=false) | UNVALIDATED | resources created |
| CodeBuild image build + push | UNVALIDATED | image tag + digest |
| Single job → SUCCEEDED, results in S3 | UNVALIDATED | |
| Array job (sweep) → all children SUCCEEDED | UNVALIDATED | |
| Deliberately failing job → JobFailed metric + alarm + EventBridge alert | UNVALIDATED | proves the failure path |
| `terraform destroy` | UNVALIDATED | |

Until this table is filled from a real run, treat the Batch stack as UNVALIDATED.
