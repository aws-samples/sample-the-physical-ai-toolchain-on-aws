# Real2Sim on AWS

Turn a short phone video of objects on a table into physics-ready simulation assets for Isaac Sim:
textured USD meshes with rigid bodies, estimated masses and convex-hull colliders. It runs
[NVlabs SimFoundry](https://github.com/NVlabs/SimFoundry) pipeline A on **AWS Deadline Cloud** GPU
workers, with **Claude on Amazon Bedrock** for SimFoundry's language-model calls.

> **Status: phase 1 of [the plan](../real2sim/PLAN-real2sim-on-aws.md).** This folder builds the
> container image. The Deadline Cloud farm, queue, fleet and job bundles come in phase 2. Until then,
> the working end-to-end version is [`../real2sim/`](../real2sim/), which still builds from a
> deadline-cloud-samples pull request.

```text
video.mp4 ─► Reconstruct (SimFoundry pipeline A, GPU) ─► Export (USDA package) ─► Validate (Isaac Sim settle check)
```

## What's here

| Path | Contents |
|---|---|
| [`../containers/real2sim/`](../containers/real2sim/) | `Dockerfile` (stages `base` and `app`), `buildspec.yml`, the Bedrock and SAM 2.1 modules (`simfoundry_ext/`), `patches/simfoundry-hooks.patch`, build `scripts/`, unit `tests/` |
| [`infra/`](infra/) | Terraform: the CodeBuild project, its IAM role and log group, and, with `use_foundation=false`, a standalone ECR repository and bucket |
| [`scripts/build_image.sh`](scripts/build_image.sh) | Zips this repo, uploads it as the CodeBuild source, and starts the build |
| [`NOTICE`](NOTICE) | SimFoundry and third-party licences, and the adapted MIT-0 code |

Every file the image build uses is in this repo. The build clones only upstream SimFoundry, at commit
`9e34ebe`.

## Build the image

You need Terraform 1.5 or later and the AWS CLI. Docker and a GPU aren't needed: the image builds in
CodeBuild.

```bash
cd real2sim-on-aws/infra
terraform init
# With the foundation component deployed (reads /physical-ai/ecr/real2sim and /physical-ai/datasets-bucket):
terraform apply -var aws_region=us-west-2
# Or standalone, without foundation:
terraform apply -var aws_region=us-west-2 -var use_foundation=false

cd ../..
AWS_REGION=us-west-2 real2sim-on-aws/scripts/build_image.sh --wait     # about 2 h 15 min
```

**Build from GitHub instead (nothing runs locally).** Once the code is pushed, point the project at
the repo and start builds from the CLI, the console, or automation. The repo is public, so CodeBuild
needs no GitHub authorization:

```bash
terraform -chdir=real2sim-on-aws/infra apply -var aws_region=us-west-2 -var use_foundation=false \
  -var source_type=GITHUB -var github_branch=main
aws codebuild start-build --region us-west-2 --project-name physical-ai-dev-real2sim-build \
  [--source-version <branch-or-commit>] \
  [--environment-variables-override name=IMAGE_TAG,value=9e34ebe-r2,type=PLAINTEXT]
```

The build uses `BUILD_GENERAL1_2XLARGE`, because the base stage is 103 GB unpacked. It pushes
`physical-ai/real2sim:9e34ebe-r1` (`terraform output image_uri`), which is about 50 GiB compressed.
To push a different tag, pass it as the last argument: `build_image.sh --wait 9e34ebe-r2`.

Unit tests for the Bedrock module need no AWS access or GPU:

```bash
uv run --no-project --with pytest --with pillow pytest containers/real2sim/tests -q
```

## Licences

Building the image accepts the NVIDIA Omniverse License Agreement and the BEHAVIOR-1K dataset terms.
Some weights baked into the image (Hunyuan3D-2.1, FoundationPose, FoundationStereo) are licensed for
research or non-commercial use only, and Hunyuan3D-2.1 grants no rights in the EU, the UK or South
Korea. FLUX.1 Kontext dev, which jobs download at run time, is non-commercial. **Use this for
evaluation, and keep the image in a private ECR repository.** See [`NOTICE`](NOTICE).

## Cost

| Item | Cost |
|---|---|
| Image build (CodeBuild 2XLARGE, about 2 h 15 min) | about $27 |
| ECR storage (about 50 GiB) | about $5 a month |
| Idle | $0 for compute |
