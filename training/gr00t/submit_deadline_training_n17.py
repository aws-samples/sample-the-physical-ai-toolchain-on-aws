"""
Submit a GR00T N1.7 Fine-Tuning Job to AWS Deadline Cloud

Also reachable as `submit_batch_training_n17.py --backend deadline`. It submits the job
bundle in isaac-gr00t-on-aws/deadline/gr00t_finetune_n17, which runs the same training as
the AWS Batch path. Unset training flags use the defaults in the bundle's template.yaml.

The farm, queue, buckets and token secret come from the Terraform outputs of
isaac-gr00t-on-aws/infra deployed with compute_backend = "deadline". Flags override them.

Usage:
    # Dry run: prints the deadline command, calls no AWS API:
    python submit_deadline_training_n17.py --dry-run --max-steps 15

    # Smoke test (15 steps). The model license must be accepted explicitly:
    python submit_deadline_training_n17.py --accept-nvidia-gr00t-license --max-steps 15
"""

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import submit_batch_training_n17 as batch

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = REPO_ROOT / "isaac-gr00t-on-aws" / "deadline" / "gr00t_finetune_n17"
TRAINING_CODE_DIR = REPO_ROOT / "containers" / "gr00t-training"
TERRAFORM_DIR = REPO_ROOT / "isaac-gr00t-on-aws" / "infra"

# Argument -> the Terraform output that supplies it when the flag isn't passed.
TERRAFORM_DEFAULTS = {
    "farm_id": "deadline_farm_id",
    "queue_id": "deadline_queue_id",
    "dataset_s3_uri": "deadline_datasets_bucket",
    "checkpoint_bucket": "deadline_checkpoints_bucket",
    "hf_token_secret_id": "deadline_hf_token_secret",
}


def terraform_outputs():
    """Read the outputs from Terraform state. Terraform prints its own errors to stderr."""
    try:
        result = subprocess.run(
            ["terraform", f"-chdir={TERRAFORM_DIR}", "output", "-json"],
            check=True, stdout=subprocess.PIPE, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"WARNING: could not read Terraform outputs: {error}", file=sys.stderr)
        return {}
    return {name: output["value"] for name, output in json.loads(result.stdout).items()}


def fill_from_terraform(args, parser):
    """Set each unset argument in TERRAFORM_DEFAULTS. A dry run uses placeholders instead."""
    missing = {arg: output for arg, output in TERRAFORM_DEFAULTS.items() if getattr(args, arg) is None}
    if not missing:
        return
    if args.dry_run:
        outputs = {output: f"<terraform output {output}>" for output in missing.values()}
    else:
        outputs = terraform_outputs()
    for arg, output in missing.items():
        value = outputs.get(output)
        if not value:
            parser.error(f"no Terraform output {output}: pass --{arg.replace('_', '-')}, or deploy "
                         'isaac-gr00t-on-aws/infra with compute_backend = "deadline"')
        if arg == "dataset_s3_uri":
            value = f"s3://{value}/{batch.DEFAULT_DATASET_PREFIX}"
        setattr(args, arg, value)


def build_job_parameters(args):
    """Job parameter values. Unset ones are omitted, so the template's defaults apply."""
    parameters = {
        "AcceptNvidiaGr00tModelLicense": "true" if args.accept_nvidia_gr00t_license else "false",
        "AwsRegion": args.region,
        "BaseModel": args.base_model,
        "BatchSize": args.batch_size,
        "CheckpointBucket": args.checkpoint_bucket,
        "CheckpointPrefix": args.checkpoint_prefix,
        "DatasetS3Uri": args.dataset_s3_uri,
        "EmbodimentConfig": args.embodiment_config,
        "GradAccumSteps": args.grad_accum_steps,
        "HfTokenSecretId": args.hf_token_secret_id,
        "LearningRate": args.learning_rate,
        "MaxSteps": args.max_steps,
        "TrainingCodeDir": TRAINING_CODE_DIR,
        "TuneVisual": "1" if args.tune_visual else None,
    }
    return {name: str(value) for name, value in parameters.items() if value is not None}


def build_submit_command(args):
    """Build the `deadline bundle submit` argv."""
    cmd = [
        "deadline", "bundle", "submit", str(BUNDLE_DIR),
        "--farm-id", args.farm_id,
        "--queue-id", args.queue_id,
        "--region", args.region,
        "--name", args.job_name or time.strftime("GR00T N1.7 fine-tune %Y%m%d-%H%M%S", time.gmtime()),
        # A failed fine-tune is rarely transient; one retry covers a lost worker.
        "--max-retries-per-task", "1",
        "--yes",
    ]
    if args.profile:
        cmd += ["--profile", args.profile]
    for name, value in build_job_parameters(args).items():
        cmd += ["-p", f"{name}={value}"]
    return cmd


def main(argv=None):
    parser = argparse.ArgumentParser(description="Submit a GR00T N1.7 fine-tuning job to AWS Deadline Cloud")
    parser.add_argument("--accept-nvidia-gr00t-license", action="store_true",
                        help="Accept the NVIDIA license of the GR00T N1.7 model and its backbone. Required to run")
    parser.add_argument("--dataset-s3-uri",
                        help="S3 URI of the staged LeRobot dataset (trailing slash). "
                        f"Default: s3://<datasets bucket>/{batch.DEFAULT_DATASET_PREFIX}")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--embodiment-config", choices=["g1_dex3", "ur3"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum-steps", type=int)
    parser.add_argument("--tune-visual", action="store_true",
                        help="Train the vision tower too. Needs 4 GPUs; the default fleet has 1 per worker")
    parser.add_argument("--learning-rate")
    parser.add_argument("--base-model")
    parser.add_argument("--checkpoint-bucket", help="Default: the checkpoints bucket the queue role may write")
    parser.add_argument("--checkpoint-prefix",
                        help="S3 key prefix for checkpoints. Default: checkpoints/groot-n17/<job ID>")
    parser.add_argument("--hf-token-secret-id",
                        help="Secrets Manager secret (name or ARN) holding a Hugging Face token. The queue role must "
                        "be allowed to read it")
    parser.add_argument("--farm-id")
    parser.add_argument("--queue-id")
    parser.add_argument("--profile", help="AWS profile for the deadline CLI")
    parser.add_argument("--region", default=batch.DEFAULT_REGION)
    parser.add_argument("--job-name", help="Default: GR00T N1.7 fine-tune <timestamp>")
    parser.add_argument("--dry-run", action="store_true", help="Print the deadline command, call no AWS API")
    args = parser.parse_args(argv)

    if not args.accept_nvidia_gr00t_license and not args.dry_run:
        parser.error("pass --accept-nvidia-gr00t-license to accept the NVIDIA GR00T model license; the job "
                     "downloads the model and fails without it")

    fill_from_terraform(args, parser)
    cmd = build_submit_command(args)
    if args.dry_run:
        print("DRY RUN - no AWS call made. Command:")
        print("  " + shlex.join(cmd))
        return 0

    result = subprocess.run(cmd, check=False)
    if result.returncode == 0:
        print()
        print("Next step: follow the job in the Deadline Cloud monitor, or run")
        print(f"  deadline job wait --farm-id {args.farm_id} --queue-id {args.queue_id} --job-id <job ID>")
        prefix = args.checkpoint_prefix or "checkpoints/groot-n17/<job ID>"
        print(f"Checkpoints land in s3://{args.checkpoint_bucket}/{prefix}/")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
