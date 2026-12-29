#!/usr/bin/env python3
"""Submit a single simulation job to AWS Batch and watch it to completion.

Usage:
    python submit_job.py [name] [--config-key configs/.../config.yaml]
                                [--job-queue Q] [--job-definition D]
                                [--no-watch] [--timeout SECONDS]

Queue and job-definition default to the ISAAC_SIM_JOB_QUEUE / ISAAC_SIM_JOB_DEF
environment variables (set them from `terraform output job_queue / job_definition`),
falling back to the deploy-time names, and can be overridden per invocation
(PR #17 F063). On failure the job's statusReason and container reason are printed
(F051). --config-key overrides the config; otherwise the job uses
configs/default.yaml (F010/F011).
"""

import argparse
import os
import re
import sys
import time

import boto3
from botocore.exceptions import ClientError

DEFAULT_QUEUE = os.environ.get("ISAAC_SIM_JOB_QUEUE", "physical-ai-dev-isaac-sim-queue")
DEFAULT_JOB_DEF = os.environ.get("ISAAC_SIM_JOB_DEF", "physical-ai-dev-isaac-sim-job-def")
TERMINAL = {"SUCCEEDED", "FAILED"}


def validate_job_name(name: str) -> str:
    """Sanitize to alphanumerics/hyphen/underscore; Batch requires an alphanumeric
    first character, so prepend one if needed (PR #17 F047)."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "", name) or "isaac-sim-single"
    if not sanitized[0].isalnum():
        sanitized = "j" + sanitized
    return sanitized[:128]


def _failure_detail(batch, job_id: str) -> str:
    """Best-effort statusReason + container reason for a failed job (F051)."""
    try:
        job = batch.describe_jobs(jobs=[job_id])["jobs"][0]
        reason = job.get("statusReason", "")
        creason = (job.get("container", {}) or {}).get("reason", "")
        return " | ".join(x for x in (reason, creason) if x) or "(no reason reported)"
    except Exception as e:
        return f"(could not fetch reason: {e})"


def watch(batch, job_id: str, timeout: int, interval: int = 15) -> str:
    """Poll a job to a terminal state; print each status transition.
    timeout <= 0 watches indefinitely (F051)."""
    last, waited = None, 0
    while True:
        try:
            status = batch.describe_jobs(jobs=[job_id])["jobs"][0]["status"]
        except ClientError as e:
            code = e.response["Error"]["Code"]
            print(f"  lost contact with AWS while watching ({code}). The job continues.\n"
                  f"  Check it with: aws batch describe-jobs --jobs {job_id}", file=sys.stderr)
            sys.exit(2)
        if status != last:
            print(f"  status: {status}")
            last = status
        if status in TERMINAL:
            return status
        if timeout > 0 and waited >= timeout:
            print(f"  still running after {timeout}s; stopping watch (job continues)")
            return status
        time.sleep(interval)
        waited += interval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="isaac-sim-single")
    parser.add_argument("--config-key", default=None,
                        help="exact S3 key of the config to run (default: configs/default.yaml)")
    parser.add_argument("--job-queue", default=DEFAULT_QUEUE,
                        help=f"Batch job queue (default: {DEFAULT_QUEUE})")
    parser.add_argument("--job-definition", default=DEFAULT_JOB_DEF,
                        help=f"Batch job definition (default: {DEFAULT_JOB_DEF})")
    parser.add_argument("--no-watch", action="store_true",
                        help="submit and print the job id only")
    parser.add_argument("--timeout", type=int, default=0,
                        help="max seconds to watch; <=0 watches to completion (default 0)")
    args = parser.parse_args()

    submit_kwargs = dict(
        jobName=validate_job_name(args.name),
        jobQueue=args.job_queue,
        jobDefinition=args.job_definition,
    )
    if args.config_key:
        submit_kwargs["containerOverrides"] = {
            "environment": [{"name": "CONFIG_KEY", "value": args.config_key}]
        }

    batch = boto3.client("batch")
    resp = batch.submit_job(**submit_kwargs)
    job_id = resp["jobId"]

    if args.no_watch:
        print(job_id)
        return

    print(f"Submitted: {job_id}")
    status = watch(batch, job_id, args.timeout)
    if status == "SUCCEEDED":
        print("Job SUCCEEDED. Results in the bucket under results/<job-id>/.")
    else:
        print(f"Job {status}: {_failure_detail(batch, job_id)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
