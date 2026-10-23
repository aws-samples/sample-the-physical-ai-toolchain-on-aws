#!/usr/bin/env python3
"""Submit a single simulation job to AWS Batch and watch it to completion.

Usage:
    python submit_job.py [name] [--config-key configs/.../config.yaml]
                                [--no-watch] [--timeout SECONDS]

Default: submit and watch to a terminal state, printing the status progression.
Pass --no-watch to submit and print only the job id. --config-key overrides the
config this single job reads; without it the job uses configs/default.yaml
(PR #17 F010/F011).
"""

import argparse
import re
import sys
import time

import boto3

QUEUE = "IsaacSim-SimQueue"
JOB_DEF = "IsaacSim-SimJob"
TERMINAL = {"SUCCEEDED", "FAILED"}


def validate_job_name(name: str) -> str:
    """Sanitize job name to alphanumerics, hyphens, and underscores."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "", name)
    return (sanitized or "isaac-sim-single")[:128]


def watch(batch, job_id: str, timeout: int, interval: int = 15) -> str:
    """Poll a job to a terminal state; print each status transition."""
    last, waited = None, 0
    while True:
        status = batch.describe_jobs(jobs=[job_id])["jobs"][0]["status"]
        if status != last:
            print(f"  status: {status}")
            last = status
        if status in TERMINAL:
            return status
        if waited >= timeout:
            print(f"  timed out after {timeout}s (last status: {status})")
            return status
        time.sleep(interval)
        waited += interval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="isaac-sim-single")
    parser.add_argument("--config-key", default=None,
                        help="exact S3 key of the config to run (default: configs/default.yaml)")
    parser.add_argument("--no-watch", action="store_true",
                        help="submit and print the job id only")
    parser.add_argument("--timeout", type=int, default=1800,
                        help="max seconds to watch (default 1800)")
    args = parser.parse_args()

    submit_kwargs = dict(
        jobName=validate_job_name(args.name),
        jobQueue=QUEUE,
        jobDefinition=JOB_DEF,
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
        print(f"Job {status}.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
