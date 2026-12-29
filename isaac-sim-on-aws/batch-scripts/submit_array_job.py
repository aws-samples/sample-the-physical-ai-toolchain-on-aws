#!/usr/bin/env python3
"""Submit a parallel array job to AWS Batch and watch all children to completion.

Usage:
    python submit_array_job.py <size> [--config-prefix configs/<sweep-id>]
                                      [--job-queue Q] [--job-definition D]
                                      [--no-watch] [--timeout SECONDS]

Queue and job-definition default to ISAAC_SIM_JOB_QUEUE / ISAAC_SIM_JOB_DEF
(set from `terraform output`), with per-invocation overrides (PR #17 F063).
size must be 2..64 - AWS Batch rejects an array size of 1 (F047). On failure the
children's statusReason is summarized (F051). --config-prefix binds the run to a
sweep's configs (F011).
"""

import argparse
import os
import sys
import time

import boto3

DEFAULT_QUEUE = os.environ.get("ISAAC_SIM_JOB_QUEUE", "physical-ai-dev-isaac-sim-queue")
DEFAULT_JOB_DEF = os.environ.get("ISAAC_SIM_JOB_DEF", "physical-ai-dev-isaac-sim-job-def")
# Guardrail: AWS Batch array jobs require size >= 2; cap the top end so a typo or
# a compromised credential cannot launch a runaway (cost/DoS) array.
MIN_ARRAY_SIZE = 2
MAX_ARRAY_SIZE = 64
STATES = ["SUBMITTED", "PENDING", "RUNNABLE", "STARTING", "RUNNING",
          "SUCCEEDED", "FAILED"]


def watch(batch, job_id: str, size: int, timeout: int, interval: int = 15):
    """Poll an array job until all children finish; print the state breakdown.
    timeout <= 0 watches indefinitely (F051)."""
    waited = 0
    while True:
        job = batch.describe_jobs(jobs=[job_id])["jobs"][0]
        summary = job.get("arrayProperties", {}).get("statusSummary", {}) or {}
        line = " · ".join(f"{s} {summary.get(s, 0)}"
                          for s in STATES if summary.get(s, 0))
        print(f"  {line or 'pending'} (of {size})")
        succeeded, failed = summary.get("SUCCEEDED", 0), summary.get("FAILED", 0)
        if succeeded + failed >= size:
            return succeeded, failed
        if timeout > 0 and waited >= timeout:
            print(f"  still running after {timeout}s; stopping watch (jobs continue)")
            return succeeded, failed
        time.sleep(interval)
        waited += interval


def _failed_child_reasons(batch, job_id: str, size: int, limit: int = 5):
    """Return statusReason for up to `limit` failed children (F051)."""
    reasons = []
    for idx in range(size):
        try:
            child = batch.describe_jobs(jobs=[f"{job_id}:{idx}"])["jobs"]
            if child and child[0].get("status") == "FAILED":
                r = child[0].get("statusReason", "") or \
                    (child[0].get("container", {}) or {}).get("reason", "")
                reasons.append(f"[{idx}] {r or '(no reason)'}")
        except Exception:
            continue
        if len(reasons) >= limit:
            break
    return reasons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int, help="number of array children (2..64)")
    parser.add_argument("--config-prefix", default=None,
                        help="S3 prefix of this sweep's configs (configs/<sweep-id>)")
    parser.add_argument("--job-queue", default=DEFAULT_QUEUE,
                        help=f"Batch job queue (default: {DEFAULT_QUEUE})")
    parser.add_argument("--job-definition", default=DEFAULT_JOB_DEF,
                        help=f"Batch job definition (default: {DEFAULT_JOB_DEF})")
    parser.add_argument("--no-watch", action="store_true",
                        help="submit and print the job id only")
    parser.add_argument("--timeout", type=int, default=0,
                        help="max seconds to watch; <=0 watches to completion (default 0)")
    args = parser.parse_args()

    if args.size < MIN_ARRAY_SIZE or args.size > MAX_ARRAY_SIZE:
        print(f"size must be between {MIN_ARRAY_SIZE} and {MAX_ARRAY_SIZE} "
              f"(AWS Batch rejects array size 1)", file=sys.stderr)
        sys.exit(1)

    submit_kwargs = dict(
        jobName="isaac-sim-array",
        jobQueue=args.job_queue,
        jobDefinition=args.job_definition,
        arrayProperties={"size": args.size},
    )
    if args.config_prefix:
        submit_kwargs["containerOverrides"] = {
            "environment": [{"name": "CONFIG_PREFIX", "value": args.config_prefix}]
        }

    batch = boto3.client("batch")
    resp = batch.submit_job(**submit_kwargs)
    job_id = resp["jobId"]

    if args.no_watch:
        print(job_id)
        return

    print(f"Array job: {job_id} (size={args.size})")
    succeeded, failed = watch(batch, job_id, args.size, args.timeout)
    if failed == 0 and succeeded >= args.size:
        print(f"Array SUCCEEDED: all {args.size} children complete. "
              f"Results in the bucket under results/<job-id>/.")
    else:
        print(f"Array finished with {failed} failed / {succeeded} succeeded.",
              file=sys.stderr)
        for r in _failed_child_reasons(batch, job_id, args.size):
            print(f"  {r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
