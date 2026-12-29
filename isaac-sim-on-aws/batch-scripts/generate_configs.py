#!/usr/bin/env python3
"""Generate a parameter sweep of simulation configs and upload them under a
fresh, never-overwritten S3 prefix.

PR #17 fixes:
  F004 - the previous `domain_randomization` block was written into every config
         but never read by the runner, so an N-child array ran N identical sims.
         This sweeps `num_steps`, a key the runner actually consumes, and drops
         the domain_randomization block. (To add real randomization later, vary
         only keys run_simulation.py reads.)
  F011 - each sweep is uploaded under configs/<sweep-id>/config_<i>.yaml so a new
         sweep never overwrites configs that in-flight jobs are still reading.
  F048 - the base config path is resolved relative to THIS script, not the
         current working directory.
"""

import argparse
import datetime
import os

import yaml

# Base config lives with the container image; resolve it relative to this script
# so the tool works from any working directory (F048).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASE_CONFIG = os.path.normpath(
    os.path.join(_SCRIPT_DIR, "..", "..", "containers", "isaac-sim-batch", "config", "default.yaml")
)

# Sweep values for a key the runner reads directly (run_simulation.py consumes
# num_steps). Override with --num-steps.
DEFAULT_NUM_STEPS_SWEEP = [250, 500, 1000, 2000]


def generate(bucket, sweep_id=None, num_steps_values=None, base_config=None, dry_run=False):
    base_path = base_config or DEFAULT_BASE_CONFIG
    with open(base_path) as f:
        base = yaml.safe_load(f)

    values = num_steps_values or DEFAULT_NUM_STEPS_SWEEP
    sweep_id = sweep_id or datetime.datetime.utcnow().strftime("sweep-%Y%m%d-%H%M%S")
    prefix = f"configs/{sweep_id}"

    planned = []
    for idx, n in enumerate(values):
        cfg = {**base, "num_steps": int(n)}
        cfg.pop("domain_randomization", None)  # ensure the dead block never ships
        planned.append((f"{prefix}/config_{idx}.yaml", cfg))

    if dry_run:
        for key, cfg in planned:
            has_dr = "domain_randomization" in cfg
            print(f"[dry-run] {key}: num_steps={cfg['num_steps']} domain_randomization={has_dr}")
        print(f"[dry-run] would upload {len(planned)} configs to s3://{bucket}/{prefix}/")
    else:
        import boto3  # imported lazily so --dry-run needs no AWS SDK
        s3 = boto3.client("s3")
        for key, cfg in planned:
            s3.put_object(Bucket=bucket, Key=key, Body=yaml.dump(cfg))
        print(f"Uploaded {len(planned)} configs to s3://{bucket}/{prefix}/")

    print("Submit the sweep with:")
    print(f"  python submit_array_job.py {len(planned)} --config-prefix {prefix}")
    return prefix, len(planned)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bucket", help="S3 bucket name")
    p.add_argument("--sweep-id", default=None,
                   help="prefix id under configs/ (default: utc timestamp sweep-YYYYmmdd-HHMMSS)")
    p.add_argument("--num-steps", type=int, nargs="+", default=None,
                   help="num_steps values to sweep (default: 250 500 1000 2000)")
    p.add_argument("--base-config", default=None,
                   help=f"base config YAML (default: {DEFAULT_BASE_CONFIG})")
    p.add_argument("--dry-run", action="store_true",
                   help="print the planned configs without uploading (no AWS needed)")
    args = p.parse_args()
    generate(args.bucket, args.sweep_id, args.num_steps, args.base_config, args.dry_run)
