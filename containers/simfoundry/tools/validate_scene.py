#!/usr/bin/env python3
"""Settle-check every object of a SimFoundry reconstruction (SimFoundry's Validate step).

For each object in s14_og/reconstructed_og_scene.json it composes scene.usda (compose.py), runs
settle_check.py on it in Isaac Sim (support-aware: an object that another rests on is checked in place),
and writes <out>/reports/<object>.json. It then writes <out>/summary.json:

    {"objects": 7, "passed": 7, "pass_rate": 1.0, "min_pass_rate": 0.9, "ok": true,
     "failed": [], "supports": {"black_square_frame": ["teal_plate"]}}

Standard library only. Inside the SimFoundry image:

    python3 /opt/simfoundry-tools/validate_scene.py --scene-dir output/fruits --out output/fruits_validation

Exit status: 0 when pass_rate >= --min-pass-rate, 2 when it's lower, 1 on errors.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, log, timeout):
    """Run cmd, tee its output to log, and return (returncode, output)."""
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = []
        try:
            for line in p.stdout:
                f.write(line)
                lines.append(line)
            p.wait(timeout=max(1, timeout - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            p.kill()
            lines.append(f"TIMEOUT after {timeout} s\n")
    return p.returncode, "".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene-dir", required=True, help="SimFoundry scene output, e.g. output/fruits")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-pass-rate", type=float, default=0.9)
    ap.add_argument("--drop-height", type=float, default=0.03)
    ap.add_argument("--settle-seconds", type=float, default=3.0)
    ap.add_argument("--robot-xy", default="-0.8,-0.1")
    ap.add_argument("--isaac-python", default="mamba run -n simfoundry python",
                    help="command that runs Python with Isaac Sim")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per object")
    args = ap.parse_args()

    scene_dir, out = os.path.abspath(args.scene_dir), os.path.abspath(args.out)
    og = json.load(open(os.path.join(scene_dir, "s14_og", "reconstructed_og_scene.json")))
    categories = [i["args"]["category"] for i in og["objects_info"]["init_info"].values()
                  if i.get("args", {}).get("category")]
    os.makedirs(os.path.join(out, "reports"), exist_ok=True)
    print(f"Validating {len(categories)} objects: {', '.join(categories)}", flush=True)

    results, supports, failed = {}, {}, []
    for cat in categories:
        work = os.path.join(out, "work", cat)
        os.makedirs(work, exist_ok=True)
        rc, comp = run([sys.executable, os.path.join(HERE, "compose.py"), "--scene-dir", scene_dir,
                        "--out", work, "--target", cat], os.path.join(work, "compose.log"), 120)
        kv = dict(l.split("=", 1) for l in comp.splitlines() if l.startswith(("SCENE_USD=", "TARGET_PRIM=")))
        if rc != 0 or "TARGET_PRIM" not in kv:
            report = {"ok": False, "error": f"compose failed (exit {rc}): {comp.strip()[-300:]}"}
        else:
            cmd = shlex.split(args.isaac_python) + [
                os.path.join(HERE, "settle_check.py"), "--scene", kv["SCENE_USD"], "--box-name", kv["TARGET_PRIM"],
                "--out", work, "--headless", "--static-prefixes", "Floor", "--support-prefixes", "Floor",
                f"--robot-xy={args.robot_xy}", f"--drop-height={args.drop_height}",
                f"--settle-seconds={args.settle_seconds}", "--rest-check=pose", "--support-aware",
                "--camera-eye=1.0,-1.1,0.8", "--camera-target=0,-0.1,0.05"]
            rc, log = run(cmd, os.path.join(work, "isaac.log"), args.timeout)
            lines = [l for l in log.splitlines() if l.startswith("ASTRA_ISAAC_REPORT ")]
            # Isaac Sim can exit 0 after an error, so the report line decides.
            report = json.loads(lines[-1].split(" ", 1)[1]) if lines else {
                "ok": False, "error": f"no ASTRA_ISAAC_REPORT (exit {rc}): {log.strip()[-300:]}"}
        results[cat] = report
        if report.get("support_for"):
            supports[cat] = report["support_for"]
        if not report.get("ok"):
            failed.append(cat)
        with open(os.path.join(out, "reports", f"{cat}.json"), "w") as f:
            json.dump(report, f, indent=1)
        keys = ("ok", "box_fell_m", "box_pose_offset_m", "box_slide_m", "support_for", "error")
        print(f"  {cat:<22} " + json.dumps({k: report.get(k) for k in keys if report.get(k) is not None}), flush=True)

    passed = len(categories) - len(failed)
    rate = passed / len(categories) if categories else 0.0
    summary = {"objects": len(categories), "passed": passed, "pass_rate": round(rate, 4),
               "min_pass_rate": args.min_pass_rate, "ok": rate >= args.min_pass_rate,
               "failed": failed, "supports": supports}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("VALIDATION_SUMMARY " + json.dumps(summary), flush=True)
    return 0 if summary["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
