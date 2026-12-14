"""Seed the studio with real robotics clips from a rollouts directory.

Groups each top-level subfolder (e.g. control/, multiturn/) into a dataset, makes one episode per
mp4 (single 'main' view), copies the video under the studio data root, and runs mock annotation so
each episode lands in 'review' ready to open.

Usage:
    PYTHONPATH=src python scripts/seed_rollouts.py \
        --rollouts path/to/rollouts --root studio_data [--limit 8] [--no-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from annotation.lerobot import writer
from annotation.pipeline.orchestrator import RunConfig, run_episode
from annotation.providers.base import Episode


def _instruction(name: str) -> str:
    embod = "DROID" if "DROID" in name else ("BridgeV2" if "BridgeV2" in name else "robot")
    view = "wrist" if "wrist" in name else ("exterior" if "exterior" in name else "camera")
    return f"{embod} robot manipulation ({view} view)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="dir with subfolders of mp4 clips")
    ap.add_argument("--root", default="studio_data", help="studio data root")
    ap.add_argument("--limit", type=int, default=0, help="max episodes per dataset (0 = all)")
    ap.add_argument("--no-run", action="store_true", help="seed only; leave episodes 'uploaded'")
    args = ap.parse_args()

    src = Path(args.rollouts)
    root = Path(args.root)
    subdirs = [d for d in sorted(src.iterdir()) if d.is_dir()] or [src]

    total = 0
    for ds in subdirs:
        mp4s = sorted(ds.glob("*.mp4"))
        if args.limit:
            mp4s = mp4s[: args.limit]
        dataset = ds.name
        for mp4 in mp4s:
            ep_id = mp4.stem
            ep_dir = root / dataset / ep_id
            ep_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(mp4, ep_dir / "main.mp4")
            manifest = {
                "id": ep_id,
                "instruction": _instruction(mp4.name),
                "robot_profile": "yam",
                "fps": 4.0,
                "views": [{"role": "main", "uri": str((ep_dir / "main.mp4").resolve()), "is_primary": True}],
            }
            (ep_dir / "episode.json").write_text(json.dumps(manifest, indent=2))
            if not args.no_run:
                result = run_episode(Episode(**manifest), RunConfig())  # mock -> stage=review
                writer.write(result, str(ep_dir))
            total += 1
        print(f"dataset '{dataset}': {len(mp4s)} episodes")
    print(f"seeded {total} episodes into {root}  (run={'no' if args.no_run else 'mock'})")


if __name__ == "__main__":
    main()
