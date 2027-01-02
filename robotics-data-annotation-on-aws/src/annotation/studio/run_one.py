"""Annotate one episode as a standalone process.

The Studio launches this as a subprocess so the heavy work (ffmpeg + model calls) runs OUT of the
web-server process — the server stays responsive regardless of inference load.

Usage:  python -m annotation.studio.run_one <episode_dir> [<model_profile_id>]
Writes annotation.json (+ meta/) into <episode_dir>.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from annotation.lerobot import writer
from annotation.pipeline.orchestrator import RunConfig, run_episode
from annotation.providers.base import Episode
from annotation.studio.server import MODEL_PROFILES


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: run_one <episode_dir> [model]", file=sys.stderr)
        return 2
    ep_dir = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else ""

    manifest = json.loads((Path(ep_dir) / "episode.json").read_text())
    ep = Episode(**manifest)
    if model and model in MODEL_PROFILES:
        cfg = RunConfig.from_dict(MODEL_PROFILES[model]["cfg"])
    else:
        cfg = RunConfig()  # default (mock)

    result = run_episode(ep, cfg)       # model stages -> pre-annotation (catches its own errors)
    writer.write(result, ep_dir)
    print(f"{ep.id}: {result.stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
