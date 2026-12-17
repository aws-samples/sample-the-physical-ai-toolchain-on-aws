"""Render a per-run copy of a CDF cookbook with this run's paths and endpoint.

Usage: render_cookbook.py <cookbook.yaml> <output.yaml> <media_dir> <out_dir> <model_cache>
                          <sam3_checkpoint> <endpoint_url> <served_model>

The output is written next to the source cookbook so that relative prompt and question-bank
paths (../prompts/..., ../question_bank.json) still resolve.

Writes one data entry per video in <media_dir>, with the file stem (the LeRobot episode ID) as
the entry ID and <out_dir>/<stem>/ as its scene directory.
"""

import sys
from pathlib import Path

import yaml


def main() -> None:
    src, dst, media, out_dir, cache, sam3, url, model = sys.argv[1:9]
    with open(src, encoding="utf-8") as f:
        cb = yaml.safe_load(f)

    cb.setdefault("runtime", {})["model_cache_path"] = cache
    container = cb.setdefault("container", {})
    env = [e for e in container.get("env", []) if not str(e).startswith("SAM3_MODEL_PATH=")]
    container["env"] = env + [f"SAM3_MODEL_PATH={sam3}"]
    videos = sorted(Path(media).glob("*.mp4"))
    if not videos:
        sys.exit(f"No .mp4 files in {media}")
    cb["data"] = [
        {"id": v.stem, "inputs": {"media_path": str(v)}, "output": {"out_dir": f"{out_dir}/{v.stem}"}}
        for v in videos
    ]
    cb["endpoints"] = {"vlm": {"url": url, "model": model}, "llm": {"url": url, "model": model}}

    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(cb, f, sort_keys=False)
    print(f"Rendered {dst}")


if __name__ == "__main__":
    main()
