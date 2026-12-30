"""pai-style CLI for the annotation pipeline.

Phase 0 runs locally with mock providers + auto review:

    python -m annotation.cli run --dataset examples/pick_place --providers configs/mock.yaml --out out/
    python -m annotation.cli review --episode out/ep_0001          # human review in a loopback UI
    python -m annotation.cli view   --episode out/ep_0001          # read-only inspect

Videos longer than 16 s are segmented window by window and stitched; control this with
`--preprocess auto|always|never`, `--long-video-threshold`, `--window-profile`, or the config's
`preprocess:` block (flags win over the config).

Model output is a *pre-annotation*; a review backend (auto | local-ui) approves/corrects it,
and only approved episodes are export-ready. Cloud paths submit the same container; see guides.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

import annotation.providers  # noqa: F401  (registers model providers)
import annotation.review  # noqa: F401  (registers review backends)
from annotation.lerobot import writer
from annotation.pipeline.orchestrator import RunConfig, is_exportable, run_episode
from annotation.preprocess.config import MODES, PROFILES
from annotation.providers.base import Episode
from annotation.review.registry import get as get_review


def _load_episodes(dataset_dir: str) -> list[Episode]:
    root = Path(dataset_dir)
    manifests = sorted(root.glob("**/episode.json"))
    if not manifests:
        raise SystemExit(f"no episode.json found under {dataset_dir}")
    return [Episode(**json.loads(m.read_text())) for m in manifests]


def _load_config(path: str | None) -> RunConfig:
    if not path:
        return RunConfig()
    try:
        return RunConfig.from_dict(yaml.safe_load(Path(path).read_text()) or {})
    except ValueError as exc:  # e.g. a bad preprocess block; report it without a traceback
        raise SystemExit(f"invalid run config {path}: {exc}")


def _process_one(ep, cfg, out_root: Path):
    """Annotate one episode end-to-end (model stages -> review -> write). Independent per episode."""
    result = run_episode(ep, cfg)                  # model stages -> pre-annotation (stage=review)
    if not result.error:
        result = get_review(cfg.review).review(result)  # human-in-the-loop (auto by default)
    out_dir = out_root / ep.id
    writer.write(result, str(out_dir))
    return ep.id, result, out_dir


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _load_config(args.providers)
    if args.review:
        cfg.review = args.review
    if args.long_video_threshold is not None and args.long_video_threshold < 0:
        raise SystemExit("--long-video-threshold must be >= 0")
    cfg.preprocess = cfg.preprocess.with_overrides(
        mode=args.preprocess, threshold_s=args.long_video_threshold, profile=args.window_profile,
    )
    episodes = _load_episodes(args.dataset)
    out_root = Path(args.out)
    workers = max(1, args.workers)
    if workers > 1 and cfg.review == "local-ui":
        print("[warn] --workers>1 with local-ui review opens one UI per episode; "
              "use the default 'auto' review for parallel batches.")

    failures = 0

    def report(ep_id, result, out_dir):
        nonlocal failures
        if result.error:
            failures += 1
        mark = "exportable" if is_exportable(result) else result.stage
        print(f"[{ep_id}] {mark} -> {out_dir}")

    if workers == 1:  # serial (deterministic; default)
        for ep in episodes:
            report(*_process_one(ep, cfg, out_root))
    else:             # parallel across episodes (I/O-bound: model calls, ffmpeg)
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_process_one, ep, cfg, out_root) for ep in episodes]
            for fut in as_completed(futures):
                report(*fut.result())

    total = len(episodes)
    print(f"done: {total - failures}/{total} processed, {failures} failed  (workers={workers})")
    return 1 if failures else 0


def cmd_review(args: argparse.Namespace) -> int:
    result = writer.load(args.episode)
    backend = get_review(args.backend)
    reviewed = backend.review(result)
    writer.write(reviewed, args.episode)
    print(f"[{reviewed.episode_id}] {reviewed.stage} "
          f"({'approved' if reviewed.approved else 'not approved'})")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from annotation.lerobot.export import export_lerobot

    result = writer.load(args.episode)
    if not is_exportable(result):
        raise SystemExit(
            f"episode '{result.episode_id}' is not approved (stage={result.stage}); "
            "run `pai annotate review` and approve it first"
        )
    path = export_lerobot(result, args.out, fps=args.fps)
    print(f"[{result.episode_id}] exported LeRobot v2 -> {path}")
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    from annotation.studio.server import launch

    launch(args.root, providers=args.providers)
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    anno = Path(args.episode) / "annotation.json"
    if not anno.exists():
        raise SystemExit(f"no annotation.json in {args.episode}")
    print(anno.read_text())
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pai annotate", description="Robotics data annotation pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="annotate a dataset (model stages + review)")
    pr.add_argument("--dataset", required=True, help="dataset dir (or s3:// in cloud mode)")
    pr.add_argument("--providers", help="provider config YAML (default: all mock, auto review)")
    pr.add_argument("--review", help="override review backend: auto | local-ui")
    pr.add_argument("--workers", type=int, default=1, help="process N episodes in parallel (default 1)")
    pr.add_argument("--out", default="out", help="output dir for LeRobot v2 annotations")
    pr.add_argument("--preprocess", choices=MODES,
                    help="long-video preprocessing: auto (by length, default) | always | never")
    pr.add_argument("--long-video-threshold", type=float, metavar="SECONDS",
                    help="auto mode: preprocess videos longer than this (default 16)")
    pr.add_argument("--window-profile", choices=sorted(PROFILES),
                    help="window size: standard (16 s) | long (32 s)")
    pr.set_defaults(func=cmd_run)

    pv = sub.add_parser("review", help="human review/correct an already-run episode")
    pv.add_argument("--episode", required=True, help="path to an episode dir (has annotation.json)")
    pv.add_argument("--backend", default="local-ui", help="review backend: local-ui | auto")
    pv.set_defaults(func=cmd_review)

    pe = sub.add_parser("export", help="export an approved episode as a LeRobot v2 dataset")
    pe.add_argument("--episode", required=True, help="path to an approved episode dir")
    pe.add_argument("--out", required=True, help="output dataset dir")
    pe.add_argument("--fps", type=float, default=4.0, help="frames per second for the parquet rows")
    pe.set_defaults(func=cmd_export)

    pw = sub.add_parser("view", help="print an annotated episode (read-only)")
    pw.add_argument("--episode", required=True, help="path to an annotated episode dir")
    pw.set_defaults(func=cmd_view)

    ps = sub.add_parser("studio", help="launch the web studio (upload + gallery + review, loopback)")
    ps.add_argument("--root", default="studio_data", help="data root for datasets/episodes")
    ps.add_argument("--providers", help="provider config YAML used by studio runs (default: mock)")
    ps.set_defaults(func=cmd_studio)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
