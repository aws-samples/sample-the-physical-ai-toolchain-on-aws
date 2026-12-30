"""pai-style CLI for the annotation pipeline.

Phase 0 runs locally with mock providers + auto review:

    python -m annotation.cli run --dataset examples/pick_place --providers configs/mock.yaml --out out/
    python -m annotation.cli review --episode out/ep_0001          # human review in a loopback UI
    python -m annotation.cli view   --episode out/ep_0001          # read-only inspect

Videos longer than 16 s are segmented window by window and stitched; control this with
`--preprocess auto|always|never`, `--long-video-threshold`, `--window-profile`, or the config's
`preprocess:` block (flags win over the config).

Datasets: `run` reads episode-json (episode.json + videos) or LeRobot v2, detected or set with
`--format`; `formats --dataset` shows what was detected and which output formats are valid.
`export --run out/` writes every approved episode as one dataset, in the input's own format by
default or another valid `--output-format` (lerobot, gr00t-lerobot).

Model output is a *pre-annotation*; a review backend (auto | local-ui) approves/corrects it,
and only approved episodes are export-ready. Cloud paths submit the same container; see guides.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

import annotation.providers  # noqa: F401  (registers model providers)
import annotation.review  # noqa: F401  (registers review backends)
from annotation import formats
from annotation.formats.lerobot_out import DEFAULT_ANNOTATION_KEY
from annotation.lerobot import writer
from annotation.pipeline.orchestrator import RunConfig, is_exportable, run_episode
from annotation.preprocess.config import MODES, PROFILES
from annotation.review.registry import get as get_review


def _open_dataset(args: argparse.Namespace) -> formats.Dataset:
    """Detect / validate the input dataset; print its warnings; exit cleanly on bad data."""
    try:
        ds = formats.open_dataset(args.dataset, fmt=args.format, primary_camera=args.primary_camera)
    except formats.FormatError as exc:
        raise SystemExit(str(exc))
    for w in ds.warnings:
        print(f"[warn] {w}", file=sys.stderr)
    return ds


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
    ds = _open_dataset(args)
    if args.output_format:  # check now, before any model call, that export will be possible
        try:
            formats.check_output(args.output_format, ds.capabilities, what=f"{ds.format} input")
        except formats.FormatError as exc:
            raise SystemExit(str(exc))
    episodes = ds.episodes
    print(f"[dataset] {ds.format} {ds.path}: {len(episodes)} episode(s), "
          f"primary camera {ds.primary_camera or 'as marked in episode.json'}")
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


def _load_results(args: argparse.Namespace) -> list:
    if args.episode:
        if not (Path(args.episode) / "annotation.json").exists():
            raise SystemExit(f"no annotation.json in {args.episode}")
        result = writer.load(args.episode)
        if not is_exportable(result):
            raise SystemExit(
                f"episode '{result.episode_id}' is not approved (stage={result.stage}); review and "
                f"approve it first: python -m annotation.cli review --episode {args.episode}")
        return [result]
    run_dir = Path(args.run)
    dirs = sorted(d for d in run_dir.iterdir() if (d / "annotation.json").exists()) if run_dir.is_dir() else []
    if not dirs:
        raise SystemExit(f"no annotated episodes (*/annotation.json) under {args.run}")
    results = [writer.load(str(d)) for d in dirs]
    skipped = [r for r in results if not is_exportable(r)]
    for r in skipped:
        print(f"[skip] {r.episode_id}: not approved (stage={r.stage})", file=sys.stderr)
    approved = [r for r in results if is_exportable(r)]
    if not approved:
        raise SystemExit(f"none of the {len(results)} episode(s) under {args.run} are approved")
    return approved


def cmd_export(args: argparse.Namespace) -> int:
    results = _load_results(args)
    try:
        report = formats.export(results, args.out, output_format=args.output_format,
                                annotation_key=args.annotation_key, fps=args.fps)
    except formats.FormatError as exc:
        raise SystemExit(str(exc))
    extra = ""
    if report.get("annotation_column"):
        extra = f", labels in column {report['annotation_column']}"
        if report.get("unlabelled_frames"):
            extra += f" ({report['unlabelled_frames']} frame(s) outside every segment)"
    print(f"exported {report['episodes']} episode(s), {report['frames']} frames as "
          f"{report['output_format']}{extra} -> {report['path']}")
    return 0


def cmd_formats(args: argparse.Namespace) -> int:
    ds = _open_dataset(args)
    caps = ds.capabilities
    print(f"input: {ds.format}" + (f" {caps.version}" if caps.version else "") + f" ({ds.path})")
    print(f"episodes: {len(ds.episodes)}" + (f", {caps.fps:g} fps" if caps.fps else ""))
    print(f"cameras: {', '.join(caps.cameras) or 'none'}"
          + (f" (primary: {ds.primary_camera})" if ds.primary_camera else ""))
    print(f"actions: {'yes' if caps.has_actions else 'no'}, state: {'yes' if caps.has_state else 'no'}, "
          f"GR00T modality.json: {'yes' if caps.gr00t_modality else 'no'}")
    default = formats.default_output(caps)
    print("output formats:")
    for name, reason in formats.availability(caps).items():
        mark = "valid" + (", default" if name == default else "") if reason is None else f"not available: {reason}"
        print(f"  {name:<14} {mark}")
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


def _dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", choices=formats.INPUT_FORMATS,
                        help="input format (default: detected from the files)")
    parser.add_argument("--primary-camera", metavar="CAMERA",
                        help="camera the models read (default: the first camera; for episode-json, "
                             "the view marked is_primary)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pai annotate", description="Robotics data annotation pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="annotate a dataset (model stages + review)")
    pr.add_argument("--dataset", required=True, help="dataset directory")
    _dataset_args(pr)
    pr.add_argument("--output-format", choices=formats.OUTPUT_FORMATS,
                    help="optional: check up front that the episodes can be exported in this format")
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

    pe = sub.add_parser("export", help="export approved episodes as one dataset")
    which = pe.add_mutually_exclusive_group(required=True)
    which.add_argument("--episode", help="one approved episode dir (has annotation.json)")
    which.add_argument("--run", help="a run's --out dir: exports every approved episode in it")
    pe.add_argument("--out", required=True, help="output dataset dir (must be new or empty)")
    pe.add_argument("--output-format", choices=formats.OUTPUT_FORMATS,
                    help="default: the input's own format (gr00t-lerobot for GR00T LeRobot input, "
                         "else lerobot)")
    pe.add_argument("--annotation-key", default=DEFAULT_ANNOTATION_KEY,
                    help="LeRobot input: label column is annotation.<key> (default %(default)s)")
    pe.add_argument("--fps", type=float, default=4.0,
                    help="episode-json input: frames per second for the generated rows")
    pe.set_defaults(func=cmd_export)

    pf = sub.add_parser("formats", help="show a dataset's detected format and valid output formats")
    pf.add_argument("--dataset", required=True, help="dataset directory")
    _dataset_args(pf)
    pf.set_defaults(func=cmd_formats)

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
