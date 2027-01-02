"""Long-video preprocessing: windowed segmentation with continuation stitching.

The orchestrator calls `segment_long_video` instead of `segmenter.segment(ep)` when the run's
`preprocess` settings say so (see config.PreprocessConfig.decide). Each window is labelled by the
provider's `segment_window`, then the fragments are validated and stitched (see stitch.py).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from annotation.preprocess.config import PreprocessConfig, SegmentationPreprocess
from annotation.preprocess.frames import VideoWindowFrames
from annotation.preprocess.plan import plan_windows
from annotation.preprocess.stitch import ValidationStats, flatten, stitch, validate_fragments
from annotation.providers.base import Episode, Segment, Window, WindowFrames, WindowSegmenter

__all__ = ["PreprocessConfig", "SegmentationPreprocess", "segment_long_video", "supports_windows"]

FramesFactory = Callable[[str, Window], WindowFrames]


def supports_windows(segmenter: object) -> bool:
    return callable(getattr(segmenter, "segment_window", None))


def primary_view(ep: Episode):
    view = next((v for v in ep.views if v.is_primary), ep.views[0] if ep.views else None)
    if view is None:
        raise ValueError("episode has no views to sample frames from")
    return view


def segment_long_video(
    ep: Episode,
    segmenter: WindowSegmenter,
    cfg: SegmentationPreprocess,
    duration_s: float,
    frames_factory: FramesFactory = VideoWindowFrames,
) -> tuple[list[Segment], dict]:
    """Segment a long episode window by window. Returns (segments, report for provenance)."""
    window_s, core_s, guard_s = cfg.geometry()
    windows = plan_windows(duration_s, window_s, core_s, guard_s, cfg.sample_hz)
    uri = primary_view(ep).uri

    def run(window: Window):
        return window, segmenter.segment_window(ep, window, frames_factory(uri, window))

    workers = min(cfg.max_workers, len(windows))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            raw = list(pool.map(run, windows))
    else:
        raw = [run(w) for w in windows]

    stats = ValidationStats()
    per_window = [(w, validate_fragments(frags, w, cfg.edge_tolerance_s, stats)) for w, frags in raw]
    events = stitch(per_window, duration_s, cfg.merge_iou)
    segments, trimmed = flatten(events, duration_s)
    if not segments:
        raise ValueError(f"windowed segmentation found no actions in {len(windows)} windows")

    unresolved = []
    for e in events:
        if e.start_unresolved or e.end_unresolved:
            side = "both" if e.start_unresolved and e.end_unresolved else (
                "start" if e.start_unresolved else "end")
            unresolved.append({"start_s": e.start_s, "end_s": e.end_s, "side": side})

    report = {
        "windows": len(windows),
        "geometry": {"window_s": window_s, "core_s": core_s, "guard_s": guard_s,
                     "sample_hz": cfg.sample_hz},
        "fragments_returned": stats.returned,
        "fragments_kept": stats.kept,
        "flag_corrections": stats.flag_corrections,
        "events": len(events),
        "segments": len(segments),
        "unresolved_boundaries": unresolved,
        "concurrent_trimmed": trimmed,
    }
    return segments, report
