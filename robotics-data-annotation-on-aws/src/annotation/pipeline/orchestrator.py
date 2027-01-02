"""Pipeline orchestrator: segment -> caption -> reward, then hand off to export.

Provider-agnostic: it only touches the registry and the protocols. Stage failures are recorded
and halt progression; a re-run with a different provider config produces a new result/version.

Long videos: before segmentation the run's `preprocess` settings decide whether the episode is
segmented window by window and stitched (annotation.preprocess) or in one call as before.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from annotation.preprocess import PreprocessConfig, segment_long_video, supports_windows
from annotation.providers import base
from annotation.providers.base import Episode, Segment
from annotation.providers.registry import get
from annotation.providers.video import probe_duration

DurationProbe = Callable[[str], "float | None"]


@dataclass
class RunConfig:
    """Which provider backs each task (names resolved via the registry)."""
    segmentation: str = "mock"
    captioning: str = "mock"
    reward_outcome: str = "mock-outcome"
    reward_process: str | None = "mock-process"
    review: str = "auto"  # review backend: auto (default/CI) | local-ui | sagemaker-ground-truth
    # Per-task provider options (e.g. {"model_id": ..., "num_frames": 2, "max_tokens": 2000}).
    # Declared in the run config so a run is reproducible without hidden env state.
    segmentation_opts: dict = field(default_factory=dict)
    captioning_opts: dict = field(default_factory=dict)
    reward_outcome_opts: dict = field(default_factory=dict)
    reward_process_opts: dict = field(default_factory=dict)
    # Long-video preprocessing (when to window, window geometry, stitching settings).
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return cls(
            segmentation=d.get("segmentation", "mock"),
            captioning=d.get("captioning", "mock"),
            reward_outcome=d.get("reward_outcome", "mock-outcome"),
            reward_process=d.get("reward_process", "mock-process"),
            review=d.get("review", "auto"),
            segmentation_opts=d.get("segmentation_opts", {}) or {},
            captioning_opts=d.get("captioning_opts", {}) or {},
            reward_outcome_opts=d.get("reward_outcome_opts", {}) or {},
            reward_process_opts=d.get("reward_process_opts", {}) or {},
            preprocess=PreprocessConfig.from_dict(d.get("preprocess")),
        )


@dataclass
class SegmentAnnotation:
    start_s: float
    end_s: float
    caption: str
    status: str
    reward: dict = field(default_factory=dict)


@dataclass
class AnnotationResult:
    episode_id: str
    segments: list[SegmentAnnotation]
    providers: dict
    # Stage after the model runs is "review": model output is a pre-annotation awaiting a human.
    stage: str = "review"
    error: str | None = None
    approved: bool = False
    reject_reason: str | None = None
    # per-segment {field: "model"|"human"} after review (empty until reviewed)
    edit_provenance: list[dict] = field(default_factory=list)
    # episode camera views [{role, uri, is_primary}] so the review UI can show the video
    views: list[dict] = field(default_factory=list)
    # whether long-video preprocessing ran, why, its settings, and what stitching reported
    preprocess: dict | None = None
    # where the episode came from (dataset format, path, episode index, what the input contains)
    source: dict | None = None


def is_exportable(result: "AnnotationResult") -> bool:
    """Only approved episodes may be exported (Req 11.6)."""
    return result.approved and result.stage == "approved"


def _segment(ep: Episode, segmenter, cfg: RunConfig, probe: DurationProbe, info: dict) -> list[Segment]:
    """Segment the episode, windowed when preprocessing applies. Fills `info` for provenance."""
    pp = cfg.preprocess
    duration = None
    if pp.mode != "never":
        primary = next((v for v in ep.views if v.is_primary), ep.views[0] if ep.views else None)
        duration = probe(primary.uri) if primary is not None else None
    apply, reason = pp.decide(duration)
    info.update(applied=False, reason=reason, duration_s=duration)
    if apply and not supports_windows(segmenter):
        if pp.mode == "always":
            raise ValueError(f"segmenter '{segmenter.name}' does not support windowed segmentation "
                             "(it has no segment_window); use preprocess mode auto or never")
        info["reason"] = f"{reason}; skipped, segmenter '{segmenter.name}' has no segment_window"
        apply = False
    if not apply:
        return segmenter.segment(ep)
    info.update(applied=True, settings=pp.to_dict())
    segments, report = segment_long_video(ep, segmenter, pp.segmentation, duration)
    info.update(report)
    return segments


def run_episode(ep: Episode, cfg: RunConfig, probe: DurationProbe | None = None) -> AnnotationResult:
    """Run the full pipeline for one episode and return an in-memory result.

    The caller (CLI / job) persists status and writes the LeRobot v2 export. `probe` returns a
    video's duration in seconds (default: ffprobe); tests inject a fake.
    """
    providers: dict = {}
    preprocess_info: dict = {}
    stage = "segment"
    try:
        segmenter = get("segmenter", cfg.segmentation, cfg.segmentation_opts)
        providers["segmentation"] = {"name": segmenter.name, "version": segmenter.version}
        segments = _segment(ep, segmenter, cfg, probe or probe_duration, preprocess_info)

        stage = "caption"
        captioner = get("captioner", cfg.captioning, cfg.captioning_opts)
        providers["captioning"] = {"name": captioner.name, "version": captioner.version}
        captions = [captioner.caption(ep, s) for s in segments]

        stage = "reward"
        outcome = get("rewarder", cfg.reward_outcome, cfg.reward_outcome_opts)
        providers["reward_outcome"] = {"name": outcome.name, "version": outcome.version}
        outcome_res = outcome.score(ep, segments)

        process_res: base.RewardResult | None = None
        if cfg.reward_process:
            proc = get("rewarder", cfg.reward_process, cfg.reward_process_opts)
            providers["reward_process"] = {"name": proc.name, "version": proc.version}
            process_res = proc.score(ep, segments)

        seg_annos: list[SegmentAnnotation] = []
        for i, (s, c) in enumerate(zip(segments, captions)):
            reward = {}
            if outcome_res.outcome is not None:
                reward["outcome"] = outcome_res.outcome
            if process_res and process_res.process is not None and i < len(process_res.process):
                reward["process"] = process_res.process[i]
            seg_annos.append(
                SegmentAnnotation(
                    start_s=s.start_s, end_s=s.end_s,
                    caption=c.text, status=c.status, reward=reward,
                )
            )

        return AnnotationResult(
            episode_id=ep.id, segments=seg_annos, providers=providers,
            views=[v.model_dump() for v in ep.views],
            preprocess=preprocess_info or None,
            source=ep.source,
        )
    except Exception as exc:  # record stage + error, halt (Req 3.4, 10.2)
        return AnnotationResult(
            episode_id=ep.id, segments=[], providers=providers,
            stage=f"failed:{stage}", error=str(exc),
            views=[v.model_dump() for v in ep.views],
            preprocess=preprocess_info or None,
            source=ep.source,
        )
