"""Pipeline orchestrator: segment -> caption -> reward, then hand off to export.

Provider-agnostic: it only touches the registry and the protocols. Stage failures are recorded
and halt progression; a re-run with a different provider config produces a new result/version.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from annotation.providers import base
from annotation.providers.base import Episode
from annotation.providers.registry import get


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


def is_exportable(result: "AnnotationResult") -> bool:
    """Only approved episodes may be exported (Req 11.6)."""
    return result.approved and result.stage == "approved"


def run_episode(ep: Episode, cfg: RunConfig) -> AnnotationResult:
    """Run the full pipeline for one episode and return an in-memory result.

    The caller (CLI / job) persists status and writes the LeRobot v2 export.
    """
    providers: dict = {}
    stage = "segment"
    try:
        segmenter = get("segmenter", cfg.segmentation, cfg.segmentation_opts)
        providers["segmentation"] = {"name": segmenter.name, "version": segmenter.version}
        segments = segmenter.segment(ep)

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
        )
    except Exception as exc:  # record stage + error, halt (Req 3.4, 10.2)
        return AnnotationResult(
            episode_id=ep.id, segments=[], providers=providers,
            stage=f"failed:{stage}", error=str(exc),
            views=[v.model_dump() for v in ep.views],
        )
