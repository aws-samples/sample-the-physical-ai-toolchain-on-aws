"""Provider conformance suite.

Every real provider (SageMaker/Qwen, Bedrock/GPT-6, Batch/Robometer, Batch/Robo-Dopamine)
MUST pass these checks so swapping models can never silently break the pipeline. The checks
assert only the provider *contract* (shapes and invariants), not model quality.
"""
from __future__ import annotations

from annotation.providers.base import (
    Caption,
    Captioner,
    Episode,
    Rewarder,
    RewardResult,
    Segment,
    Segmenter,
)


def _sample_episode() -> Episode:
    return Episode(
        id="conformance_ep",
        instruction="pick up the cube",
        robot_profile="yam",
        fps=4.0,
        views=[{"role": "main", "uri": "x.mp4", "is_primary": True}],
    )


def check_segmenter(seg: Segmenter) -> None:
    assert isinstance(seg.name, str) and seg.name
    assert isinstance(seg.version, str) and seg.version
    ep = _sample_episode()
    out = seg.segment(ep)
    assert isinstance(out, list) and out, "segmenter must return a non-empty list"
    for s in out:
        assert isinstance(s, Segment)
        assert s.end_s > s.start_s >= 0, f"invalid interval {s}"


def check_captioner(cap: Captioner) -> None:
    assert isinstance(cap.name, str) and cap.name
    assert isinstance(cap.version, str) and cap.version
    ep = _sample_episode()
    out = cap.caption(ep, Segment(start_s=0.0, end_s=1.0))
    assert isinstance(out, Caption)
    assert out.text, "caption text must be non-empty"
    assert out.status in {"complete", "partial"}


def check_rewarder(rew: Rewarder) -> None:
    assert isinstance(rew.name, str) and rew.name
    assert isinstance(rew.version, str) and rew.version
    assert rew.kind in {"outcome", "process"}, f"bad kind {rew.kind!r}"
    ep = _sample_episode()
    segs = [Segment(start_s=0.0, end_s=1.0), Segment(start_s=1.0, end_s=2.0)]
    out = rew.score(ep, segs)
    assert isinstance(out, RewardResult)
    if rew.kind == "outcome":
        assert out.outcome is not None, "outcome rewarder must set .outcome"
    else:
        assert out.process is not None, "process rewarder must set .process"
        assert all(isinstance(v, (int, float)) for v in out.process)
