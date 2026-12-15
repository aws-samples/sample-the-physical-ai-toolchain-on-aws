"""Deterministic mock providers so the full pipeline runs offline (no GPU, no AWS).

Real providers (SageMaker/Qwen, Bedrock/GPT-6, Batch/Robometer, Batch/Robo-Dopamine) implement
the same protocols and register under their own names later.
"""
from __future__ import annotations

import hashlib

from annotation.providers.base import Caption, Episode, RewardResult, Segment
from annotation.providers.registry import register


def _seed(ep: Episode) -> int:
    return int(hashlib.sha256(ep.id.encode()).hexdigest(), 16) % 10_000


class MockSegmenter:
    name = "mock"
    version = "0.0.1"

    def __init__(self, n: int = 4):
        self.n = n

    def segment(self, ep: Episode) -> list[Segment]:
        """Split the primary view's real duration into n even segments.

        Uses the actual clip length (via ffprobe) so segments line up with the footage; falls
        back to a nominal 60s when the duration can't be determined (no local file / no ffprobe).
        """
        from annotation.providers.video import probe_duration

        total = 60.0
        primary = next((v for v in ep.views if v.is_primary), ep.views[0] if ep.views else None)
        if primary is not None:
            dur = probe_duration(primary.uri)
            if dur and dur > 0:
                total = dur
        step = total / self.n
        return [Segment(start_s=round(i * step, 2), end_s=round((i + 1) * step, 2)) for i in range(self.n)]


class MockCaptioner:
    name = "mock"
    version = "0.0.1"

    def caption(self, ep: Episode, seg: Segment) -> Caption:
        verb = ["reach for", "grasp", "move", "place"][int(seg.start_s // 15) % 4]
        obj = ep.instruction or "the object"
        return Caption(text=f"{verb} {obj}", status="complete")


class MockOutcomeRewarder:
    name = "mock-outcome"
    version = "0.0.1"
    kind = "outcome"

    def score(self, ep: Episode, segments: list[Segment]) -> RewardResult:
        val = ((_seed(ep) % 100) / 100.0)
        return RewardResult(outcome=round(val, 3))


class MockProcessRewarder:
    name = "mock-process"
    version = "0.0.1"
    kind = "process"

    def score(self, ep: Episode, segments: list[Segment]) -> RewardResult:
        base = (_seed(ep) % 50) / 100.0
        series = [round(min(1.0, base + 0.1 * i), 3) for i in range(len(segments) or 1)]
        return RewardResult(process=series)


def register_mocks() -> None:
    register("segmenter", "mock", MockSegmenter)
    register("captioner", "mock", MockCaptioner)
    register("rewarder", "mock-outcome", MockOutcomeRewarder)
    register("rewarder", "mock-process", MockProcessRewarder)
