"""Domain types and provider protocols — the pluggable core.

Pipeline code depends only on these protocols, never on a specific model. A provider
implementation may wrap a SageMaker endpoint, a Bedrock InvokeModel call, an AWS Batch job,
or an in-process mock.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class View(BaseModel):
    """One synchronized camera stream of an episode."""
    role: str                      # "main" | "left_wrist" | "right_wrist" | ...
    uri: str                       # s3://... or local path
    is_primary: bool = False


class Episode(BaseModel):
    """A set of time-synchronized views plus metadata."""
    id: str
    views: list[View]
    instruction: str | None = None
    robot_profile: str | None = None   # "human" | "yam" | "dex" | ...
    fps: float = 4.0


class Segment(BaseModel):
    start_s: float
    end_s: float


class Caption(BaseModel):
    text: str
    status: str = "complete"           # "complete" | "partial"


class RewardResult(BaseModel):
    outcome: float | None = None       # episode success/score
    process: list[float] | None = None  # per-step/dense signal
    extra: dict = Field(default_factory=dict)


@runtime_checkable
class Segmenter(Protocol):
    name: str
    version: str
    def segment(self, ep: Episode) -> list[Segment]: ...


@runtime_checkable
class Captioner(Protocol):
    name: str
    version: str
    def caption(self, ep: Episode, seg: Segment) -> Caption: ...


@runtime_checkable
class Rewarder(Protocol):
    name: str
    version: str
    kind: str                           # "outcome" | "process"
    def score(self, ep: Episode, segments: list[Segment]) -> RewardResult: ...
