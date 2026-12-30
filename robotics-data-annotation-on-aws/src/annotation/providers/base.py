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
    # Where the episode came from, set by the dataset reader (annotation.formats):
    # {"format", "dataset", "episode_index", "capabilities"}. Writers use it to copy the source
    # episode's actions, state and videos into the labelled output.
    source: dict | None = None


class Segment(BaseModel):
    start_s: float
    end_s: float


class Window(BaseModel):
    """One overlapping analysis window over an episode. All times are episode seconds.

    The segmenter sees [valid_start_s, valid_end_s) but only reports actions that overlap the
    central core [core_start_s, core_end_s); the guard bands on either side are context.
    """
    index: int
    valid_start_s: float
    valid_end_s: float
    core_start_s: float
    core_end_s: float
    sample_hz: float
    duration_s: float                  # full episode length, for prompts and edge checks


class Fragment(BaseModel):
    """A segmenter's prediction inside one window, in episode seconds.

    lo / ro: the action continues past the window's left / right visible edge, so that
    endpoint is where the window ends, not where the action ends.
    """
    start_s: float
    end_s: float
    lo: bool = False
    ro: bool = False


class ContactSheet(BaseModel):
    """A grid of sampled frames packed into one JPEG, read left to right, top to bottom."""
    image: bytes
    times_s: list[float]               # time of each tile, in reading order
    cols: int
    rows: int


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
class WindowFrames(Protocol):
    """Frames for one window, prepared by the preprocessing layer and extracted on first use."""
    def frames(self) -> list[tuple[float, bytes]]: ...
    def contact_sheets(self) -> list[ContactSheet]: ...


@runtime_checkable
class WindowSegmenter(Protocol):
    """A segmenter that can label one window of a long video (used by preprocessing).

    Returns fragments in episode seconds with continuation flags; it may return an empty list.
    The preprocessing layer validates, filters to the core, and stitches them across windows.
    """
    name: str
    version: str
    def segment_window(self, ep: Episode, window: Window, frames: WindowFrames) -> list[Fragment]: ...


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
