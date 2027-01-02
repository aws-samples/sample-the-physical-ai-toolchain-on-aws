"""Shared types for dataset formats: what an input contains, and the error for invalid data."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


class FormatError(ValueError):
    """The dataset doesn't match its format, or an output format doesn't fit the input."""


@dataclass(frozen=True)
class Capabilities:
    """What an input dataset contains. Decides which output formats are available."""
    format: str                        # input format name, e.g. "lerobot"
    has_video: bool                    # every episode's camera videos exist locally
    has_actions: bool
    has_state: bool
    fps: float | None                  # dataset frame rate, when the format has one
    cameras: tuple[str, ...]
    gr00t_modality: bool = False       # meta/modality.json present (GR00T flavour of LeRobot)
    version: str | None = None         # e.g. LeRobot codebase_version

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cameras"] = list(self.cameras)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Capabilities":
        return cls(**{**d, "cameras": tuple(d.get("cameras") or ())})


@dataclass
class Dataset:
    """An opened, validated input dataset."""
    format: str
    path: str
    episodes: list                     # list[annotation.providers.base.Episode]
    capabilities: Capabilities
    primary_camera: str | None = None
    warnings: list[str] = field(default_factory=list)


def problems_message(what: str, problems: list[str], limit: int = 10) -> str:
    shown = "\n  - ".join(problems[:limit])
    more = f"\n  ... and {len(problems) - limit} more" if len(problems) > limit else ""
    return f"{what}:\n  - {shown}{more}"
