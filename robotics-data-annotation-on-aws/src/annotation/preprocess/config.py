"""Preprocessing settings and the rule for when preprocessing runs.

Set in the run config under `preprocess:`; the CLI and Studio can override mode, threshold, and
window profile per run. Precedence: CLI / Studio value, then the config file, then these defaults.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

MODES = ("auto", "always", "never")

# Window geometry from the Flora segmenter's trained profiles: window = core + 2 * guard.
PROFILES: dict[str, dict[str, float]] = {
    "standard": {"window_s": 16.0, "core_s": 12.0, "guard_s": 2.0},
    "long": {"window_s": 32.0, "core_s": 24.0, "guard_s": 4.0},
}


def _reject_unknown(d: dict, allowed: set[str], where: str) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"unknown {where} key(s): {sorted(unknown)}; expected {sorted(allowed)}")


@dataclass(frozen=True)
class SegmentationPreprocess:
    """How a long video is cut into windows for segmentation, and how results are stitched."""
    profile: str = "standard"           # standard | long | custom
    window_s: float | None = None       # custom profile only
    core_s: float | None = None         # custom profile only
    guard_s: float | None = None        # custom profile only
    sample_hz: float = 4.0              # frames per second sampled inside each window
    merge_iou: float = 0.5              # tIoU at which two complete fragments are the same action
    edge_tolerance_s: float = 0.5       # how close to a window edge a continuing action must end
    max_workers: int = 4                # windows segmented in parallel

    def __post_init__(self) -> None:
        custom = (self.window_s, self.core_s, self.guard_s)
        if self.profile == "custom":
            if any(v is None for v in custom):
                raise ValueError("profile 'custom' needs window_s, core_s and guard_s")
            if min(custom) < 0 or self.core_s <= 0:
                raise ValueError("custom window sizes must be positive")
            if abs(self.window_s - (self.core_s + 2 * self.guard_s)) > 1e-9:
                raise ValueError("custom profile needs window_s == core_s + 2 * guard_s")
        elif self.profile in PROFILES:
            if any(v is not None for v in custom):
                raise ValueError("window_s / core_s / guard_s are only used with profile: custom")
        else:
            raise ValueError(f"unknown window profile {self.profile!r}; expected "
                             f"{sorted(PROFILES) + ['custom']}")
        if self.sample_hz <= 0:
            raise ValueError("sample_hz must be > 0")
        if not 0 < self.merge_iou <= 1:
            raise ValueError("merge_iou must be in (0, 1]")
        if self.edge_tolerance_s < 0:
            raise ValueError("edge_tolerance_s must be >= 0")
        if self.max_workers < 1:
            raise ValueError("max_workers must be >= 1")

    def geometry(self) -> tuple[float, float, float]:
        """Return (window_s, core_s, guard_s)."""
        if self.profile == "custom":
            return float(self.window_s), float(self.core_s), float(self.guard_s)
        p = PROFILES[self.profile]
        return p["window_s"], p["core_s"], p["guard_s"]

    @classmethod
    def from_dict(cls, d: dict) -> "SegmentationPreprocess":
        _reject_unknown(d, set(cls.__dataclass_fields__), "preprocess.segmentation")
        return cls(**d)


@dataclass(frozen=True)
class PreprocessConfig:
    mode: str = "auto"                  # auto | always | never
    threshold_s: float = 16.0           # auto: preprocess only videos longer than this
    segmentation: SegmentationPreprocess = field(default_factory=SegmentationPreprocess)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"preprocess mode must be one of {MODES}, got {self.mode!r}")
        if self.threshold_s < 0:
            raise ValueError("threshold_s must be >= 0")

    @classmethod
    def from_dict(cls, d: dict | None) -> "PreprocessConfig":
        d = dict(d or {})
        _reject_unknown(d, {"mode", "threshold_s", "segmentation"}, "preprocess")
        seg = SegmentationPreprocess.from_dict(d.pop("segmentation", None) or {})
        return cls(segmentation=seg, **d)

    def with_overrides(
        self,
        mode: str | None = None,
        threshold_s: float | None = None,
        profile: str | None = None,
    ) -> "PreprocessConfig":
        """Apply per-run values (CLI flags, Studio option); None leaves a setting as configured."""
        seg = self.segmentation
        if profile is not None:
            seg = replace(seg, profile=profile, window_s=None, core_s=None, guard_s=None)
        return replace(
            self,
            mode=self.mode if mode is None else mode,
            threshold_s=self.threshold_s if threshold_s is None else threshold_s,
            segmentation=seg,
        )

    def decide(self, duration_s: float | None) -> tuple[bool, str]:
        """Return (run preprocessing?, reason recorded in provenance)."""
        known = duration_s is not None and duration_s > 0
        if self.mode == "never":
            return False, "mode=never"
        if self.mode == "always":
            if not known:
                raise ValueError("preprocess mode 'always' needs the video duration, "
                                 "but it could not be read (is ffprobe on PATH and the file local?)")
            return True, "mode=always"
        if not known:
            return False, "auto: video duration unknown"
        if duration_s > self.threshold_s:
            return True, f"auto: {duration_s:.1f}s > threshold {self.threshold_s:g}s"
        return False, f"auto: {duration_s:.1f}s <= threshold {self.threshold_s:g}s"

    def to_dict(self) -> dict:
        return asdict(self)
