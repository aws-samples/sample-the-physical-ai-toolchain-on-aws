"""Segment hygiene — make any segmenter's raw output safe for the rest of the pipeline.

A model (or endpoint) can return segments that are out of order, overlapping, zero-length, or run
past the clip. Downstream (captioning per segment, reward, LeRobot export) assumes clean,
ordered, non-overlapping spans within the clip, so every segmenter normalizes through this.
"""
from __future__ import annotations

from annotation.providers.base import Segment


def normalize_segments(segments: list[Segment], duration: float = 0.0) -> list[Segment]:
    """Return segments clamped to [0, duration], sorted, and with overlaps trimmed.

    - drops zero/negative-length and fully-out-of-range spans
    - clamps to the clip when a duration is known (>0)
    - sorts by start time and trims each start to the previous end so spans never overlap
    """
    cleaned: list[Segment] = []
    for s in segments:
        start = max(0.0, float(s.start_s))
        end = float(s.end_s)
        if duration and duration > 0:
            start = min(start, duration)
            end = min(end, duration)
        if end > start:
            cleaned.append(Segment(start_s=round(start, 3), end_s=round(end, 3)))

    cleaned.sort(key=lambda s: (s.start_s, s.end_s))

    out: list[Segment] = []
    prev_end = 0.0
    for s in cleaned:
        start = max(s.start_s, prev_end)   # trim overlap with the previous segment
        if s.end_s > start:
            out.append(Segment(start_s=round(start, 3), end_s=round(s.end_s, 3)))
            prev_end = s.end_s
    return out
