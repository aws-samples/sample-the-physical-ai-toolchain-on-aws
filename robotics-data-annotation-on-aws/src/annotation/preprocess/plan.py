"""Window planning: cut an episode into overlapping windows. Pure arithmetic, no video access.

Window k starts at k * core_s - guard_s. Its core is [k * core_s, (k + 1) * core_s), so the cores
cover the episode exactly once, and neighbouring windows share 2 * guard_s seconds. Windows are
clipped to the episode: the first has no left guard and the last ends at the episode end.
"""
from __future__ import annotations

import math

from annotation.providers.base import Window


def plan_windows(
    duration_s: float,
    window_s: float,
    core_s: float,
    guard_s: float,
    sample_hz: float,
) -> list[Window]:
    if duration_s <= 0:
        raise ValueError("duration must be > 0 to plan windows")
    if core_s <= 0 or guard_s < 0:
        raise ValueError("core_s must be > 0 and guard_s >= 0")
    if abs(window_s - (core_s + 2 * guard_s)) > 1e-9:
        raise ValueError("window_s must equal core_s + 2 * guard_s")
    count = max(1, math.ceil(duration_s / core_s - 1e-9))
    windows = []
    for k in range(count):
        origin = k * core_s - guard_s
        windows.append(Window(
            index=k,
            valid_start_s=round(max(0.0, origin), 6),
            valid_end_s=round(min(duration_s, origin + window_s), 6),
            core_start_s=round(k * core_s, 6),
            core_end_s=round(min(duration_s, (k + 1) * core_s), 6),
            sample_hz=sample_hz,
            duration_s=duration_s,
        ))
    return windows
