"""Which objects rest on a target? Pure geometry on axis-aligned bounds, so it can be tested anywhere.

settle_check.py drops its target a few centimetres and checks that it lands back on its pose. That is
wrong for a target that supports another object (Fruits' black mat under the teal plate): lifting it
pushes it into the object above, which shoves it sideways. For such a target the check runs without
the drop, and the report lists what rests on it.

A bounds tuple is (min_x, min_y, min_z, max_x, max_y, max_z) in metres, Z up.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

Bounds = Sequence[float]


def xy_overlap(a: Bounds, b: Bounds) -> float:
    """Area (m^2) where the two footprints overlap in XY."""
    dx = min(a[3], b[3]) - max(a[0], b[0])
    dy = min(a[4], b[4]) - max(a[1], b[1])
    return dx * dy if dx > 0 and dy > 0 else 0.0


def supported_by(target: Bounds, others: Dict[str, Bounds], z_tolerance: float = 0.01,
                 min_overlap_fraction: float = 0.05) -> List[str]:
    """Names of objects resting on `target`.

    An object rests on the target when its bottom is within `z_tolerance` of the target's top (or
    inside the target's upper half, for colliders that interpenetrate a little), it sits above the
    target's middle, and its footprint overlaps the target's by at least `min_overlap_fraction` of
    the smaller footprint.
    """
    t_mid = (target[2] + target[5]) / 2.0
    t_area = max((target[3] - target[0]) * (target[4] - target[1]), 1e-12)
    hits = []
    for name, b in others.items():
        bottom = b[2]
        if not (t_mid < bottom <= target[5] + z_tolerance):
            continue
        b_area = max((b[3] - b[0]) * (b[4] - b[1]), 1e-12)
        if xy_overlap(target, b) >= min_overlap_fraction * min(t_area, b_area):
            hits.append(name)
    return sorted(hits)
