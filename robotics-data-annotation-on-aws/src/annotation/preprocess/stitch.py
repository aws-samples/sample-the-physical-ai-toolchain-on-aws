"""Stitch per-window fragments into episode-level action segments.

1. validate: clip each fragment to its window, enforce the continuation-flag contract
   (lo => starts at the left edge, ro => ends at the right edge), and drop fragments that only
   touch the guard bands.
2. link: walk consecutive windows and join fragments that are the same action, either because one
   continues into the other (ro / lo flags) or because both windows saw it whole (tIoU >= merge_iou).
3. resolve: take each boundary from a fragment that actually observed it, preferring the window
   whose core contains it. A boundary nobody observed keeps the observed extent and is reported as
   unresolved; no transition is invented.
4. flatten: the pipeline needs non-overlapping segments, so actions that still overlap
   (concurrent actions) are trimmed as before, and each trimmed action is reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from annotation.providers.base import Fragment, Segment, Window
from annotation.providers.segment_utils import normalize_segments


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _tiou(a: Fragment, b: Fragment) -> float:
    inter = _overlap(a.start_s, a.end_s, b.start_s, b.end_s)
    union = max(a.end_s, b.end_s) - min(a.start_s, b.start_s)
    return inter / union if union > 0 else 0.0


@dataclass
class ValidationStats:
    returned: int = 0
    kept: int = 0
    flag_corrections: int = 0


def validate_fragments(
    raw: list[Fragment], window: Window, edge_tolerance_s: float, stats: ValidationStats | None = None,
) -> list[Fragment]:
    stats = stats if stats is not None else ValidationStats()
    vs, ve = window.valid_start_s, window.valid_end_s
    at_episode_start = vs <= 0.0
    at_episode_end = ve >= window.duration_s - 1e-6
    kept: list[Fragment] = []
    for f in raw:
        stats.returned += 1
        start, end = max(vs, f.start_s), min(ve, f.end_s)
        lo, ro = f.lo, f.ro
        # Nothing exists before the episode start or after its end, so no continuation there.
        # Elsewhere a continuing action must end at the window edge; snap it if it is close.
        if lo and (at_episode_start or start - vs > edge_tolerance_s):
            lo = False
            stats.flag_corrections += 1
        elif lo:
            start = vs
        if ro and (at_episode_end or ve - end > edge_tolerance_s):
            ro = False
            stats.flag_corrections += 1
        elif ro:
            end = ve
        if end <= start:
            continue
        if _overlap(start, end, window.core_start_s, window.core_end_s) <= 0:
            continue  # guard-only fragment: the neighbouring window owns it
        kept.append(Fragment(start_s=round(start, 3), end_s=round(end, 3), lo=lo, ro=ro))
        stats.kept += 1
    return kept


@dataclass
class Event:
    start_s: float
    end_s: float
    start_unresolved: bool = False
    end_unresolved: bool = False
    windows: list[int] = field(default_factory=list)


def _link(per_window: list[tuple[Window, list[Fragment]]], merge_iou: float) -> list[list[tuple[Window, Fragment]]]:
    chains: list[list[tuple[Window, Fragment]]] = []
    previous: list[int] = []  # chains that have a fragment in the previous window
    for window, frags in sorted(per_window, key=lambda wf: wf[0].index):
        candidates = []
        for ci in previous:
            prev_window, prev = chains[ci][-1]
            if prev_window.index != window.index - 1:
                continue
            for fi, f in enumerate(frags):
                shared = _overlap(prev.start_s, prev.end_s, f.start_s, f.end_s)
                if shared <= 0:
                    continue
                flags = int(prev.ro) + int(f.lo)
                if flags or _tiou(prev, f) >= merge_iou:
                    candidates.append((flags, shared, ci, fi))
        # One-to-one, strongest evidence first: both flags agree, then one flag, then overlap.
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        used_chains: set[int] = set()
        used_frags: set[int] = set()
        current: list[int] = []
        for _, _, ci, fi in candidates:
            if ci in used_chains or fi in used_frags:
                continue
            chains[ci].append((window, frags[fi]))
            used_chains.add(ci)
            used_frags.add(fi)
            current.append(ci)
        for fi, f in enumerate(frags):
            if fi not in used_frags:
                chains.append([(window, f)])
                current.append(len(chains) - 1)
        previous = current
    return chains


def _pick(observed: list[tuple[Window, Fragment]], boundary: str) -> float:
    """Choose a boundary value, preferring the window whose core contains it."""
    for window, f in observed:
        value = getattr(f, boundary)
        if window.core_start_s <= value < window.core_end_s or (
            boundary == "end_s" and value == window.core_end_s
        ):
            return value
    return getattr(observed[0][1] if boundary == "start_s" else observed[-1][1], boundary)


def _resolve(chain: list[tuple[Window, Fragment]], duration_s: float) -> Event:
    starts = [(w, f) for w, f in chain if not f.lo]
    ends = [(w, f) for w, f in chain if not f.ro]
    lo_bound = min(f.start_s for _, f in chain)
    hi_bound = max(f.end_s for _, f in chain)
    start = _pick(starts, "start_s") if starts else lo_bound
    end = _pick(ends, "end_s") if ends else hi_bound
    if end <= start:  # inconsistent observations: fall back to the full observed extent
        start, end = lo_bound, hi_bound
    return Event(
        start_s=round(start, 3), end_s=round(end, 3),
        start_unresolved=not starts and start > 0.0,
        end_unresolved=not ends and end < duration_s - 1e-6,
        windows=sorted({w.index for w, _ in chain}),
    )


def stitch(per_window: list[tuple[Window, list[Fragment]]], duration_s: float, merge_iou: float) -> list[Event]:
    events = [_resolve(chain, duration_s) for chain in _link(per_window, merge_iou)]
    return sorted(events, key=lambda e: (e.start_s, e.end_s))


def flatten(events: list[Event], duration_s: float) -> tuple[list[Segment], list[dict]]:
    """Return non-overlapping segments plus a record of every action that had to be trimmed."""
    segments = normalize_segments([Segment(start_s=e.start_s, end_s=e.end_s) for e in events], duration_s)
    kept = {(s.start_s, s.end_s) for s in segments}
    by_end = {s.end_s: s for s in segments}
    trimmed = []
    for e in events:
        if (e.start_s, e.end_s) in kept:
            continue
        survivor = by_end.get(e.end_s)
        trimmed.append({
            "start_s": e.start_s, "end_s": e.end_s,
            "kept": [survivor.start_s, survivor.end_s] if survivor and survivor.start_s >= e.start_s else None,
        })
    return segments, trimmed
