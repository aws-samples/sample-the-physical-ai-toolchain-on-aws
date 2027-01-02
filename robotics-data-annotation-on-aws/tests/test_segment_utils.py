"""Segment hygiene tests — ordering, clamping, overlap trimming, dropping invalid spans."""
from annotation.providers.base import Segment
from annotation.providers.segment_utils import normalize_segments


def _spans(segs):
    return [(s.start_s, s.end_s) for s in segs]


def test_sorts_by_start():
    out = normalize_segments([Segment(start_s=2, end_s=3), Segment(start_s=0, end_s=1)], 5)
    assert _spans(out) == [(0.0, 1.0), (2.0, 3.0)]


def test_trims_overlap():
    out = normalize_segments([Segment(start_s=0, end_s=2), Segment(start_s=1, end_s=3)], 5)
    assert _spans(out) == [(0.0, 2.0), (2.0, 3.0)]


def test_clamps_to_duration():
    out = normalize_segments([Segment(start_s=0, end_s=10)], 4)
    assert _spans(out) == [(0.0, 4.0)]


def test_drops_zero_and_negative_length():
    out = normalize_segments([Segment(start_s=1, end_s=1), Segment(start_s=3, end_s=2)], 5)
    assert out == []


def test_no_duration_keeps_values():
    out = normalize_segments([Segment(start_s=0, end_s=15), Segment(start_s=15, end_s=30)], 0)
    assert _spans(out) == [(0.0, 15.0), (15.0, 30.0)]
