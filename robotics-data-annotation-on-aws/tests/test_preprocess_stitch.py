"""Stitching: flag validation, continuation and duplicate merges, unresolved ends, concurrency."""
import pytest

from annotation.preprocess import SegmentationPreprocess, segment_long_video
from annotation.preprocess.plan import plan_windows
from annotation.preprocess.stitch import ValidationStats, flatten, stitch, validate_fragments
from annotation.providers.base import Episode, Fragment
from annotation.providers.mock import MockSegmenter

DURATION = 42.0
# valid / core: w0 [0,14)/[0,12)  w1 [10,26)/[12,24)  w2 [22,38)/[24,36)  w3 [34,42)/[36,42)
W = plan_windows(DURATION, 16, 12, 2, 4)


def F(s, e, lo=False, ro=False):
    return Fragment(start_s=s, end_s=e, lo=lo, ro=ro)


def run(per_window, merge_iou=0.5):
    validated = [(W[i], validate_fragments(frags, W[i], 0.5)) for i, frags in per_window]
    return stitch(validated, DURATION, merge_iou)


def spans(events):
    return [(e.start_s, e.end_s) for e in events]


# ---- validation ----------------------------------------------------------------------------

def test_clips_to_window_and_keeps_flags():
    out = validate_fragments([F(8, 20, ro=True)], W[0], 0.5)
    assert out == [F(8, 14, ro=True)]


def test_guard_only_fragment_dropped():
    assert validate_fragments([F(10.5, 11.5)], W[1], 0.5) == []   # inside w1's left guard


def test_flag_contract_enforced():
    stats = ValidationStats()
    out = validate_fragments([
        F(0, 3, lo=True),          # lo at the episode start is impossible -> cleared
        F(2, 9, ro=True),          # ro but ends 5 s before the edge -> cleared
        F(9.5, 13.7, ro=True),     # ro within tolerance -> snapped to the edge
    ], W[0], 0.5, stats)
    assert out == [F(0, 3), F(2, 9), F(9.5, 14, ro=True)]
    assert (stats.returned, stats.kept, stats.flag_corrections) == (3, 3, 2)


def test_ro_cleared_at_episode_end():
    assert validate_fragments([F(37, 42, ro=True)], W[3], 0.5) == [F(37, 42)]


# ---- linking and resolution ----------------------------------------------------------------

def test_long_action_chains_across_windows():
    events = run([(0, [F(5, 14, ro=True)]), (1, [F(10, 26, lo=True, ro=True)]), (2, [F(22, 30, lo=True)])])
    assert spans(events) == [(5.0, 30.0)]
    assert events[0].windows == [0, 1, 2]
    assert not events[0].start_unresolved and not events[0].end_unresolved


def test_duplicate_takes_each_boundary_from_the_owning_core():
    # Seen whole by both windows; w0's core holds the start, w1's core holds the end.
    events = run([(0, [F(11.0, 13.4)]), (1, [F(11.2, 13.5)])])
    assert spans(events) == [(11.0, 13.5)]


def test_continuation_where_next_window_sees_the_start():
    # Both windows saw the start; 13.x s is in w1's core, so w1's value wins over w0's guard view.
    events = run([(0, [F(13.0, 14, ro=True)]), (1, [F(13.1, 19)])])
    assert spans(events) == [(13.1, 19.0)]


def test_low_overlap_without_flags_stays_separate():
    events = run([(0, [F(9, 12.5)]), (1, [F(12.2, 20)])])
    assert spans(events) == [(9.0, 12.5), (12.2, 20.0)]


def test_unmatched_continuation_is_unresolved():
    events = run([(0, [F(8, 14, ro=True)]), (1, [])])
    assert spans(events) == [(8.0, 14.0)]
    assert events[0].end_unresolved and not events[0].start_unresolved


def test_orphan_left_continuation_is_unresolved():
    events = run([(0, []), (1, [F(10, 18, lo=True)])])
    assert events[0].start_unresolved


def test_concurrent_continuations_pair_one_to_one():
    events = run([
        (0, [F(3, 14, ro=True), F(12.5, 14, ro=True)]),
        (1, [F(10, 20, lo=True), F(12.5, 16)]),
    ])
    assert spans(events) == [(3.0, 20.0), (12.5, 16.0)]


# ---- flattening ----------------------------------------------------------------------------

def test_flatten_trims_and_records_concurrent_actions():
    events = run([(0, [F(2, 8), F(6, 11), F(3, 5)])])
    segments, trimmed = flatten(events, DURATION)
    assert [(s.start_s, s.end_s) for s in segments] == [(2.0, 8.0), (8.0, 11.0)]
    assert trimmed == [
        {"start_s": 3.0, "end_s": 5.0, "kept": None},
        {"start_s": 6.0, "end_s": 11.0, "kept": [8.0, 11.0]},
    ]


# ---- end to end with the mock segmenter ----------------------------------------------------

def _ep():
    return Episode(id="long", instruction="pick up the cube",
                   views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])


class _NoFrames:
    """Frames object whose extraction must never run (the mock ignores frames)."""
    def __init__(self, uri, window):
        pass

    def frames(self):
        raise AssertionError("the mock must not read frames")

    def contact_sheets(self):
        raise AssertionError("the mock must not read frames")


_no_frames = _NoFrames


@pytest.mark.parametrize("duration", [17.0, 42.7, 60.0, 100.0, 601.3])
@pytest.mark.parametrize("profile", ["standard", "long"])
def test_mock_windows_reproduce_whole_video_segments(duration, profile):
    seg = MockSegmenter()
    segments, report = segment_long_video(
        _ep(), seg, SegmentationPreprocess(profile=profile), duration, frames_factory=_no_frames)
    assert segments == seg._even(duration)
    assert report["unresolved_boundaries"] == [] and report["concurrent_trimmed"] == []
    assert report["flag_corrections"] == 0


def test_report_counts():
    _, report = segment_long_video(_ep(), MockSegmenter(), SegmentationPreprocess(), 60.0,
                                   frames_factory=_no_frames)
    assert report["windows"] == 5
    assert report["geometry"] == {"window_s": 16.0, "core_s": 12.0, "guard_s": 2.0, "sample_hz": 4.0}
    assert (report["events"], report["segments"]) == (4, 4)


def test_serial_and_parallel_windows_agree():
    serial, _ = segment_long_video(_ep(), MockSegmenter(n=9), SegmentationPreprocess(max_workers=1),
                                   100.0, frames_factory=_no_frames)
    parallel, _ = segment_long_video(_ep(), MockSegmenter(n=9), SegmentationPreprocess(max_workers=8),
                                     100.0, frames_factory=_no_frames)
    assert serial == parallel


def test_no_actions_anywhere_is_an_error():
    class Quiet:
        name, version = "quiet", "1"

        def segment_window(self, ep, window, frames):
            return []

    with pytest.raises(ValueError, match="no actions"):
        segment_long_video(_ep(), Quiet(), SegmentationPreprocess(), 30.0, frames_factory=_no_frames)
