"""Window planning: cores cover the episode once, neighbours share 2 * guard, edges are clipped."""
import pytest

from annotation.preprocess.plan import plan_windows


def _spans(windows):
    return [(w.valid_start_s, w.valid_end_s, w.core_start_s, w.core_end_s) for w in windows]


def test_standard_profile_layout():
    windows = plan_windows(42.0, 16, 12, 2, 4)
    assert _spans(windows) == [
        (0.0, 14.0, 0.0, 12.0),     # first window: no left guard
        (10.0, 26.0, 12.0, 24.0),
        (22.0, 38.0, 24.0, 36.0),
        (34.0, 42.0, 36.0, 42.0),   # last window: ends at the episode end
    ]
    assert [w.index for w in windows] == [0, 1, 2, 3]
    assert all(w.duration_s == 42.0 and w.sample_hz == 4 for w in windows)


@pytest.mark.parametrize("duration", [5.0, 12.0, 13.0, 24.0, 42.7, 100.0, 601.3])
@pytest.mark.parametrize("geometry", [(16, 12, 2), (32, 24, 4)])
def test_cores_cover_episode_exactly_once(duration, geometry):
    windows = plan_windows(duration, *geometry, 4)
    assert windows[0].core_start_s == 0.0
    assert windows[-1].core_end_s == pytest.approx(duration)
    for a, b in zip(windows, windows[1:]):
        assert a.core_end_s == b.core_start_s
        # Neighbours share 2 * guard, less only where the episode end clips the earlier window.
        shared = a.valid_end_s - b.valid_start_s
        assert shared == pytest.approx(min(2 * geometry[2], duration - b.valid_start_s))
    for w in windows:
        assert 0 <= w.valid_start_s <= w.core_start_s < w.core_end_s <= w.valid_end_s <= duration


def test_exact_multiple_has_no_empty_tail_window():
    assert len(plan_windows(24.0, 16, 12, 2, 4)) == 2


def test_short_video_single_window():
    assert _spans(plan_windows(5.0, 16, 12, 2, 4)) == [(0.0, 5.0, 0.0, 5.0)]


def test_long_profile_count():
    assert len(plan_windows(600.0, 32, 24, 4, 4)) == 25
    assert len(plan_windows(600.0, 16, 12, 2, 4)) == 50


@pytest.mark.parametrize("args", [(0, 16, 12, 2, 4), (10, 16, 12, 3, 4), (10, 0, 0, 0, 4)])
def test_rejects_bad_geometry(args):
    with pytest.raises(ValueError):
        plan_windows(*args)
