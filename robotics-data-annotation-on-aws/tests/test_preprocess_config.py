"""Preprocess settings: parsing, validation, per-run overrides, and the when-to-run rule."""
import pytest

from annotation.preprocess.config import PreprocessConfig, SegmentationPreprocess


def test_defaults():
    cfg = PreprocessConfig()
    assert (cfg.mode, cfg.threshold_s) == ("auto", 16.0)
    assert cfg.segmentation.geometry() == (16.0, 12.0, 2.0)
    assert cfg.segmentation.sample_hz == 4.0


def test_auto_uses_threshold():
    cfg = PreprocessConfig()
    assert cfg.decide(16.0) == (False, "auto: 16.0s <= threshold 16s")
    assert cfg.decide(16.5) == (True, "auto: 16.5s > threshold 16s")


def test_auto_skips_unknown_duration():
    assert PreprocessConfig().decide(None) == (False, "auto: video duration unknown")


def test_always_and_never():
    assert PreprocessConfig(mode="always").decide(5.0) == (True, "mode=always")
    assert PreprocessConfig(mode="never").decide(600.0) == (False, "mode=never")
    assert PreprocessConfig(mode="never").decide(None) == (False, "mode=never")


def test_always_needs_duration():
    with pytest.raises(ValueError, match="needs the video duration"):
        PreprocessConfig(mode="always").decide(None)


def test_from_dict():
    cfg = PreprocessConfig.from_dict({
        "mode": "always", "threshold_s": 30,
        "segmentation": {"profile": "long", "sample_hz": 2, "max_workers": 2},
    })
    assert cfg.mode == "always" and cfg.threshold_s == 30
    assert cfg.segmentation.geometry() == (32.0, 24.0, 4.0)
    assert cfg.segmentation.sample_hz == 2


def test_from_dict_empty_is_default():
    assert PreprocessConfig.from_dict(None) == PreprocessConfig()
    assert PreprocessConfig.from_dict({}) == PreprocessConfig()


def test_custom_profile():
    seg = SegmentationPreprocess(profile="custom", window_s=20, core_s=10, guard_s=5)
    assert seg.geometry() == (20.0, 10.0, 5.0)


@pytest.mark.parametrize("bad", [
    {"mode": "sometimes"},
    {"threshold_s": -1},
    {"typo": 1},
    {"segmentation": {"profile": "huge"}},
    {"segmentation": {"profile": "custom", "window_s": 20}},
    {"segmentation": {"profile": "custom", "window_s": 20, "core_s": 12, "guard_s": 2}},
    {"segmentation": {"profile": "standard", "core_s": 10}},
    {"segmentation": {"sample_hz": 0}},
    {"segmentation": {"merge_iou": 0}},
    {"segmentation": {"max_workers": 0}},
    {"segmentation": {"unknown": True}},
])
def test_rejects_bad_settings(bad):
    with pytest.raises(ValueError):
        PreprocessConfig.from_dict(bad)


def test_overrides_win_and_none_keeps_config():
    base = PreprocessConfig.from_dict({"mode": "never", "threshold_s": 30})
    assert base.with_overrides() == base
    out = base.with_overrides(mode="always", threshold_s=60, profile="long")
    assert (out.mode, out.threshold_s) == ("always", 60)
    assert out.segmentation.geometry() == (32.0, 24.0, 4.0)


def test_profile_override_replaces_custom_sizes():
    base = PreprocessConfig.from_dict(
        {"segmentation": {"profile": "custom", "window_s": 20, "core_s": 10, "guard_s": 5}})
    assert base.with_overrides(profile="standard").segmentation.geometry() == (16.0, 12.0, 2.0)
