"""Preprocessing wired into the pipeline: the trigger, provenance, CLI flags, config, and Studio."""
import json

import pytest
import yaml

import annotation.providers  # noqa: F401  (registers providers)
from annotation.cli import main
from annotation.lerobot import writer
from annotation.pipeline.orchestrator import RunConfig, run_episode
from annotation.preprocess.config import PreprocessConfig
from annotation.providers.base import Episode, Segment
from annotation.providers.registry import register


def _ep():
    return Episode(id="ep_long", instruction="pick up the cube",
                   views=[{"role": "main", "uri": "missing.mp4", "is_primary": True}])


def _probe(seconds):
    return lambda uri: seconds


class WholeVideoOnly:
    """A third-party segmenter without segment_window."""
    name, version = "whole-only", "1"

    def segment(self, ep):
        return [Segment(start_s=0, end_s=1)]


register("segmenter", "test-whole-only", WholeVideoOnly)


def test_short_video_takes_the_existing_path():
    res = run_episode(_ep(), RunConfig(), probe=_probe(5.0))
    assert res.error is None
    assert res.preprocess == {"applied": False, "reason": "auto: 5.0s <= threshold 16s", "duration_s": 5.0}


def test_long_video_is_windowed_and_recorded():
    res = run_episode(_ep(), RunConfig(), probe=_probe(42.0))
    assert res.error is None
    assert [(s.start_s, s.end_s) for s in res.segments] == [(0.0, 10.5), (10.5, 21.0), (21.0, 31.5), (31.5, 42.0)]
    pp = res.preprocess
    assert pp["applied"] is True and pp["reason"] == "auto: 42.0s > threshold 16s"
    assert pp["windows"] == 4 and pp["settings"]["threshold_s"] == 16.0
    assert pp["unresolved_boundaries"] == [] and pp["concurrent_trimmed"] == []


def test_never_does_not_probe():
    def boom(uri):
        raise AssertionError("mode=never must not probe the video")
    cfg = RunConfig(preprocess=PreprocessConfig(mode="never"))
    res = run_episode(_ep(), cfg, probe=boom)
    assert res.preprocess == {"applied": False, "reason": "mode=never", "duration_s": None}


def test_always_without_duration_fails_the_segment_stage():
    cfg = RunConfig(preprocess=PreprocessConfig(mode="always"))
    res = run_episode(_ep(), cfg, probe=_probe(None))
    assert res.stage == "failed:segment" and "needs the video duration" in res.error


def test_always_with_whole_video_segmenter_fails_clearly():
    cfg = RunConfig(segmentation="test-whole-only", preprocess=PreprocessConfig(mode="always"))
    res = run_episode(_ep(), cfg, probe=_probe(42.0))
    assert res.stage == "failed:segment" and "no segment_window" in res.error


def test_auto_with_whole_video_segmenter_falls_back():
    res = run_episode(_ep(), RunConfig(segmentation="test-whole-only"), probe=_probe(42.0))
    assert res.error is None and len(res.segments) == 1
    assert res.preprocess["applied"] is False and "has no segment_window" in res.preprocess["reason"]


def test_preprocess_survives_write_and_load(tmp_path):
    res = run_episode(_ep(), RunConfig(), probe=_probe(42.0))
    writer.write(res, str(tmp_path))
    assert json.loads((tmp_path / "annotation.json").read_text())["preprocess"]["windows"] == 4
    prov = json.loads((tmp_path / "meta" / "annotation_provenance.json").read_text())
    assert prov["preprocess"]["applied"] is True
    assert writer.load(str(tmp_path)).preprocess == res.preprocess


def test_old_annotation_files_still_load(tmp_path):
    res = run_episode(_ep(), RunConfig(), probe=_probe(5.0))
    writer.write(res, str(tmp_path))
    d = json.loads((tmp_path / "annotation.json").read_text())
    del d["preprocess"]
    (tmp_path / "annotation.json").write_text(json.dumps(d))
    assert writer.load(str(tmp_path)).preprocess is None


def test_run_config_reads_preprocess_block():
    cfg = RunConfig.from_dict({"preprocess": {"mode": "always", "segmentation": {"profile": "long"}}})
    assert cfg.preprocess.mode == "always"
    assert cfg.preprocess.segmentation.geometry() == (32.0, 24.0, 4.0)


# ---- CLI -----------------------------------------------------------------------------------

@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr("annotation.pipeline.orchestrator.probe_duration", _probe(42.0))
    d = tmp_path / "ds" / "ep_long"
    d.mkdir(parents=True)
    (d / "episode.json").write_text(_ep().model_dump_json())
    return tmp_path


def _cli(tmp, *flags, config=None):
    args = ["run", "--dataset", str(tmp / "ds"), "--out", str(tmp / "out"), *flags]
    if config is not None:
        path = tmp / "cfg.yaml"
        path.write_text(yaml.safe_dump(config))
        args += ["--providers", str(path)]
    assert main(args) == 0
    return json.loads((tmp / "out" / "ep_long" / "annotation.json").read_text())["preprocess"]


def test_cli_default_windows_long_video(dataset):
    pp = _cli(dataset)
    assert pp["applied"] is True and pp["windows"] == 4


def test_cli_flags(dataset):
    assert _cli(dataset, "--preprocess", "never")["applied"] is False
    assert _cli(dataset, "--long-video-threshold", "50")["reason"] == "auto: 42.0s <= threshold 50s"
    pp = _cli(dataset, "--window-profile", "long")
    assert pp["windows"] == 2 and pp["geometry"]["window_s"] == 32.0


def test_cli_flag_beats_config(dataset):
    assert _cli(dataset, config={"preprocess": {"mode": "never"}})["applied"] is False
    assert _cli(dataset, "--preprocess", "always", config={"preprocess": {"mode": "never"}})["applied"] is True


def test_cli_reports_bad_config(dataset):
    path = dataset / "bad.yaml"
    path.write_text("preprocess:\n  mode: sometimes\n")
    with pytest.raises(SystemExit, match="invalid run config"):
        main(["run", "--dataset", str(dataset / "ds"), "--providers", str(path)])


def test_cli_rejects_negative_threshold(dataset):
    with pytest.raises(SystemExit, match="must be >= 0"):
        main(["run", "--dataset", str(dataset / "ds"), "--long-video-threshold", "-1"])


# ---- Studio --------------------------------------------------------------------------------

def test_studio_per_run_mode_keeps_launch_settings(tmp_path):
    from annotation.studio.server import Studio
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"preprocess": {"threshold_s": 30}}))
    studio = Studio(str(tmp_path / "data"), providers=str(cfg_path))
    try:
        run_cfg = studio.cfg_for("gpt-6-astra", "always")
        assert run_cfg.segmentation == "bedrock:gpt-6"
        assert (run_cfg.preprocess.mode, run_cfg.preprocess.threshold_s) == ("always", 30)
        assert studio.cfg_for(None, "never").preprocess.mode == "never"
        assert studio.cfg.preprocess.mode == "auto"            # launch config untouched
        assert studio.cfg_for(None).preprocess.threshold_s == 30
    finally:
        studio._httpd.server_close()


def test_studio_rejects_unknown_preprocess_value(tmp_path):
    import urllib.error
    import urllib.request

    from annotation.studio.server import Studio
    studio = Studio(str(tmp_path / "data"))
    studio.start_background()
    try:
        for path, body in [("/api/run", {"dir": "x/y", "preprocess": "sometimes"}),
                           ("/api/run-dataset", {"dataset": "x", "preprocess": "sometimes"})]:
            req = urllib.request.Request(studio.url.rstrip("/") + path, method="POST",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(req, timeout=10)
            assert err.value.code == 400
    finally:
        studio.shutdown()
