"""End-to-end orchestrator + LeRobot writer tests."""
import json

import annotation.providers  # noqa: F401
from annotation.lerobot import writer
from annotation.pipeline.orchestrator import RunConfig, run_episode
from annotation.providers.base import Episode
from annotation.providers.registry import register


def _ep() -> Episode:
    return Episode(
        id="ep_test",
        instruction="pick up the cube",
        views=[{"role": "main", "uri": "x.mp4", "is_primary": True}],
    )


def test_run_episode_success():
    res = run_episode(_ep(), RunConfig())
    assert res.stage == "review"  # model output is a pre-annotation awaiting review
    assert res.approved is False
    assert res.error is None
    assert len(res.segments) == 4
    for s in res.segments:
        assert s.caption
        assert "outcome" in s.reward and "process" in s.reward
    assert set(res.providers) == {"segmentation", "captioning", "reward_outcome", "reward_process"}


def test_run_episode_without_process_reward():
    cfg = RunConfig(reward_process=None)
    res = run_episode(_ep(), cfg)
    assert res.stage == "review"
    assert "reward_process" not in res.providers


def test_run_episode_failure_records_stage():
    class Boom:
        name = "boom"
        version = "0"

        def segment(self, ep):
            raise RuntimeError("kaboom")

    register("segmenter", "boom", Boom)
    res = run_episode(_ep(), RunConfig(segmentation="boom"))
    assert res.stage == "failed:segment"
    assert "kaboom" in (res.error or "")
    assert res.segments == []


def test_writer_emits_lerobot_v2(tmp_path):
    res = run_episode(_ep(), RunConfig())
    out = writer.write(res, str(tmp_path / "ep_test"))
    meta = tmp_path / "ep_test" / "meta"
    assert (meta / "tasks.jsonl").exists()
    assert (meta / "episodes.jsonl").exists()
    assert (meta / "annotation_provenance.json").exists()
    prov = json.loads((meta / "annotation_provenance.json").read_text())
    assert prov["schema_version"] == "lerobot_v2_annotation"
    assert "segmentation" in prov["providers"]
    # tasks.jsonl has one line per segment
    lines = (meta / "tasks.jsonl").read_text().strip().splitlines()
    assert len(lines) == len(res.segments)
