"""Batch reward provider tests — offline via an injected fake runner."""
import annotation.providers  # noqa: F401
from annotation.providers.base import Episode, Segment
from annotation.providers.batch_reward import RoboDopamineRewarder, RobometerRewarder
from annotation.providers.registry import available, get

from tests.conformance import check_rewarder


def _ep():
    return Episode(id="e", instruction="pick", views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])


def test_registered():
    assert "batch:robometer" in available("rewarder")
    assert "batch:robo-dopamine" in available("rewarder")


def test_robometer_outcome():
    r = RobometerRewarder(runner=lambda payload: {"outcome": 0.73})
    assert r.kind == "outcome"
    out = r.score(_ep(), [Segment(start_s=0.0, end_s=1.0)])
    assert out.outcome == 0.73


def test_robodopamine_process():
    r = RoboDopamineRewarder(runner=lambda payload: {"process": [0.1, 0.4, 0.9]})
    assert r.kind == "process"
    out = r.score(_ep(), [Segment(start_s=0.0, end_s=1.0)])
    assert out.process == [0.1, 0.4, 0.9]


def test_runner_receives_payload():
    seen = {}
    r = RobometerRewarder(runner=lambda p: seen.update(p) or {"outcome": 0.5})
    r.score(_ep(), [Segment(start_s=0.0, end_s=2.0)])
    assert seen["episode_id"] == "e"
    assert seen["kind"] == "outcome"
    assert seen["segments"] == [{"start_s": 0.0, "end_s": 2.0}]


def test_default_runner_fail_closed_when_unconfigured():
    r = RobometerRewarder()  # no job_queue/definition/s3_output
    try:
        r.score(_ep(), [Segment(start_s=0.0, end_s=1.0)])
    except RuntimeError as exc:
        assert "not configured" in str(exc)
    else:
        raise AssertionError("expected RuntimeError when Batch runner is unconfigured")


def test_conformance():
    check_rewarder(RobometerRewarder(runner=lambda p: {"outcome": 0.5}))
    check_rewarder(RoboDopamineRewarder(runner=lambda p: {"process": [0.2, 0.6]}))
