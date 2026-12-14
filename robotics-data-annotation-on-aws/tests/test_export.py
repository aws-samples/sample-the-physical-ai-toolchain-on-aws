"""LeRobot v2 export tests."""
import json

import pyarrow.parquet as pq

import annotation.providers  # noqa: F401
import annotation.review  # noqa: F401
from annotation.lerobot.export import export_lerobot
from annotation.pipeline.orchestrator import RunConfig, run_episode
from annotation.providers.base import Episode
from annotation.review.registry import get as get_review


def _approved():
    ep = Episode(id="ep_x", instruction="pick up the cube",
                 views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])
    res = run_episode(ep, RunConfig())          # segments 0-15,15-30,30-45,45-60 (60s fallback)
    return get_review("auto").review(res)       # approve


def test_export_requires_approval():
    ep = Episode(id="ep_y", views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])
    pre = run_episode(ep, RunConfig())          # stage=review, not approved
    try:
        export_lerobot(pre, "/tmp/should_not_write")
    except ValueError as exc:
        assert "not approved" in str(exc)
    else:
        raise AssertionError("expected ValueError exporting an unapproved episode")


def test_export_writes_lerobot_v2(tmp_path):
    out = export_lerobot(_approved(), str(tmp_path / "ds"), fps=2.0, copy_videos=False)
    base = tmp_path / "ds"
    # parquet exists with expected columns + row count (60s * 2fps = 120)
    pqf = base / "data" / "chunk-000" / "episode_000000.parquet"
    assert pqf.exists()
    table = pq.read_table(pqf)
    assert table.num_rows == 120
    assert set(["timestamp", "frame_index", "task_index", "next.reward", "reward.process"]).issubset(table.column_names)
    # meta
    info = json.loads((base / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.0"
    assert info["fps"] == 2.0
    assert info["total_frames"] == 120
    tasks = (base / "meta" / "tasks.jsonl").read_text().strip().splitlines()
    assert len(tasks) >= 1
    assert (base / "meta" / "annotation_provenance.json").exists()
