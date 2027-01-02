"""Dataset formats: detection, input validation, which outputs are valid, and the LeRobot writers.

LeRobot v2 datasets are built in a temp dir (parquet via pyarrow, placeholder video files), so
nothing large is committed. Video content isn't read here: the mock providers don't need it.
"""
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import annotation.providers  # noqa: F401  (registers providers)
from annotation import formats
from annotation.cli import main
from annotation.formats import FormatError
from annotation.lerobot import writer
from annotation.pipeline.orchestrator import AnnotationResult, SegmentAnnotation
from annotation.providers.base import Episode
from annotation.review.base import finalize

VALIDATOR = Path(__file__).resolve().parents[2] / "training" / "gr00t" / "validate_lerobot_gr00t_dataset.py"


# ---- fixtures ------------------------------------------------------------------------------

def make_lerobot(root: Path, lengths=(50, 30, 40), fps=10, cameras=("wrist", "front"),
                 modality=True, version="v2.1", with_action=True, tasks=("", "stack the cups")):
    """Write a small LeRobot v2 dataset. Episode i uses task i % len(tasks)."""
    (root / "meta").mkdir(parents=True)
    features = {
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "observation.state": {"dtype": "float32", "shape": [3]},
    }
    if with_action:
        features["action"] = {"dtype": "float32", "shape": [3]}
    for cam in cameras:
        features[f"observation.images.{cam}"] = {"dtype": "video", "shape": [180, 320, 3]}
    info = {
        "codebase_version": version, "robot_type": "test_arm", "fps": fps,
        "total_episodes": len(lengths), "total_frames": sum(lengths), "total_tasks": len(tasks),
        "total_videos": len(lengths) * len(cameras), "total_chunks": 1, "chunks_size": 1000,
        "splits": {"train": f"0:{len(lengths)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": i, "task": t}) + "\n" for i, t in enumerate(tasks)))
    episodes, offset = [], 0
    for e, n in enumerate(lengths):
        task = e % len(tasks)
        episodes.append({"episode_index": e, "tasks": [tasks[task]], "length": n})
        cols = {
            "timestamp": pa.array([i / fps for i in range(n)], pa.float32()),
            "frame_index": pa.array(range(n), pa.int64()),
            "episode_index": pa.array([e] * n, pa.int64()),
            "index": pa.array(range(offset, offset + n), pa.int64()),
            "task_index": pa.array([task] * n, pa.int64()),
            "observation.state": pa.array([[float(e), float(i), 0.5] for i in range(n)], pa.list_(pa.float32())),
        }
        if with_action:
            cols["action"] = pa.array([[float(i), 1.0, -1.0] for i in range(n)], pa.list_(pa.float32()))
        data = root / "data" / "chunk-000" / f"episode_{e:06d}.parquet"
        data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), data)
        for cam in cameras:
            video = root / "videos" / "chunk-000" / f"observation.images.{cam}" / f"episode_{e:06d}.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(f"video {cam} {e}".encode())
        offset += n
    (root / "meta" / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in episodes))
    if modality:
        (root / "meta" / "modality.json").write_text(json.dumps({
            "state": {"arm": {"start": 0, "end": 3}},
            "action": {"arm": {"start": 0, "end": 3}},
            "video": {cam: {"original_key": f"observation.images.{cam}"} for cam in cameras},
            "annotation": {"human.task_description": {"original_key": "task_index"}},
        }))
    return root


def make_episode_json(root: Path, ids=("ep_a", "ep_b"), videos=False):
    for i in ids:
        d = root / i
        d.mkdir(parents=True)
        uri = str(d / "main.mp4")
        if videos:
            Path(uri).write_bytes(b"video")
        (d / "episode.json").write_text(json.dumps({
            "id": i, "instruction": "pick up the cube",
            "views": [{"role": "main", "uri": uri, "is_primary": True},
                      {"role": "left_wrist", "uri": str(d / "wrist.mp4")}]}))
    return root


def approved(ep: Episode, segments) -> AnnotationResult:
    segs = [SegmentAnnotation(start_s=a, end_s=b, caption=c, status="complete",
                              reward={"outcome": 0.8, "process": 0.1 * k})
            for k, (a, b, c) in enumerate(segments)]
    res = AnnotationResult(episode_id=ep.id, segments=segs, providers={"segmentation": {"name": "test"}},
                           views=[v.model_dump() for v in ep.views], source=ep.source)
    return finalize(res, segs, approved=True)


@pytest.fixture
def gr00t_ds(tmp_path):
    return make_lerobot(tmp_path / "src")


# ---- detection and input validation --------------------------------------------------------

def test_detects_each_format(tmp_path, gr00t_ds):
    assert formats.detect(gr00t_ds) == "lerobot"
    assert formats.detect(make_episode_json(tmp_path / "ej")) == "episode-json"


def test_detect_errors(tmp_path):
    with pytest.raises(FormatError, match="does not exist"):
        formats.detect(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FormatError, match="Pass --format"):
        formats.detect(tmp_path / "empty")
    both = make_lerobot(tmp_path / "both")
    make_episode_json(both / "extra")
    with pytest.raises(FormatError, match="more than one format"):
        formats.detect(both)


def test_explicit_format_must_match(gr00t_ds):
    with pytest.raises(FormatError, match="not in episode-json format"):
        formats.open_dataset(gr00t_ds, fmt="episode-json")


def test_lerobot_episodes(gr00t_ds):
    ds = formats.open_dataset(gr00t_ds)
    assert [e.id for e in ds.episodes] == ["episode_000000", "episode_000001", "episode_000002"]
    ep = ds.episodes[1]
    assert ep.instruction == "stack the cups" and ds.episodes[0].instruction is None
    assert ep.fps == 10.0 and ep.robot_profile == "test_arm"
    assert [v.role for v in ep.views] == ["wrist", "front"]
    primary = [v for v in ep.views if v.is_primary]
    assert [v.role for v in primary] == ["front"]          # scene camera preferred over wrist
    assert Path(primary[0].uri).is_file()
    assert ep.source["format"] == "lerobot" and ep.source["episode_index"] == 1
    caps = ds.capabilities
    assert (caps.has_actions, caps.has_state, caps.gr00t_modality, caps.fps) == (True, True, True, 10.0)


def test_primary_camera_choice(gr00t_ds):
    ds = formats.open_dataset(gr00t_ds, primary_camera="wrist")
    assert ds.primary_camera == "wrist"
    with pytest.raises(FormatError, match="no camera 'top'; cameras are: wrist, front"):
        formats.open_dataset(gr00t_ds, primary_camera="top")


def _break(root: Path, how: str) -> None:
    meta = root / "meta"
    if how == "v3":
        info = json.loads((meta / "info.json").read_text())
        info["codebase_version"] = "v3.0"
        (meta / "info.json").write_text(json.dumps(info))
    elif how == "no_fps":
        info = json.loads((meta / "info.json").read_text())
        del info["fps"]
        (meta / "info.json").write_text(json.dumps(info))
    elif how == "length":
        (meta / "episodes.jsonl").write_text((meta / "episodes.jsonl").read_text().replace('"length": 30', '"length": 31'))
    elif how == "parquet":
        (root / "data" / "chunk-000" / "episode_000001.parquet").unlink()
    elif how == "video":
        (root / "videos" / "chunk-000" / "observation.images.front" / "episode_000002.mp4").unlink()
    elif how == "jsonl":
        (meta / "episodes.jsonl").write_text("{not json\n")
    elif how == "modality":
        (meta / "modality.json").write_text(json.dumps({"video": {}}))
    elif how == "tasks":
        (meta / "tasks.jsonl").unlink()


@pytest.mark.parametrize("how, message", [
    ("v3", "Only LeRobot v2"),
    ("no_fps", "info.json is missing fps"),
    ("length", "episodes.jsonl says 31 frames, the parquet file has 30"),
    ("parquet", "episode 1: parquet file missing"),
    ("video", "episode 2: video missing"),
    ("jsonl", "episodes.jsonl line 1: not valid JSON"),
    ("modality", "modality.json needs 'state' and 'action'"),
    ("tasks", "tasks.jsonl is missing"),
])
def test_invalid_lerobot_is_rejected(gr00t_ds, how, message):
    _break(gr00t_ds, how)
    with pytest.raises(FormatError, match=message):
        formats.open_dataset(gr00t_ds)


def test_lerobot_needs_a_video_feature(tmp_path):
    root = make_lerobot(tmp_path / "novideo", cameras=())
    with pytest.raises(FormatError, match="declares no video features"):
        formats.open_dataset(root)


def test_episode_json_validation(tmp_path):
    root = make_episode_json(tmp_path / "ej", ids=("ep_a",))
    (root / "dup").mkdir()
    (root / "dup" / "episode.json").write_text((root / "ep_a" / "episode.json").read_text())
    (root / "bad").mkdir()
    (root / "bad" / "episode.json").write_text("{oops")
    (root / "noviews").mkdir()
    (root / "noviews" / "episode.json").write_text(json.dumps({"id": "x", "views": []}))
    (root / "noid").mkdir()
    (root / "noid" / "episode.json").write_text(json.dumps({"views": [{"role": "main", "uri": "a.mp4"}]}))
    with pytest.raises(FormatError) as err:
        formats.open_dataset(root)
    text = str(err.value)
    assert "not valid JSON" in text and "no views" in text and "id: Field required" in text
    assert "episode id 'ep_a' is also used by" in text


def test_episode_json_missing_videos_is_a_warning(tmp_path):
    ds = formats.open_dataset(make_episode_json(tmp_path / "ej"))
    assert len(ds.episodes) == 2 and ds.capabilities.has_video is False
    assert "video file(s) not found" in ds.warnings[0]


def test_episode_json_primary_camera(tmp_path):
    root = make_episode_json(tmp_path / "ej")
    ds = formats.open_dataset(root, primary_camera="left_wrist")
    assert all([v.role for v in ep.views if v.is_primary] == ["left_wrist"] for ep in ds.episodes)
    with pytest.raises(FormatError, match="no camera 'front'"):
        formats.open_dataset(root, primary_camera="front")


# ---- which output formats are valid --------------------------------------------------------

def test_availability_matrix(tmp_path):
    ej = formats.open_dataset(make_episode_json(tmp_path / "ej")).capabilities
    plain = formats.open_dataset(make_lerobot(tmp_path / "plain", modality=False)).capabilities
    no_action = formats.open_dataset(make_lerobot(tmp_path / "noact", with_action=False, modality=False)).capabilities
    gr00t = formats.open_dataset(make_lerobot(tmp_path / "gr00t")).capabilities

    assert formats.availability(ej) == {"lerobot": None,
                                        "gr00t-lerobot": "the input (episode-json) has no actions or state"}
    assert "no meta/modality.json" in formats.availability(plain)["gr00t-lerobot"]
    assert "no 'action' column" in formats.availability(no_action)["gr00t-lerobot"]
    assert formats.availability(gr00t) == {"lerobot": None, "gr00t-lerobot": None}
    assert [formats.default_output(c) for c in (ej, plain, gr00t)] == ["lerobot", "lerobot", "gr00t-lerobot"]


def test_check_output_lists_valid_formats(tmp_path):
    caps = formats.open_dataset(make_episode_json(tmp_path / "ej")).capabilities
    formats.check_output("lerobot", caps)
    with pytest.raises(FormatError, match="Valid output formats: lerobot$"):
        formats.check_output("gr00t-lerobot", caps)
    with pytest.raises(FormatError, match="unknown output format"):
        formats.check_output("rlds", caps)


# ---- LeRobot writers -----------------------------------------------------------------------

def _export(src, out, segments_by_episode, **kw):
    ds = formats.open_dataset(src)
    results = [approved(ds.episodes[i], segs) for i, segs in segments_by_episode.items()]
    return formats.export(results, out, **kw)


def test_gr00t_export_adds_labels_and_keeps_source(tmp_path, gr00t_ds):
    out = tmp_path / "out"
    report = _export(gr00t_ds, out, {
        0: [(0.0, 2.0, "reach for the cup"), (2.0, 4.0, "grasp the cup")],   # 5 s episode, 4-5 s unlabelled
        2: [(0.0, 4.0, "reach for the cup")],
    })
    assert report["output_format"] == "gr00t-lerobot" and report["episodes"] == 2
    assert report["frames"] == 90 and report["unlabelled_frames"] == 10

    tasks = [json.loads(line) for line in (out / "meta" / "tasks.jsonl").read_text().splitlines()]
    assert tasks == [{"task_index": 0, "task": ""}, {"task_index": 1, "task": "stack the cups"},
                     {"task_index": 2, "task": "reach for the cup"}, {"task_index": 3, "task": "grasp the cup"}]

    t0 = pq.read_table(out / "data" / "chunk-000" / "episode_000000.parquet").to_pydict()
    labels = t0["annotation.auto.subtask_description"]
    assert labels[:20] == [2] * 20 and labels[20:40] == [3] * 20 and labels[40:] == [0] * 10
    assert t0["reward.outcome"][0] == pytest.approx(0.8) and t0["reward.outcome"][45] is None
    assert t0["reward.process"][25] == pytest.approx(0.1)
    src0 = pq.read_table(gr00t_ds / "data" / "chunk-000" / "episode_000000.parquet").to_pydict()
    for col in ("timestamp", "frame_index", "task_index", "observation.state", "action"):
        assert t0[col] == src0[col]

    # source episode 2 becomes episode 1, with its global index continuing after episode 0
    t1 = pq.read_table(out / "data" / "chunk-000" / "episode_000001.parquet").to_pydict()
    assert set(t1["episode_index"]) == {1} and t1["index"][0] == 50
    assert t1["action"] == pq.read_table(gr00t_ds / "data/chunk-000/episode_000002.parquet").to_pydict()["action"]

    modality = json.loads((out / "meta" / "modality.json").read_text())
    assert modality["annotation"]["auto.subtask_description"] == {"original_key": "annotation.auto.subtask_description"}
    assert modality["annotation"]["human.task_description"] == {"original_key": "task_index"}
    info = json.loads((out / "meta" / "info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["total_tasks"], info["total_videos"]) == (2, 90, 4, 4)
    assert info["splits"] == {"train": "0:2"} and info["total_chunks"] == 1
    assert info["features"]["annotation.auto.subtask_description"]["dtype"] == "int64"
    episodes = [json.loads(line) for line in (out / "meta" / "episodes.jsonl").read_text().splitlines()]
    assert [(e["episode_index"], e["length"]) for e in episodes] == [(0, 50), (1, 40)]
    for cam in ("wrist", "front"):
        assert (out / f"videos/chunk-000/observation.images.{cam}/episode_000001.mp4").read_bytes() == \
            f"video {cam} 2".encode()
    prov = json.loads((out / "meta" / "annotation_provenance.json").read_text())
    assert [(e["episode_index"], e["source_episode_index"], e["unlabelled_frames"]) for e in prov["episodes"]] == \
        [(0, 0, 10), (1, 2, 0)]
    assert not (out / "meta" / "stats.json").exists()
    assert formats.open_dataset(out).capabilities.gr00t_modality  # the output reads back as valid input


@pytest.mark.skipif(not VALIDATOR.exists(), reason="toolchain GR00T validator not present")
def test_gr00t_export_passes_the_toolchain_validator(tmp_path, gr00t_ds):
    out = tmp_path / "out"
    _export(gr00t_ds, out, {0: [(0.0, 5.0, "reach")], 1: [(0.0, 3.0, "grasp")], 2: [(0.0, 4.0, "place")]})
    proc = subprocess.run([sys.executable, str(VALIDATOR), "--dataset-dir", str(out), "--action-horizon", "16"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:]


def test_final_frame_takes_last_segment_only_when_labels_reach_the_end(tmp_path, gr00t_ds):
    # Episode 1: 30 frames at 10 fps, last frame at 2.9 s.
    _export(gr00t_ds, tmp_path / "a", {1: [(0.0, 2.85, "reach")]})   # ends within a frame of the end
    labels = pq.read_table(tmp_path / "a/data/chunk-000/episode_000000.parquet").to_pydict()
    assert labels["annotation.auto.subtask_description"][-1] != 0
    _export(gr00t_ds, tmp_path / "b", {1: [(0.0, 2.5, "reach")]})    # ends 0.4 s early
    labels = pq.read_table(tmp_path / "b/data/chunk-000/episode_000000.parquet").to_pydict()
    assert labels["annotation.auto.subtask_description"][-4:] == [0, 0, 0, 0]


def test_plain_lerobot_export_has_no_modality(tmp_path, gr00t_ds):
    out = tmp_path / "out"
    report = _export(gr00t_ds, out, {1: [(0.0, 3.0, "grasp")]}, output_format="lerobot")
    assert report["output_format"] == "lerobot"
    assert not (out / "meta" / "modality.json").exists()
    assert "annotation.auto.subtask_description" in pq.read_table(out / "data/chunk-000/episode_000000.parquet").column_names


def test_custom_annotation_key(tmp_path, gr00t_ds):
    out = tmp_path / "out"
    _export(gr00t_ds, out, {1: [(0.0, 3.0, "grasp")]}, annotation_key="model.action.subtask")
    assert "annotation.model.action.subtask" in pq.read_table(out / "data/chunk-000/episode_000000.parquet").column_names
    assert "model.action.subtask" in json.loads((out / "meta" / "modality.json").read_text())["annotation"]


def test_episode_stats_are_subset_and_renumbered(tmp_path, gr00t_ds):
    (gr00t_ds / "meta" / "episodes_stats.jsonl").write_text(
        "".join(json.dumps({"episode_index": e, "stats": {"x": e}}) + "\n" for e in range(3)))
    out = tmp_path / "out"
    _export(gr00t_ds, out, {2: [(0.0, 4.0, "place")]})
    rows = [json.loads(line) for line in (out / "meta" / "episodes_stats.jsonl").read_text().splitlines()]
    assert rows == [{"episode_index": 0, "stats": {"x": 2}}]


def test_export_refuses_column_clash(tmp_path, gr00t_ds):
    info = json.loads((gr00t_ds / "meta" / "info.json").read_text())
    info["features"]["reward.process"] = {"dtype": "float32", "shape": [1]}
    (gr00t_ds / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(FormatError, match="already has column"):
        _export(gr00t_ds, tmp_path / "out", {0: [(0.0, 5.0, "reach")]})


def test_export_refuses_existing_modality_annotation(tmp_path, gr00t_ds):
    with pytest.raises(FormatError, match="already has an annotation named 'human.task_description'"):
        _export(gr00t_ds, tmp_path / "out", {0: [(0.0, 5.0, "reach")]}, annotation_key="human.task_description")


def test_export_refuses_bad_output_dirs(tmp_path, gr00t_ds):
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "keep.txt").write_text("x")
    with pytest.raises(FormatError, match="is not empty"):
        _export(gr00t_ds, busy, {0: [(0.0, 5.0, "reach")]})
    with pytest.raises(FormatError, match="inside the source dataset"):
        _export(gr00t_ds, gr00t_ds / "labelled", {0: [(0.0, 5.0, "reach")]})


def test_export_refuses_mixed_datasets_and_unapproved(tmp_path, gr00t_ds):
    other = make_lerobot(tmp_path / "other")
    a = approved(formats.open_dataset(gr00t_ds).episodes[0], [(0.0, 5.0, "reach")])
    b = approved(formats.open_dataset(other).episodes[0], [(0.0, 5.0, "reach")])
    with pytest.raises(FormatError, match="different datasets"):
        formats.export([a, b], tmp_path / "out")
    pending = AnnotationResult(episode_id="p", segments=[], providers={}, source=a.source)
    with pytest.raises(FormatError, match="not approved, so not exportable: p"):
        formats.export([a, pending], tmp_path / "out2")


def test_source_rechecked_at_export(tmp_path, gr00t_ds):
    result = approved(formats.open_dataset(gr00t_ds).episodes[0], [(0.0, 5.0, "reach")])
    (gr00t_ds / "meta" / "modality.json").unlink()   # changed after `run`
    with pytest.raises(FormatError, match="no meta/modality.json"):
        formats.export([result], tmp_path / "out", output_format="gr00t-lerobot")
    assert formats.export([result], tmp_path / "out")["output_format"] == "lerobot"


def test_episode_json_exports_one_generated_dataset(tmp_path):
    ds = formats.open_dataset(make_episode_json(tmp_path / "ej"))
    results = [approved(ep, [(0.0, 2.0, "reach"), (2.0, 3.0, f"place {ep.id}")]) for ep in ds.episodes]
    report = formats.export(results, tmp_path / "out", fps=2.0)
    assert (report["output_format"], report["episodes"], report["frames"]) == ("lerobot", 2, 12)
    out = tmp_path / "out"
    t1 = pq.read_table(out / "data/chunk-000/episode_000001.parquet").to_pydict()
    assert set(t1["episode_index"]) == {1} and t1["index"][0] == 6
    tasks = [json.loads(line)["task"] for line in (out / "meta" / "tasks.jsonl").read_text().splitlines()]
    assert tasks == ["reach", "place ep_a", "place ep_b"]


def test_results_from_before_formats_still_export(tmp_path):
    ep = Episode(id="old", views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])
    result = approved(ep, [(0.0, 1.0, "reach")])
    assert result.source is None
    assert formats.export([result], tmp_path / "out", fps=2.0)["output_format"] == "lerobot"
    with pytest.raises(FormatError, match="not available"):
        formats.export([result], tmp_path / "out2", output_format="gr00t-lerobot")


# ---- CLI -----------------------------------------------------------------------------------

def test_cli_run_and_export_lerobot(tmp_path, gr00t_ds, capsys):
    assert main(["run", "--dataset", str(gr00t_ds), "--out", str(tmp_path / "run")]) == 0
    assert "[dataset] lerobot" in capsys.readouterr().out
    anno = writer.load(str(tmp_path / "run" / "episode_000001"))
    assert anno.source["episode_index"] == 1 and anno.approved
    assert main(["export", "--run", str(tmp_path / "run"), "--out", str(tmp_path / "ds")]) == 0
    assert "exported 3 episode(s), 120 frames as gr00t-lerobot" in capsys.readouterr().out


def test_cli_rejects_invalid_output_format_before_running(tmp_path, monkeypatch):
    root = make_episode_json(tmp_path / "ej")
    monkeypatch.setattr("annotation.cli.run_episode", lambda *a, **k: pytest.fail("models must not run"))
    with pytest.raises(SystemExit, match="Valid output formats: lerobot"):
        main(["run", "--dataset", str(root), "--out", str(tmp_path / "run"), "--output-format", "gr00t-lerobot"])
    assert not (tmp_path / "run").exists()


def test_cli_reports_invalid_dataset(tmp_path, gr00t_ds):
    _break(gr00t_ds, "length")
    with pytest.raises(SystemExit, match="not a valid LeRobot v2 dataset"):
        main(["run", "--dataset", str(gr00t_ds), "--out", str(tmp_path / "run")])


def test_cli_export_skips_unapproved(tmp_path, gr00t_ds, capsys):
    main(["run", "--dataset", str(gr00t_ds), "--out", str(tmp_path / "run")])
    r = writer.load(str(tmp_path / "run" / "episode_000000"))
    writer.write(finalize(r, r.segments, approved=False, reject_reason="blurry"), str(tmp_path / "run" / "episode_000000"))
    capsys.readouterr()
    assert main(["export", "--run", str(tmp_path / "run"), "--out", str(tmp_path / "ds")]) == 0
    captured = capsys.readouterr()
    assert "[skip] episode_000000: not approved (stage=rejected)" in captured.err
    assert "exported 2 episode(s)" in captured.out


def test_cli_export_episode_not_approved(tmp_path):
    root = make_episode_json(tmp_path / "ej", ids=("ep_a",))
    main(["run", "--dataset", str(root), "--out", str(tmp_path / "run"), "--review", "auto"])
    r = writer.load(str(tmp_path / "run" / "ep_a"))
    writer.write(finalize(r, r.segments, approved=False), str(tmp_path / "run" / "ep_a"))
    with pytest.raises(SystemExit, match="python -m annotation.cli review --episode"):
        main(["export", "--episode", str(tmp_path / "run" / "ep_a"), "--out", str(tmp_path / "ds")])


def test_cli_formats_command(tmp_path, gr00t_ds, capsys):
    assert main(["formats", "--dataset", str(gr00t_ds)]) == 0
    out = capsys.readouterr().out
    assert "input: lerobot v2.1" in out and "episodes: 3, 10 fps" in out
    assert "cameras: wrist, front (primary: front)" in out
    assert "gr00t-lerobot  valid, default" in out
    assert main(["formats", "--dataset", str(make_episode_json(tmp_path / "ej"))]) == 0
    assert "gr00t-lerobot  not available: the input (episode-json) has no actions or state" in capsys.readouterr().out
