"""Export an approved annotation as a real LeRobot v2 dataset (parquet + meta + videos).

Our pipeline annotates video with action segments, captions, and rewards. This writes those as a
LeRobot v2 dataset so GR00T-style training can ingest them:

    <out>/
      meta/info.json                       # dataset descriptor (v2.0, fps, features, counts)
      meta/tasks.jsonl                     # task_index -> caption
      meta/episodes.jsonl                  # episode_index -> tasks + length
      meta/annotation_provenance.json      # model/human provenance (Req 8.3, 11.4)
      data/chunk-000/episode_000000.parquet  # per-frame rows (timestamp, task_index, reward...)
      videos/chunk-000/observation.images.<role>/episode_000000.mp4

Per-frame rows are emitted at `fps`; each frame is assigned to the segment whose window contains
its timestamp (task_index = that segment's caption, rewards = that segment's reward).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from annotation.pipeline.orchestrator import AnnotationResult, is_exportable

CODEBASE_VERSION = "v2.0"


def _segment_for(t: float, result: AnnotationResult) -> int:
    for i, s in enumerate(result.segments):
        if s.start_s <= t < s.end_s:
            return i
    return max(0, len(result.segments) - 1)  # clamp tail to last segment


def export_lerobot(result: AnnotationResult, out_dir: str, fps: float = 4.0,
                   robot_type: str = "unknown", copy_videos: bool = True) -> str:
    if not is_exportable(result):
        raise ValueError(
            f"episode '{result.episode_id}' is not approved (stage={result.stage}); "
            "only approved episodes export"
        )
    out = Path(out_dir)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    duration = max((s.end_s for s in result.segments), default=0.0)
    n_frames = max(1, int(round(duration * fps)))

    # unique captions -> task_index
    tasks: list[str] = []
    for s in result.segments:
        if s.caption not in tasks:
            tasks.append(s.caption)
    task_index_of = {c: i for i, c in enumerate(tasks)}

    # per-frame rows
    cols: dict[str, list] = {
        "timestamp": [], "frame_index": [], "episode_index": [], "index": [],
        "task_index": [], "next.reward": [], "reward.process": [],
    }
    for i in range(n_frames):
        t = i / fps
        seg_i = _segment_for(t, result)
        seg = result.segments[seg_i] if result.segments else None
        cols["timestamp"].append(float(t))
        cols["frame_index"].append(i)
        cols["episode_index"].append(0)
        cols["index"].append(i)
        cols["task_index"].append(task_index_of.get(seg.caption, 0) if seg else 0)
        cols["next.reward"].append(float(seg.reward.get("outcome")) if seg and seg.reward.get("outcome") is not None else None)
        cols["reward.process"].append(float(seg.reward.get("process")) if seg and seg.reward.get("process") is not None else None)

    table = pa.table({
        "timestamp": pa.array(cols["timestamp"], pa.float32()),
        "frame_index": pa.array(cols["frame_index"], pa.int64()),
        "episode_index": pa.array(cols["episode_index"], pa.int64()),
        "index": pa.array(cols["index"], pa.int64()),
        "task_index": pa.array(cols["task_index"], pa.int64()),
        "next.reward": pa.array(cols["next.reward"], pa.float32()),
        "reward.process": pa.array(cols["reward.process"], pa.float32()),
    })
    pq.write_table(table, out / "data" / "chunk-000" / "episode_000000.parquet")

    # meta/tasks.jsonl
    with (out / "meta" / "tasks.jsonl").open("w") as f:
        for i, c in enumerate(tasks):
            f.write(json.dumps({"task_index": i, "task": c}) + "\n")

    # meta/episodes.jsonl
    with (out / "meta" / "episodes.jsonl").open("w") as f:
        f.write(json.dumps({"episode_index": 0, "tasks": tasks, "length": n_frames}) + "\n")

    # videos
    video_keys = []
    if copy_videos:
        for v in result.views:
            uri = v.get("uri", "")
            if uri and not uri.startswith(("s3://", "http://", "https://")) and Path(uri).is_file():
                key = f"observation.images.{v['role']}"
                vdir = out / "videos" / "chunk-000" / key
                vdir.mkdir(parents=True, exist_ok=True)
                shutil.copy(uri, vdir / "episode_000000.mp4")
                video_keys.append(key)

    # meta/info.json
    features = {
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "next.reward": {"dtype": "float32", "shape": [1]},
        "reward.process": {"dtype": "float32", "shape": [1]},
    }
    for key in video_keys:
        features[key] = {"dtype": "video", "shape": [None, None, 3]}
    (out / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": CODEBASE_VERSION,
        "robot_type": robot_type,
        "fps": fps,
        "total_episodes": 1,
        "total_frames": n_frames,
        "total_tasks": len(tasks),
        "total_videos": len(video_keys),
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }, indent=2))

    # provenance
    (out / "meta" / "annotation_provenance.json").write_text(json.dumps({
        "episode_id": result.episode_id,
        "providers": result.providers,
        "edit_provenance": result.edit_provenance,
    }, indent=2))

    return str(out)
