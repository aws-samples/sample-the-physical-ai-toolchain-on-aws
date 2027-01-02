"""Export approved annotations as a LeRobot v2 dataset built from the labels alone.

Used when the input has no frame data of its own (episode-json input: video only). Frame rows are
generated at `fps` from the labels; each frame takes the segment whose window contains its
timestamp (task_index = that segment's caption, rewards = that segment's reward):
    <out>/
      meta/info.json                       # dataset descriptor (v2.0, fps, features, counts)
      meta/tasks.jsonl                     # task_index -> caption
      meta/episodes.jsonl                  # episode_index -> tasks + length
      meta/annotation_provenance.json      # model/human provenance per episode (Req 8.3, 11.4)
      data/chunk-000/episode_000000.parquet  # per-frame rows (timestamp, task_index, reward...)
      videos/chunk-000/observation.images.<role>/episode_000000.mp4

LeRobot input is exported by annotation.formats.lerobot_out instead, which copies the source
episode's rows, actions, state and videos and adds the labels as new columns.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from annotation.pipeline.orchestrator import AnnotationResult, is_exportable

CODEBASE_VERSION = "v2.0"
CHUNKS_SIZE = 1000


def _segment_for(t: float, result: AnnotationResult) -> int:
    for i, s in enumerate(result.segments):
        if s.start_s <= t < s.end_s:
            return i
    return max(0, len(result.segments) - 1)  # clamp tail to last segment


def _reward(seg, key: str) -> float | None:
    value = seg.reward.get(key) if seg else None
    return float(value) if value is not None else None


def export_lerobot_many(results: list[AnnotationResult], out_dir: str, fps: float = 4.0,
                        robot_type: str = "unknown", copy_videos: bool = True) -> dict:
    """Write approved episodes as one dataset (episode_index 0..N-1). Returns a small report."""
    if not results:
        raise ValueError("no episodes to export")
    for result in results:
        if not is_exportable(result):
            raise ValueError(
                f"episode '{result.episode_id}' is not approved (stage={result.stage}); "
                "only approved episodes export"
            )
    out = Path(out_dir)
    (out / "meta").mkdir(parents=True, exist_ok=True)

    # unique captions across all episodes -> task_index
    tasks: list[str] = []
    for result in results:
        for s in result.segments:
            if s.caption not in tasks:
                tasks.append(s.caption)
    task_index_of = {c: i for i, c in enumerate(tasks)}

    episodes, provenance, video_keys = [], [], set()
    offset = 0
    for ep_index, result in enumerate(results):
        duration = max((s.end_s for s in result.segments), default=0.0)
        n_frames = max(1, int(round(duration * fps)))
        cols: dict[str, list] = {
            "timestamp": [], "frame_index": [], "episode_index": [], "index": [],
            "task_index": [], "next.reward": [], "reward.process": [],
        }
        for i in range(n_frames):
            t = i / fps
            seg = result.segments[_segment_for(t, result)] if result.segments else None
            cols["timestamp"].append(float(t))
            cols["frame_index"].append(i)
            cols["episode_index"].append(ep_index)
            cols["index"].append(offset + i)
            cols["task_index"].append(task_index_of.get(seg.caption, 0) if seg else 0)
            cols["next.reward"].append(_reward(seg, "outcome"))
            cols["reward.process"].append(_reward(seg, "process"))
        table = pa.table({
            "timestamp": pa.array(cols["timestamp"], pa.float32()),
            "frame_index": pa.array(cols["frame_index"], pa.int64()),
            "episode_index": pa.array(cols["episode_index"], pa.int64()),
            "index": pa.array(cols["index"], pa.int64()),
            "task_index": pa.array(cols["task_index"], pa.int64()),
            "next.reward": pa.array(cols["next.reward"], pa.float32()),
            "reward.process": pa.array(cols["reward.process"], pa.float32()),
        })
        chunk = f"chunk-{ep_index // CHUNKS_SIZE:03d}"
        (out / "data" / chunk).mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out / "data" / chunk / f"episode_{ep_index:06d}.parquet")

        if copy_videos:
            for v in result.views:
                uri = v.get("uri", "")
                if uri and not uri.startswith(("s3://", "http://", "https://")) and Path(uri).is_file():
                    key = f"observation.images.{v['role']}"
                    vdir = out / "videos" / chunk / key
                    vdir.mkdir(parents=True, exist_ok=True)
                    shutil.copy(uri, vdir / f"episode_{ep_index:06d}.mp4")
                    video_keys.add(key)

        ep_tasks = list(dict.fromkeys(s.caption for s in result.segments))
        episodes.append({"episode_index": ep_index, "tasks": ep_tasks, "length": n_frames})
        provenance.append({
            "episode_index": ep_index, "episode_id": result.episode_id,
            "providers": result.providers, "edit_provenance": result.edit_provenance,
        })
        offset += n_frames

    with (out / "meta" / "tasks.jsonl").open("w") as f:
        for i, c in enumerate(tasks):
            f.write(json.dumps({"task_index": i, "task": c}) + "\n")
    with (out / "meta" / "episodes.jsonl").open("w") as f:
        for row in episodes:
            f.write(json.dumps(row) + "\n")

    features = {
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "next.reward": {"dtype": "float32", "shape": [1]},
        "reward.process": {"dtype": "float32", "shape": [1]},
    }
    for key in sorted(video_keys):
        features[key] = {"dtype": "video", "shape": [None, None, 3]}
    video_count = sum(1 for _ in (out / "videos").glob("chunk-*/*/episode_*.mp4")) if copy_videos else 0
    (out / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": CODEBASE_VERSION,
        "robot_type": robot_type,
        "fps": fps,
        "total_episodes": len(results),
        "total_frames": offset,
        "total_tasks": len(tasks),
        "total_videos": video_count,
        "chunks_size": CHUNKS_SIZE,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }, indent=2))

    (out / "meta" / "annotation_provenance.json").write_text(json.dumps({
        "output_format": "lerobot",
        "episodes": provenance,
    }, indent=2))
    return {"path": str(out), "episodes": len(results), "frames": offset}


def export_lerobot(result: AnnotationResult, out_dir: str, fps: float = 4.0,
                   robot_type: str = "unknown", copy_videos: bool = True) -> str:
    """Export one approved episode (kept for callers of the original single-episode API)."""
    return export_lerobot_many([result], out_dir, fps=fps, robot_type=robot_type,
                               copy_videos=copy_videos)["path"]
