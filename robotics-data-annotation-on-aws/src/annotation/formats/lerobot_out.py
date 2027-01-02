"""Output formats `lerobot` and `gr00t-lerobot` for LeRobot v2 input: a copy with labels added.

For every approved episode the source parquet rows are copied (actions, state and any other
columns are untouched), three columns are added, and every camera video is copied:

    annotation.<key>   int64    index into meta/tasks.jsonl of the segment caption for this frame
    reward.outcome     float32  episode outcome score (null on unlabelled frames)
    reward.process     float32  progress score of the frame's segment (null on unlabelled frames)

Existing tasks keep their indices, so the source's task_index column stays valid; captions are
appended. Frames no segment covers point at an empty task "". Episodes are renumbered 0..N-1
because only approved episodes are exported.

`gr00t-lerobot` also copies meta/modality.json and registers the new column under "annotation",
so GR00T training can read it. `lerobot` leaves modality.json out: the result is plain LeRobot.

meta/stats.json and meta/relative_stats.json are not copied. They describe the full source
dataset, not the exported subset; GR00T regenerates stats.json when training starts.
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from annotation.formats import lerobot_in
from annotation.formats.base import FormatError

DEFAULT_ANNOTATION_KEY = "auto.subtask_description"
_KEY = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)+$")
REWARD_COLUMNS = ("reward.outcome", "reward.process")


def check_annotation_key(key: str) -> str:
    if not _KEY.match(key):
        raise FormatError(
            f"annotation key {key!r} must look like <source>.<type>[.<name>] using lowercase "
            "letters, digits and underscores, for example auto.subtask_description")
    return key


def _segment_at(t: float, segments, frame_s: float, last_t: float):
    for s in segments:
        if s.start_s <= t < s.end_s:
            return s
    # When the labels run to the end of the video, rounding can leave the final frame just past
    # the last segment's end; give it that segment. Frames after an earlier end stay unlabelled.
    if segments and t == last_t and segments[-1].end_s >= last_t - frame_s:
        return segments[-1]
    return None


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def export_copy(results: list, out: Path, gr00t: bool, annotation_key: str) -> dict:
    src = Path(results[0].source["dataset"])
    meta = lerobot_in.read_meta(src)
    info, video_keys = meta["info"], meta["video_keys"]
    column = f"annotation.{check_annotation_key(annotation_key)}"
    features = info["features"]
    clashes = [c for c in (column, *REWARD_COLUMNS) if c in features]
    if clashes:
        raise FormatError(f"the source dataset already has column(s) {', '.join(clashes)}; "
                          "choose another --annotation-key or export from the original dataset")
    modality = meta["modality"]
    if gr00t:
        if modality is None:
            raise FormatError(f"{src} has no meta/modality.json, so it can't be exported as gr00t-lerobot")
        if annotation_key in (modality.get("annotation") or {}):
            raise FormatError(f"modality.json already has an annotation named {annotation_key!r}; "
                              "choose another --annotation-key")

    tasks: dict[int, str] = dict(meta["tasks"])
    index_of: dict[str, int] = {}
    for i in sorted(tasks):
        index_of.setdefault(tasks[i], i)

    def task_index(text: str) -> int:
        if text not in index_of:
            new = max(tasks) + 1 if tasks else 0
            tasks[new] = text
            index_of[text] = new
        return index_of[text]

    by_source = sorted(results, key=lambda r: r.source["episode_index"])
    seen = [r.source["episode_index"] for r in by_source]
    if len(set(seen)) != len(seen):
        raise FormatError("the same source episode appears more than once in the export")
    source_rows = {row["episode_index"]: row for row in meta["episodes"]}
    stats_rows = {}
    stats_path = src / "meta" / "episodes_stats.jsonl"
    if stats_path.exists():
        stats_rows = {json.loads(line)["episode_index"]: json.loads(line)
                      for line in stats_path.read_text().splitlines() if line.strip()}

    frame_s = 1.0 / float(info["fps"])
    out_episodes, out_stats, provenance = [], [], []
    offset = 0
    for new_index, result in enumerate(by_source):
        src_index = result.source["episode_index"]
        if src_index not in source_rows:
            raise FormatError(f"source episode {src_index} is no longer in {src}/meta/episodes.jsonl")
        data_in, videos_in = lerobot_in.episode_paths(src, info, src_index, video_keys)
        try:
            table = pq.read_table(data_in)
        except FileNotFoundError:
            raise FormatError(f"source episode {src_index}: parquet file missing ({data_in})") from None
        n = table.num_rows
        labels, outcome, process, unlabelled = [], [], [], 0
        times = [float(t) for t in table.column("timestamp").to_pylist()]
        last_t = max(times, default=0.0)
        for t in times:
            seg = _segment_at(t, result.segments, frame_s, last_t)
            if seg is None:
                unlabelled += 1
                labels.append(task_index(""))
                outcome.append(None)
                process.append(None)
            else:
                labels.append(task_index(seg.caption))
                outcome.append(seg.reward.get("outcome"))
                process.append(seg.reward.get("process"))
        for name, values in (("episode_index", [new_index] * n), ("index", range(offset, offset + n))):
            if name in table.column_names:
                pos = table.column_names.index(name)
                table = table.set_column(pos, name, pa.array(list(values), table.schema.field(name).type))
        table = table.append_column(column, pa.array(labels, pa.int64()))
        table = table.append_column("reward.outcome", pa.array(outcome, pa.float32()))
        table = table.append_column("reward.process", pa.array(process, pa.float32()))

        data_out, videos_out = lerobot_in.episode_paths(out, info, new_index, video_keys)
        data_out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, data_out)
        for key in video_keys:
            if not videos_in[key].is_file():
                raise FormatError(f"source episode {src_index}: video missing ({videos_in[key]})")
            videos_out[key].parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(videos_in[key], videos_out[key])

        out_episodes.append({**source_rows[src_index], "episode_index": new_index})
        if src_index in stats_rows:
            out_stats.append({**stats_rows[src_index], "episode_index": new_index})
        provenance.append({
            "episode_index": new_index, "source_episode_index": src_index,
            "episode_id": result.episode_id, "providers": result.providers,
            "edit_provenance": result.edit_provenance, "unlabelled_frames": unlabelled,
            "preprocess": result.preprocess,
        })
        offset += n

    meta_out = out / "meta"
    meta_out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(meta_out / "tasks.jsonl", [{"task_index": i, "task": tasks[i]} for i in sorted(tasks)])
    _write_jsonl(meta_out / "episodes.jsonl", out_episodes)
    if out_stats:
        _write_jsonl(meta_out / "episodes_stats.jsonl", out_stats)

    count = len(by_source)
    new_info = dict(info)
    new_info["features"] = {
        **features,
        column: {"dtype": "int64", "shape": [1], "names": None},
        "reward.outcome": {"dtype": "float32", "shape": [1], "names": None},
        "reward.process": {"dtype": "float32", "shape": [1], "names": None},
    }
    new_info.update(total_episodes=count, total_frames=offset, total_tasks=len(tasks),
                    total_videos=count * len(video_keys), splits={"train": f"0:{count}"})
    if "total_chunks" in info:
        new_info["total_chunks"] = math.ceil(count / int(info.get("chunks_size", 1000)))
    (meta_out / "info.json").write_text(json.dumps(new_info, indent=4))

    if gr00t:
        new_modality = json.loads(json.dumps(modality))
        new_modality.setdefault("annotation", {})[annotation_key] = {"original_key": column}
        (meta_out / "modality.json").write_text(json.dumps(new_modality, indent=4))

    name = "gr00t-lerobot" if gr00t else "lerobot"
    (meta_out / "annotation_provenance.json").write_text(json.dumps({
        "output_format": name,
        "annotation_column": column,
        "source": {"format": "lerobot", "dataset": str(src), "version": info.get("codebase_version")},
        "episodes": provenance,
    }, indent=2))
    return {"path": str(out), "episodes": count, "frames": offset, "annotation_column": column,
            "unlabelled_frames": sum(p["unlabelled_frames"] for p in provenance)}
