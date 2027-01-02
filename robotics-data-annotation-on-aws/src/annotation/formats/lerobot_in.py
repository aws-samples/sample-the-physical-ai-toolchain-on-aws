"""Input format `lerobot`: a LeRobot v2 dataset (v2.0 or v2.1), including GR00T's flavour.

Layout (paths come from meta/info.json):
    meta/info.json, meta/episodes.jsonl, meta/tasks.jsonl, [meta/modality.json for GR00T]
    data/chunk-XXX/episode_XXXXXX.parquet
    videos/chunk-XXX/observation.images.<camera>/episode_XXXXXX.mp4

Each LeRobot episode becomes one pipeline episode. Models read the primary camera's video; the
writers copy the episode's rows (actions, state, ...) and every camera video into the output.
LeRobot v3 (shared parquet and video files) is not read yet.
"""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from annotation.formats.base import Capabilities, Dataset, FormatError, problems_message
from annotation.providers.base import Episode

NAME = "lerobot"
IMAGE_PREFIX = "observation.images."
REQUIRED_INFO_KEYS = ("codebase_version", "fps", "data_path", "features")


def detect(root: Path) -> bool:
    return (root / "meta" / "info.json").is_file()


def _read_json(path: Path, problems: list[str]):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        problems.append(f"{path.name} is missing ({path})")
    except json.JSONDecodeError as exc:
        problems.append(f"{path}: not valid JSON ({exc.msg}, line {exc.lineno})")
    return None


def _read_jsonl(path: Path, problems: list[str]) -> list[dict] | None:
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        problems.append(f"{path.name} is missing ({path})")
        return None
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            problems.append(f"{path.name} line {n}: not valid JSON ({exc.msg})")
    return rows


def read_meta(root: Path) -> dict:
    """Read and check meta/. Returns {info, episodes, tasks, modality, video_keys}."""
    meta = root / "meta"
    problems: list[str] = []
    info = _read_json(meta / "info.json", problems)
    if info is None:
        raise FormatError(problems_message(f"{root} is not a valid LeRobot dataset", problems))
    version = str(info.get("codebase_version", ""))
    if version.startswith("v3"):
        raise FormatError(
            f"{root} is LeRobot {version}. Only LeRobot v2 (v2.0, v2.1) is supported so far; "
            "convert it to v2 first, for example with the v3-to-v2 script that GR00T's data "
            "preparation guide links to.")
    if not version.startswith("v2"):
        raise FormatError(f"{root}: unsupported LeRobot codebase_version {version!r}; expected v2.x")
    missing = [k for k in REQUIRED_INFO_KEYS if k not in info]
    if missing:
        problems.append(f"info.json is missing {', '.join(missing)}")
    features = info.get("features") or {}
    if "timestamp" not in features:
        problems.append("info.json features has no 'timestamp' column (labels are mapped to frames by it)")
    if not info.get("fps") or float(info.get("fps", 0)) <= 0:
        problems.append("info.json fps must be > 0")
    video_keys = [k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") == "video"]
    if video_keys and "video_path" not in info:
        problems.append("info.json declares video features but has no video_path")
    if not video_keys:
        problems.append("info.json declares no video features; the models need at least one camera video")

    episodes = _read_jsonl(meta / "episodes.jsonl", problems)
    tasks_rows = _read_jsonl(meta / "tasks.jsonl", problems)
    tasks: dict[int, str] = {}
    for row in tasks_rows or []:
        if not isinstance(row.get("task_index"), int) or not isinstance(row.get("task"), str):
            problems.append(f"tasks.jsonl row {row} needs an integer task_index and a string task")
        else:
            tasks[row["task_index"]] = row["task"]
    for row in episodes or []:
        if not isinstance(row.get("episode_index"), int) or not isinstance(row.get("length"), int):
            problems.append(f"episodes.jsonl row {row} needs integer episode_index and length")
    if episodes is not None and not episodes:
        problems.append("episodes.jsonl lists no episodes")

    modality = None
    if (meta / "modality.json").exists():
        modality = _read_json(meta / "modality.json", problems)
        if modality is not None and not all(isinstance(modality.get(k), dict) for k in ("state", "action")):
            problems.append("modality.json needs 'state' and 'action' sections")
    if problems:
        raise FormatError(problems_message(f"{root} is not a valid LeRobot v2 dataset", problems))
    return {"info": info, "episodes": episodes, "tasks": tasks, "modality": modality,
            "video_keys": video_keys}


def _capabilities(meta: dict) -> Capabilities:
    info, video_keys = meta["info"], meta["video_keys"]
    features = info["features"]
    return Capabilities(
        format=NAME, has_video=True, has_actions="action" in features,
        has_state="observation.state" in features, fps=float(info["fps"]),
        cameras=tuple(k[len(IMAGE_PREFIX):] if k.startswith(IMAGE_PREFIX) else k for k in video_keys),
        gr00t_modality=meta["modality"] is not None, version=str(info["codebase_version"]),
    )


def capabilities(root: Path) -> Capabilities:
    """Capabilities from meta/ alone (no per-episode file checks)."""
    return _capabilities(read_meta(root))


def episode_paths(root: Path, info: dict, episode_index: int, video_keys: list[str]) -> tuple[Path, dict[str, Path]]:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    data = root / info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)
    videos = {k: root / info["video_path"].format(episode_chunk=chunk, episode_index=episode_index, video_key=k)
              for k in video_keys}
    return data, videos


def load(root: Path, primary_camera: str | None = None) -> Dataset:
    meta = read_meta(root)
    info, video_keys = meta["info"], meta["video_keys"]
    cameras = tuple(k[len(IMAGE_PREFIX):] if k.startswith(IMAGE_PREFIX) else k for k in video_keys)
    if primary_camera is None:
        # Prefer a scene camera: wrist views rarely show the whole task.
        primary_camera = next((c for c in cameras if "wrist" not in c.lower()), cameras[0])
    elif primary_camera not in cameras:
        raise FormatError(f"{root}: no camera {primary_camera!r}; cameras are: {', '.join(cameras)}")

    problems: list[str] = []
    for row in meta["episodes"]:
        idx = row["episode_index"]
        data, videos = episode_paths(root, info, idx, video_keys)
        if not data.is_file():
            problems.append(f"episode {idx}: parquet file missing ({data.relative_to(root)})")
        else:
            rows = pq.ParquetFile(data).metadata.num_rows
            if rows != row["length"]:
                problems.append(f"episode {idx}: episodes.jsonl says {row['length']} frames, "
                                f"the parquet file has {rows}")
        for key, path in videos.items():
            if not path.is_file():
                problems.append(f"episode {idx}: video missing ({path.relative_to(root)})")
    if problems:
        raise FormatError(problems_message(f"{root} is not a valid LeRobot v2 dataset", problems))

    caps = _capabilities(meta)
    source_root = str(root.resolve())
    episodes = []
    for row in meta["episodes"]:
        idx = row["episode_index"]
        _, videos = episode_paths(root.resolve(), info, idx, video_keys)
        instruction = next((t for t in row.get("tasks") or [] if isinstance(t, str) and t.strip()), None)
        episodes.append(Episode(
            id=f"episode_{idx:06d}",
            instruction=instruction,
            robot_profile=info.get("robot_type"),
            fps=float(info["fps"]),
            views=[{"role": cam, "uri": str(videos[key]), "is_primary": cam == primary_camera}
                   for cam, key in zip(cameras, video_keys)],
            source={"format": NAME, "dataset": source_root, "episode_index": idx,
                    "capabilities": caps.to_dict()},
        ))
    return Dataset(format=NAME, path=source_root, episodes=episodes, capabilities=caps,
                   primary_camera=primary_camera)
