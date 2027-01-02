"""Input format `episode-json`: a folder tree with one episode.json (plus its videos) per episode.

This is the pipeline's original input. It has video but no actions or state, so it can only be
exported as `lerobot` with frame rows generated from the labels.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from annotation.formats.base import Capabilities, Dataset, FormatError, problems_message
from annotation.providers.base import Episode

NAME = "episode-json"


def detect(root: Path) -> bool:
    return root.is_dir() and next(root.glob("**/episode.json"), None) is not None


def _is_local(uri: str) -> bool:
    return not uri.startswith(("s3://", "http://", "https://"))


def load(root: Path, primary_camera: str | None = None) -> Dataset:
    manifests = sorted(root.glob("**/episode.json"))
    if not manifests:
        raise FormatError(f"no episode.json found under {root}")
    problems: list[str] = []
    episodes: list[Episode] = []
    seen: dict[str, Path] = {}
    for m in manifests:
        try:
            ep = Episode(**json.loads(m.read_text()))
        except json.JSONDecodeError as exc:
            problems.append(f"{m}: not valid JSON ({exc.msg}, line {exc.lineno})")
            continue
        except (ValidationError, TypeError) as exc:
            detail = exc.errors()[0] if isinstance(exc, ValidationError) else {"loc": (), "msg": str(exc)}
            where = ".".join(str(p) for p in detail["loc"]) or "manifest"
            problems.append(f"{m}: {where}: {detail['msg']}")
            continue
        if not ep.views:
            problems.append(f"{m}: no views")
            continue
        if ep.id in seen:  # outputs are written to <out>/<id>, so ids must be unique
            problems.append(f"{m}: episode id {ep.id!r} is also used by {seen[ep.id]}")
            continue
        seen[ep.id] = m
        if primary_camera:
            roles = [v.role for v in ep.views]
            if primary_camera not in roles:
                problems.append(f"{m}: no camera {primary_camera!r} (cameras: {', '.join(roles)})")
                continue
            for v in ep.views:
                v.is_primary = v.role == primary_camera
        episodes.append(ep)
    if problems:
        raise FormatError(problems_message(f"{root} is not a valid {NAME} dataset", problems))

    # Missing videos are a warning, not an error: the mock providers don't read video, so an
    # offline run still works. Video-based models fail on the first frame they can't read.
    missing = [f"{ep.id}: {v.uri}" for ep in episodes for v in ep.views
               if _is_local(v.uri) and not Path(v.uri).is_file()]
    warnings = []
    if missing:
        warnings.append(problems_message(
            f"{len(missing)} video file(s) not found; mock providers still run, models that read "
            "video will fail, and the export will have no videos", missing, limit=5))
    caps = Capabilities(
        format=NAME, has_video=not missing, has_actions=False, has_state=False, fps=None,
        cameras=tuple(sorted({v.role for ep in episodes for v in ep.views})),
    )
    source_root = str(root.resolve())
    for ep in episodes:
        ep.source = {"format": NAME, "dataset": source_root, "capabilities": caps.to_dict()}
    return Dataset(format=NAME, path=source_root, episodes=episodes, capabilities=caps,
                   primary_camera=primary_camera, warnings=warnings)
