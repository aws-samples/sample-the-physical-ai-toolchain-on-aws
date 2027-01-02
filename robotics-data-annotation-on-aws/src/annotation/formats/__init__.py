"""Dataset formats: read episodes from an input format, write labels to an output format.

Inputs:  episode-json (episode.json + videos), lerobot (LeRobot v2, plain or GR00T flavour).
Outputs: lerobot, gr00t-lerobot.

An output format is only offered when the input can support it (see `availability`). The default
output keeps the input's own format: gr00t-lerobot for GR00T LeRobot input, lerobot otherwise.
"""
from __future__ import annotations

from pathlib import Path

from annotation.formats import episode_json, lerobot_in, lerobot_out
from annotation.formats.base import Capabilities, Dataset, FormatError

__all__ = ["INPUT_FORMATS", "OUTPUT_FORMATS", "Capabilities", "Dataset", "FormatError",
           "availability", "check_output", "default_output", "detect", "export", "open_dataset"]

_READERS = {episode_json.NAME: episode_json, lerobot_in.NAME: lerobot_in}
INPUT_FORMATS = tuple(_READERS)
OUTPUT_FORMATS = ("lerobot", "gr00t-lerobot")


def detect(path: Path) -> str:
    if not path.exists():
        raise FormatError(f"dataset path does not exist: {path}")
    matches = [name for name, reader in _READERS.items() if reader.detect(path)]
    if not matches:
        raise FormatError(
            f"could not tell the format of {path}: no episode.json files and no meta/info.json. "
            f"Pass --format ({', '.join(INPUT_FORMATS)}).")
    if len(matches) > 1:
        raise FormatError(f"{path} looks like more than one format ({', '.join(matches)}); pass --format")
    return matches[0]


def open_dataset(path: str | Path, fmt: str | None = None, primary_camera: str | None = None) -> Dataset:
    """Detect (or take) the input format and validate the dataset against it."""
    root = Path(path)
    name = fmt or detect(root)
    if name not in _READERS:
        raise FormatError(f"unknown input format {name!r}; expected one of {', '.join(INPUT_FORMATS)}")
    if not root.exists():
        raise FormatError(f"dataset path does not exist: {root}")
    if fmt and not _READERS[name].detect(root):
        hint = {"episode-json": "no episode.json files found",
                "lerobot": "no meta/info.json found"}[name]
        raise FormatError(f"{root} is not in {name} format: {hint}")
    return _READERS[name].load(root, primary_camera=primary_camera)


def availability(caps: Capabilities) -> dict[str, str | None]:
    """{output format: None if available, else the reason it isn't}."""
    gr00t_missing = []
    if caps.format != lerobot_in.NAME:
        gr00t_missing.append(f"the input ({caps.format}) has no actions or state")
    else:
        if not caps.has_actions:
            gr00t_missing.append("the input has no 'action' column")
        if not caps.has_state:
            gr00t_missing.append("the input has no 'observation.state' column")
        if not caps.gr00t_modality:
            gr00t_missing.append("the input has no meta/modality.json describing its state and actions")
    return {
        "lerobot": None,
        "gr00t-lerobot": "; ".join(gr00t_missing) or None,
    }


def default_output(caps: Capabilities) -> str:
    return "gr00t-lerobot" if availability(caps)["gr00t-lerobot"] is None else "lerobot"


def check_output(name: str, caps: Capabilities, what: str = "this dataset") -> None:
    if name not in OUTPUT_FORMATS:
        raise FormatError(f"unknown output format {name!r}; expected one of {', '.join(OUTPUT_FORMATS)}")
    reasons = availability(caps)
    if reasons[name] is not None:
        valid = ", ".join(n for n, r in reasons.items() if r is None)
        raise FormatError(f"output format {name!r} is not available for {what}: {reasons[name]}.\n"
                          f"Valid output formats: {valid}")


# Results annotated before formats existed carry no source; they were all episode-json.
_LEGACY = Capabilities(format=episode_json.NAME, has_video=False, has_actions=False,
                       has_state=False, fps=None, cameras=())


def _source_capabilities(results: list) -> Capabilities:
    sources = {(r.source or {}).get("dataset") for r in results}
    if len(sources) > 1:
        raise FormatError("these episodes come from different datasets ("
                          + ", ".join(sorted(str(s) for s in sources)) + "); export each dataset separately")
    first = results[0].source
    if not first:
        return _LEGACY
    if first["format"] == lerobot_in.NAME:
        # Re-read the source: it may have changed since `run` (for example a modality.json added).
        return lerobot_in.capabilities(Path(first["dataset"]))
    return Capabilities.from_dict(first["capabilities"])


def _check_out_dir(out: Path, results: list) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FormatError(f"output directory {out} is not empty; choose a new or empty directory")
    for r in results:
        src = (r.source or {}).get("dataset")
        if src and r.source.get("format") == lerobot_in.NAME:
            src_path, out_path = Path(src).resolve(), out.resolve()
            if out_path == src_path or src_path in out_path.parents:
                raise FormatError(f"output directory {out} is inside the source dataset {src}")


def export(results: list, out: str | Path, output_format: str | None = None,
           annotation_key: str = lerobot_out.DEFAULT_ANNOTATION_KEY, fps: float = 4.0) -> dict:
    """Write approved results as one dataset. Returns a report (path, episodes, frames, ...)."""
    from annotation.lerobot.export import export_lerobot_many
    from annotation.pipeline.orchestrator import is_exportable

    if not results:
        raise FormatError("no episodes to export")
    unapproved = [r.episode_id for r in results if not is_exportable(r)]
    if unapproved:
        raise FormatError(f"not approved, so not exportable: {', '.join(unapproved)}")
    caps = _source_capabilities(results)
    name = output_format or default_output(caps)
    check_output(name, caps, what=f"{caps.format} input")
    lerobot_out.check_annotation_key(annotation_key)
    out = Path(out)
    _check_out_dir(out, results)
    if caps.format == lerobot_in.NAME:
        report = lerobot_out.export_copy(results, out, gr00t=name == "gr00t-lerobot",
                                         annotation_key=annotation_key)
    else:
        report = export_lerobot_many(results, str(out), fps=fps)
    return {"output_format": name, "input_format": caps.format, **report}
