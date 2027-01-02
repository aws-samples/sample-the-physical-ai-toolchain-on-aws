"""Write annotation results as LeRobot v2 (the toolchain's canonical format).

Phase 0 writes the metadata/sidecar structure and a JSON fallback; parquet/mp4 wiring comes
with the real importer. Layout mirrors LeRobot v2:

    <out>/
      meta/tasks.jsonl                 # captions as task/sub-task language
      meta/episodes.jsonl              # per-episode index + reward summary
      meta/modality.json               # action space + sensor layout (stub)
      meta/annotation_provenance.json  # provider name/version per field (Req 8.3, NFR5)
      data/<episode_id>.parquet        # numeric per-step incl. reward (TODO real parquet)
      videos/<episode_id>/<role>.mp4   # camera views (copied/linked from input)
"""
from __future__ import annotations

import json
from pathlib import Path

from annotation.pipeline.orchestrator import AnnotationResult

SCHEMA_VERSION = "lerobot_v2_annotation"


def write(result: AnnotationResult, out_dir: str) -> str:
    out = Path(out_dir)
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)

    # captions -> tasks.jsonl
    with (meta / "tasks.jsonl").open("w") as f:
        for i, seg in enumerate(result.segments):
            f.write(json.dumps({"task_index": i, "task": seg.caption,
                                "start_s": seg.start_s, "end_s": seg.end_s,
                                "status": seg.status}) + "\n")

    # episode index + reward summary
    outcomes = [s.reward.get("outcome") for s in result.segments if "outcome" in s.reward]
    with (meta / "episodes.jsonl").open("w") as f:
        f.write(json.dumps({
            "episode_id": result.episode_id,
            "num_segments": len(result.segments),
            "outcome_reward": outcomes[0] if outcomes else None,
            "stage": result.stage,
        }) + "\n")

    # provenance: which model produced each field, and which fields a human edited (Req 8.3, 11.4)
    (meta / "annotation_provenance.json").write_text(
        json.dumps({
            "schema_version": SCHEMA_VERSION,
            "providers": result.providers,
            "edit_provenance": result.edit_provenance,
            "preprocess": result.preprocess,
        }, indent=2)
    )

    # modality stub
    (meta / "modality.json").write_text(
        json.dumps({"note": "stub — real action/sensor layout added with the importer"}, indent=2)
    )

    # full result JSON (secondary/debug export + reload source for the review subcommand)
    (out / "annotation.json").write_text(
        json.dumps({
            "schema_version": SCHEMA_VERSION,
            "episode_id": result.episode_id,
            "stage": result.stage,
            "approved": result.approved,
            "reject_reason": result.reject_reason,
            "error": result.error,
            "providers": result.providers,
            "edit_provenance": result.edit_provenance,
            "views": result.views,
            "preprocess": result.preprocess,
            "source": result.source,
            "segments": [vars(s) for s in result.segments],
        }, indent=2)
    )
    return str(out)


def load(episode_dir: str) -> AnnotationResult:
    """Reload a written episode's annotation.json back into an AnnotationResult."""
    from annotation.pipeline.orchestrator import SegmentAnnotation

    d = json.loads((Path(episode_dir) / "annotation.json").read_text())
    segments = [SegmentAnnotation(**s) for s in d.get("segments", [])]
    return AnnotationResult(
        episode_id=d["episode_id"],
        segments=segments,
        providers=d.get("providers", {}),
        stage=d.get("stage", "review"),
        error=d.get("error"),
        approved=d.get("approved", False),
        reject_reason=d.get("reject_reason"),
        edit_provenance=d.get("edit_provenance", []),
        views=d.get("views", []),
        preprocess=d.get("preprocess"),
        source=d.get("source"),
    )
