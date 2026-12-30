"""Human-in-the-loop review backend abstraction.

Model output is a *pre-annotation*; a review backend lets a human verify/correct it and
approve (or reject). Backends are pluggable behind one interface, mirroring model providers:

  - auto                    : non-interactive auto-approve (tests / CI / offline)
  - local-ui                : loopback web UI (the grown-up m3_rate.html)
  - sagemaker-ground-truth  : cloud, pre-labels + QA consolidation (later)
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Protocol, runtime_checkable

from annotation.pipeline.orchestrator import AnnotationResult, SegmentAnnotation

_REWARD_FIELDS = ("outcome", "process")
_SEG_FIELDS = ("start_s", "end_s", "caption", "status")


@runtime_checkable
class ReviewBackend(Protocol):
    name: str
    def review(self, result: AnnotationResult) -> AnnotationResult: ...


def compute_edit_provenance(
    pre: list[SegmentAnnotation], post: list[SegmentAnnotation]
) -> list[dict]:
    """Per-segment {field: "model"|"human"} by comparing pre- vs post-review values (Req 11.4)."""
    prov: list[dict] = []
    for i, seg in enumerate(post):
        if i >= len(pre):
            # segment added by the human
            prov.append({f: "human" for f in (*_SEG_FIELDS, *(f"reward.{r}" for r in _REWARD_FIELDS))})
            continue
        before = pre[i]
        entry: dict = {}
        for f in _SEG_FIELDS:
            entry[f] = "human" if getattr(before, f) != getattr(seg, f) else "model"
        for r in _REWARD_FIELDS:
            entry[f"reward.{r}"] = "human" if before.reward.get(r) != seg.reward.get(r) else "model"
        prov.append(entry)
    return prov


def finalize(
    result: AnnotationResult,
    edited_segments: list[SegmentAnnotation],
    approved: bool,
    reject_reason: str | None = None,
) -> AnnotationResult:
    """Build the post-review result: apply edits, set stage, record edit provenance."""
    prov = compute_edit_provenance(result.segments, edited_segments)
    return replace(
        copy.deepcopy(result),
        segments=edited_segments,
        stage="approved" if approved else "rejected",
        approved=approved,
        reject_reason=reject_reason,
        edit_provenance=prov,
    )
