"""Auto-approve review backend.

Non-interactive: approves the model's pre-annotations unchanged. Keeps the pipeline runnable
offline and in CI (no human needed). It is the test/default backend, never a substitute for a
real human review in production.
"""
from __future__ import annotations

from annotation.pipeline.orchestrator import AnnotationResult
from annotation.review.base import finalize


class AutoApproveReview:
    name = "auto"

    def review(self, result: AnnotationResult) -> AnnotationResult:
        if result.error:  # don't approve a failed episode
            return result
        return finalize(result, result.segments, approved=True)
