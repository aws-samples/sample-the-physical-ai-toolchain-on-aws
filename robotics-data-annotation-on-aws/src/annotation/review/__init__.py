"""Review backends: auto (CI/tests), local-ui (loopback web app), SMGT (later)."""
from annotation.review.auto import AutoApproveReview
from annotation.review.local_ui import LocalUIReview
from annotation.review.registry import register

register("auto", AutoApproveReview)
register("local-ui", LocalUIReview)
