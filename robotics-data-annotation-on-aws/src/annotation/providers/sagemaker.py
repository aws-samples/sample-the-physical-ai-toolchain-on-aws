"""Qwen-on-SageMaker providers — self-hosted custom models behind the standard interfaces.

A fine-tuned Qwen vision model is served as a SageMaker real-time endpoint; these providers sample
frames and call `invoke_endpoint`. The boto3 client and frame sampler are injectable, so they're
unit-tested offline with no endpoint and no ffmpeg.

Endpoint JSON contract (what the deployed Qwen container must honor):
  Segmenter  request : {"instruction": str, "images": [b64jpeg, ...]}
             response: {"segments": [{"start_s": float, "end_s": float}, ...]}
  Captioner  request : {"instruction": str, "images": [b64jpeg, ...]}
             response: {"caption": str, "status": "complete"|"partial"}
  Window     request : {"instruction": str, "images": [b64jpeg, ...],          (long videos)
                        "window": {"valid_start_s", "valid_end_s", "core_start_s", "core_end_s",
                                   "duration_s", "frame_times_s": [float, ...]}}
             response: {"segments": [{"start_s": float, "end_s": float, "lo": bool, "ro": bool}]}
             Times are episode seconds. Report actions overlapping the core; lo / ro mean the
             action continues past the window's left / right edge. An empty list is allowed.

Prerequisites for LIVE use (not needed for tests): a deployed SageMaker endpoint serving the
contract, credentials with sagemaker:InvokeEndpoint, and ffmpeg on PATH.
"""
from __future__ import annotations

import base64
import json
from typing import Any, Callable

from annotation.providers.base import Caption, Episode, Fragment, Segment, Window, WindowFrames
from annotation.providers.registry import register
from annotation.providers.segment_utils import normalize_segments
from annotation.providers.video import probe_duration, sample_frames

FrameSampler = Callable[[str, float, float, int], list[bytes]]


class _QwenEndpoint:
    def __init__(
        self,
        endpoint: str,
        region: str | None = None,
        client: Any | None = None,
        frame_sampler: FrameSampler | None = None,
        num_frames: int = 4,
    ):
        if not endpoint:
            raise ValueError("a SageMaker 'endpoint' name is required (set it in the run config)")
        self.endpoint = endpoint
        self.version = endpoint
        self._region = region
        self._client = client
        self._sampler: FrameSampler = frame_sampler or sample_frames
        self.num_frames = num_frames

    @property
    def client(self) -> Any:
        if self._client is None:  # lazy so boto3 isn't needed to import/register
            import boto3

            self._client = boto3.client("sagemaker-runtime", region_name=self._region)
        return self._client

    def _primary(self, ep: Episode):
        view = next((v for v in ep.views if v.is_primary), ep.views[0] if ep.views else None)
        if view is None:
            raise ValueError("episode has no views to sample frames from")
        return view

    def _invoke(self, images: list[bytes], instruction: str, window: dict | None = None) -> dict:
        payload = {
            "instruction": instruction,
            "images": [base64.b64encode(f).decode() for f in images],
        }
        if window is not None:
            payload["window"] = window
        resp = self.client.invoke_endpoint(
            EndpointName=self.endpoint,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload).encode(),
        )
        return json.loads(resp["Body"].read())


class SageMakerQwenSegmenter(_QwenEndpoint):
    name = "sagemaker:qwen"

    def segment(self, ep: Episode) -> list[Segment]:
        view = self._primary(ep)
        dur = probe_duration(view.uri) or 0.0
        frames = self._sampler(view.uri, 0.0, dur if dur > 0 else 1e9, self.num_frames)
        out = self._invoke(frames, ep.instruction or "")
        raw = [Segment(start_s=float(s["start_s"]), end_s=float(s["end_s"])) for s in out["segments"]]
        segs = normalize_segments(raw, dur)
        if not segs:
            raise ValueError("Qwen segmenter returned no usable segments")
        return segs


    def segment_window(self, ep: Episode, window: Window, frames: WindowFrames) -> list[Fragment]:
        timed = frames.frames()
        out = self._invoke([data for _, data in timed], ep.instruction or "", window={
            "valid_start_s": window.valid_start_s, "valid_end_s": window.valid_end_s,
            "core_start_s": window.core_start_s, "core_end_s": window.core_end_s,
            "duration_s": window.duration_s, "frame_times_s": [t for t, _ in timed],
        })
        return [
            Fragment(start_s=float(s["start_s"]), end_s=float(s["end_s"]),
                     lo=s.get("lo") is True, ro=s.get("ro") is True)
            for s in out.get("segments", [])
        ]


class SageMakerQwenCaptioner(_QwenEndpoint):
    name = "sagemaker:qwen"

    def caption(self, ep: Episode, seg: Segment) -> Caption:
        view = self._primary(ep)
        frames = self._sampler(view.uri, seg.start_s, seg.end_s, self.num_frames)
        out = self._invoke(frames, ep.instruction or "")
        return Caption(text=out["caption"].strip(), status=out.get("status", "complete"))


def register_sagemaker() -> None:
    register("segmenter", "sagemaker:qwen", SageMakerQwenSegmenter)
    register("captioner", "sagemaker:qwen", SageMakerQwenCaptioner)
