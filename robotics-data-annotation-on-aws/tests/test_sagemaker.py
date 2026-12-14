"""Qwen SageMaker provider tests — offline via a fake sagemaker-runtime client + fake sampler."""
import json

import annotation.providers  # noqa: F401
from annotation.providers.base import Caption, Episode, Segment
from annotation.providers.registry import available, get
from annotation.providers.sagemaker import SageMakerQwenCaptioner, SageMakerQwenSegmenter

from tests.conformance import check_captioner, check_segmenter


class _Body:
    def __init__(self, data: bytes):
        self._data = data

    def read(self):
        return self._data


class FakeSM:
    """Fake sagemaker-runtime; returns a canned JSON body from invoke_endpoint."""

    def __init__(self, response: dict):
        self.response = response
        self.calls = []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        return {"Body": _Body(json.dumps(self.response).encode())}


def fake_sampler(uri, start_s, end_s, n):
    return [f"jpeg-{i}".encode() for i in range(n)]


def _ep():
    return Episode(id="e", instruction="pick up the cube",
                   views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])


def test_registered():
    assert "sagemaker:qwen" in available("segmenter")
    assert "sagemaker:qwen" in available("captioner")


def test_segmenter_parses_segments():
    sm = FakeSM({"segments": [{"start_s": 0.0, "end_s": 1.0}, {"start_s": 1.0, "end_s": 2.5}]})
    seg = SageMakerQwenSegmenter(endpoint="ep", client=sm, frame_sampler=fake_sampler)
    out = seg.segment(_ep())
    assert [(s.start_s, s.end_s) for s in out] == [(0.0, 1.0), (1.0, 2.5)]
    assert sm.calls[0]["EndpointName"] == "ep"


def test_captioner_parses_caption():
    sm = FakeSM({"caption": "grasp the cube", "status": "complete"})
    cap = SageMakerQwenCaptioner(endpoint="ep", client=sm, frame_sampler=fake_sampler)
    out = cap.caption(_ep(), Segment(start_s=0.0, end_s=1.0))
    assert isinstance(out, Caption)
    assert out.text == "grasp the cube"


def test_missing_endpoint_raises():
    try:
        SageMakerQwenSegmenter(endpoint="", client=FakeSM({}), frame_sampler=fake_sampler)
    except ValueError as exc:
        assert "endpoint" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing endpoint")


def test_conformance():
    check_segmenter(SageMakerQwenSegmenter(
        endpoint="ep", frame_sampler=fake_sampler,
        client=FakeSM({"segments": [{"start_s": 0.0, "end_s": 1.0}]})))
    check_captioner(SageMakerQwenCaptioner(
        endpoint="ep", frame_sampler=fake_sampler,
        client=FakeSM({"caption": "do the thing", "status": "complete"})))


def test_opts_build_via_registry():
    p = get("segmenter", "sagemaker:qwen", {"endpoint": "my-ep", "num_frames": 8})
    assert p.endpoint == "my-ep"
    assert p.num_frames == 8
