"""Bedrock GPT-6 captioner tests — fully offline via a fake Bedrock client + fake frame sampler."""
import annotation.providers  # noqa: F401  (registers providers)
from annotation.providers.base import Caption, Episode, Segment
from annotation.providers.bedrock import BedrockCaptioner, BedrockSegmenter
from annotation.providers.registry import available, get

from tests.conformance import check_segmenter

from tests.conformance import check_captioner


class FakeBedrock:
    """Stands in for boto3 bedrock-runtime; records calls, returns a canned Converse response."""

    def __init__(self, text="pick up the red cube"):
        self.text = text
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {"output": {"message": {"content": [{"text": self.text}]}}}


def fake_sampler(uri, start_s, end_s, n):
    return [f"jpeg-{i}".encode() for i in range(n)]


def _ep():
    return Episode(id="e", instruction="pick up the cube",
                   views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])


def test_registered():
    assert "bedrock:gpt-6" in available("captioner")


def test_returns_caption():
    cap = BedrockCaptioner(client=FakeBedrock(), frame_sampler=fake_sampler, num_frames=3)
    out = cap.caption(_ep(), Segment(start_s=0.0, end_s=2.0))
    assert isinstance(out, Caption)
    assert out.text == "pick up the red cube"
    assert out.status == "complete"


def test_request_shape():
    fake = FakeBedrock()
    cap = BedrockCaptioner(client=fake, frame_sampler=fake_sampler, num_frames=2, model_id="openai.gpt-6")
    cap.caption(Episode(id="e", instruction="stack the blocks",
                        views=[{"role": "main", "uri": "x.mp4", "is_primary": True}]),
                Segment(start_s=0.0, end_s=1.0))
    kw = fake.calls[0]
    assert kw["modelId"] == "openai.gpt-6"
    content = kw["messages"][0]["content"]
    assert sum(1 for b in content if "image" in b) == 2         # two frames sent
    assert any("text" in b and "stack the blocks" in b["text"] for b in content)


def test_no_views_raises():
    cap = BedrockCaptioner(client=FakeBedrock(), frame_sampler=fake_sampler)
    ep = Episode(id="e", instruction="x", views=[])
    try:
        cap.caption(ep, Segment(start_s=0.0, end_s=1.0))
    except ValueError as exc:
        assert "views" in str(exc)
    else:
        raise AssertionError("expected ValueError when episode has no views")


def test_conformance():
    check_captioner(BedrockCaptioner(client=FakeBedrock(), frame_sampler=fake_sampler))


def test_config_opts_reach_provider():
    # cleanup (a): per-task options from the run config build the provider (no env needed)
    p = get("captioner", "bedrock:gpt-6",
            {"model_id": "us.openai.gpt-6-sol", "num_frames": 3, "max_tokens": 1234})
    assert p.model_id == "us.openai.gpt-6-sol"
    assert p.num_frames == 3
    assert p.max_tokens == 1234


# ---- segmenter -----------------------------------------------------------------------------

def fake_timed_sampler(uri, start_s, end_s, n):
    return [(float(i), f"jpeg-{i}".encode()) for i in range(n)]


def test_segmenter_registered():
    assert "bedrock:gpt-6" in available("segmenter")


def test_segmenter_parses_json_segments():
    fb = FakeBedrock(text='{"segments":[{"start_s":0,"end_s":1.5},{"start_s":1.5,"end_s":3}]}')
    seg = BedrockSegmenter(client=fb, frame_sampler=fake_timed_sampler, num_frames=3)
    out = seg.segment(_ep())
    assert [(s.start_s, s.end_s) for s in out] == [(0.0, 1.5), (1.5, 3.0)]


def test_segmenter_tolerates_code_fences():
    fb = FakeBedrock(text='```json\n{"segments":[{"start_s":0,"end_s":2}]}\n```')
    seg = BedrockSegmenter(client=fb, frame_sampler=fake_timed_sampler, num_frames=2)
    assert len(seg.segment(_ep())) == 1


def test_segmenter_conformance():
    fb = FakeBedrock(text='{"segments":[{"start_s":0,"end_s":1}]}')
    check_segmenter(BedrockSegmenter(client=fb, frame_sampler=fake_timed_sampler))
