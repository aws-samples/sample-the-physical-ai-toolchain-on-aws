"""Window segmentation in the Bedrock and SageMaker providers — offline, with fake clients/frames."""
import io
import json

import pytest

from annotation.preprocess.plan import plan_windows
from annotation.providers.base import ContactSheet, Episode, Fragment
from annotation.providers.bedrock import BedrockSegmenter
from annotation.providers.sagemaker import SageMakerQwenSegmenter

WINDOWS = plan_windows(42.0, 16, 12, 2, 4)   # w0 [0,14) ... w1 [10,26) core [12,24) ... w3 [34,42)


class FakeFrames:
    def __init__(self, window):
        self.window = window

    def frames(self):
        return [(self.window.valid_start_s + i / 4, f"frame-{i}".encode()) for i in range(6)]

    def contact_sheets(self):
        return [ContactSheet(image=b"sheet-0", times_s=[10.0, 13.75], cols=4, rows=4),
                ContactSheet(image=b"sheet-1", times_s=[14.0, 15.75], cols=4, rows=4)]


class FakeBedrock:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        content = [{"text": text}] if text is not None else [{"reasoningContent": {}}]
        return {"output": {"message": {"content": content}}, "stopReason": "end_turn"}


def _ep():
    return Episode(id="e", instruction="stack the cups",
                   views=[{"role": "main", "uri": "x.mp4", "is_primary": True}])


def _prompt_and_images(call):
    content = call["messages"][0]["content"]
    return content[0]["text"], [c["image"]["source"]["bytes"] for c in content[1:]]


def test_bedrock_window_sends_contact_sheets_and_parses_flags():
    fb = FakeBedrock('{"segments":[{"start_s":10,"end_s":15.5,"lo":true,"ro":false},'
                     '{"start_s":20,"end_s":26,"lo":false,"ro":true}]}')
    seg = BedrockSegmenter(client=fb)
    out = seg.segment_window(_ep(), WINDOWS[1], FakeFrames(WINDOWS[1]))
    assert out == [Fragment(start_s=10, end_s=15.5, lo=True), Fragment(start_s=20, end_s=26, ro=True)]
    prompt, images = _prompt_and_images(fb.calls[0])
    assert images == [b"sheet-0", b"sheet-1"]
    assert "10.00s to 26.00s" in prompt and "12.00s to 24.00s" in prompt
    assert "sheet 1: 10.00s to 13.75s" in prompt and "4x4 grid" in prompt
    assert "stack the cups" in prompt


def test_bedrock_window_frames_packing():
    fb = FakeBedrock('{"segments":[]}')
    seg = BedrockSegmenter(client=fb, window_packing="frames")
    seg.segment_window(_ep(), WINDOWS[1], FakeFrames(WINDOWS[1]))
    prompt, images = _prompt_and_images(fb.calls[0])
    assert images == [f"frame-{i}".encode() for i in range(6)]
    assert "10.00s, 10.25s" in prompt


def test_bedrock_prompt_mentions_continuation_only_where_possible():
    first, last = WINDOWS[0], WINDOWS[-1]
    for window, has_lo, has_ro in [(first, False, True), (WINDOWS[1], True, True), (last, True, False)]:
        fb = FakeBedrock('{"segments":[]}')
        BedrockSegmenter(client=fb).segment_window(_ep(), window, FakeFrames(window))
        prompt, _ = _prompt_and_images(fb.calls[0])
        assert ("lo to true" in prompt) == has_lo
        assert ("ro to true" in prompt) == has_ro


def test_bedrock_empty_window_is_valid_without_retry():
    fb = FakeBedrock('{"segments":[]}')
    assert BedrockSegmenter(client=fb).segment_window(_ep(), WINDOWS[1], FakeFrames(WINDOWS[1])) == []
    assert len(fb.calls) == 1


def test_bedrock_retries_unparsable_then_succeeds():
    fb = FakeBedrock(None, "no json here", '```json\n{"segments":[{"start_s":12,"end_s":14}]}\n```')
    out = BedrockSegmenter(client=fb).segment_window(_ep(), WINDOWS[1], FakeFrames(WINDOWS[1]))
    assert out == [Fragment(start_s=12, end_s=14)]
    assert len(fb.calls) == 3


def test_bedrock_gives_up_after_three_bad_answers():
    fb = FakeBedrock("still no json")
    with pytest.raises(ValueError, match="window 1"):
        BedrockSegmenter(client=fb).segment_window(_ep(), WINDOWS[1], FakeFrames(WINDOWS[1]))


def test_bedrock_flags_must_be_real_booleans():
    fb = FakeBedrock('{"segments":[{"start_s":12,"end_s":14,"lo":"true","ro":1}]}')
    out = BedrockSegmenter(client=fb).segment_window(_ep(), WINDOWS[1], FakeFrames(WINDOWS[1]))
    assert out == [Fragment(start_s=12, end_s=14)]


def test_bedrock_rejects_unknown_packing():
    with pytest.raises(ValueError, match="window_packing"):
        BedrockSegmenter(client=FakeBedrock("{}"), window_packing="video")


class FakeSageMaker:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        return {"Body": io.BytesIO(json.dumps(self.response).encode())}


def test_sagemaker_window_contract():
    fake = FakeSageMaker({"segments": [{"start_s": 11, "end_s": 26, "lo": False, "ro": True}]})
    seg = SageMakerQwenSegmenter(endpoint="qwen-seg", client=fake)
    out = seg.segment_window(_ep(), WINDOWS[1], FakeFrames(WINDOWS[1]))
    assert out == [Fragment(start_s=11, end_s=26, ro=True)]
    body = json.loads(fake.calls[0]["Body"])
    assert len(body["images"]) == 6
    assert body["window"] == {
        "valid_start_s": 10.0, "valid_end_s": 26.0, "core_start_s": 12.0, "core_end_s": 24.0,
        "duration_s": 42.0, "frame_times_s": [10.0, 10.25, 10.5, 10.75, 11.0, 11.25],
    }


def test_sagemaker_whole_video_request_unchanged():
    fake = FakeSageMaker({"segments": [{"start_s": 0, "end_s": 1}]})
    seg = SageMakerQwenSegmenter(endpoint="qwen-seg", client=fake,
                                 frame_sampler=lambda uri, s, e, n: [b"f"] * n)
    seg.segment(_ep())
    assert "window" not in json.loads(fake.calls[0]["Body"])
