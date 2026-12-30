"""Window frame extraction against a real (generated) video. Skipped when ffmpeg is missing."""
import json
import shutil
import subprocess

import pytest

from annotation.preprocess.frames import MAX_FRAME_PIXELS, VideoWindowFrames
from annotation.preprocess.plan import plan_windows

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def _jpeg_size(data: bytes) -> tuple[int, int]:
    """Read (width, height) from a baseline or progressive JPEG's SOF marker."""
    assert data[:2] == b"\xff\xd8", "not a JPEG"
    i = 2
    while i < len(data):
        marker, length = data[i + 1], int.from_bytes(data[i + 2:i + 4], "big")
        if marker in (0xC0, 0xC2):
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + length
    raise AssertionError("no SOF marker")


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "long.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc2=size=1280x704:rate=24:duration=20", "-pix_fmt", "yuv420p",
                    str(path)], check=True, stdin=subprocess.DEVNULL)
    return str(path)


def _last_window(video):
    windows = plan_windows(20.0, 16, 12, 2, 4)   # w1: valid [10, 20), core [12, 20)
    return windows[1]


def test_frames_are_timed_and_capped(video):
    w = _last_window(video)
    frames = VideoWindowFrames(video, w).frames()
    assert len(frames) == 40                                   # 10 s at 4 Hz
    assert [t for t, _ in frames[:3]] == [10.0, 10.25, 10.5]
    width, height = _jpeg_size(frames[0][1])
    assert width * height <= MAX_FRAME_PIXELS
    assert abs(width / height - 1280 / 704) < 0.05            # aspect ratio kept


def test_contact_sheets_pack_frames_in_order(video):
    w = _last_window(video)
    sheets = VideoWindowFrames(video, w).contact_sheets()
    assert [len(s.times_s) for s in sheets] == [16, 16, 8]     # the partial last sheet is kept
    assert sheets[0].times_s[0] == 10.0 and sheets[-1].times_s[-1] == 19.75
    assert _jpeg_size(sheets[0].image) == (1280, 960)          # 4 x 320 by 4 x 240


def test_extraction_is_lazy_and_cached(video, monkeypatch):
    frames = VideoWindowFrames(video, _last_window(video))
    first = frames.frames()
    monkeypatch.setattr("annotation.preprocess.frames._ffmpeg",
                        lambda args: pytest.fail("frames should be cached"))
    assert frames.frames() is first


class WindowAwareBedrock:
    """Fake Bedrock that answers like a perfect model: it reads the window from the prompt and
    reports ground-truth actions clipped to it, with lo / ro flags. Everything else is real."""
    TRUTH = [(0.0, 7.0), (7.0, 19.0), (19.0, 33.0), (33.0, 40.0)]

    def __init__(self):
        self.image_counts = []

    def converse(self, **kwargs):
        import re
        content = kwargs["messages"][0]["content"]
        prompt = content[0]["text"]
        self.image_counts.append(len(content) - 1)
        vs, ve = map(float, re.search(r"window shows ([\d.]+)s to ([\d.]+)s", prompt).groups())
        cs, ce = map(float, re.search(r"overlap ([\d.]+)s to ([\d.]+)s", prompt).groups())
        segs = []
        for a, b in self.TRUTH:
            s, e = max(a, vs), min(b, ve)
            if e > s and min(e, ce) > max(s, cs):
                segs.append({"start_s": s, "end_s": e, "lo": a < vs, "ro": b > ve})
        return {"output": {"message": {"content": [{"text": json.dumps({"segments": segs})}]}}}


def test_bedrock_long_video_end_to_end(tmp_path):
    """40 s real video -> 4 windows -> real contact sheets -> fake model -> stitched segments."""
    import json as _json

    from annotation.pipeline.orchestrator import RunConfig, run_episode
    from annotation.providers.base import Episode
    from annotation.providers.registry import register
    from annotation.providers.bedrock import BedrockSegmenter

    path = tmp_path / "long.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc2=size=640x352:rate=24:duration=40", "-pix_fmt", "yuv420p",
                    str(path)], check=True, stdin=subprocess.DEVNULL)
    fake = WindowAwareBedrock()
    register("segmenter", "test-bedrock-fake", lambda **kw: BedrockSegmenter(client=fake))
    ep = Episode(id="long", instruction="stack the cups",
                 views=[{"role": "main", "uri": str(path), "is_primary": True}])
    res = run_episode(ep, RunConfig(segmentation="test-bedrock-fake"))
    assert res.error is None, res.error
    assert [(s.start_s, s.end_s) for s in res.segments] == WindowAwareBedrock.TRUTH
    assert res.preprocess["applied"] is True and res.preprocess["windows"] == 4
    assert res.preprocess["unresolved_boundaries"] == []
    # 14 s, 16 s, 16 s and 8 s windows at 4 Hz -> 56, 64, 64, 32 frames -> 4, 4, 4, 2 sheets
    assert sorted(fake.image_counts) == [2, 4, 4, 4]
    _json.dumps(res.preprocess)  # provenance must be JSON-serialisable


def test_missing_file_raises(tmp_path):
    w = plan_windows(20.0, 16, 12, 2, 4)[0]
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        VideoWindowFrames(str(tmp_path / "nope.mp4"), w).frames()
