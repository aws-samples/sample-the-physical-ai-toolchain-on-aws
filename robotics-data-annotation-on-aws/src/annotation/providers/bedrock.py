"""Bedrock GPT-6 captioner — the first real (cloud) model provider.

Implements the `Captioner` protocol by sending sampled video frames + the task instruction to an
OpenAI GPT-6 model on Amazon Bedrock (via the Converse API) and returning the action caption.

Auth is IAM in the caller's account (no OpenAI key). The boto3 client and frame sampler are
injectable so the provider is unit-tested without live AWS or ffmpeg.

Prerequisites for LIVE use (not needed for tests):
  - Enable model access for an `openai.gpt-6*` model in the Bedrock console.
  - Credentials/region with bedrock:InvokeModel on that model.
  - ffmpeg on PATH (for the default frame sampler).
Live calls incur per-token cost.
"""
from __future__ import annotations

import os
from typing import Any, Callable

import json
import re

from annotation.providers.base import Caption, Episode, Fragment, Segment, Window, WindowFrames
from annotation.providers.registry import register
from annotation.providers.segment_utils import normalize_segments
from annotation.providers.video import probe_duration, sample_frames, sample_frames_with_times

FrameSampler = Callable[[str, float, float, int], list[bytes]]
TimedFrameSampler = Callable[[str, float, float, int], list[tuple[float, bytes]]]


class BedrockCaptioner:
    name = "bedrock:gpt-6"

    # On-demand invocation usually needs a region inference-profile id, hence the `us.` prefix.
    DEFAULT_MODEL_ID = "us.openai.gpt-6-astra"

    def __init__(
        self,
        model_id: str | None = None,       # env: BEDROCK_MODEL_ID (e.g. us.openai.gpt-6-sol)
        region: str | None = None,
        client: Any | None = None,
        frame_sampler: FrameSampler | None = None,
        num_frames: int | None = None,     # env: BEDROCK_NUM_FRAMES
        max_tokens: int | None = None,     # env: BEDROCK_MAX_TOKENS
    ):
        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", self.DEFAULT_MODEL_ID)
        self.version = self.model_id
        self._region = region
        self._client = client
        self._sampler: FrameSampler = frame_sampler or sample_frames
        self.num_frames = num_frames if num_frames is not None else int(os.getenv("BEDROCK_NUM_FRAMES", "4"))
        # GPT-6 is a reasoning model: reasoning tokens count against maxTokens, so a short caption
        # still needs headroom or the budget is spent before any text block is emitted.
        self.max_tokens = max_tokens if max_tokens is not None else int(os.getenv("BEDROCK_MAX_TOKENS", "2000"))

    @property
    def client(self) -> Any:
        if self._client is None:  # lazy so boto3 isn't required to import/register this module
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=self._region)
        return self._client

    def _prompt(self, ep: Episode) -> str:
        task = ep.instruction or "a manipulation task"
        return (
            f"These frames are a short clip from a robot or human performing: {task}. "
            "Describe the single action in this clip as a short imperative instruction "
            "(for example, 'pick up the red cube'). Reply with only the instruction."
        )

    def caption(self, ep: Episode, seg: Segment) -> Caption:
        view = next((v for v in ep.views if v.is_primary), ep.views[0] if ep.views else None)
        if view is None:
            raise ValueError("episode has no views to sample frames from")
        frames = self._sampler(view.uri, seg.start_s, seg.end_s, self.num_frames)

        content: list[dict] = [{"text": self._prompt(ep)}]
        for fr in frames:
            content.append({"image": {"format": "jpeg", "source": {"bytes": fr}}})

        messages = [{"role": "user", "content": content}]
        # A reasoning model occasionally spends the turn on reasoning and emits no text block;
        # retry a couple of times before giving up.
        last_stop = None
        for _ in range(3):
            resp = self.client.converse(
                modelId=self.model_id,
                messages=messages,
                inferenceConfig={"maxTokens": self.max_tokens},  # GPT-6 rejects the temperature field
            )
            text = self._extract_text(resp)
            if text and text.strip():
                return Caption(text=text.strip(), status="complete")
            last_stop = resp.get("stopReason")
        raise ValueError(
            f"Bedrock returned no text after retries (last stopReason={last_stop}); "
            "try a higher BEDROCK_MAX_TOKENS"
        )

    @staticmethod
    def _extract_text(resp: dict) -> str | None:
        # Bedrock Converse response: output.message.content[] may hold reasoningContent + text
        for block in resp["output"]["message"]["content"]:
            if "text" in block:
                return block["text"]
        return None


class BedrockSegmenter:
    """GPT-6 proposes action intervals over the whole episode.

    Samples timestamped frames spanning the clip, tells the model each frame's time, and asks for
    a JSON list of action segments. Client/sampler injectable for offline tests.
    """

    name = "bedrock:gpt-6"
    DEFAULT_MODEL_ID = "us.openai.gpt-6-astra"

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
        client: Any | None = None,
        frame_sampler: TimedFrameSampler | None = None,
        num_frames: int | None = None,
        max_tokens: int | None = None,
        window_packing: str = "contact_sheet",
    ):
        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", self.DEFAULT_MODEL_ID)
        self.version = self.model_id
        self._region = region
        self._client = client
        self._sampler: TimedFrameSampler = frame_sampler or sample_frames_with_times
        self.num_frames = num_frames if num_frames is not None else int(os.getenv("BEDROCK_SEG_NUM_FRAMES", "8"))
        self.max_tokens = max_tokens if max_tokens is not None else int(os.getenv("BEDROCK_MAX_TOKENS", "3000"))
        # Long-video windows: send contact sheets (a few grid images) or every frame separately.
        # Sheets keep a 16 s window at 4 Hz to 4 images instead of 64.
        if window_packing not in ("contact_sheet", "frames"):
            raise ValueError("window_packing must be 'contact_sheet' or 'frames'")
        self.window_packing = window_packing

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=self._region)
        return self._client

    def segment(self, ep: Episode) -> list[Segment]:
        view = next((v for v in ep.views if v.is_primary), ep.views[0] if ep.views else None)
        if view is None:
            raise ValueError("episode has no views to sample frames from")
        dur = probe_duration(view.uri) or 0.0
        timed = self._sampler(view.uri, 0.0, dur if dur > 0 else 1e9, self.num_frames)

        task = ep.instruction or "a manipulation task"
        times = ", ".join(f"{t:.2f}s" for t, _ in timed)
        prompt = (
            f"These {len(timed)} frames are sampled from a {dur:.1f}s video of a robot or human "
            f"performing: {task}. The frames are at these timestamps in order: {times}. "
            "Divide the video into consecutive action segments. Return ONLY JSON of the form "
            '{"segments":[{"start_s":0.0,"end_s":1.2},...]} covering the clip in order.'
        )
        content: list[dict] = [{"text": prompt}]
        for _, fr in timed:
            content.append({"image": {"format": "jpeg", "source": {"bytes": fr}}})

        messages = [{"role": "user", "content": content}]
        last_stop = None
        for _ in range(3):
            resp = self.client.converse(
                modelId=self.model_id, messages=messages,
                inferenceConfig={"maxTokens": self.max_tokens},
            )
            text = BedrockCaptioner._extract_text(resp)
            if text and text.strip():
                segs = normalize_segments(self._parse_segments(text, dur), dur)
                if segs:
                    return segs
            last_stop = resp.get("stopReason")
        raise ValueError(
            f"Bedrock segmenter returned no usable segments (last stopReason={last_stop}); "
            "try a higher BEDROCK_MAX_TOKENS"
        )

    # ---- long-video preprocessing: one window at a time --------------------------------------

    def _window_prompt(self, ep: Episode, w: Window, image_desc: str) -> str:
        task = ep.instruction or "a manipulation task"
        lines = [
            f"You are labelling one window of a longer video. The full video is {w.duration_s:.1f}s "
            f"of a robot or human performing: {task}. This window shows {w.valid_start_s:.2f}s to "
            f"{w.valid_end_s:.2f}s. {image_desc}",
            "Find the distinct manipulation actions. Picking something up and putting it down are "
            "separate actions when both are visible, and so is handing an object from one hand to "
            "the other. Small contacts, adjustments and pauses that belong to the same ongoing "
            "action are not new actions.",
            f"Report only actions that overlap {w.core_start_s:.2f}s to {w.core_end_s:.2f}s; the "
            "rest of the window is context. Use absolute times in seconds.",
        ]
        if w.valid_start_s > 0:
            lines.append(f"If an action is already under way at {w.valid_start_s:.2f}s, set its "
                         f"start_s to {w.valid_start_s:.2f} and lo to true.")
        if w.valid_end_s < w.duration_s:
            lines.append(f"If an action is still under way at {w.valid_end_s:.2f}s, set its "
                         f"end_s to {w.valid_end_s:.2f} and ro to true.")
        lines.append('Otherwise lo and ro are false. Return ONLY JSON of the form '
                     '{"segments":[{"start_s":12.0,"end_s":15.5,"lo":false,"ro":false}]}, or '
                     '{"segments":[]} if no action overlaps that range.')
        return "\n".join(lines)

    def segment_window(self, ep: Episode, window: Window, frames: WindowFrames) -> list[Fragment]:
        if self.window_packing == "contact_sheet":
            sheets = frames.contact_sheets()
            images = [s.image for s in sheets]
            ranges = "; ".join(f"sheet {i + 1}: {s.times_s[0]:.2f}s to {s.times_s[-1]:.2f}s"
                               for i, s in enumerate(sheets))
            desc = (f"The {len(images)} images are contact sheets. Each is a "
                    f"{sheets[0].cols}x{sheets[0].rows} grid of frames read left to right, top to "
                    f"bottom, one frame every {1 / window.sample_hz:.2f}s ({ranges}).")
        else:
            timed = frames.frames()
            images = [data for _, data in timed]
            desc = (f"The {len(images)} images are frames at these times, in order: "
                    + ", ".join(f"{t:.2f}s" for t, _ in timed) + ".")
        content: list[dict] = [{"text": self._window_prompt(ep, window, desc)}]
        content += [{"image": {"format": "jpeg", "source": {"bytes": img}}} for img in images]
        messages = [{"role": "user", "content": content}]
        last_stop = None
        for _ in range(3):
            resp = self.client.converse(
                modelId=self.model_id, messages=messages,
                inferenceConfig={"maxTokens": self.max_tokens},
            )
            text = BedrockCaptioner._extract_text(resp)
            fragments = self._parse_fragments(text) if text else None
            if fragments is not None:
                return fragments  # an empty list is a valid answer for a quiet window
            last_stop = resp.get("stopReason")
        raise ValueError(
            f"Bedrock segmenter returned no parsable JSON for window {window.index} "
            f"(last stopReason={last_stop}); try a higher BEDROCK_MAX_TOKENS"
        )

    @staticmethod
    def _parse_fragments(text: str) -> list[Fragment] | None:
        """Parse window output; None means unparsable (retry), [] means no actions."""
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            return None
        out: list[Fragment] = []
        for s in data["segments"]:
            try:
                start, end = float(s["start_s"]), float(s["end_s"])
            except (KeyError, TypeError, ValueError):
                continue
            if end > start:
                out.append(Fragment(start_s=start, end_s=end,
                                    lo=s.get("lo") is True, ro=s.get("ro") is True))
        return out

    @staticmethod
    def _parse_segments(text: str, dur: float) -> list[Segment]:
        match = re.search(r"\{.*\}", text, re.DOTALL)  # tolerate code fences / prose around JSON
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
        out: list[Segment] = []
        for s in data.get("segments", []):
            try:
                start = max(0.0, float(s["start_s"]))
                end = float(s["end_s"])
            except (KeyError, TypeError, ValueError):
                continue
            if dur > 0:
                end = min(end, dur)
            if end > start:
                out.append(Segment(start_s=round(start, 3), end_s=round(end, 3)))
        return out


def register_bedrock() -> None:
    # The classes are generic Bedrock Converse providers; model_id picks the actual model
    # (GPT-6, Qwen-VL, etc). Registered under a neutral "bedrock" name plus the gpt-6 alias.
    register("captioner", "bedrock", BedrockCaptioner)
    register("segmenter", "bedrock", BedrockSegmenter)
    register("captioner", "bedrock:gpt-6", BedrockCaptioner)
    register("segmenter", "bedrock:gpt-6", BedrockSegmenter)
