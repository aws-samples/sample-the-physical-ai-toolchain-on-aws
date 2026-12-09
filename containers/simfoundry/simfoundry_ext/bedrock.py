# SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Claude on Amazon Bedrock as a drop-in for SimFoundry's text-only Gemini calls.

Set SIMFOUNDRY_VLM_BACKEND=bedrock and every `Gemini` instance whose model returns text sends its
prompt and images to the Bedrock Converse API instead. Configs and stage code keep their Gemini
model names. Pro models map to the reasoning model and Flash models to the fast one.

Image-generating Gemini models have no Bedrock equivalent here. Point those stages at `flux`.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from types import SimpleNamespace

from PIL import Image

BACKEND_ENV = "SIMFOUNDRY_VLM_BACKEND"
REASONING_MODEL_ENV = "SIMFOUNDRY_BEDROCK_MODEL"
FAST_MODEL_ENV = "SIMFOUNDRY_BEDROCK_FAST_MODEL"
REGION_ENV = "SIMFOUNDRY_BEDROCK_REGION"
MAX_TOKENS_ENV = "SIMFOUNDRY_BEDROCK_MAX_TOKENS"

DEFAULT_REASONING_MODEL = "us.anthropic.claude-opus-5-5"
DEFAULT_FAST_MODEL = "us.anthropic.claude-sonnet-5-5"
DEFAULT_MAX_TOKENS = 16000

# Bedrock rejects images over 3.75 MB or 8,000 px a side. Claude downsamples anything past
# about 1,568 px on the long side, so sending more only costs upload time.
MAX_IMAGE_BYTES = 3_750_000
MAX_IMAGE_SIDE = 1568
FORMATS = {"PNG": "png", "JPEG": "jpeg", "GIF": "gif", "WEBP": "webp"}

_STOP_REASONS = {"end_turn": "STOP", "stop_sequence": "STOP", "max_tokens": "MAX_TOKENS"}


def bedrock_enabled() -> bool:
    """Whether Gemini text calls go to Bedrock."""
    return os.environ.get(BACKEND_ENV, "").strip().lower() == "bedrock"


def bedrock_model_for(gemini_model: str) -> str:
    """The Bedrock model id that stands in for a Gemini model name."""
    if "flash" in gemini_model:
        return os.environ.get(FAST_MODEL_ENV) or DEFAULT_FAST_MODEL
    return os.environ.get(REASONING_MODEL_ENV) or DEFAULT_REASONING_MODEL


def image_block(image) -> dict:
    """A Converse image content block from a path or a PIL image, resized to Claude's limits."""
    img = image if isinstance(image, Image.Image) else Image.open(image)
    fmt = FORMATS.get(img.format or "")
    raw = None
    if fmt and max(img.size) <= MAX_IMAGE_SIDE and not isinstance(image, Image.Image):
        with open(image, "rb") as f:
            raw = f.read()
    if raw is None or len(raw) > MAX_IMAGE_BYTES:
        img = img.convert("RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB")
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw, fmt = buf.getvalue(), "png"
    return {"image": {"format": fmt, "source": {"bytes": raw}}}


class BedrockConverse:
    """A minimal Converse client: images then a text prompt in, the reply text out."""

    def __init__(self, model_id: str, region: str | None = None, max_tokens: int | None = None):
        import boto3
        from botocore.config import Config

        self.model_id = model_id
        self.max_tokens = int(max_tokens or os.environ.get(MAX_TOKENS_ENV) or DEFAULT_MAX_TOKENS)
        region = region or os.environ.get(REGION_ENV) or os.environ.get("AWS_REGION") or "us-west-2"
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(read_timeout=600, retries={"max_attempts": 8, "mode": "adaptive"}),
        )

    def converse(self, prompt: str, images=(), temperature: float | None = 0, n_retries: int = 3):
        """Send one user turn. Returns (text, stop_reason)."""
        content = [image_block(i) for i in images] + [{"text": prompt}]
        inference = {"maxTokens": self.max_tokens}
        if temperature is not None:
            inference["temperature"] = float(temperature)
        last_exc = None
        for attempt in range(n_retries):
            try:
                resp = self.client.converse(
                    modelId=self.model_id,
                    messages=[{"role": "user", "content": content}],
                    inferenceConfig=inference,
                )
                text = "".join(c.get("text", "") for c in resp["output"]["message"]["content"])
                return text, resp.get("stopReason", "end_turn")
            except Exception as e:  # noqa: BLE001 - botocore already retried throttling
                last_exc = e
                if "temperature" in str(e) and "temperature" in inference:
                    # Some Claude versions reject sampling parameters; retry without them.
                    inference.pop("temperature")
                    continue
                time.sleep(min(2 ** attempt * 5, 60))
        raise RuntimeError(f"Bedrock [{self.model_id}] failed after {n_retries} attempts: {last_exc}") from last_exc


_CLIENTS: dict[str, BedrockConverse] = {}


def client_for(model_id: str) -> BedrockConverse:
    if model_id not in _CLIENTS:
        _CLIENTS[model_id] = BedrockConverse(model_id)
    return _CLIENTS[model_id]


def call_for_gemini(gemini_model, modalities, prompt, image_paths, temperature, n_retries, print_results):
    """Answer a Gemini text call with Claude, in the chunk shape Gemini.get_result_text joins."""
    if "IMAGE" in modalities:
        raise NotImplementedError(
            f"{BACKEND_ENV}=bedrock can't stand in for the image model {gemini_model}. "
            "Set the stage's model to flux, for example s5_scene.removal_model=flux and s6_upsample.model=flux."
        )
    model_id = bedrock_model_for(gemini_model)
    t0 = time.time()
    text, stop = client_for(model_id).converse(prompt, image_paths, temperature=temperature, n_retries=n_retries)
    print(f"[bedrock] {gemini_model} -> {model_id}: {time.time() - t0:.1f}s, stop={stop}", flush=True)
    if print_results:
        print(text)
    chunk = SimpleNamespace(
        text=text,
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason=_STOP_REASONS.get(stop, stop.upper()))],
    )
    return [chunk]


def parse_json_reply(text: str):
    """The first JSON value in a reply, ignoring Markdown fences and surrounding prose."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = fenced.group(1) if fenced else text
    start = min((i for i in (body.find("["), body.find("{")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError(f"no JSON in reply: {text[:200]!r}")
    return json.JSONDecoder().raw_decode(body[start:])[0]
