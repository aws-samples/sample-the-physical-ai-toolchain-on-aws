"""Unit tests for simfoundry_ext/bedrock.py. They need Pillow and pytest, not AWS or a GPU:

    uv run --no-project --with pytest --with pillow pytest containers/simfoundry/tests -q
"""
from __future__ import annotations

import copy
import importlib.util
import io
import os
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

MODULE = Path(__file__).resolve().parents[1] / "simfoundry_ext" / "bedrock.py"


class FakeClient:
    """Stands in for boto3's bedrock-runtime client and records each converse call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def bedrock(monkeypatch):
    """Load bedrock.py with fake boto3/botocore modules, so no AWS SDK or credentials are needed."""
    holder = {}
    boto3 = types.ModuleType("boto3")
    boto3.client = lambda service, region_name=None, config=None: holder.setdefault(
        "client", FakeClient(holder.get("replies", [])))
    botocore = types.ModuleType("botocore")
    botocore_config = types.ModuleType("botocore.config")
    botocore_config.Config = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.config", botocore_config)
    for var in ("SIMFOUNDRY_VLM_BACKEND", "SIMFOUNDRY_BEDROCK_MODEL", "SIMFOUNDRY_BEDROCK_FAST_MODEL",
                "SIMFOUNDRY_BEDROCK_MAX_TOKENS", "SIMFOUNDRY_BEDROCK_REGION"):
        monkeypatch.delenv(var, raising=False)
    spec = importlib.util.spec_from_file_location("simfoundry_bedrock_under_test", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._holder = holder
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    return mod


def reply(text, stop="end_turn"):
    return {"output": {"message": {"content": [{"text": text}]}}, "stopReason": stop}


def test_enabled_only_for_bedrock_backend(bedrock, monkeypatch):
    assert not bedrock.bedrock_enabled()
    monkeypatch.setenv("SIMFOUNDRY_VLM_BACKEND", " Bedrock ")
    assert bedrock.bedrock_enabled()


def test_model_mapping_and_overrides(bedrock, monkeypatch):
    assert bedrock.bedrock_model_for("gemini-2.5-pro") == bedrock.DEFAULT_REASONING_MODEL
    assert bedrock.bedrock_model_for("gemini-2.5-flash") == bedrock.DEFAULT_FAST_MODEL
    monkeypatch.setenv("SIMFOUNDRY_BEDROCK_MODEL", "my.reasoning")
    monkeypatch.setenv("SIMFOUNDRY_BEDROCK_FAST_MODEL", "my.fast")
    assert bedrock.bedrock_model_for("gemini-2.5-pro") == "my.reasoning"
    assert bedrock.bedrock_model_for("gemini-2.5-flash-lite") == "my.fast"


def test_small_png_is_sent_as_is(bedrock, tmp_path):
    path = tmp_path / "small.png"
    Image.new("RGB", (64, 32), "red").save(path)
    block = bedrock.image_block(str(path))
    assert block["image"]["format"] == "png"
    assert block["image"]["source"]["bytes"] == path.read_bytes()


def test_large_image_is_downscaled(bedrock, tmp_path):
    path = tmp_path / "big.jpg"
    Image.new("RGB", (4000, 1000), "blue").save(path)
    block = bedrock.image_block(str(path))
    img = Image.open(io.BytesIO(block["image"]["source"]["bytes"]))
    assert block["image"]["format"] == "png"
    assert max(img.size) == bedrock.MAX_IMAGE_SIDE
    assert img.size[0] / img.size[1] == pytest.approx(4.0, rel=0.01)


def test_pil_image_is_encoded(bedrock):
    block = bedrock.image_block(Image.new("RGBA", (10, 10)))
    assert block["image"]["format"] == "png"


def test_call_for_gemini_returns_gemini_shaped_chunks(bedrock, tmp_path):
    bedrock._holder["replies"] = [reply("hello", "max_tokens")]
    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(path)
    chunks = bedrock.call_for_gemini("gemini-2.5-pro", ["TEXT"], "describe", [str(path)], 0, 3, False)
    assert chunks[0].text == "hello"
    assert chunks[0].candidates[0].finish_reason == "MAX_TOKENS"
    call = bedrock._holder["client"].calls[0]
    assert call["modelId"] == bedrock.DEFAULT_REASONING_MODEL
    content = call["messages"][0]["content"]
    assert "image" in content[0] and content[-1] == {"text": "describe"}
    assert call["inferenceConfig"] == {"maxTokens": bedrock.DEFAULT_MAX_TOKENS, "temperature": 0.0}


def test_image_models_are_refused(bedrock):
    with pytest.raises(NotImplementedError, match="flux"):
        bedrock.call_for_gemini("gemini-2.5-flash-image", ["TEXT", "IMAGE"], "edit", [], 0, 1, False)


def test_temperature_rejection_retries_without_it(bedrock):
    bedrock._holder["replies"] = [ValueError("temperature is not supported"), reply("ok")]
    text, stop = bedrock.BedrockConverse("m").converse("p")
    assert (text, stop) == ("ok", "end_turn")
    calls = bedrock._holder["client"].calls
    assert "temperature" in calls[0]["inferenceConfig"] and "temperature" not in calls[1]["inferenceConfig"]


def test_gives_up_after_retries(bedrock):
    bedrock._holder["replies"] = [RuntimeError("boom")] * 3
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        bedrock.BedrockConverse("m").converse("p", n_retries=3)


@pytest.mark.parametrize("text,expected", [
    ('Sure:\n```json\n{"a": [1, 2]}\n```\nDone.', {"a": [1, 2]}),
    ('The answer is [3, 4] as requested.', [3, 4]),
    ('{"x": 1} trailing {"y": 2}', {"x": 1}),
])
def test_parse_json_reply(bedrock, text, expected):
    assert bedrock.parse_json_reply(text) == expected


def test_parse_json_reply_without_json(bedrock):
    with pytest.raises(ValueError):
        bedrock.parse_json_reply("no json here")


def test_hooks_patch_names_the_modules():
    patch = (MODULE.parents[1] / "patches" / "simfoundry-hooks.patch").read_text()
    assert "from simfoundry.models import bedrock" in patch
    assert "from simfoundry.models.sam2_grounded import" in patch
    assert os.path.exists(MODULE.parent / "sam2_grounded.py")
