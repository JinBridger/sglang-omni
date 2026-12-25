# SPDX-License-Identifier: Apache-2.0
"""HeartRender HTTP, score normalization and Template 13 prefill contracts."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import PreTrainedTokenizerFast

from sglang_omni.client.client import Client
from sglang_omni.client.types import SpeechResult
from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.heartmoe.config import (
    HeartMoEPipelineConfig,
    HeartRenderPipelineConfig,
)
from sglang_omni.models.heartmoe.heartrender import normalize_mabc
from sglang_omni.models.heartmoe.request import build_request
from sglang_omni.proto.request import StagePayload
from sglang_omni.sampling.seed import derive_sampling_seed
from sglang_omni.serve.openai_api import create_app

HEADER = (
    "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=120\n"
    "%%trk piano pan=center width=medium\n"
    "%%trk electric_bass pan=center width=narrow\nK:C\n"
)
VOCAL = 'V: Vocal\n"C"C4E4G4c4|\n'
SECTION = "% verse\n%%lyrics sing along now\n"
DRUMS = "%%drums -\n"
PIANO = "%%piano E8G8|\n"
BASS = "%%electric_bass C16|\n"
AGENT = HEADER + SECTION + VOCAL + DRUMS + BASS + PIANO
NATIVE = HEADER + SECTION + DRUMS + PIANO + BASS + VOCAL
ENDPOINT = "/v1/music/generate"


def test_variant_preserves_heartmoe_default(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["HeartMoEForConditionalGeneration"]})
    )
    normal = ConfigManager.from_model_path(str(tmp_path)).config
    render = ConfigManager.from_model_path(str(tmp_path), variant="heartrender").config
    assert type(normal) is HeartMoEPipelineConfig
    assert not normal.stage_named("heartmoe_ar").factory.render_mabc
    assert isinstance(render, HeartRenderPipelineConfig)
    assert render.stage_named("heartmoe_ar").factory.render_mabc


@pytest.fixture
def render_client() -> tuple[TestClient, AsyncMock, HeartRenderPipelineConfig]:
    backend = AsyncMock(spec=Client)
    backend.speech.return_value = SpeechResult(
        audio_bytes=b"RIFFtest", mime_type="audio/wav", format="wav"
    )
    pipeline = HeartRenderPipelineConfig(model_path="test")
    app = create_app(
        backend,
        architectures=[pipeline.architecture],
        max_speech_input_chars=pipeline.max_speech_input_chars,
        supported_speech_fields=pipeline.supported_speech_fields,
    )
    return TestClient(app), backend, pipeline


@pytest.fixture
def tokens() -> PreTrainedTokenizerFast:
    vocabulary = {char: i for i, char in enumerate(ByteLevel.alphabet())}
    tokenizer = Tokenizer(BPE(vocabulary, merges=[]))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokens = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
    tokens.add_tokens(["<|lyrics_start|>", "<|style_start|>"], special_tokens=True)
    return tokens


def test_render_only_score_to_waveform(
    render_client: tuple[TestClient, AsyncMock, HeartRenderPipelineConfig],
    tokens: PreTrainedTokenizerFast,
) -> None:
    client, backend, pipeline = render_client
    for invalid in (
        {"lyrics": "not a score"},
        {"mabc": AGENT, "instructions": "rock"},
        {"mabc": "a short song"},
        {"mabc": HEADER},
        {"mabc": AGENT.replace("sing", "<|music_audio_start|>")},
        {"mabc": AGENT, "style": "<|im_end|>"},
        {"mabc": AGENT, "style": {"genre": ["<|style_end|>"]}},
        {"mabc": AGENT, "style": ["pop"]},
        {"mabc": AGENT, "seed": -1},
        {"mabc": AGENT, "seed": 2**64},
        {"mabc": AGENT, "seed": True},
        {"mabc": AGENT, "max_duration": 0.079},
        {"mabc": AGENT, "max_duration": 600.01},
        {"mabc": AGENT, "max_duration": "30"},
        {"mabc": AGENT, "max_new_tokens": 10},
    ):
        assert client.post(ENDPOINT, json=invalid).status_code in (400, 422)
    backend.speech.assert_not_called()
    long_score = AGENT + ("% intro\n" + DRUMS + PIANO) * 150
    response = client.post(ENDPOINT, json={"mabc": long_score})
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content == b"RIFFtest"
    request = Client.build_omni_request(backend.speech.await_args.args[0])
    assert request.inputs == NATIVE + ("% intro\n" + DRUMS + PIANO) * 150
    assert normalize_mabc(request.inputs) == request.inputs
    payload = StagePayload(request_id="music", request=request, data={})
    factory = pipeline.stage_named("heartmoe_ar").factory
    state = build_request(
        payload, tokens, 16384, factory.max_abc_tokens, render_mabc=factory.render_mabc
    )
    prefix = state.req.origin_input_ids
    assert prefix[-2:] == [248071, 248072]
    assert prefix[prefix.index(248070) + 1 : -2] == tokens.encode(
        request.inputs, add_special_tokens=False
    )
    assert tokens.convert_tokens_to_ids("<|lyrics_start|>") not in prefix
    assert tokens.convert_tokens_to_ids("<|style_start|>") not in prefix
    assert "multi-track" in tokens.decode(prefix[: prefix.index(248070)])
    assert state.phase == "audio" and state.max_abc_tokens == 0
    assert state.max_new_tokens == 7500
    limited = build_request(payload, tokens, len(prefix) + 6, 4096, render_mabc=True)
    assert limited.req.sampling_params.max_new_tokens == 5
    with pytest.raises(ValueError, match="no room"):
        build_request(payload, tokens, len(prefix) + 1, 4096, render_mabc=True)


@pytest.mark.parametrize(
    ("style", "seed", "duration_seconds", "expected_frames"),
    [
        ({"genre": ["民谣"], "tempo_bpm": ["120"]}, 0, 16, 200),
        ('{"gender": ["female"]}', 42, 0.08, 1),
        ("acoustic pop", 2**64 - 1, 31.99, 399),
        ("  ", 7, 600, 7500),
    ],
)
def test_render_controls_reach_model(
    render_client: tuple[TestClient, AsyncMock, HeartRenderPipelineConfig],
    tokens: PreTrainedTokenizerFast,
    style: str | dict[str, list[str]],
    seed: int,
    duration_seconds: float,
    expected_frames: int,
) -> None:
    client, backend, pipeline = render_client
    response = client.post(
        ENDPOINT,
        json={
            "mabc": AGENT,
            "style": style,
            "seed": seed,
            "max_duration": duration_seconds,
        },
    )
    assert response.status_code == 200, response.text
    request = Client.build_omni_request(backend.speech.await_args.args[0])
    payload = StagePayload(request_id="music", request=request, data={})
    factory = pipeline.stage_named("heartmoe_ar").factory
    state = build_request(
        payload, tokens, 16384, factory.max_abc_tokens, render_mabc=factory.render_mabc
    )
    style_text = (
        json.dumps(style, ensure_ascii=False) if isinstance(style, dict) else style
    )
    style_line = (
        f"<|style_start|>{style_text}<|style_end|>\n" if style_text.strip() else ""
    )
    prefix = state.req.origin_input_ids
    prompt = tokens.decode(prefix[: prefix.index(248070)], skip_special_tokens=False)
    assert prompt.endswith(
        f"instrument tracks and drums).\n{style_line}<|im_end|>\n<|im_start|>assistant\n"
    )
    assert tokens.decode(prefix[prefix.index(248070) + 1 : -2]) == NATIVE
    assert state.sampling_seed == derive_sampling_seed("heartmoe", seed)
    assert state.options.max_new_tokens == expected_frames
    assert state.req.sampling_params.max_new_tokens == expected_frames
    limited = build_request(payload, tokens, len(prefix) + 3, 4096, render_mabc=True)
    assert limited.max_new_tokens == min(expected_frames, 2)


def test_heartmoe_still_uses_lyrics_and_cover_score() -> None:
    backend = AsyncMock(spec=Client)
    backend.speech.return_value = SpeechResult(
        audio_bytes=b"RIFFtest", mime_type="audio/wav", format="wav"
    )
    app = create_app(backend, architectures=[HeartMoEPipelineConfig.architecture])
    client = TestClient(app)
    assert client.post(ENDPOINT, json={"mabc": AGENT}).status_code in (400, 422)
    response = client.post(
        ENDPOINT, json={"lyrics": "sing", "task_type": "Cover", "score": VOCAL}
    )
    assert response.status_code == 200
    request = Client.build_omni_request(backend.speech.await_args.args[0])
    assert request.inputs == "sing"
    assert request.metadata["tts_params"]["ref_audio"] == VOCAL
