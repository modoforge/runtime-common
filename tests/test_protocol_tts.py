from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modoforge_runtime_common import device as runtime_device
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_protocol.server import (
    ERROR_KEY, EXTRA_INFERENCE_ARGS, HEALTH_PATH, MODOFORGE_SECTION, READY, ServerError,
)
from modoforge_runtime_protocol.tts import (
    COMPLETED, COMPLETED_WITH_ERRORS, FAILED, RUNTIME_NAME_ENV, RUNTIME_PACKAGE_ENV,
    SPEECH_BATCHES_PATH, SPEECH_PATH, SpeechBatchItemResult, SpeechBatchRequest, SpeechBatchResult,
    SpeechItem, SpeechRequest, SpeechResult, voice_descriptor_error, voice_descriptor_line,
)
from modoforge_runtime_server_common.core.errors import InvalidRequestError
from modoforge_runtime_server_common.tts import schema
from modoforge_runtime_server_common.tts.router import create_tts_router
from modoforge_runtime_server_common.tts.server import create_app
from modoforge_runtime_server_common.tts.service import EngineSession


PARAMS = {
    "output": ParamSpec(key="output", description="", request_sources=("modoforge.output",)),
    "voice": ParamSpec(key="voice", description="", request_sources=("top.voice",), provider_arg="voice"),
    "language": ParamSpec(
        key="language", description="", request_sources=("modoforge.language",), provider_arg="language",
    ),
}


class RecordingProvider:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def preload(self, *, model, device, load_options) -> None:
        self.loaded = (model, device, dict(load_options))

    def synthesize(self, *, text, output, voice=None, language=None, extra_inference_args=None) -> None:
        self.calls.append({
            "text": text, "voice": voice, "language": language,
            "extra_inference_args": extra_inference_args,
        })
        Path(output).write_bytes(b"RIFF")


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RecordingProvider:
    provider = RecordingProvider()
    package = "demo_tts_runtime"
    modules = {
        package: types.ModuleType(package),
        f"{package}.providers": types.SimpleNamespace(get_tts_provider=lambda _name: provider),
        f"{package}.param": types.SimpleNamespace(PARAMS=PARAMS),
        f"{package}.device": types.SimpleNamespace(SUPPORTED_DEVICES=frozenset({"cpu"})),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime_device, "torch_devices", lambda: (False, False))
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, package)
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-demo")
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / "home"))
    return provider


def _client(tmp_path: Path) -> TestClient:
    session = EngineSession(provider_name="demo", model="org/model", device="cpu", load_options={})
    endpoint = {"transport": "tcp", "host": "127.0.0.1", "port": 8123, "socket_path": None}
    return TestClient(create_app(
        session, auth_token=None, state_file=tmp_path / "state.json", endpoint=endpoint,
        parent_pid=os.getpid(),
    ))


def test_request_schemas_carry_exactly_the_declared_fields() -> None:
    assert set(schema.SpeechRequest.model_fields) == set(SpeechRequest.__annotations__)
    assert set(schema.SpeechBatchItem.model_fields) == set(SpeechItem.__annotations__)
    assert set(schema.SpeechBatchRequest.model_fields) == set(SpeechBatchRequest.__annotations__)


def test_router_serves_the_declared_paths() -> None:
    assert {route.path for route in create_tts_router(None).routes} == {SPEECH_PATH, SPEECH_BATCHES_PATH}


def test_server_requires_the_declared_runtime_package_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUNTIME_PACKAGE_ENV, raising=False)

    with pytest.raises(InvalidRequestError, match=RUNTIME_PACKAGE_ENV):
        EngineSession(provider_name="demo", model="org/model", device="cpu", load_options={})


def test_speech_request_resolves_declared_sections_and_returns_the_declared_result(
    provider: RecordingProvider, tmp_path: Path,
) -> None:
    output = tmp_path / "out" / "speech.wav"
    request: SpeechRequest = {
        "model": "org/model",
        "input": "hello",
        "voice": "narrator",
        "extra_body": {MODOFORGE_SECTION: {
            "output": str(output), "language": "en", EXTRA_INFERENCE_ARGS: {"seed": 7},
        }},
    }

    with _client(tmp_path) as client:
        health = client.get(HEALTH_PATH).json()
        response = client.post(SPEECH_PATH, json=request)

    assert health["status"] == READY
    assert response.status_code == 200
    assert set(response.json()) == set(SpeechResult.__annotations__)
    assert response.json()["output"] == str(output)
    assert provider.calls == [{
        "text": "hello", "voice": "narrator", "language": "en", "extra_inference_args": {"seed": 7},
    }]


def test_speech_batch_returns_the_declared_result_for_completed_and_failed_items(
    provider: RecordingProvider, tmp_path: Path,
) -> None:
    request: SpeechBatchRequest = {
        "model": "org/model",
        "items": [
            {"custom_id": "0", "input": "hello", "extra_body": {MODOFORGE_SECTION: {
                "output": str(tmp_path / "0.wav"),
            }}},
            {"custom_id": "1", "input": "hello", "extra_body": {}},
        ],
    }

    with _client(tmp_path) as client:
        body = client.post(SPEECH_BATCHES_PATH, json=request).json()
        mismatch = client.post(SPEECH_BATCHES_PATH, json={**request, "model": "other"})

    completed, failed = body["items"]
    assert set(body) == set(SpeechBatchResult.__annotations__)
    assert body["status"] == COMPLETED_WITH_ERRORS
    assert (completed["custom_id"], completed["status"]) == ("0", COMPLETED)
    assert (failed["custom_id"], failed["status"]) == ("1", FAILED)
    assert set(completed) | set(failed) == set(SpeechBatchItemResult.__annotations__)
    assert set(failed["error"]) == set(ServerError.__annotations__)
    assert mismatch.status_code == 409
    assert set(mismatch.json()[ERROR_KEY]) == set(ServerError.__annotations__)


def test_voice_descriptor_needs_a_mode_and_an_args_object() -> None:
    assert voice_descriptor_error({"mode": "freeze-file", "model": None, "args": {}}) is None
    assert voice_descriptor_error({"args": {}}) == "missing string 'mode'"
    assert voice_descriptor_error({"mode": "", "args": {}}) == "missing string 'mode'"
    assert voice_descriptor_error({"mode": "freeze-file", "args": []}) == "missing object 'args'"


def test_voice_descriptor_line_keeps_runtime_fields_between_mode_and_args() -> None:
    assert voice_descriptor_line("freeze-file", {"voice-file": "voice.pt"}, model="org/model") == (
        '{"mode": "freeze-file", "model": "org/model", "args": {"voice-file": "voice.pt"}}\n'
    )
    assert voice_descriptor_line("freeze-file", {"text": "你好"}, **{"gpt-model": "/gpt.ckpt"}) == (
        '{"mode": "freeze-file", "gpt-model": "/gpt.ckpt", "args": {"text": "你好"}}\n'
    )
