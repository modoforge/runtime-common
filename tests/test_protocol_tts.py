"""Protocol and HTTP server contracts for the shared TTS server."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from modoforge_runtime_common import device as runtime_device
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_protocol.server import (
    ERROR_KEY,
    EXTRA_INFERENCE_ARGS,
    HEALTH_PATH,
    MODEL_PATH,
    MODOFORGE_SECTION,
    READY,
    SHUTDOWN_PATH,
    ServerError,
)
from modoforge_runtime_protocol.tts import (
    COMPLETED,
    COMPLETED_WITH_ERRORS,
    FAILED,
    RUNTIME_NAME_ENV,
    RUNTIME_PACKAGE_ENV,
    SPEECH_BATCHES_PATH,
    SPEECH_PATH,
    SpeechBatchItemResult,
    SpeechBatchRequest,
    SpeechBatchResult,
    SpeechItem,
    SpeechRequest,
    SpeechResult,
    voice_descriptor_error,
    voice_descriptor_line,
)
from modoforge_runtime_server_common.core.errors import InvalidRequestError
from modoforge_runtime_server_common.tts import schema
from modoforge_runtime_server_common.tts.device import resolve_dtype
from modoforge_runtime_server_common.tts.router import create_tts_router
from modoforge_runtime_server_common.tts.server import create_app
from modoforge_runtime_server_common.tts.service import EngineSession

COMMON_SRC = Path(__file__).resolve().parents[1] / "src"

PARAMS = {
    "output": ParamSpec(key="output", description="", request_sources=("modoforge.output",)),
    "voice": ParamSpec(key="voice", description="", request_sources=("top.voice",), provider_arg="voice"),
    "language": ParamSpec(
        key="language", description="", request_sources=("modoforge.language",), provider_arg="language",
    ),
    "startup-only": ParamSpec(
        key="startup-only",
        description="",
        request_sources=("load_options.startup_only",),
        engine_options_key="startup_only",
    ),
}


def _wire_demo_runtime(
    monkeypatch: pytest.MonkeyPatch,
    package: str,
    provider_instance: Any,
    *,
    supported_devices: frozenset[str] = frozenset({"cpu"}),
) -> None:
    modules = {
        package: types.ModuleType(package),
        f"{package}.providers": types.SimpleNamespace(get_tts_provider=lambda _name: provider_instance),
        f"{package}.param": types.SimpleNamespace(PARAMS=PARAMS),
        f"{package}.device": types.SimpleNamespace(SUPPORTED_DEVICES=supported_devices),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime_device, "torch_devices", lambda: (False, False))
    monkeypatch.setenv(RUNTIME_PACKAGE_ENV, package)
    monkeypatch.setenv(RUNTIME_NAME_ENV, "tts-demo")


class RecordingProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def preload(self, *, model, device, load_options) -> None:
        self.loaded = (model, device, dict(load_options))

    def synthesize(self, *, text, output, voice=None, language=None, extra_inference_args=None) -> None:
        self.calls.append({
            "text": text,
            "voice": voice,
            "language": language,
            "extra_inference_args": extra_inference_args,
        })
        Path(output).write_bytes(b"RIFF")


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> RecordingProvider:
    instance = RecordingProvider()
    _wire_demo_runtime(monkeypatch, "demo_tts_runtime", instance)
    return instance


def _client(
    tmp_path: Path,
    *,
    auth_token: str | None = None,
    shutdown_thread_factory: Any | None = None,
) -> tuple[TestClient, Path, dict[str, Any]]:
    session = EngineSession(provider_name="demo", model="org/model", device="cpu", load_options={})
    endpoint = {"transport": "tcp", "host": "127.0.0.1", "port": 8123, "socket_path": None}
    state_file = tmp_path / "state.json"
    kwargs: dict[str, Any] = {}
    if shutdown_thread_factory is not None:
        kwargs["shutdown_thread_factory"] = shutdown_thread_factory
    app = create_app(
        session,
        auth_token=auth_token,
        state_file=state_file,
        endpoint=endpoint,
        parent_pid=os.getpid(),
        **kwargs,
    )
    return TestClient(app, raise_server_exceptions=False), state_file, endpoint


def test_tts_server_import_does_not_load_web_stack() -> None:
    code = (
        "import sys\n"
        "import modoforge_runtime_server_common.tts.server\n"
        "web = {'fastapi', 'uvicorn', 'pydantic', 'anyio', 'starlette'}\n"
        "print(sorted(web & set(sys.modules)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(COMMON_SRC)},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.strip() == "[]"


def test_request_schemas_carry_exactly_the_declared_fields() -> None:
    assert set(schema.SpeechRequest.model_fields) == set(SpeechRequest.__annotations__)
    assert set(schema.SpeechBatchItem.model_fields) == set(SpeechItem.__annotations__)
    assert set(schema.SpeechBatchRequest.model_fields) == set(SpeechBatchRequest.__annotations__)


def test_router_serves_the_declared_paths(provider: RecordingProvider) -> None:
    del provider
    session = EngineSession(provider_name="demo", model="org/model", device="cpu", load_options={})
    assert {route.path for route in create_tts_router(session).routes} == {SPEECH_PATH, SPEECH_BATCHES_PATH}


def test_server_requires_the_declared_runtime_package_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUNTIME_PACKAGE_ENV, raising=False)

    with pytest.raises(InvalidRequestError, match=RUNTIME_PACKAGE_ENV):
        EngineSession(provider_name="demo", model="org/model", device="cpu", load_options={})


def test_speech_request_resolves_declared_sections_binary_and_errors(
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

    client, state_file, endpoint = _client(tmp_path)
    with client:
        health = client.get(HEALTH_PATH)
        model = client.get(MODEL_PATH)
        mapped = client.post(SPEECH_PATH, json=request)
        binary = client.post(SPEECH_PATH, json={"model": "org/model", "input": "hello"})
        empty = client.post(SPEECH_PATH, json={"model": "org/model", "input": " "})
        mismatch = client.post(SPEECH_PATH, json={"model": "other/model", "input": "hello"})
        unknown = client.post(SPEECH_PATH, json={"model": "org/model", "input": "hello", "unknown": 1})

    assert health.status_code == 200
    assert health.json()["status"] == READY
    assert model.status_code == 200
    assert model.json()["model"] == "org/model"

    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["status"] == READY
    assert state["endpoint"] == endpoint
    assert isinstance(state["pid"], int)

    assert mapped.status_code == 200
    assert set(mapped.json()) == set(SpeechResult.__annotations__)
    assert mapped.json()["output"] == str(output)

    assert binary.status_code == 200
    assert binary.content == b"RIFF"
    assert binary.headers["content-type"] == "audio/wav"

    assert empty.status_code == 400
    assert empty.json()[ERROR_KEY]["code"] == "invalid_argument"
    assert mismatch.status_code == 409
    assert mismatch.json()[ERROR_KEY]["code"] == "model_mismatch"
    assert unknown.status_code == 422
    assert unknown.json()["detail"][0]["type"] == "extra_forbidden"

    assert provider.calls[0] == {
        "text": "hello", "voice": "narrator", "language": "en", "extra_inference_args": {"seed": 7},
    }


def test_speech_batch_returns_declared_result_and_rejects_empty_items(
    provider: RecordingProvider, tmp_path: Path,
) -> None:
    del provider
    request: SpeechBatchRequest = {
        "model": "org/model",
        "items": [
            {"custom_id": "0", "input": "hello", "extra_body": {MODOFORGE_SECTION: {
                "output": str(tmp_path / "0.wav"),
            }}},
            {"custom_id": "1", "input": "hello", "extra_body": {}},
        ],
    }

    client, _state_file, _endpoint = _client(tmp_path)
    with client:
        body = client.post(SPEECH_BATCHES_PATH, json=request).json()
        empty = client.post(SPEECH_BATCHES_PATH, json={"model": "org/model", "items": []})
        mismatch = client.post(SPEECH_BATCHES_PATH, json={**request, "model": "other"})

    completed, failed = body["items"]
    assert set(body) == set(SpeechBatchResult.__annotations__)
    assert body["status"] == COMPLETED_WITH_ERRORS
    assert (completed["custom_id"], completed["status"]) == ("0", COMPLETED)
    assert (failed["custom_id"], failed["status"]) == ("1", FAILED)
    assert set(completed) | set(failed) == set(SpeechBatchItemResult.__annotations__)
    assert set(failed["error"]) == set(ServerError.__annotations__)
    assert empty.status_code == 400
    assert empty.json()[ERROR_KEY]["code"] == "invalid_argument"
    assert mismatch.status_code == 409
    assert set(mismatch.json()[ERROR_KEY]) == set(ServerError.__annotations__)


def test_auth_applies_to_control_and_data_routes(
    provider: RecordingProvider, tmp_path: Path,
) -> None:
    del provider
    started: list[bool] = []

    class _NoopThread:
        def __init__(self, *, target, daemon: bool) -> None:
            del target
            self.daemon = daemon

        def start(self) -> None:
            started.append(self.daemon)

    client, _state_file, _endpoint = _client(
        tmp_path, auth_token="secret", shutdown_thread_factory=_NoopThread,
    )
    ok_headers = {"Authorization": "Bearer secret"}
    bad_headers = {"Authorization": "Bearer wrong"}
    speech_payload = {"model": "org/model", "input": "hello"}
    batch_payload = {
        "model": "org/model",
        "items": [{"custom_id": "0", "input": "hello", "extra_body": {MODOFORGE_SECTION: {"output": str(tmp_path / "0.wav")}}}],
    }

    with client:
        for method, path, body in (
            ("GET", HEALTH_PATH, None),
            ("GET", MODEL_PATH, None),
            ("POST", SPEECH_PATH, speech_payload),
            ("POST", SPEECH_BATCHES_PATH, batch_payload),
            ("POST", SHUTDOWN_PATH, None),
        ):
            missing = client.request(method, path, json=body)
            wrong = client.request(method, path, json=body, headers=bad_headers)
            allowed = client.request(method, path, json=body, headers=ok_headers)
            assert missing.status_code == 401
            assert missing.json()[ERROR_KEY]["code"] == "unauthorized"
            assert wrong.status_code == 401
            assert allowed.status_code == 200

    assert started == [True]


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


def test_tts_device_dtype_and_session_device_validation(
    provider: RecordingProvider, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert resolve_dtype(None, "cuda:1") == "bfloat16"
    assert resolve_dtype("auto", "cpu") == "float32"
    assert resolve_dtype("float16", "cpu") == "float16"

    monkeypatch.setattr(runtime_device, "torch_devices", lambda: (True, False))
    with pytest.raises(ValueError, match="unsupported device 'cuda'"):
        EngineSession(provider_name="demo", model="org/model", device="cuda", load_options={})

    EngineSession(
        provider_name="demo",
        model="org/model",
        device="cpu",
        load_options={"dtype": "auto"},
    )
    assert provider.loaded == ("org/model", "cpu", {"dtype": "float32"})


def test_tts_session_micro_batches_audits_and_cleans_partial_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class BatchProvider:
        def __init__(self) -> None:
            self.batch_calls: list[list[str]] = []
            self.scalar_calls: list[str] = []

        def preload(self, *, model, device, load_options) -> None:
            self.loaded = (model, device, dict(load_options))

        def synthesize(self, *, text, output, voice=None, language=None, extra_inference_args=None) -> None:
            self.scalar_calls.append(str(text))
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_bytes(b"RIFF")

        def synthesize_batch(self, *, items) -> None:
            self.batch_calls.append([str(item["text"]) for item in items])
            for item in items:
                Path(item["output"]).parent.mkdir(parents=True, exist_ok=True)
                Path(item["output"]).write_bytes(b"RIFF")

    batch_provider = BatchProvider()
    package = "demo_batch_tts"
    _wire_demo_runtime(monkeypatch, package, batch_provider)
    modoforge_home = tmp_path / "home"
    monkeypatch.setenv("MODOFORGE_HOME", str(modoforge_home))

    items = [
        {
            "custom_id": str(i),
            "input": f"line-{i}",
            "voice": "narrator",
            "extra_body": {MODOFORGE_SECTION: {
                "output": str(tmp_path / f"{i}.wav"),
                EXTRA_INFERENCE_ARGS: {"seed": i},
            }},
        }
        for i in range(5)
    ]
    req = schema.SpeechBatchRequest(
        model="org/model",
        defaults={"extra_body": {MODOFORGE_SECTION: {"language": "en"}}},
        items=items,
    )

    session = EngineSession(
        provider_name="demo", model="org/model", device="cpu", load_options={}, batch_size=2,
    )
    result = asyncio.run(session.synthesize_batch(req))
    assert result["status"] == COMPLETED
    assert batch_provider.batch_calls == [["line-0", "line-1"], ["line-2", "line-3"], ["line-4"]]
    assert batch_provider.scalar_calls == []
    assert session.model_info()["capabilities"]["batch_size"] == 2

    audit_files = sorted((modoforge_home / "requests" / "tts-demo").glob("*/*.json"))
    audits = [json.loads(path.read_text(encoding="utf-8")) for path in audit_files]
    assert len(audits) == 3
    assert all(entry["kind"] == "speech_batch" for entry in audits)
    assert [[item["custom_id"] for item in entry["items"]] for entry in audits] == [
        ["0", "1"], ["2", "3"], ["4"],
    ]
    assert audits[0]["items"][0]["bags"]["modoforge"]["language"] == "en"
    assert audits[0]["items"][0]["provider_kwargs"]["extra_inference_args"] == {"seed": 0}

    scalar_session = EngineSession(
        provider_name="demo", model="org/model", device="cpu", load_options={}, batch_size=1,
    )
    batch_provider.batch_calls.clear()
    scalar_req = schema.SpeechBatchRequest(model="org/model", items=items[:2])
    assert asyncio.run(scalar_session.synthesize_batch(scalar_req))["status"] == COMPLETED
    assert batch_provider.batch_calls == []
    assert batch_provider.scalar_calls == ["line-0", "line-1"]

    class FailingProvider:
        def preload(self, *, model, device, load_options) -> None:
            return None

        def synthesize(self, *, text, output, **_kwargs) -> None:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_bytes(b"partial")
            raise RuntimeError("boom")

    monkeypatch.setitem(
        sys.modules,
        f"{package}.providers",
        types.SimpleNamespace(get_tts_provider=lambda _name: FailingProvider()),
    )
    partial_path = tmp_path / "partial.wav"
    fail_session = EngineSession(provider_name="demo", model="org/model", device="cpu", load_options={})
    fail_req = schema.SpeechBatchRequest(
        model="org/model",
        items=[{"custom_id": "0", "input": "hi", "extra_body": {MODOFORGE_SECTION: {"output": str(partial_path)}}}],
    )
    fail_result = asyncio.run(fail_session.synthesize_batch(fail_req))
    assert fail_result["status"] == COMPLETED_WITH_ERRORS
    assert not partial_path.exists()


def test_tts_session_warns_and_filters_conflicts_unknown_keys_and_unsupported_extras(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[dict[str, Any]] = []

    class StrictProvider:
        def preload(self, *, model, device, load_options) -> None:
            return None

        def synthesize(
            self, *, text, output, voice="default-voice", language="default-lang", engine_options=None,
        ) -> None:
            calls.append({
                "text": text,
                "voice": voice,
                "language": language,
                "engine_options": engine_options,
            })
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_bytes(b"RIFF")

    _wire_demo_runtime(monkeypatch, "demo_strict_tts", StrictProvider())

    session = EngineSession(
        provider_name="demo", model="org/model", device="cpu", load_options={"startup_only": "x"},
    )
    # Omitted optional fields keep provider defaults and load_options stay startup-only.
    minimal = schema.SpeechRequest(
        model="org/model",
        input="hi",
        extra_body={MODOFORGE_SECTION: {"output": str(tmp_path / "min.wav")}},
    )
    asyncio.run(session.synthesize_one(minimal))
    assert calls[-1] == {
        "text": "hi", "voice": "default-voice", "language": "default-lang", "engine_options": None,
    }

    # Top-level wins over modoforge duplicate; unknown keys, non-modoforge bags, and unsupported extras warn & drop.
    noisy = schema.SpeechRequest(
        model="org/model",
        input="hi",
        voice="top-voice",
        extra_body={
            MODOFORGE_SECTION: {
                "output": str(tmp_path / "noisy.wav"),
                "voice": "nested-voice",
                "totally_unknown": 42,
                EXTRA_INFERENCE_ARGS: {"vendor_knob": 1},
            },
            "runtime_options": {"legacy": True},
        },
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(session.synthesize_one(noisy))

    assert calls[-1] == {
        "text": "hi", "voice": "top-voice", "language": "default-lang", "engine_options": None,
    }
    for token in ("modoforge.voice", "totally_unknown", "runtime_options", "vendor_knob"):
        assert token in caplog.text
