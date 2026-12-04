"""Frozen HTTP and import contracts for the shared TTS runtime server."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
COMMON_SRC = ROOT / "src"


@pytest.fixture(autouse=True)
def _common_import_path():
    sys.path.insert(0, str(COMMON_SRC))
    yield
    sys.path.remove(str(COMMON_SRC))


class _FakeSession:
    runtime_name = "modoforge_tts_demo_runtime"
    provider_name = "demo"
    model = "demo/model"
    requested_device = None
    device = "cuda:1"

    def model_info(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime_name,
            "provider": self.provider_name,
            "model": self.model,
            "device": self.device,
            "capabilities": {
                "batch_synthesis": True,
                "native_batch_synthesis": False,
                "batch_size": 1,
                "concurrency": 1,
            },
            "load_options": {"dtype": "bfloat16"},
        }

    async def synthesize_one(self, request):
        from modoforge_runtime_server_common.core.errors import (
            InvalidRequestError,
            ModelMismatchError,
        )

        if request.model != self.model:
            raise ModelMismatchError(
                "request model does not match server model",
                details={
                    "request_model": request.model,
                    "server_model": self.model,
                },
            )
        if not request.input.strip():
            raise InvalidRequestError("input must not be empty")
        output = (request.extra_body.get("modoforge") or {}).get("output")
        if output:
            return {
                "output": output,
                "format": request.response_format,
                "duration_sec": None,
                "model": self.model,
                "voice": request.voice,
                "size_bytes": 3,
            }
        return b"wav"

    async def synthesize_batch(self, request):
        from modoforge_runtime_server_common.core.errors import ModelMismatchError

        if request.model != self.model:
            raise ModelMismatchError(
                "request model does not match server model",
                details={
                    "request_model": request.model,
                    "server_model": self.model,
                },
            )
        return {
            "id": "tts_batch_contract",
            "object": "audio.speech.batch",
            "model": self.model,
            "status": "completed",
            "items": [
                {
                    "custom_id": item.custom_id,
                    "status": "completed",
                    "output": str(
                        (item.extra_body.get("modoforge") or {})["output"]
                    ),
                    "duration_sec": None,
                }
                for item in request.items
            ],
        }


def _app(tmp_path: Path, *, auth_token: str | None = None):
    from modoforge_runtime_server_common.tts.server import create_app

    state_file = tmp_path / "server-state.json"
    endpoint = {
        "transport": "tcp",
        "host": "127.0.0.1",
        "port": 8123,
        "socket_path": None,
    }
    return create_app(
        _FakeSession(),
        auth_token=auth_token,
        state_file=state_file,
        endpoint=endpoint,
        parent_pid=123,
    ), state_file, endpoint


def test_package_root_and_tts_package_do_not_load_web_stack() -> None:
    names = (
        "modoforge_runtime_server_common",
        "modoforge_runtime_server_common.tts",
        "modoforge_runtime_server_common.tts.server",
    )
    for name in names:
        sys.modules.pop(name, None)
    before = set(sys.modules)

    importlib.import_module("modoforge_runtime_server_common")
    importlib.import_module("modoforge_runtime_server_common.tts")

    loaded = set(sys.modules) - before
    assert "modoforge_runtime_server_common.tts.server" not in loaded
    assert "fastapi" not in loaded
    assert "uvicorn" not in loaded


def test_health_model_and_startup_state_contract(tmp_path: Path) -> None:
    app, state_file, endpoint = _app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        model = client.get("/v1/modoforge/runtime/model")

    assert health.status_code == 200
    assert health.json() == {"status": "ready", **_FakeSession().model_info()}
    assert model.status_code == 200
    assert model.json() == _FakeSession().model_info()
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state == {
        "schema_version": 1,
        "runtime": "modoforge_tts_demo_runtime",
        "provider": "demo",
        "model": "demo/model",
        "device": None,
        "resolved_device": "cuda:1",
        "pid": state["pid"],
        "parent_pid": 123,
        "endpoint": endpoint,
        "status": "ready",
        "started_at": state["started_at"],
        "last_request_at": None,
    }
    assert isinstance(state["pid"], int)
    assert isinstance(state["started_at"], int)


def test_auth_contract_applies_to_data_and_control_routes(tmp_path: Path) -> None:
    app, _, _ = _app(tmp_path, auth_token="secret")
    with TestClient(app, raise_server_exceptions=False) as client:
        for path in ("/health", "/v1/modoforge/runtime/model"):
            response = client.get(path)
            assert response.status_code == 401
            assert response.json()["error"]["code"] == "unauthorized"
            assert client.get(
                path, headers={"Authorization": "Bearer wrong"}
            ).status_code == 401
            assert client.get(
                path, headers={"Authorization": "Bearer secret"}
            ).status_code == 200


def test_speech_bytes_json_and_error_contract(tmp_path: Path) -> None:
    app, _, _ = _app(tmp_path)
    output = tmp_path / "result.wav"
    with TestClient(app, raise_server_exceptions=False) as client:
        binary = client.post(
            "/v1/audio/speech",
            json={"model": "demo/model", "input": "hello"},
        )
        mapping = client.post(
            "/v1/audio/speech",
            json={
                "model": "demo/model",
                "input": "hello",
                "voice": "voice-a",
                "extra_body": {"modoforge": {"output": str(output)}},
            },
        )
        empty = client.post(
            "/v1/audio/speech",
            json={"model": "demo/model", "input": " "},
        )
        mismatch = client.post(
            "/v1/audio/speech",
            json={"model": "other/model", "input": "hello"},
        )
        unknown = client.post(
            "/v1/audio/speech",
            json={"model": "demo/model", "input": "hello", "unknown": 1},
        )

    assert binary.status_code == 200
    assert binary.content == b"wav"
    assert binary.headers["content-type"] == "audio/wav"
    assert mapping.status_code == 200
    assert mapping.json() == {
        "output": str(output),
        "format": "wav",
        "duration_sec": None,
        "model": "demo/model",
        "voice": "voice-a",
        "size_bytes": 3,
    }
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "invalid_argument"
    assert mismatch.status_code == 409
    assert mismatch.json()["error"] == {
        "code": "model_mismatch",
        "message": "request model does not match server model",
        "type": "ModelMismatch",
        "details": {
            "request_model": "other/model",
            "server_model": "demo/model",
        },
    }
    assert unknown.status_code == 422
    assert unknown.json()["detail"][0]["type"] == "extra_forbidden"


def test_batch_contract_preserves_order_and_rejects_empty_items(tmp_path: Path) -> None:
    app, _, _ = _app(tmp_path)
    outputs = (tmp_path / "one.wav", tmp_path / "two.wav")
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/audio/speech/batches",
            json={
                "model": "demo/model",
                "items": [
                    {
                        "custom_id": custom_id,
                        "input": custom_id,
                        "extra_body": {
                            "modoforge": {"output": str(output)}
                        },
                    }
                    for custom_id, output in zip(("one", "two"), outputs)
                ],
            },
        )
        empty = client.post(
            "/v1/audio/speech/batches",
            json={"model": "demo/model", "items": []},
        )
        mismatch = client.post(
            "/v1/audio/speech/batches",
            json={
                "model": "other/model",
                "items": [
                    {
                        "custom_id": "one",
                        "input": "one",
                        "extra_body": {
                            "modoforge": {"output": str(outputs[0])}
                        },
                    }
                ],
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "id": "tts_batch_contract",
        "object": "audio.speech.batch",
        "model": "demo/model",
        "status": "completed",
        "items": [
            {
                "custom_id": "one",
                "status": "completed",
                "output": str(outputs[0]),
                "duration_sec": None,
            },
            {
                "custom_id": "two",
                "status": "completed",
                "output": str(outputs[1]),
                "duration_sec": None,
            },
        ],
    }
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "invalid_argument"
    assert mismatch.status_code == 409
    assert mismatch.json()["error"]["code"] == "model_mismatch"


def test_shutdown_response_contract_without_exiting_process(
    tmp_path: Path, monkeypatch,
) -> None:
    from modoforge_runtime_server_common.tts import server

    started: list[tuple[Any, bool]] = []

    class _Thread:
        def __init__(self, *, target, daemon):
            started.append((target, daemon))

        def start(self):
            return None

    monkeypatch.setattr(server.threading, "Thread", _Thread)
    app, _, _ = _app(tmp_path)
    with TestClient(app) as client:
        response = client.post("/v1/modoforge/runtime/shutdown")

    assert response.status_code == 200
    assert response.json() == {"status": "shutting_down"}
    assert len(started) == 1
    assert started[0][1] is True
