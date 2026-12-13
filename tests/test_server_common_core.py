"""Core lifecycle, state, lazy-import, and shared server CLI contracts for server-common."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from modoforge_runtime_server_common.audio.sound import server as audio_server
from modoforge_runtime_server_common.audio.sound.service import EngineSession as AudioEngineSession
from modoforge_runtime_server_common.avatar import server as avatar_server
from modoforge_runtime_server_common.avatar.router import create_avatar_router
from modoforge_runtime_server_common.avatar.service import EngineSession as AvatarEngineSession
from modoforge_runtime_server_common.avatar.service import GenerationService as AvatarGenerationService
from modoforge_runtime_server_common.core.app import create_runtime_app
from modoforge_runtime_server_common.core.errors import InvalidRequestError
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.core.state import ServerStateStore, build_state_payload
from modoforge_runtime_server_common.lip_sync import server as lip_sync_server
from modoforge_runtime_server_common.lip_sync.service import EngineSession as LipSyncEngineSession

COMMON_SRC = Path(__file__).resolve().parents[1] / "src"


def test_domain_packages_do_not_eagerly_load_web_or_each_other() -> None:
    code = """
import importlib, json, sys
names = (
    "modoforge_runtime_server_common",
    "modoforge_runtime_server_common.core",
    "modoforge_runtime_server_common.audio",
    "modoforge_runtime_server_common.audio.music",
    "modoforge_runtime_server_common.audio.sound",
    "modoforge_runtime_server_common.audio.video_foley",
    "modoforge_runtime_server_common.avatar",
    "modoforge_runtime_server_common.lip_sync",
    "modoforge_runtime_server_common.tts",
)
before = set(sys.modules)
for name in names:
    importlib.import_module(name)
loaded = sorted(set(sys.modules) - before)
forbidden = [
    "fastapi",
    "uvicorn",
    "modoforge_runtime_server_common.audio.music.router",
    "modoforge_runtime_server_common.audio.music.server",
    "modoforge_runtime_server_common.audio.sound.router",
    "modoforge_runtime_server_common.audio.sound.server",
    "modoforge_runtime_server_common.audio.video_foley.router",
    "modoforge_runtime_server_common.audio.video_foley.server",
    "modoforge_runtime_server_common.avatar.router",
    "modoforge_runtime_server_common.lip_sync.router",
    "modoforge_runtime_server_common.tts.router",
    "modoforge_runtime_server_common.tts.server",
]
print(json.dumps([name for name in forbidden if name in loaded]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(COMMON_SRC)},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == []


def test_core_state_is_atomic_and_tracks_requests(tmp_path: Path) -> None:
    state_file = tmp_path / "state.json"
    store = ServerStateStore(
        state_file,
        build_state_payload(
            runtime="avatar-demo",
            provider="demo",
            model="demo/model",
            requested_device="cuda",
            resolved_device="cuda:0",
            parent_pid=123,
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
            served_provider_identities=("avatar-video:demo",),
            protocols=("avatar-generation-v1",),
        ),
    )
    app = create_runtime_app(
        title="Demo",
        model_info={"runtime": "avatar-demo", "model": "demo/model"},
        state_store=store,
        lifecycle=ServerLifecycle(),
    )
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ready"
        state = json.loads(state_file.read_text(encoding="utf-8"))
        assert state["status"] == "ready"
        assert state["last_request_at"] is not None
        assert state["served_provider_identities"] == ["avatar-video:demo"]
        assert list(tmp_path.glob(".state.json.*")) == []
    assert json.loads(state_file.read_text(encoding="utf-8"))["status"] == "stopping"


def test_running_generation_returns_explicit_cancel_conflict(tmp_path: Path) -> None:
    audio = tmp_path / "speech.wav"
    output = tmp_path / "avatar.mp4"
    audio.write_bytes(b"audio")
    started = threading.Event()
    release = threading.Event()

    def render(request, **_context):
        started.set()
        assert release.wait(timeout=2)
        Path(request.output_path).write_bytes(b"video")

    generations = AvatarGenerationService(provider="demo", model="demo/model", handler=render)
    store = ServerStateStore(
        tmp_path / "state.json",
        build_state_payload(
            runtime="avatar-demo",
            provider="demo",
            model="demo/model",
            requested_device="cuda",
            resolved_device="cuda:0",
            parent_pid=1,
            endpoint={"transport": "tcp"},
        ),
    )
    app = create_runtime_app(
        title="Avatar Demo",
        model_info={"model": "demo/model"},
        state_store=store,
        lifecycle=ServerLifecycle(close_hooks=(generations.close,)),
        routers=(create_avatar_router(generations),),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        try:
            generation = client.post(
                "/v1/avatar/generations",
                json={
                    "model": "demo/model",
                    "avatar_id": "presenter",
                    "speech": {"audio_path": str(audio)},
                    "output_path": str(output),
                },
            ).json()
            assert started.wait(timeout=1)
            cancelled = client.delete(f"/v1/avatar/generations/{generation['generation_id']}")
            assert cancelled.status_code == 409
            assert cancelled.json()["error"]["code"] == "generation_not_cancellable"
        finally:
            release.set()


class _MinimalEngine:
    def __init__(self) -> None:
        self.closed = 0

    def generate(self, *, output: Path, **_kwargs: Any) -> dict[str, str]:
        output.write_bytes(b"ok")
        return {"output_path": str(output)}

    def close(self) -> None:
        self.closed += 1


@pytest.mark.parametrize(
    ("server_module", "runtime_name", "make_session", "accepting_of"),
    [
        (
            avatar_server,
            "avatar-demo",
            lambda engine: AvatarEngineSession(
                provider_name="demo", model="demo/model", engine=engine, params={},
                material_kind="image", material_arg="image",
            ),
            lambda service: service.accepting,
        ),
        (
            lip_sync_server,
            "lip-sync-demo",
            lambda engine: LipSyncEngineSession(
                provider_name="demo", model="demo/model", engine=engine, params={},
            ),
            lambda service: service.finite.accepting,
        ),
        (
            audio_server,
            "audio-demo",
            lambda engine: AudioEngineSession(
                provider_name="demo", model="demo/model", engine=engine, params={},
            ),
            lambda service: service.finite.accepting,
        ),
    ],
)
def test_domain_run_session_closes_service_and_engine_on_failure(
    tmp_path: Path, monkeypatch, server_module, runtime_name: str, make_session, accepting_of,
) -> None:
    engine = _MinimalEngine()
    session = make_session(engine)
    captured: dict[str, Any] = {}

    def fake_run(service, **options):
        captured.update(service=service, **options)
        raise RuntimeError("server failed")

    monkeypatch.setattr(server_module, "run", fake_run)
    with pytest.raises(RuntimeError, match="server failed"):
        server_module.run_session(
            session,
            runtime=runtime_name,
            requested_device="cuda",
            resolved_device="cuda:0",
            state_file=tmp_path / "state.json",
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
            parent_pid=0,
        )
    assert accepting_of(captured["service"]) is False
    assert engine.closed == 1


@pytest.mark.parametrize(
    ("server_module", "runtime_name"),
    [
        (avatar_server, "avatar-demo"),
        (lip_sync_server, "lip-sync-demo"),
        (audio_server, "audio-demo"),
    ],
)
def test_domain_run_server_consumes_standard_namespace(
    tmp_path: Path, monkeypatch, server_module, runtime_name: str,
) -> None:
    session = object()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        server_module,
        "run_session",
        lambda current, **options: captured.update(session=current, **options) or 0,
    )
    args = Namespace(
        server_command="run",
        device="cuda",
        state_file=str(tmp_path / "state.json"),
        transport="tcp",
        host="127.0.0.1",
        port=8765,
        socket_path=None,
        parent_pid=123,
        orphan_check_interval_sec=1.5,
        auth_token="secret",
    )
    assert server_module.run_server(
        args,
        session,
        runtime=runtime_name,
        resolved_device="cuda:0",
        title="Demo",
        load_options={"dtype": "float16"},
        generations_directory=tmp_path / "generations",
    ) == 0
    assert captured == {
        "session": session,
        "runtime": runtime_name,
        "requested_device": "cuda",
        "resolved_device": "cuda:0",
        "state_file": tmp_path / "state.json",
        "endpoint": {
            "transport": "tcp",
            "host": "127.0.0.1",
            "port": 8765,
            "socket_path": None,
        },
        "parent_pid": 123,
        "orphan_check_interval_sec": 1.5,
        "auth_token": "secret",
        "title": "Demo",
        "load_options": {"dtype": "float16"},
        "generations_directory": tmp_path / "generations",
    }


@pytest.mark.parametrize("server_module", [lip_sync_server, audio_server])
def test_load_options_require_json_object(tmp_path: Path, server_module) -> None:
    path = tmp_path / "load-options.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(InvalidRequestError, match="must contain a JSON object"):
        server_module.read_load_options(path)
