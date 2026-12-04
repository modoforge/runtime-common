"""Contracts for domain-neutral server core, avatar, and lip-sync packages."""

from __future__ import annotations

import importlib
import json
import sys
import threading
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from modoforge_runtime_common.params import ParamSpec


ROOT = Path(__file__).resolve().parents[1]
SERVER_COMMON_SRC = ROOT / "src"


@pytest.fixture(autouse=True)
def _server_common_import_path():
    path = str(SERVER_COMMON_SRC)
    original_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "modoforge_runtime_server_common"
        or name.startswith("modoforge_runtime_server_common.")
    }
    for name in original_modules:
        sys.modules.pop(name, None)
    sys.path.insert(0, path)
    yield
    sys.path.remove(path)
    for name in tuple(sys.modules):
        if name == "modoforge_runtime_server_common" or name.startswith(
            "modoforge_runtime_server_common."
        ):
            sys.modules.pop(name, None)
    sys.modules.update(original_modules)


def _wait(client: TestClient, path: str) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for _ in range(100):
        payload = client.get(path).json()
        if payload.get("status") in {"completed", "failed", "cancelled"}:
            return payload
        time.sleep(0.01)
    return payload


def test_domain_packages_do_not_eagerly_load_web_or_each_other() -> None:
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
    for name in names:
        sys.modules.pop(name, None)
    before = set(sys.modules)
    for name in names:
        importlib.import_module(name)
    loaded = set(sys.modules) - before
    assert "fastapi" not in loaded
    assert "uvicorn" not in loaded
    assert "modoforge_runtime_server_common.audio.music.router" not in loaded
    assert "modoforge_runtime_server_common.audio.music.server" not in loaded
    assert "modoforge_runtime_server_common.audio.sound.router" not in loaded
    assert "modoforge_runtime_server_common.audio.sound.server" not in loaded
    assert "modoforge_runtime_server_common.audio.video_foley.router" not in loaded
    assert "modoforge_runtime_server_common.audio.video_foley.server" not in loaded
    assert "modoforge_runtime_server_common.avatar.router" not in loaded
    assert "modoforge_runtime_server_common.lip_sync.router" not in loaded
    assert "modoforge_runtime_server_common.tts.router" not in loaded
    assert "modoforge_runtime_server_common.tts.server" not in loaded


def test_core_state_is_atomic_and_tracks_requests(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.core.app import create_runtime_app
    from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
    from modoforge_runtime_server_common.core.state import (
        ServerStateStore,
        build_state_payload,
    )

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


def test_avatar_generation_and_session_routes(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.avatar.service import GenerationService
    from modoforge_runtime_server_common.avatar.router import create_avatar_router
    from modoforge_runtime_server_common.avatar.session import SessionService
    from modoforge_runtime_server_common.core.app import create_runtime_app
    from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
    from modoforge_runtime_server_common.core.state import (
        ServerStateStore,
        build_state_payload,
    )

    audio = tmp_path / "speech.wav"
    output = tmp_path / "avatar.mp4"
    audio.write_bytes(b"audio")
    loaded: list[str] = []

    def render(request, **_context):
        Path(request.output_path).write_bytes(b"video")

    generations = GenerationService(
        provider="demo", model="demo/model", handler=render,
    )
    sessions = SessionService(
        generations=generations,
        load_avatar=lambda avatar_id, _options: loaded.append(avatar_id),
    )
    store = ServerStateStore(
        tmp_path / "state.json",
        build_state_payload(
            runtime="avatar-demo", provider="demo", model="demo/model",
            requested_device="cuda", resolved_device="cuda:0", parent_pid=1,
            endpoint={"transport": "tcp"},
        ),
    )
    app = create_runtime_app(
        title="Avatar Demo",
        model_info={"runtime": "avatar-demo", "model": "demo/model"},
        state_store=store,
        lifecycle=ServerLifecycle(close_hooks=(generations.close,)),
        routers=(create_avatar_router(generations, sessions=sessions),),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        relative = client.post(
            "/v1/avatar/generations",
            json={
                "model": "demo/model", "avatar_id": "presenter",
                "speech": {"audio_path": "relative.wav"},
                "output_path": str(output),
            },
        )
        assert relative.status_code == 400
        mismatch = client.post(
            "/v1/avatar/generations",
            json={
                "model": "other/model", "avatar_id": "presenter",
                "speech": {"audio_path": str(audio)},
                "output_path": str(output),
            },
        )
        assert mismatch.status_code == 409
        session = client.post(
            "/v1/avatar/sessions",
            json={"model": "demo/model", "avatar_id": "presenter"},
        ).json()
        accepted = client.post(
            f"/v1/avatar/sessions/{session['session_id']}/utterances",
            json={
                "utterance_id": "u1",
                "speech": {"audio_path": str(audio)},
                "output_path": str(output),
            },
        )
        assert accepted.status_code == 202
        generation_id = accepted.json()["generation_id"]
        completed = _wait(client, f"/v1/avatar/generations/{generation_id}")
        assert completed["status"] == "completed"
        assert completed["session_id"] == session["session_id"]
        assert loaded == ["presenter"]


def test_running_generation_returns_explicit_cancel_conflict(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.avatar.service import GenerationService
    from modoforge_runtime_server_common.avatar.router import create_avatar_router
    from modoforge_runtime_server_common.core.app import create_runtime_app
    from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
    from modoforge_runtime_server_common.core.state import ServerStateStore, build_state_payload

    audio = tmp_path / "speech.wav"
    output = tmp_path / "avatar.mp4"
    audio.write_bytes(b"audio")
    started = threading.Event()
    release = threading.Event()

    def render(request, **_context):
        started.set()
        assert release.wait(timeout=2)
        Path(request.output_path).write_bytes(b"video")

    generations = GenerationService(provider="demo", model="demo/model", handler=render)
    store = ServerStateStore(
        tmp_path / "state.json",
        build_state_payload(
            runtime="avatar-demo", provider="demo", model="demo/model",
            requested_device="cuda", resolved_device="cuda:0", parent_pid=1,
            endpoint={"transport": "tcp"},
        ),
    )
    app = create_runtime_app(
        title="Avatar Demo", model_info={"model": "demo/model"}, state_store=store,
        lifecycle=ServerLifecycle(close_hooks=(generations.close,)),
        routers=(create_avatar_router(generations),),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        generation = client.post(
            "/v1/avatar/generations",
            json={
                "model": "demo/model", "avatar_id": "presenter",
                "speech": {"audio_path": str(audio)}, "output_path": str(output),
            },
        ).json()
        assert started.wait(timeout=1)
        cancelled = client.delete(
            f"/v1/avatar/generations/{generation['generation_id']}"
        )
        assert cancelled.status_code == 409
        assert cancelled.json()["error"]["code"] == "generation_not_cancellable"
        release.set()


def test_lip_sync_has_independent_schema_and_routes(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.core.app import create_runtime_app
    from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
    from modoforge_runtime_server_common.core.state import ServerStateStore, build_state_payload
    from modoforge_runtime_server_common.lip_sync.service import GenerationService
    from modoforge_runtime_server_common.lip_sync.router import create_lip_sync_router

    visual = tmp_path / "input.mp4"
    audio = tmp_path / "audio.wav"
    output = tmp_path / "output.mp4"
    visual.write_bytes(b"video")
    audio.write_bytes(b"audio")
    received = []

    def render(request, **_context):
        received.append(request)
        Path(request.output_path).write_bytes(b"synced")

    generations = GenerationService(provider="demo", model="demo/model", handler=render)
    store = ServerStateStore(
        tmp_path / "state.json",
        build_state_payload(
            runtime="lip-sync-demo", provider="demo", model="demo/model",
            requested_device="cuda", resolved_device="cuda:0", parent_pid=1,
            endpoint={"transport": "tcp"},
        ),
    )
    app = create_runtime_app(
        title="Lip Sync Demo", model_info={"model": "demo/model"}, state_store=store,
        lifecycle=ServerLifecycle(close_hooks=(generations.close,)),
        routers=(create_lip_sync_router(generations),),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        unknown = client.post(
            "/v1/lip-sync/generations",
            json={
                "model": "demo/model",
                "visual": {"kind": "video", "path": str(visual)},
                "audio": {"path": str(audio)},
                "output_path": str(output),
                "avatar_id": "not-part-of-lip-sync",
            },
        )
        assert unknown.status_code == 422
        accepted = client.post(
            "/v1/lip-sync/generations",
            json={
                "model": "demo/model",
                "visual": {"kind": "video", "path": str(visual)},
                "audio": {"path": str(audio)},
                "output_path": str(output),
            },
        )
        assert accepted.status_code == 202
        generation_id = accepted.json()["generation_id"]
        completed = _wait(client, f"/v1/lip-sync/generations/{generation_id}")
        assert completed["status"] == "completed"
        assert received[0].visual.path == str(visual)
        assert output.read_bytes() == b"synced"


def test_avatar_default_server_is_optional_complete_assembly(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.avatar.server import create_app
    from modoforge_runtime_server_common.avatar.service import GenerationService

    audio = tmp_path / "audio.wav"
    output = tmp_path / "avatar.mp4"
    audio.write_bytes(b"audio")

    def render(request, **_context):
        Path(request.output_path).write_bytes(b"avatar")

    service = GenerationService(provider="demo", model="demo/model", handler=render)
    app = create_app(
        service,
        runtime="avatar-demo",
        requested_device="cuda",
        resolved_device="cuda:0",
        state_file=tmp_path / "avatar-state.json",
        endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
        parent_pid=1,
    )
    with TestClient(app) as client:
        model = client.get("/v1/modoforge/runtime/model").json()
        accepted = client.post(
            "/v1/avatar/generations",
            json={
                "model": "demo/model",
                "avatar_id": "presenter",
                "speech": {"audio_path": str(audio)},
                "output_path": str(output),
            },
        ).json()
        completed = _wait(
            client, f"/v1/avatar/generations/{accepted['generation_id']}"
        )
    assert model["served_provider_identities"] == ["avatar-video:demo"]
    assert model["protocols"] == ["avatar-generation-v1"]
    assert completed["status"] == "completed"


def test_lip_sync_default_server_is_optional_complete_assembly(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.lip_sync.server import create_app
    from modoforge_runtime_server_common.lip_sync.service import GenerationService

    visual = tmp_path / "input.mp4"
    audio = tmp_path / "audio.wav"
    output = tmp_path / "synced.mp4"
    visual.write_bytes(b"video")
    audio.write_bytes(b"audio")

    def render(request, **_context):
        Path(request.output_path).write_bytes(b"synced")

    service = GenerationService(provider="demo", model="demo/model", handler=render)
    app = create_app(
        service,
        runtime="lip-sync-demo",
        requested_device="cuda",
        resolved_device="cuda:0",
        state_file=tmp_path / "lip-sync-state.json",
        endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8766},
        parent_pid=1,
    )
    with TestClient(app) as client:
        model = client.get("/v1/modoforge/runtime/model").json()
        accepted = client.post(
            "/v1/lip-sync/generations",
            json={
                "model": "demo/model",
                "visual": {"kind": "video", "path": str(visual)},
                "audio": {"path": str(audio)},
                "output_path": str(output),
            },
        ).json()
        completed = _wait(
            client, f"/v1/lip-sync/generations/{accepted['generation_id']}"
        )
    assert model["served_provider_identities"] == ["lip-sync:demo"]
    assert model["protocols"] == ["lip-sync-generation-v1"]
    assert completed["status"] == "completed"


def test_avatar_engine_session_maps_declared_generation_options(
    tmp_path: Path,
) -> None:
    from modoforge_runtime_server_common.avatar.schema import AvatarGenerationRequest
    from modoforge_runtime_server_common.avatar.service import EngineSession
    from modoforge_runtime_server_common.core.errors import InvalidRequestError

    class Engine:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []
            self.validated: list[dict[str, Any]] = []
            self.closed = 0

        def generate(
            self,
            *,
            image: Path,
            audio: Path,
            output: Path,
            width: int,
            height: int,
            fps: int,
            video_length: int,
            seed: int,
        ) -> dict[str, str]:
            values = {
                "image": image, "audio": audio, "output": output,
                "width": width, "height": height, "fps": fps,
                "video_length": video_length, "seed": seed,
            }
            self.requests.append(values)
            output.write_bytes(b"avatar")
            return {"output_path": str(output)}

        def validate_generation_options(self, **kwargs: Any) -> None:
            self.validated.append(kwargs)
            if kwargs["width"] % 8:
                raise ValueError("width must be a multiple of 8")

        def close(self) -> None:
            self.closed += 1

    params = {
        "width": ParamSpec(
            key="width", description="width", default=512, type=int,
            request_sources=("top.width", "modoforge.width"),
            provider_arg="width",
        ),
        "height": ParamSpec(
            key="height", description="height", default=512, type=int,
            request_sources=("top.height", "modoforge.height"),
            provider_arg="height",
        ),
        "fps": ParamSpec(
            key="fps", description="fps", default=24, type=int,
            request_sources=("top.fps", "modoforge.fps"), provider_arg="fps",
        ),
        "video-length": ParamSpec(
            key="video-length", description="frames", default=1200, type=int,
            request_sources=("modoforge.video_length", "modoforge.max_frames"),
            provider_arg="video_length",
        ),
        "seed": ParamSpec(
            key="seed", description="seed", default=420, type=int,
            request_sources=("modoforge.seed",), provider_arg="seed",
        ),
        "load-only": ParamSpec(
            key="load-only", description="load only", default="startup",
            request_sources=("load_options.load_only",),
            provider_arg="load_only",
        ),
    }
    engine = Engine()
    session = EngineSession(
        provider_name="demo", model="demo/model", engine=engine, params=params,
        material_kind="image", material_arg="image",
    )
    request = AvatarGenerationRequest.model_validate({
        "model": "demo/model",
        "material": {"kind": "image", "path": str(tmp_path / "input.png")},
        "speech": {"audio_path": str(tmp_path / "audio.wav")},
        "output_path": str(tmp_path / "output.mp4"),
        "width": 640,
        "height": 512,
        "fps": 30,
        "extra_body": {"modoforge": {"max_frames": 240, "seed": 0}},
    })
    assert session.validate(request) == {
        "width": 640, "height": 512, "video_length": 240,
        "seed": 0, "fps": 30,
    }
    session(request, generation_id="generation_1", session_id=None, utterance_id=None)
    assert engine.requests == [{
        "image": tmp_path / "input.png",
        "audio": tmp_path / "audio.wav",
        "output": tmp_path / "output.mp4",
        "width": 640,
        "height": 512,
        "fps": 30,
        "video_length": 240,
        "seed": 0,
    }]
    assert engine.validated[-1]["seed"] == 0

    for updates, message in (
        ({"extra_body": {"modoforge": {"unknown": 1}}}, "unsupported Avatar"),
        ({"width": True}, "must be an integer"),
        ({"width": 641}, "width must be a multiple of 8"),
        ({"speaker_count": 2}, "supports one speaker"),
    ):
        with pytest.raises(InvalidRequestError, match=message):
            session.validate(request.model_copy(update=updates))
    video = request.model_copy(update={
        "material": request.material.model_copy(update={"kind": "video"}),
    })
    with pytest.raises(InvalidRequestError, match="requires image material"):
        session.validate(video)
    session.close()
    session.close()
    assert engine.closed == 1


def test_avatar_engine_session_materialless_is_explicit_opt_in(
    tmp_path: Path,
) -> None:
    from modoforge_runtime_server_common.avatar.schema import AvatarGenerationRequest
    from modoforge_runtime_server_common.avatar.service import EngineSession
    from modoforge_runtime_server_common.core.errors import InvalidRequestError

    class Engine:
        def __init__(self) -> None:
            self.request: dict[str, Any] = {}

        def generate(
            self, *, image: Path | None, audio: Path, output: Path,
        ) -> dict[str, str]:
            self.request = {"image": image, "audio": audio, "output": output}
            return {"output_path": str(output)}

        def close(self) -> None:
            pass

    request = AvatarGenerationRequest.model_validate({
        "model": "demo/model",
        "speech": {"audio_path": str(tmp_path / "audio.wav")},
        "output_path": str(tmp_path / "output.mp4"),
    })
    engine = Engine()
    strict = EngineSession(
        provider_name="demo", model="demo/model", engine=engine, params={},
        material_kind="image", material_arg="image",
    )
    with pytest.raises(InvalidRequestError, match="requires inline material"):
        strict.validate(request)
    materialless = EngineSession(
        provider_name="demo", model="demo/model", engine=engine, params={},
        material_kind="image", material_arg="image", allow_materialless=True,
    )
    materialless(
        request, generation_id="generation_1", session_id=None, utterance_id=None,
    )
    assert engine.request["image"] is None


def test_avatar_run_session_owns_service_and_engine_lifecycle(
    tmp_path: Path, monkeypatch,
) -> None:
    from modoforge_runtime_server_common.avatar import server
    from modoforge_runtime_server_common.avatar.service import EngineSession

    class Engine:
        def __init__(self) -> None:
            self.closed = 0

        def generate(
            self, *, image: Path, audio: Path, output: Path,
        ) -> dict[str, str]:
            output.write_bytes(b"avatar")
            return {"output_path": str(output)}

        def close(self) -> None:
            self.closed += 1

    engine = Engine()
    session = EngineSession(
        provider_name="demo", model="demo/model", engine=engine, params={},
        material_kind="image", material_arg="image",
    )
    captured: dict[str, Any] = {}

    def fake_run(service, **options):
        captured.update(service=service, **options)
        raise RuntimeError("server failed")

    monkeypatch.setattr(server, "run", fake_run)
    with pytest.raises(RuntimeError, match="server failed"):
        server.run_session(
            session,
            runtime="avatar-demo",
            requested_device="cuda",
            resolved_device="cuda:0",
            state_file=tmp_path / "state.json",
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
            parent_pid=0,
        )
    assert captured["service"].accepting is False
    assert engine.closed == 1


def test_avatar_engine_session_maps_multi_speaker_structure(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.avatar.schema import AvatarGenerationRequest
    from modoforge_runtime_server_common.avatar.service import EngineSession
    from modoforge_runtime_server_common.core.errors import InvalidRequestError

    class Engine:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []

        def generate(
            self,
            *,
            material: Path,
            material_kind: str,
            audio: Path,
            additional_speeches: tuple[Path, ...],
            speaker_audio_mode: str | None,
            speaker_bboxes: tuple[tuple[int, int, int, int] | None, ...],
            output: Path,
            prompt: str,
        ) -> dict[str, str]:
            self.requests.append(locals() | {})
            output.write_bytes(b"avatar")
            return {"output_path": str(output)}

        def close(self) -> None:
            pass

    engine = Engine()
    session = EngineSession(
        provider_name="demo",
        model="demo/model",
        engine=engine,
        params={
            "prompt": ParamSpec(
                key="prompt", description="prompt", default="speaking",
                request_sources=("top.prompt",), provider_arg="prompt",
            ),
        },
        material_kind=("image", "video"),
        material_arg="material",
    )
    request = AvatarGenerationRequest.model_validate({
        "model": "demo/model",
        "material": {"kind": "video", "path": str(tmp_path / "input.mp4")},
        "speech": {"audio_path": str(tmp_path / "one.wav")},
        "additional_speeches": [{"audio_path": str(tmp_path / "two.wav")}],
        "output_path": str(tmp_path / "output.mp4"),
        "speaker_count": 2,
        "speaker_audio_mode": "sequential",
        "speaker_bboxes": [
            {"x_min": 0, "y_min": 1, "x_max": 100, "y_max": 101},
            {"x_min": 100, "y_min": 1, "x_max": 200, "y_max": 101},
        ],
        "prompt": "two people talking",
    })
    session(request, generation_id="generation_1", session_id=None, utterance_id=None)
    received = engine.requests[0]
    assert received["material"] == tmp_path / "input.mp4"
    assert received["material_kind"] == "video"
    assert received["audio"] == tmp_path / "one.wav"
    assert received["additional_speeches"] == (tmp_path / "two.wav",)
    assert received["speaker_audio_mode"] == "sequential"
    assert received["speaker_bboxes"] == (
        (0, 1, 100, 101), (100, 1, 200, 101),
    )
    assert received["prompt"] == "two people talking"

    invalid = request.model_copy(update={"speaker_count": 1})
    with pytest.raises(InvalidRequestError, match="must match"):
        session.validate(invalid)


def test_avatar_engine_session_maps_partial_audio_slots_and_background_bboxes(
    tmp_path: Path,
) -> None:
    from modoforge_runtime_server_common.avatar.schema import AvatarGenerationRequest
    from modoforge_runtime_server_common.avatar.service import EngineSession

    class Engine:
        def __init__(self) -> None:
            self.request: dict[str, Any] = {}

        def generate(
            self,
            *,
            image: Path,
            audio: Path,
            additional_speeches: tuple[Path, ...],
            speaker_audio_slots: tuple[int, ...],
            background_speaker_bboxes: tuple[
                tuple[int, int, int, int], ...
            ],
            output: Path,
        ) -> dict[str, str]:
            self.request = {
                "image": image,
                "audio": audio,
                "additional_speeches": additional_speeches,
                "speaker_audio_slots": speaker_audio_slots,
                "background_speaker_bboxes": background_speaker_bboxes,
                "output": output,
            }
            return {"output_path": str(output)}

        def close(self) -> None:
            pass

    engine = Engine()
    session = EngineSession(
        provider_name="demo", model="demo/model", engine=engine, params={},
        material_kind="image", material_arg="image",
    )
    request = AvatarGenerationRequest.model_validate({
        "model": "demo/model",
        "material": {"kind": "image", "path": str(tmp_path / "input.png")},
        "speech": {"audio_path": str(tmp_path / "speaker-two.wav")},
        "output_path": str(tmp_path / "output.mp4"),
        "speaker_count": 2,
        "speaker_audio_slots": [1],
        "background_speaker_bboxes": [
            {"x_min": 10, "y_min": 20, "x_max": 30, "y_max": 40},
        ],
    })
    session(request, generation_id="generation_1", session_id=None, utterance_id=None)
    assert engine.request["additional_speeches"] == ()
    assert engine.request["speaker_audio_slots"] == (1,)
    assert engine.request["background_speaker_bboxes"] == ((10, 20, 30, 40),)


def test_avatar_run_server_consumes_standard_namespace(
    tmp_path: Path, monkeypatch,
) -> None:
    from modoforge_runtime_server_common.avatar import server

    session = object()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        server,
        "run_session",
        lambda current, **options: (
            captured.update(session=current, **options) or 0
        ),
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
    assert server.run_server(
        args,
        session,
        runtime="avatar-demo",
        resolved_device="cuda:0",
        title="Demo",
        load_options={"dtype": "float16"},
        generations_directory=tmp_path / "generations",
    ) == 0
    assert captured == {
        "session": session,
        "runtime": "avatar-demo",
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


def test_lip_sync_engine_session_maps_declared_generation_options(
    tmp_path: Path,
) -> None:
    from modoforge_runtime_server_common.core.errors import InvalidRequestError
    from modoforge_runtime_server_common.lip_sync.schema import (
        LipSyncGenerationRequest,
    )
    from modoforge_runtime_server_common.lip_sync.service import EngineSession

    class Engine:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []
            self.validated: list[dict[str, Any]] = []
            self.closed = 0

        def generate(
            self,
            *,
            video: Path,
            audio: Path,
            output: Path,
            steps: int,
            guidance: float,
            enabled: bool,
            seed: int,
        ) -> dict[str, str]:
            values = {
                "video": video, "audio": audio, "output": output,
                "steps": steps, "guidance": guidance,
                "enabled": enabled, "seed": seed,
            }
            self.requests.append(values)
            output.write_bytes(b"synced")
            return {"output_path": str(output)}

        def validate_generation_options(self, **kwargs: Any) -> None:
            self.validated.append(kwargs)
            if kwargs["steps"] > 50:
                raise ValueError("steps must not exceed 50")

        def close(self) -> None:
            self.closed += 1

    params = {
        "steps": ParamSpec(
            key="steps", description="steps", default=20, type=int,
            request_sources=("modoforge.steps",), provider_arg="steps",
        ),
        "guidance": ParamSpec(
            key="guidance", description="guidance", default=1.5, type=float,
            request_sources=("modoforge.guidance",), provider_arg="guidance",
        ),
        "enabled": ParamSpec(
            key="enabled", description="enabled", default=True,
            action="boolean_optional", request_sources=("modoforge.enabled",),
            provider_arg="enabled",
        ),
        "seed": ParamSpec(
            key="seed", description="seed", default=1247, type=int,
            request_sources=("modoforge.seed",), provider_arg="seed",
        ),
        "load-only": ParamSpec(
            key="load-only", description="load only", default="startup",
            request_sources=("load_options.load_only",),
            provider_arg="load_only",
        ),
    }
    engine = Engine()
    session = EngineSession(
        provider_name="demo", model="demo/model", engine=engine, params=params,
    )
    request = LipSyncGenerationRequest.model_validate({
        "model": "demo/model",
        "visual": {"kind": "video", "path": str(tmp_path / "input.mp4")},
        "audio": {"path": str(tmp_path / "audio.wav")},
        "output_path": str(tmp_path / "output.mp4"),
        "extra_body": {"modoforge": {
            "steps": 24, "guidance": 2, "enabled": False, "seed": 0,
        }},
    })
    assert session.validate(request) == {
        "steps": 24, "guidance": 2.0, "enabled": False, "seed": 0,
    }
    session(request, generation_id="generation_1")
    assert engine.requests == [{
        "video": tmp_path / "input.mp4",
        "audio": tmp_path / "audio.wav",
        "output": tmp_path / "output.mp4",
        "steps": 24,
        "guidance": 2.0,
        "enabled": False,
        "seed": 0,
    }]
    assert engine.validated[-1]["seed"] == 0

    for modoforge, message in (
        ({"unknown": 1}, "unsupported Lip Sync generation options"),
        ({"steps": True}, "must be an integer"),
        ({"steps": 51}, "steps must not exceed 50"),
    ):
        invalid = request.model_copy(
            update={"extra_body": {"modoforge": modoforge}},
        )
        with pytest.raises(InvalidRequestError, match=message):
            session.validate(invalid)
    image_request = request.model_copy(
        update={"visual": request.visual.model_copy(update={"kind": "image"})},
    )
    with pytest.raises(InvalidRequestError, match="requires video"):
        session.validate(image_request)
    session.close()
    session.close()
    assert engine.closed == 1


def test_lip_sync_run_session_owns_service_and_engine_lifecycle(
    tmp_path: Path, monkeypatch,
) -> None:
    from modoforge_runtime_server_common.lip_sync import server
    from modoforge_runtime_server_common.lip_sync.service import EngineSession

    class Engine:
        def __init__(self) -> None:
            self.closed = 0

        def generate(
            self, *, video: Path, audio: Path, output: Path,
        ) -> dict[str, str]:
            output.write_bytes(b"synced")
            return {"output_path": str(output)}

        def close(self) -> None:
            self.closed += 1

    engine = Engine()
    session = EngineSession(
        provider_name="demo", model="demo/model", engine=engine, params={},
    )
    captured: dict[str, Any] = {}

    def fake_run(service, **options):
        captured.update(service=service, **options)
        raise RuntimeError("server failed")

    monkeypatch.setattr(server, "run", fake_run)
    with pytest.raises(RuntimeError, match="server failed"):
        server.run_session(
            session,
            runtime="lip-sync-demo",
            requested_device="cuda",
            resolved_device="cuda:0",
            state_file=tmp_path / "state.json",
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
            parent_pid=0,
        )
    assert captured["service"].finite.accepting is False
    assert engine.closed == 1


def test_lip_sync_run_server_consumes_standard_namespace(
    tmp_path: Path, monkeypatch,
) -> None:
    from modoforge_runtime_server_common.lip_sync import server

    session = object()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        server,
        "run_session",
        lambda current, **options: (
            captured.update(session=current, **options) or 0
        ),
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
    assert server.run_server(
        args,
        session,
        runtime="lip-sync-demo",
        resolved_device="cuda:0",
        title="Demo",
        load_options={"dtype": "float16"},
        generations_directory=tmp_path / "generations",
    ) == 0
    assert captured == {
        "session": session,
        "runtime": "lip-sync-demo",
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


def test_lip_sync_load_options_require_json_object(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.core.errors import InvalidRequestError
    from modoforge_runtime_server_common.lip_sync.server import read_load_options

    path = tmp_path / "load-options.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(InvalidRequestError, match="must contain a JSON object"):
        read_load_options(path)


def test_audio_generation_routes_keep_domains_separate(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.audio.service import GenerationService
    from modoforge_runtime_server_common.audio.music.router import create_music_router
    from modoforge_runtime_server_common.audio.sound.router import create_sound_router
    from modoforge_runtime_server_common.audio.video_foley.router import (
        create_video_foley_router,
    )
    from modoforge_runtime_server_common.core.app import create_runtime_app
    from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
    from modoforge_runtime_server_common.core.state import ServerStateStore, build_state_payload

    reference = tmp_path / "reference.wav"
    video = tmp_path / "input.mp4"
    sound_output = tmp_path / "sound.wav"
    music_output = tmp_path / "music.wav"
    foley_output = tmp_path / "foley.wav"
    reference.write_bytes(b"reference")
    video.write_bytes(b"video")
    received: list[Any] = []

    def write_audio(request, **_context):
        received.append(request)
        Path(request.output_path).write_bytes(b"audio")

    sound = GenerationService(
        provider_kind="sound-generation", provider="demo", model="demo/model",
        handler=write_audio,
    )
    music = GenerationService(
        provider_kind="music-generation", provider="demo-music", model="demo/model",
        handler=write_audio,
    )
    foley = GenerationService(
        provider_kind="video-foley-generation", provider="demo-foley",
        model="demo/model", handler=write_audio,
    )
    store = ServerStateStore(
        tmp_path / "state.json",
        build_state_payload(
            runtime="audio-demo", provider="demo", model="demo/model",
            requested_device="cuda", resolved_device="cuda:0", parent_pid=1,
            endpoint={"transport": "tcp"},
        ),
    )
    app = create_runtime_app(
        title="Audio Demo", model_info={"model": "demo/model"}, state_store=store,
        lifecycle=ServerLifecycle(
            close_hooks=(sound.close, music.close, foley.close),
        ),
        routers=(
            create_sound_router(sound),
            create_music_router(music),
            create_video_foley_router(foley),
        ),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        unknown = client.post(
            "/v1/audio/sound/generations",
            json={
                "model": "demo/model", "prompt": "rain",
                "output_path": str(sound_output), "video": {"path": str(video)},
            },
        )
        assert unknown.status_code == 422
        relative = client.post(
            "/v1/audio/video-foley/generations",
            json={
                "model": "demo/model", "video": {"path": "relative.mp4"},
                "output_path": str(foley_output),
            },
        )
        assert relative.status_code == 400
        mismatch = client.post(
            "/v1/audio/music/generations",
            json={
                "model": "other/model", "prompt": "strings",
                "output_path": str(music_output),
            },
        )
        assert mismatch.status_code == 409
        accepted_sound = client.post(
            "/v1/audio/sound/generations",
            json={
                "model": "demo/model",
                "prompt": "rain on glass",
                "reference_audio": {"path": str(reference)},
                "duration_sec": 4.0,
                "seed": 0,
                "output_path": str(sound_output),
            },
        )
        assert accepted_sound.status_code == 202
        accepted_music = client.post(
            "/v1/audio/music/generations",
            json={
                "model": "demo/model",
                "prompt": "quiet strings",
                "mode": "instrumental",
                "references": [{"kind": "melody", "path": str(reference)}],
                "output_path": str(music_output),
            },
        )
        assert accepted_music.status_code == 202
        accepted_foley = client.post(
            "/v1/audio/video-foley/generations",
            json={
                "model": "demo/model",
                "video": {"path": str(video)},
                "prompt": "cloth rustle",
                "output_path": str(foley_output),
            },
        )
        assert accepted_foley.status_code == 202
        for response in (accepted_sound, accepted_music, accepted_foley):
            payload = response.json()
            completed = _wait(
                client,
                response.request.url.path + f"/{payload['generation_id']}",
            )
            assert completed["status"] == "completed"
            assert completed["provider_kind"] in {
                "sound-generation", "music-generation", "video-foley-generation",
            }
    assert [type(request).__name__ for request in received] == [
        "SoundGenerationRequest", "MusicGenerationRequest",
        "VideoFoleyGenerationRequest",
    ]


def test_audio_default_server_is_optional_complete_assembly(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.audio.service import GenerationService
    from modoforge_runtime_server_common.audio.sound.server import create_app

    output = tmp_path / "sound.wav"

    def render(request, **_context):
        Path(request.output_path).write_bytes(b"sound")

    service = GenerationService(
        provider_kind="sound-generation", provider="demo", model="demo/model",
        handler=render,
    )
    app = create_app(
        service,
        runtime="audio-demo",
        requested_device="cuda",
        resolved_device="cuda:0",
        state_file=tmp_path / "audio-state.json",
        endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8767},
        parent_pid=1,
    )
    with TestClient(app) as client:
        model = client.get("/v1/modoforge/runtime/model").json()
        accepted = client.post(
            "/v1/audio/sound/generations",
            json={
                "model": "demo/model",
                "prompt": "rain",
                "output_path": str(output),
            },
        ).json()
        completed = _wait(
            client, f"/v1/audio/sound/generations/{accepted['generation_id']}"
        )
    assert model["served_provider_identities"] == ["sound-generation:demo"]
    assert model["protocols"] == ["sound-generation-v1"]
    assert model["provider_kind"] == "sound-generation"
    assert completed["status"] == "completed"


def test_audio_engine_session_maps_declared_generation_options(
    tmp_path: Path,
) -> None:
    from modoforge_runtime_server_common.audio.sound.schema import SoundGenerationRequest
    from modoforge_runtime_server_common.audio.sound.service import EngineSession
    from modoforge_runtime_server_common.core.errors import InvalidRequestError

    class Engine:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []
            self.validated: list[dict[str, Any]] = []
            self.closed = 0

        def generate(
            self,
            *,
            prompt: str,
            output: Path,
            duration: float,
            steps: int,
            guidance: float,
            enabled: bool,
            seed: int,
        ) -> dict[str, str]:
            values = {
                "prompt": prompt, "output": output, "duration": duration,
                "steps": steps, "guidance": guidance,
                "enabled": enabled, "seed": seed,
            }
            self.requests.append(values)
            output.write_bytes(b"audio")
            return {"output_path": str(output)}

        def validate_generation_options(self, **kwargs: Any) -> None:
            self.validated.append(kwargs)
            if kwargs["steps"] > 80:
                raise ValueError("steps must not exceed 80")

        def close(self) -> None:
            self.closed += 1

    params = {
        "steps": ParamSpec(
            key="steps", description="steps", default=30, type=int,
            request_sources=("modoforge.steps",), provider_arg="steps",
        ),
        "guidance": ParamSpec(
            key="guidance", description="guidance", default=1.0, type=float,
            request_sources=("modoforge.guidance",), provider_arg="guidance",
        ),
        "enabled": ParamSpec(
            key="enabled", description="enabled", default=True,
            action="boolean_optional", request_sources=("modoforge.enabled",),
            provider_arg="enabled",
        ),
        "seed": ParamSpec(
            key="seed", description="seed", default=123, type=int,
            request_sources=("top.seed", "modoforge.seed"), provider_arg="seed",
        ),
        "load-only": ParamSpec(
            key="load-only", description="load only", default="startup",
            request_sources=("load_options.load_only",), provider_arg="load_only",
        ),
    }
    engine = Engine()
    session = EngineSession(
        provider_name="demo",
        model="demo/model",
        engine=engine,
        params=params,
    )
    request = SoundGenerationRequest.model_validate({
        "model": "demo/model",
        "prompt": "rain",
        "duration_sec": 4,
        "seed": 0,
        "output_path": str(tmp_path / "output.wav"),
        "extra_body": {"modoforge": {
            "steps": 40, "guidance": 2, "enabled": False,
        }},
    })
    assert session.validate(request) == {
        "steps": 40, "guidance": 2.0, "enabled": False,
    }
    session(request, generation_id="generation_1")
    assert engine.requests == [{
        "prompt": "rain",
        "output": tmp_path / "output.wav",
        "duration": 4.0,
        "steps": 40,
        "guidance": 2.0,
        "enabled": False,
        "seed": 0,
    }]
    assert engine.validated[-1]["seed"] == 0

    for modoforge, message in (
        ({"unknown": 1}, "unsupported Sound generation options"),
        ({"steps": True}, "must be an integer"),
        ({"steps": 81}, "steps must not exceed 80"),
    ):
        invalid = request.model_copy(
            update={"extra_body": {"modoforge": modoforge}},
        )
        with pytest.raises(InvalidRequestError, match=message):
            session.validate(invalid)
    session.close()
    session.close()
    assert engine.closed == 1


def test_audio_run_session_owns_service_and_engine_lifecycle(
    tmp_path: Path, monkeypatch,
) -> None:
    from modoforge_runtime_server_common.audio.sound import server
    from modoforge_runtime_server_common.audio.sound.service import EngineSession

    class Engine:
        def __init__(self) -> None:
            self.closed = 0

        def generate(self, *, prompt: str, output: Path) -> dict[str, str]:
            output.write_bytes(b"audio")
            return {"output_path": str(output)}

        def close(self) -> None:
            self.closed += 1

    engine = Engine()
    session = EngineSession(
        provider_name="demo",
        model="demo/model",
        engine=engine,
        params={},
    )
    captured: dict[str, Any] = {}

    def fake_run(service, **options):
        captured.update(service=service, **options)
        raise RuntimeError("server failed")

    monkeypatch.setattr(server, "run", fake_run)
    with pytest.raises(RuntimeError, match="server failed"):
        server.run_session(
            session,
            runtime="audio-demo",
            requested_device="cuda",
            resolved_device="cuda:0",
            state_file=tmp_path / "state.json",
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
            parent_pid=0,
        )
    assert captured["service"].finite.accepting is False
    assert engine.closed == 1


def test_audio_run_server_consumes_standard_namespace(
    tmp_path: Path, monkeypatch,
) -> None:
    from modoforge_runtime_server_common.audio.sound import server

    session = object()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        server,
        "run_session",
        lambda current, **options: (
            captured.update(session=current, **options) or 0
        ),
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
    assert server.run_server(
        args,
        session,
        runtime="audio-demo",
        resolved_device="cuda:0",
        title="Demo",
        load_options={"dtype": "float16"},
        generations_directory=tmp_path / "generations",
    ) == 0
    assert captured == {
        "session": session,
        "runtime": "audio-demo",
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


def test_audio_load_options_require_json_object(tmp_path: Path) -> None:
    from modoforge_runtime_server_common.audio.sound.server import read_load_options
    from modoforge_runtime_server_common.core.errors import InvalidRequestError

    path = tmp_path / "load-options.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(InvalidRequestError, match="must contain a JSON object"):
        read_load_options(path)
