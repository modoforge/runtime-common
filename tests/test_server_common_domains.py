"""Domain route, default server assembly, and EngineSession option contracts."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_server_common.audio.music.router import create_music_router
from modoforge_runtime_server_common.audio.service import GenerationService as AudioGenerationService
from modoforge_runtime_server_common.audio.sound.router import create_sound_router
from modoforge_runtime_server_common.audio.sound.schema import SoundGenerationRequest
from modoforge_runtime_server_common.audio.sound.server import create_app as create_sound_app
from modoforge_runtime_server_common.audio.sound.service import EngineSession as SoundEngineSession
from modoforge_runtime_server_common.audio.video_foley.router import create_video_foley_router
from modoforge_runtime_server_common.avatar.router import create_avatar_router
from modoforge_runtime_server_common.avatar.schema import AvatarGenerationRequest
from modoforge_runtime_server_common.avatar.server import create_app as create_avatar_app
from modoforge_runtime_server_common.avatar.service import (
    EngineSession as AvatarEngineSession,
)
from modoforge_runtime_server_common.avatar.service import (
    GenerationService as AvatarGenerationService,
)
from modoforge_runtime_server_common.avatar.session import SessionService as AvatarSessionService
from modoforge_runtime_server_common.core.app import create_runtime_app
from modoforge_runtime_server_common.core.errors import InvalidRequestError
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.core.state import ServerStateStore, build_state_payload
from modoforge_runtime_server_common.lip_sync.router import create_lip_sync_router
from modoforge_runtime_server_common.lip_sync.schema import LipSyncGenerationRequest
from modoforge_runtime_server_common.lip_sync.server import create_app as create_lip_sync_app
from modoforge_runtime_server_common.lip_sync.service import (
    EngineSession as LipSyncEngineSession,
)
from modoforge_runtime_server_common.lip_sync.service import (
    GenerationService as LipSyncGenerationService,
)


def _wait(client: TestClient, path: str, *, timeout_sec: float = 2.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    payload: dict[str, Any] = {}
    while time.monotonic() < deadline:
        payload = client.get(path).json()
        if payload.get("status") in {"completed", "failed", "cancelled"}:
            return payload
        time.sleep(0.01)
    raise AssertionError(f"generation at {path} did not reach terminal status within {timeout_sec}s: {payload!r}")


def _state_store(tmp_path: Path, runtime: str) -> ServerStateStore:
    return ServerStateStore(
        tmp_path / "state.json",
        build_state_payload(
            runtime=runtime,
            provider="demo",
            model="demo/model",
            requested_device="cuda",
            resolved_device="cuda:0",
            parent_pid=1,
            endpoint={"transport": "tcp"},
        ),
    )


def test_avatar_generation_and_session_routes(tmp_path: Path) -> None:
    audio = tmp_path / "speech.wav"
    output = tmp_path / "avatar.mp4"
    audio.write_bytes(b"audio")
    loaded: list[str] = []

    def render(request, **_context):
        Path(request.output_path).write_bytes(b"video")

    generations = AvatarGenerationService(provider="demo", model="demo/model", handler=render)
    sessions = AvatarSessionService(
        generations=generations,
        load_avatar=lambda avatar_id, _options: loaded.append(avatar_id),
    )
    app = create_runtime_app(
        title="Avatar Demo",
        model_info={"runtime": "avatar-demo", "model": "demo/model"},
        state_store=_state_store(tmp_path, "avatar-demo"),
        lifecycle=ServerLifecycle(close_hooks=(generations.close,)),
        routers=(create_avatar_router(generations, sessions=sessions),),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        relative = client.post(
            "/v1/avatar/generations",
            json={
                "model": "demo/model", "avatar_id": "presenter",
                "speech": {"audio_path": "relative.wav"}, "output_path": str(output),
            },
        )
        assert relative.status_code == 400
        mismatch = client.post(
            "/v1/avatar/generations",
            json={
                "model": "other/model", "avatar_id": "presenter",
                "speech": {"audio_path": str(audio)}, "output_path": str(output),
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
        completed = _wait(client, f"/v1/avatar/generations/{accepted.json()['generation_id']}")
        assert completed["status"] == "completed"
        assert completed["session_id"] == session["session_id"]
        assert loaded == ["presenter"]


def test_lip_sync_has_independent_schema_and_routes(tmp_path: Path) -> None:
    visual = tmp_path / "input.mp4"
    audio = tmp_path / "audio.wav"
    output = tmp_path / "output.mp4"
    visual.write_bytes(b"video")
    audio.write_bytes(b"audio")
    received: list[Any] = []

    def render(request, **_context):
        received.append(request)
        Path(request.output_path).write_bytes(b"synced")

    generations = LipSyncGenerationService(provider="demo", model="demo/model", handler=render)
    app = create_runtime_app(
        title="Lip Sync Demo",
        model_info={"model": "demo/model"},
        state_store=_state_store(tmp_path, "lip-sync-demo"),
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
        completed = _wait(client, f"/v1/lip-sync/generations/{accepted.json()['generation_id']}")
        assert completed["status"] == "completed"
        assert received[0].visual.path == str(visual)
        assert output.read_bytes() == b"synced"


def test_audio_generation_routes_keep_domains_separate(tmp_path: Path) -> None:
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

    sound = AudioGenerationService(provider_kind="sound-generation", provider="demo", model="demo/model", handler=write_audio)
    music = AudioGenerationService(provider_kind="music-generation", provider="demo-music", model="demo/model", handler=write_audio)
    foley = AudioGenerationService(provider_kind="video-foley-generation", provider="demo-foley", model="demo/model", handler=write_audio)
    app = create_runtime_app(
        title="Audio Demo",
        model_info={"model": "demo/model"},
        state_store=_state_store(tmp_path, "audio-demo"),
        lifecycle=ServerLifecycle(close_hooks=(sound.close, music.close, foley.close)),
        routers=(create_sound_router(sound), create_music_router(music), create_video_foley_router(foley)),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post(
            "/v1/audio/sound/generations",
            json={"model": "demo/model", "prompt": "rain", "output_path": str(sound_output), "video": {"path": str(video)}},
        ).status_code == 422
        assert client.post(
            "/v1/audio/video-foley/generations",
            json={"model": "demo/model", "video": {"path": "relative.mp4"}, "output_path": str(foley_output)},
        ).status_code == 400
        assert client.post(
            "/v1/audio/music/generations",
            json={"model": "other/model", "prompt": "strings", "output_path": str(music_output)},
        ).status_code == 409

        submissions = (
            (
                "sound-generation",
                client.post(
                    "/v1/audio/sound/generations",
                    json={
                        "model": "demo/model", "prompt": "rain on glass",
                        "reference_audio": {"path": str(reference)}, "duration_sec": 4.0,
                        "seed": 0, "output_path": str(sound_output),
                    },
                ),
            ),
            (
                "music-generation",
                client.post(
                    "/v1/audio/music/generations",
                    json={
                        "model": "demo/model", "prompt": "quiet strings", "mode": "instrumental",
                        "references": [{"kind": "melody", "path": str(reference)}], "output_path": str(music_output),
                    },
                ),
            ),
            (
                "video-foley-generation",
                client.post(
                    "/v1/audio/video-foley/generations",
                    json={
                        "model": "demo/model", "video": {"path": str(video)},
                        "prompt": "cloth rustle", "output_path": str(foley_output),
                    },
                ),
            ),
        )
        for expected_kind, response in submissions:
            assert response.status_code == 202
            payload = response.json()
            completed = _wait(client, f"{response.request.url.path}/{payload['generation_id']}")
            assert completed["status"] == "completed"
            assert completed["provider_kind"] == expected_kind

    assert [type(request).__name__ for request in received] == [
        "SoundGenerationRequest",
        "MusicGenerationRequest",
        "VideoFoleyGenerationRequest",
    ]


@pytest.mark.parametrize(
    ("domain", "route", "identity", "protocol", "extra_model_fields"),
    [
        ("avatar", "/v1/avatar/generations", "avatar-video:demo", "avatar-generation-v1", {}),
        ("lip_sync", "/v1/lip-sync/generations", "lip-sync:demo", "lip-sync-generation-v1", {}),
        ("sound", "/v1/audio/sound/generations", "sound-generation:demo", "sound-generation-v1", {"provider_kind": "sound-generation"}),
    ],
)
def test_default_domain_server_assembly(
    tmp_path: Path, domain: str, route: str, identity: str, protocol: str, extra_model_fields: dict[str, str],
) -> None:
    audio = tmp_path / "audio.wav"
    visual = tmp_path / "input.mp4"
    output = tmp_path / "out.bin"
    audio.write_bytes(b"audio")
    visual.write_bytes(b"video")

    def render(request, **_context):
        Path(request.output_path).write_bytes(b"ok")

    if domain == "avatar":
        service = AvatarGenerationService(provider="demo", model="demo/model", handler=render)
        app = create_avatar_app(
            service, runtime="avatar-demo", requested_device="cuda", resolved_device="cuda:0",
            state_file=tmp_path / "state.json", endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765}, parent_pid=1,
        )
        body = {"model": "demo/model", "avatar_id": "presenter", "speech": {"audio_path": str(audio)}, "output_path": str(output)}
    elif domain == "lip_sync":
        service = LipSyncGenerationService(provider="demo", model="demo/model", handler=render)
        app = create_lip_sync_app(
            service, runtime="lip-sync-demo", requested_device="cuda", resolved_device="cuda:0",
            state_file=tmp_path / "state.json", endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8766}, parent_pid=1,
        )
        body = {"model": "demo/model", "visual": {"kind": "video", "path": str(visual)}, "audio": {"path": str(audio)}, "output_path": str(output)}
    else:
        service = AudioGenerationService(provider_kind="sound-generation", provider="demo", model="demo/model", handler=render)
        app = create_sound_app(
            service, runtime="audio-demo", requested_device="cuda", resolved_device="cuda:0",
            state_file=tmp_path / "state.json", endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8767}, parent_pid=1,
        )
        body = {"model": "demo/model", "prompt": "rain", "output_path": str(output)}

    with TestClient(app) as client:
        model = client.get("/v1/modoforge/runtime/model").json()
        accepted = client.post(route, json=body).json()
        completed = _wait(client, f"{route}/{accepted['generation_id']}")

    assert model["served_provider_identities"] == [identity]
    assert model["protocols"] == [protocol]
    for key, value in extra_model_fields.items():
        assert model[key] == value
    assert completed["status"] == "completed"


def test_avatar_engine_session_maps_declared_generation_options(tmp_path: Path) -> None:
    class Engine:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []
            self.validated: list[dict[str, Any]] = []
            self.closed = 0

        def generate(
            self, *, image: Path, audio: Path, output: Path,
            width: int, height: int, fps: int, video_length: int, seed: int,
        ) -> dict[str, str]:
            self.requests.append({
                "image": image, "audio": audio, "output": output,
                "width": width, "height": height, "fps": fps, "video_length": video_length, "seed": seed,
            })
            output.write_bytes(b"avatar")
            return {"output_path": str(output)}

        def validate_generation_options(self, **kwargs: Any) -> None:
            self.validated.append(kwargs)
            if kwargs["width"] % 8:
                raise ValueError("width must be a multiple of 8")

        def close(self) -> None:
            self.closed += 1

    params = {
        "width": ParamSpec(key="width", description="width", default=512, type=int, request_sources=("top.width", "modoforge.width"), provider_arg="width"),
        "height": ParamSpec(key="height", description="height", default=512, type=int, request_sources=("top.height", "modoforge.height"), provider_arg="height"),
        "fps": ParamSpec(key="fps", description="fps", default=24, type=int, request_sources=("top.fps", "modoforge.fps"), provider_arg="fps"),
        "video-length": ParamSpec(key="video-length", description="frames", default=1200, type=int, request_sources=("modoforge.video_length", "modoforge.max_frames"), provider_arg="video_length"),
        "seed": ParamSpec(key="seed", description="seed", default=420, type=int, request_sources=("modoforge.seed",), provider_arg="seed"),
        "load-only": ParamSpec(key="load-only", description="load only", default="startup", request_sources=("load_options.load_only",), provider_arg="load_only"),
    }
    engine = Engine()
    session = AvatarEngineSession(
        provider_name="demo", model="demo/model", engine=engine, params=params,
        material_kind="image", material_arg="image",
    )
    request = AvatarGenerationRequest.model_validate({
        "model": "demo/model",
        "material": {"kind": "image", "path": str(tmp_path / "input.png")},
        "speech": {"audio_path": str(tmp_path / "audio.wav")},
        "output_path": str(tmp_path / "output.mp4"),
        "width": 640, "height": 512, "fps": 30,
        "extra_body": {"modoforge": {"max_frames": 240, "seed": 0}},
    })
    assert session.validate(request) == {"width": 640, "height": 512, "video_length": 240, "seed": 0, "fps": 30}
    session(request, generation_id="generation_1", session_id=None, utterance_id=None)
    assert engine.requests == [{
        "image": tmp_path / "input.png", "audio": tmp_path / "audio.wav", "output": tmp_path / "output.mp4",
        "width": 640, "height": 512, "fps": 30, "video_length": 240, "seed": 0,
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
    video = request.model_copy(update={"material": request.material.model_copy(update={"kind": "video"})})
    with pytest.raises(InvalidRequestError, match="requires image material"):
        session.validate(video)
    session.close()
    session.close()
    assert engine.closed == 1


def test_avatar_engine_session_materialless_and_multi_speaker(tmp_path: Path) -> None:
    class MateriallessEngine:
        def __init__(self) -> None:
            self.request: dict[str, Any] = {}

        def generate(self, *, image: Path | None, audio: Path, output: Path) -> dict[str, str]:
            self.request = {"image": image, "audio": audio, "output": output}
            return {"output_path": str(output)}

        def close(self) -> None:
            pass

    request = AvatarGenerationRequest.model_validate({
        "model": "demo/model",
        "speech": {"audio_path": str(tmp_path / "audio.wav")},
        "output_path": str(tmp_path / "output.mp4"),
    })
    engine = MateriallessEngine()
    strict = AvatarEngineSession(
        provider_name="demo", model="demo/model", engine=engine, params={},
        material_kind="image", material_arg="image",
    )
    with pytest.raises(InvalidRequestError, match="requires inline material"):
        strict.validate(request)
    materialless = AvatarEngineSession(
        provider_name="demo", model="demo/model", engine=engine, params={},
        material_kind="image", material_arg="image", allow_materialless=True,
    )
    materialless(request, generation_id="generation_1", session_id=None, utterance_id=None)
    assert engine.request["image"] is None

    class MultiSpeakerEngine:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []

        def generate(
            self, *, material: Path, material_kind: str, audio: Path,
            additional_speeches: tuple[Path, ...], speaker_audio_mode: str | None,
            speaker_bboxes: tuple[tuple[int, int, int, int] | None, ...], output: Path, prompt: str,
        ) -> dict[str, str]:
            self.requests.append({
                "material": material, "material_kind": material_kind, "audio": audio,
                "additional_speeches": additional_speeches, "speaker_audio_mode": speaker_audio_mode,
                "speaker_bboxes": speaker_bboxes, "output": output, "prompt": prompt,
            })
            output.write_bytes(b"avatar")
            return {"output_path": str(output)}

        def close(self) -> None:
            pass

    multi_engine = MultiSpeakerEngine()
    multi_session = AvatarEngineSession(
        provider_name="demo",
        model="demo/model",
        engine=multi_engine,
        params={"prompt": ParamSpec(key="prompt", description="prompt", default="speaking", request_sources=("top.prompt",), provider_arg="prompt")},
        material_kind=("image", "video"),
        material_arg="material",
    )
    multi_request = AvatarGenerationRequest.model_validate({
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
    multi_session(multi_request, generation_id="generation_1", session_id=None, utterance_id=None)
    assert multi_engine.requests[0] == {
        "material": tmp_path / "input.mp4",
        "material_kind": "video",
        "audio": tmp_path / "one.wav",
        "additional_speeches": (tmp_path / "two.wav",),
        "speaker_audio_mode": "sequential",
        "speaker_bboxes": ((0, 1, 100, 101), (100, 1, 200, 101)),
        "output": tmp_path / "output.mp4",
        "prompt": "two people talking",
    }
    with pytest.raises(InvalidRequestError, match="must match"):
        multi_session.validate(multi_request.model_copy(update={"speaker_count": 1}))


def test_avatar_engine_session_maps_partial_audio_slots_and_background_bboxes(tmp_path: Path) -> None:
    class SlotEngine:
        def __init__(self) -> None:
            self.request: dict[str, Any] = {}

        def generate(
            self, *, image: Path, audio: Path, additional_speeches: tuple[Path, ...],
            speaker_audio_slots: tuple[int, ...],
            background_speaker_bboxes: tuple[tuple[int, int, int, int], ...], output: Path,
        ) -> dict[str, str]:
            self.request = {
                "image": image, "audio": audio, "additional_speeches": additional_speeches,
                "speaker_audio_slots": speaker_audio_slots,
                "background_speaker_bboxes": background_speaker_bboxes, "output": output,
            }
            return {"output_path": str(output)}

        def close(self) -> None:
            pass

    engine = SlotEngine()
    session = AvatarEngineSession(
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
        "background_speaker_bboxes": [{"x_min": 10, "y_min": 20, "x_max": 30, "y_max": 40}],
    })
    session(request, generation_id="generation_1", session_id=None, utterance_id=None)
    assert engine.request["additional_speeches"] == ()
    assert engine.request["speaker_audio_slots"] == (1,)
    assert engine.request["background_speaker_bboxes"] == ((10, 20, 30, 40),)


def test_lip_sync_engine_session_maps_declared_generation_options(tmp_path: Path) -> None:
    class Engine:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []
            self.validated: list[dict[str, Any]] = []
            self.closed = 0

        def generate(
            self, *, video: Path, audio: Path, output: Path,
            steps: int, guidance: float, enabled: bool, seed: int,
        ) -> dict[str, str]:
            self.requests.append({
                "video": video, "audio": audio, "output": output,
                "steps": steps, "guidance": guidance, "enabled": enabled, "seed": seed,
            })
            output.write_bytes(b"synced")
            return {"output_path": str(output)}

        def validate_generation_options(self, **kwargs: Any) -> None:
            self.validated.append(kwargs)
            if kwargs["steps"] > 50:
                raise ValueError("steps must not exceed 50")

        def close(self) -> None:
            self.closed += 1

    params = {
        "steps": ParamSpec(key="steps", description="steps", default=20, type=int, request_sources=("modoforge.steps",), provider_arg="steps"),
        "guidance": ParamSpec(key="guidance", description="guidance", default=1.5, type=float, request_sources=("modoforge.guidance",), provider_arg="guidance"),
        "enabled": ParamSpec(key="enabled", description="enabled", default=True, action="boolean_optional", request_sources=("modoforge.enabled",), provider_arg="enabled"),
        "seed": ParamSpec(key="seed", description="seed", default=1247, type=int, request_sources=("modoforge.seed",), provider_arg="seed"),
        "load-only": ParamSpec(key="load-only", description="load only", default="startup", request_sources=("load_options.load_only",), provider_arg="load_only"),
    }
    engine = Engine()
    session = LipSyncEngineSession(provider_name="demo", model="demo/model", engine=engine, params=params)
    request = LipSyncGenerationRequest.model_validate({
        "model": "demo/model",
        "visual": {"kind": "video", "path": str(tmp_path / "input.mp4")},
        "audio": {"path": str(tmp_path / "audio.wav")},
        "output_path": str(tmp_path / "output.mp4"),
        "extra_body": {"modoforge": {"steps": 24, "guidance": 2, "enabled": False, "seed": 0}},
    })
    assert session.validate(request) == {"steps": 24, "guidance": 2.0, "enabled": False, "seed": 0}
    session(request, generation_id="generation_1")
    assert engine.requests == [{
        "video": tmp_path / "input.mp4", "audio": tmp_path / "audio.wav", "output": tmp_path / "output.mp4",
        "steps": 24, "guidance": 2.0, "enabled": False, "seed": 0,
    }]
    assert engine.validated[-1]["seed"] == 0

    for modoforge, message in (
        ({"unknown": 1}, "unsupported Lip Sync generation options"),
        ({"steps": True}, "must be an integer"),
        ({"steps": 51}, "steps must not exceed 50"),
    ):
        with pytest.raises(InvalidRequestError, match=message):
            session.validate(request.model_copy(update={"extra_body": {"modoforge": modoforge}}))
    with pytest.raises(InvalidRequestError, match="requires video"):
        session.validate(request.model_copy(update={"visual": request.visual.model_copy(update={"kind": "image"})}))
    session.close()
    session.close()
    assert engine.closed == 1


def test_audio_engine_session_maps_declared_generation_options(tmp_path: Path) -> None:
    class Engine:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []
            self.validated: list[dict[str, Any]] = []
            self.closed = 0

        def generate(
            self, *, prompt: str, output: Path, duration: float,
            steps: int, guidance: float, enabled: bool, seed: int,
        ) -> dict[str, str]:
            self.requests.append({
                "prompt": prompt, "output": output, "duration": duration,
                "steps": steps, "guidance": guidance, "enabled": enabled, "seed": seed,
            })
            output.write_bytes(b"audio")
            return {"output_path": str(output)}

        def validate_generation_options(self, **kwargs: Any) -> None:
            self.validated.append(kwargs)
            if kwargs["steps"] > 80:
                raise ValueError("steps must not exceed 80")

        def close(self) -> None:
            self.closed += 1

    params = {
        "steps": ParamSpec(key="steps", description="steps", default=30, type=int, request_sources=("modoforge.steps",), provider_arg="steps"),
        "guidance": ParamSpec(key="guidance", description="guidance", default=1.0, type=float, request_sources=("modoforge.guidance",), provider_arg="guidance"),
        "enabled": ParamSpec(key="enabled", description="enabled", default=True, action="boolean_optional", request_sources=("modoforge.enabled",), provider_arg="enabled"),
        "seed": ParamSpec(key="seed", description="seed", default=123, type=int, request_sources=("top.seed", "modoforge.seed"), provider_arg="seed"),
        "load-only": ParamSpec(key="load-only", description="load only", default="startup", request_sources=("load_options.load_only",), provider_arg="load_only"),
    }
    engine = Engine()
    session = SoundEngineSession(provider_name="demo", model="demo/model", engine=engine, params=params)
    request = SoundGenerationRequest.model_validate({
        "model": "demo/model",
        "prompt": "rain",
        "duration_sec": 4,
        "seed": 0,
        "output_path": str(tmp_path / "output.wav"),
        "extra_body": {"modoforge": {"steps": 40, "guidance": 2, "enabled": False}},
    })
    assert session.validate(request) == {"steps": 40, "guidance": 2.0, "enabled": False}
    session(request, generation_id="generation_1")
    assert engine.requests == [{
        "prompt": "rain", "output": tmp_path / "output.wav", "duration": 4.0,
        "steps": 40, "guidance": 2.0, "enabled": False, "seed": 0,
    }]
    assert engine.validated[-1]["seed"] == 0

    for modoforge, message in (
        ({"unknown": 1}, "unsupported Sound generation options"),
        ({"steps": True}, "must be an integer"),
        ({"steps": 81}, "steps must not exceed 80"),
    ):
        with pytest.raises(InvalidRequestError, match=message):
            session.validate(request.model_copy(update={"extra_body": {"modoforge": modoforge}}))
    session.close()
    session.close()
    assert engine.closed == 1
