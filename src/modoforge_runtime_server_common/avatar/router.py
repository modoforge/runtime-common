"""FastAPI router assembly for avatar-video Generations and Sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_server_common.core.errors import InvalidRequestError

from .schema import (
    AvatarGenerationRequest,
    AvatarSessionRequest,
    AvatarUtteranceRequest,
)
from .service import GenerationService
from .session import SessionService


def create_avatar_router(
    generations: GenerationService,
    *,
    sessions: SessionService | None = None,
    prefix: str = "/v1/avatar",
) -> Any:
    from fastapi import APIRouter

    router = APIRouter(prefix=prefix)

    @router.post("/generations", status_code=202)
    async def create_generation(request: AvatarGenerationRequest):
        _validate_generation_paths(request)
        state = await generations.create_generation(request)
        return generations.generation_payload(state.generation_id)

    @router.get("/generations/{generation_id}")
    async def get_generation(generation_id: str):
        return generations.generation_payload(generation_id)

    @router.delete("/generations/{generation_id}")
    async def cancel_generation(generation_id: str):
        return {"cancelled": await generations.cancel_generation(generation_id)}

    if sessions is not None:
        @router.post("/sessions")
        async def create_session(request: AvatarSessionRequest):
            session = await sessions.create_session(request)
            return sessions.session_payload(session.session_id)

        @router.get("/sessions/{session_id}")
        async def get_session(session_id: str):
            return sessions.session_payload(session_id)

        @router.post("/sessions/{session_id}/utterances", status_code=202)
        async def create_utterance(
            session_id: str,
            request: AvatarUtteranceRequest,
        ):
            _require_input_file(request.speech.audio_path, "utterance audio")
            _require_output_path(request.output_path, "output")
            state = await sessions.create_utterance(session_id, request)
            return generations.generation_payload(state.generation_id)

        @router.post("/sessions/{session_id}/interrupt")
        async def interrupt_session(session_id: str):
            return {"interrupted": await sessions.interrupt_session(session_id)}

        @router.delete("/sessions/{session_id}")
        async def close_session(session_id: str):
            return {"closed": await sessions.close_session(session_id)}

    return router


def _validate_generation_paths(request: AvatarGenerationRequest) -> None:
    if request.material is not None:
        _require_input_file(request.material.path, "material")
    _require_input_file(request.speech.audio_path, "speech audio")
    for index, speech in enumerate(request.additional_speeches):
        _require_input_file(speech.audio_path, f"additional speech {index}")
    _require_output_path(request.output_path, "output")


def _require_input_file(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise InvalidRequestError(f"{label} must be an absolute path: {value}")
    if not path.is_file():
        raise InvalidRequestError(f"{label} file does not exist: {path}")
    return path


def _require_output_path(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise InvalidRequestError(f"{label} must be an absolute path: {value}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


__all__ = ["create_avatar_router"]
