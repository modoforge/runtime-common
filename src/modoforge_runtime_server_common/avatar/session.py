"""Prepared-avatar Session resources built on standard Generations."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

from modoforge_runtime_server_common.core.errors import ConflictError, NotFoundError

from .schema import (
    AvatarGenerationRequest,
    AvatarSessionRequest,
    AvatarSpeechRequest,
    AvatarUtteranceRequest,
)
from .service import GenerationService, GenerationState


SessionStatus = Literal["creating", "ready", "stopped", "failed"]


class AvatarLoader(Protocol):
    def __call__(self, avatar_id: str, options: dict[str, Any]) -> Any: ...


@dataclass
class RenderSession:
    session_id: str
    avatar_id: str
    model: str
    status: SessionStatus = "creating"
    created_at: float = field(default_factory=time.time)
    generation_ids: list[str] = field(default_factory=list)
    utterances: dict[str, str] = field(default_factory=dict)
    current_generation_id: str | None = None
    error: dict[str, Any] | None = None


class SessionService:
    def __init__(
        self,
        *,
        generations: GenerationService,
        load_avatar: AvatarLoader,
    ) -> None:
        self.generations = generations
        self.load_avatar = load_avatar
        self.sessions: dict[str, RenderSession] = {}

    async def create_session(self, request: AvatarSessionRequest) -> RenderSession:
        self.generations.validate_model(request.model)
        session = RenderSession(
            session_id=f"session_{uuid.uuid4().hex}",
            avatar_id=request.avatar_id,
            model=self.generations.model,
        )
        try:
            self.load_avatar(request.avatar_id, request.options)
            session.status = "ready"
        except Exception as exc:
            session.status = "failed"
            session.error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        self.sessions[session.session_id] = session
        return session

    async def create_utterance(
        self,
        session_id: str,
        request: AvatarUtteranceRequest,
    ) -> GenerationState:
        session = self._session(session_id)
        if session.status != "ready":
            raise ConflictError(
                f"session is {session.status}",
                code="session_not_ready",
                error_type="AvatarSessionError",
            )
        if request.utterance_id in session.utterances:
            raise ConflictError(
                f"utterance already exists: {request.utterance_id}",
                code="duplicate_utterance",
                error_type="AvatarSessionError",
            )
        generation = await self.generations.create_generation(
            AvatarGenerationRequest(
                model=session.model,
                avatar_id=session.avatar_id,
                speech=AvatarSpeechRequest(audio_path=request.speech.audio_path),
                output_path=request.output_path,
                extra_body=request.extra_body,
            ),
            session_id=session_id,
            utterance_id=request.utterance_id,
        )
        session.generation_ids.append(generation.generation_id)
        session.utterances[request.utterance_id] = generation.generation_id
        return generation

    async def interrupt_session(self, session_id: str) -> bool:
        session = self._session(session_id)
        candidates = reversed(session.generation_ids)
        for generation_id in candidates:
            state = self.generations.store.get(generation_id)
            if state.status in {"queued", "running"}:
                return await self.generations.cancel_generation(generation_id)
        return False

    async def close_session(self, session_id: str) -> bool:
        session = self._session(session_id)
        for generation_id in session.generation_ids:
            state = self.generations.store.get(generation_id)
            if state.status == "queued":
                await self.generations.cancel_generation(generation_id)
        session.status = "stopped"
        session.current_generation_id = None
        return True

    def session_payload(self, session_id: str) -> dict[str, Any]:
        return asdict(self._session(session_id))

    def _session(self, session_id: str) -> RenderSession:
        try:
            return self.sessions[session_id]
        except KeyError as exc:
            raise NotFoundError(
                f"unknown session: {session_id}",
                code="session_not_found",
                error_type="AvatarSessionError",
            ) from exc


__all__ = ["AvatarLoader", "RenderSession", "SessionService", "SessionStatus"]
