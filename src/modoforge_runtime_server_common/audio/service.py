"""Shared finite Generation service wrappers for audio runtimes."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from modoforge_runtime_server_common.avatar.service import (
    ExecutionQueue,
    GenerationService as FiniteGenerationService,
)
from modoforge_runtime_server_common.avatar.service import GenerationState, GenerationStore

AudioProviderKind = Literal["sound-generation", "music-generation", "video-foley-generation"]

_PROTOCOLS: dict[AudioProviderKind, str] = {
    "sound-generation": "sound-generation-v1",
    "music-generation": "music-generation-v1",
    "video-foley-generation": "video-foley-generation-v1",
}


class AudioGenerationHandler(Protocol):
    def __call__(
        self,
        request: Any,
        *,
        generation_id: str,
    ) -> Any: ...


class GenerationService:
    """Audio-domain wrapper over the shared finite Generation queue."""

    def __init__(
        self,
        *,
        provider_kind: AudioProviderKind,
        provider: str,
        model: str,
        handler: AudioGenerationHandler,
        store: GenerationStore | None = None,
        finite_service: FiniteGenerationService | None = None,
        execution_queue: ExecutionQueue | None = None,
        close_execution_queue: bool | None = None,
        request_validator: Any | None = None,
    ) -> None:
        self.provider_kind = provider_kind
        self.provider = provider
        self.model = model
        self.protocol = _PROTOCOLS[provider_kind]
        self.handler = handler
        self.finite = finite_service or FiniteGenerationService(
            provider=provider,
            model=model,
            handler=self._handle,
            store=store,
            execution_queue=execution_queue,
            close_execution_queue=close_execution_queue,
            request_validator=request_validator,
        )

    async def create_generation(
        self,
        request: Any,
    ) -> GenerationState:
        return await self.finite.create_generation(request)

    async def cancel_generation(self, generation_id: str) -> bool:
        return await self.finite.cancel_generation(generation_id)

    def generation_payload(self, generation_id: str) -> dict[str, Any]:
        payload = self.finite.generation_payload(generation_id)
        payload["provider_kind"] = self.provider_kind
        return payload

    def begin_shutdown(self) -> None:
        self.finite.begin_shutdown()

    def close(self) -> None:
        self.finite.close()

    def _handle(
        self,
        request: Any,
        *,
        generation_id: str,
        session_id: str | None,
        utterance_id: str | None,
    ) -> Any:
        del session_id, utterance_id
        return self.handler(request, generation_id=generation_id)


__all__ = [
    "AudioGenerationHandler",
    "AudioProviderKind",
    "ExecutionQueue",
    "GenerationService",
    "GenerationState",
    "GenerationStore",
]
