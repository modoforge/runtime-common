"""FastAPI router assembly for TTS speech and batch synthesis."""

from __future__ import annotations

from typing import Any

from fastapi.responses import Response
from modoforge_runtime_protocol.tts import SPEECH_BATCHES_PATH, SPEECH_PATH

from modoforge_runtime_server_common.core.errors import InvalidRequestError

from .schema import SpeechBatchRequest, SpeechRequest
from .service import EngineSession


def create_tts_router(session: EngineSession) -> Any:
    from fastapi import APIRouter

    router = APIRouter()

    @router.post(SPEECH_PATH)
    async def speech(req: SpeechRequest):
        result = await session.synthesize_one(req)
        if isinstance(result, bytes):
            return Response(result, media_type=f"audio/{req.response_format or 'wav'}")
        return result

    @router.post(SPEECH_BATCHES_PATH)
    async def speech_batch(req: SpeechBatchRequest) -> dict:
        if not req.items:
            raise InvalidRequestError("batch items must not be empty")
        return await session.synthesize_batch(req)

    return router


__all__ = ["create_tts_router"]
