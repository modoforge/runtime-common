"""FastAPI router assembly for finite lip-sync Generations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_server_common.core.errors import InvalidRequestError

from .schema import LipSyncGenerationRequest
from .service import GenerationService


def create_lip_sync_router(
    generations: GenerationService,
    *,
    prefix: str = "/v1/lip-sync",
) -> Any:
    from fastapi import APIRouter

    router = APIRouter(prefix=prefix)

    @router.post("/generations", status_code=202)
    async def create_generation(request: LipSyncGenerationRequest):
        _require_input_file(request.visual.path, "visual")
        _require_input_file(request.audio.path, "audio")
        _require_output_path(request.output_path)
        state = await generations.create_generation(request)
        return generations.generation_payload(state.generation_id)

    @router.get("/generations/{generation_id}")
    async def get_generation(generation_id: str):
        return generations.generation_payload(generation_id)

    @router.delete("/generations/{generation_id}")
    async def cancel_generation(generation_id: str):
        return {"cancelled": await generations.cancel_generation(generation_id)}

    return router


def _require_input_file(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise InvalidRequestError(f"{label} must be an absolute path: {value}")
    if not path.is_file():
        raise InvalidRequestError(f"{label} file does not exist: {path}")
    return path


def _require_output_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise InvalidRequestError(f"output must be an absolute path: {value}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


__all__ = ["create_lip_sync_router"]
