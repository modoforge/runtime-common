"""FastAPI router assembly for finite image Generations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_server_common.core.errors import InvalidRequestError

from .schema import ImageGenerationRequest
from .service import GenerationService


def create_image_generation_router(
    generations: GenerationService,
    *,
    prefix: str = "/v1/image",
) -> Any:
    from fastapi import APIRouter

    router = APIRouter(prefix=prefix)

    @router.post("/generations", status_code=202)
    async def create_generation(request: ImageGenerationRequest):
        for index, image in enumerate(request.images):
            _require_input_file(image.path, f"images[{index}]")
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
        raise InvalidRequestError(f"output_path must be an absolute path: {value}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


__all__ = ["create_image_generation_router"]
