"""EngineSession adapter for music-generation runtime servers."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_runtime_common.params import ParamSpec

from modoforge_runtime_server_common.audio._engine import (
    generation_specs,
    resolve_generation_kwargs,
    validate_required_and_runtime_options,
)
from modoforge_runtime_server_common.audio.service import GenerationService, GenerationStore

from .schema import MusicGenerationRequest


class EngineSession:
    """Adapt one preloaded music engine to the Music Generation protocol."""

    provider_kind = "music-generation"
    protocol = "music-generation-v1"

    def __init__(
        self,
        *,
        provider_name: str,
        model: str,
        engine: Any,
        params: Mapping[str, ParamSpec],
    ) -> None:
        self.provider_name = provider_name
        self.model = model
        self.engine = engine
        self.params = params
        self.provider_signature = inspect.signature(engine.generate).parameters
        self.generation_specs = generation_specs(
            params,
            self.provider_signature,
            excluded={
                "model", "device", "prompt", "mode", "lyrics", "styles",
                "negative_prompt", "references", "output", "duration",
                "duration_sec", "seed", "sample_count", "output_format",
            },
        )
        self.closed = False

    def create_service(
        self,
        *,
        store: GenerationStore | None = None,
    ) -> GenerationService:
        return GenerationService(
            provider_kind=self.provider_kind,
            provider=self.provider_name,
            model=self.model,
            handler=self,
            store=store,
            request_validator=self.validate,
        )

    def __call__(
        self,
        request: MusicGenerationRequest,
        *,
        generation_id: str,
    ) -> Any:
        del generation_id
        return self.engine.generate(**{
            **self._base_kwargs(request),
            **self.validate(request),
        })

    def validate(self, request: MusicGenerationRequest) -> dict[str, Any]:
        kwargs = resolve_generation_kwargs(
            label="Music", specs=self.generation_specs, request=request,
        )
        validate_required_and_runtime_options(
            label="Music",
            provider_signature=self.provider_signature,
            engine=self.engine,
            values={**self._base_kwargs(request), **kwargs},
        )
        return kwargs

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.engine.close()

    def _base_kwargs(self, request: MusicGenerationRequest) -> dict[str, Any]:
        values: dict[str, Any] = {
            "prompt": request.prompt,
            "mode": request.mode,
            "lyrics": request.lyrics,
            "styles": tuple(request.styles),
            "negative_prompt": request.negative_prompt,
            "references": tuple(
                (reference.kind, Path(reference.path))
                for reference in request.references
            ),
            "output": Path(request.output_path),
            "duration": request.duration_sec,
            "duration_sec": request.duration_sec,
            "seed": request.seed,
            "sample_count": request.sample_count,
            "output_format": request.output_format,
        }
        return {
            name: value
            for name, value in values.items()
            if name in self.provider_signature and value is not None
        }


__all__ = ["EngineSession"]
