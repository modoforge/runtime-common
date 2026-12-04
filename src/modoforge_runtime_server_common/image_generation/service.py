"""Image-generation specialization of the shared finite Generation queue."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.request import (
    missing_required_kwargs,
    split_modoforge_section,
)

from modoforge_runtime_server_common.avatar.service import (
    ExecutionQueue,
    GenerationState,
    GenerationStore,
)
from modoforge_runtime_server_common.avatar.service import (
    GenerationService as FiniteGenerationService,
)
from modoforge_runtime_server_common.core.errors import InvalidRequestError

from .schema import ImageGenerationRequest

TOP_LEVEL_OPTIONAL_FIELDS = (
    "references", "negative_prompt", "height", "width", "aspect_ratio", "resolution_tier",
    "seed", "loras",
)


class ImageGenerationHandler(Protocol):
    def __call__(
        self,
        request: ImageGenerationRequest,
        *,
        generation_id: str,
    ) -> Any: ...


class EngineSession:
    """Adapt one preloaded image-generation engine to the standard protocol."""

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
        self.generation_specs = _generation_specs(params, self.provider_signature)
        self.closed = False

    def create_service(
        self,
        *,
        store: GenerationStore | None = None,
    ) -> GenerationService:
        return GenerationService(
            provider=self.provider_name,
            model=self.model,
            handler=self,
            store=store,
            request_validator=self.validate,
        )

    def __call__(
        self,
        request: ImageGenerationRequest,
        *,
        generation_id: str,
    ) -> Any:
        del generation_id
        return self.engine.generate(**self.validate(request))

    def validate(self, request: ImageGenerationRequest) -> dict[str, Any]:
        try:
            modoforge, extra_inference_args = split_modoforge_section(request.extra_body)
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc
        if extra_inference_args:
            raise InvalidRequestError(
                "Image Generation engine does not accept extra inference arguments"
            )
        unknown = sorted(set(modoforge) - set(self.generation_specs))
        if unknown:
            raise InvalidRequestError(
                f"unsupported Image Generation options: {unknown}"
            )
        kwargs = self._top_level_kwargs(request)
        for source_name, spec in self.generation_specs.items():
            if source_name not in modoforge:
                continue
            value = _validated_value(spec, modoforge[source_name], source_name)
            if value is not None:
                kwargs[spec.provider_arg] = value
        missing = missing_required_kwargs(self.provider_signature, kwargs)
        if missing:
            raise InvalidRequestError(
                f"missing required Image Generation options: {missing}"
            )
        validate = getattr(self.engine, "validate_generation_options", None)
        if callable(validate):
            accepted = inspect.signature(validate).parameters
            try:
                validate(**{name: value for name, value in kwargs.items() if name in accepted})
            except InvalidRequestError:
                raise
            except (InvalidArgumentError, ValueError) as exc:
                raise InvalidRequestError(str(exc)) from exc
        return kwargs

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.engine.close()

    def _top_level_kwargs(self, request: ImageGenerationRequest) -> dict[str, Any]:
        values: dict[str, Any] = {
            "prompt": request.prompt,
            "output": Path(request.output_path),
            "references": tuple(item.path for item in request.images),
            "negative_prompt": request.negative_prompt,
            "height": request.height,
            "width": request.width,
            "aspect_ratio": request.aspect_ratio,
            "resolution_tier": request.resolution_tier,
            "seed": request.seed,
            "loras": tuple({"id": item.id, "scale": item.scale} for item in request.loras),
        }
        kwargs = {name: value for name, value in values.items() if name in self.provider_signature}
        unsupported = [
            name for name in TOP_LEVEL_OPTIONAL_FIELDS
            if name not in self.provider_signature and values[name] not in (None, ())
        ]
        if unsupported:
            raise InvalidRequestError(f"unsupported Image Generation request fields: {unsupported}")
        return kwargs


class GenerationService:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        handler: ImageGenerationHandler,
        store: GenerationStore | None = None,
        finite_service: FiniteGenerationService | None = None,
        execution_queue: ExecutionQueue | None = None,
        close_execution_queue: bool | None = None,
        request_validator: Any | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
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

    async def create_generation(self, request: ImageGenerationRequest) -> GenerationState:
        return await self.finite.create_generation(request)

    async def cancel_generation(self, generation_id: str) -> bool:
        return await self.finite.cancel_generation(generation_id)

    def generation_payload(self, generation_id: str) -> dict[str, Any]:
        return self.finite.generation_payload(generation_id)

    def begin_shutdown(self) -> None:
        self.finite.begin_shutdown()

    def close(self) -> None:
        self.finite.close()

    def _handle(
        self,
        request: ImageGenerationRequest,
        *,
        generation_id: str,
        session_id: str | None,
        utterance_id: str | None,
    ) -> Any:
        del session_id, utterance_id
        return self.handler(request, generation_id=generation_id)


def _generation_specs(
    params: Mapping[str, ParamSpec],
    provider_signature: Mapping[str, inspect.Parameter],
) -> dict[str, ParamSpec]:
    specs: dict[str, ParamSpec] = {}
    for spec in params.values():
        if not spec.provider_arg or spec.provider_arg not in provider_signature:
            continue
        for token in spec.request_sources:
            scope, _, name = token.partition(".")
            if scope == "modoforge" and name:
                specs[name] = spec
    return specs


def _validated_value(spec: ParamSpec, value: Any, name: str) -> Any:
    if value is None:
        return None
    if spec.action == "append":
        if not isinstance(value, (list, tuple)):
            raise InvalidRequestError(f"Image Generation option {name} must be a list")
        return tuple(value)
    if spec.action in {"boolean_optional", "store_true"}:
        if not isinstance(value, bool):
            raise InvalidRequestError(f"Image Generation option {name} must be boolean")
    elif spec.type is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise InvalidRequestError(f"Image Generation option {name} must be an integer")
    elif spec.type is float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise InvalidRequestError(f"Image Generation option {name} must be numeric")
        value = float(value)
    elif spec.type is str and not isinstance(value, str):
        raise InvalidRequestError(f"Image Generation option {name} must be a string")
    if spec.choices is not None and value not in spec.choices:
        raise InvalidRequestError(
            f"Image Generation option {name} must be one of {list(spec.choices)}"
        )
    return value


__all__ = [
    "EngineSession", "GenerationService", "GenerationState", "GenerationStore",
    "ImageGenerationHandler", "TOP_LEVEL_OPTIONAL_FIELDS",
]
