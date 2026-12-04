"""Lip-sync specialization of the shared finite Generation queue."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.request import missing_required_kwargs, split_modoforge_section

from modoforge_runtime_server_common.avatar.service import (
    ExecutionQueue,
    GenerationService as FiniteGenerationService,
)
from modoforge_runtime_server_common.avatar.service import GenerationState, GenerationStore
from modoforge_runtime_server_common.core.errors import InvalidRequestError

from .schema import LipSyncGenerationRequest


class LipSyncGenerationHandler(Protocol):
    def __call__(
        self,
        request: LipSyncGenerationRequest,
        *,
        generation_id: str,
    ) -> Any: ...


class EngineSession:
    """Adapt one preloaded runtime engine to the standard Lip Sync protocol."""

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
        request: LipSyncGenerationRequest,
        *,
        generation_id: str,
    ) -> Any:
        del generation_id
        return self.engine.generate(
            video=Path(request.visual.path),
            audio=Path(request.audio.path),
            output=Path(request.output_path),
            **self.validate(request),
        )

    def validate(self, request: LipSyncGenerationRequest) -> dict[str, Any]:
        if request.visual.kind != "video":
            raise InvalidRequestError("Lip Sync engine requires video visual media")
        try:
            modoforge, extra_inference_args = split_modoforge_section(
                request.extra_body
            )
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc
        if extra_inference_args:
            raise InvalidRequestError(
                "Lip Sync engine does not accept extra inference arguments"
            )
        unknown = sorted(set(modoforge) - set(self.generation_specs))
        if unknown:
            raise InvalidRequestError(
                f"unsupported Lip Sync generation options: {unknown}"
            )
        kwargs = {
            spec.provider_arg: _validated_value(
                spec,
                modoforge.get(source_name, spec.default),
                source_name,
            )
            for source_name, spec in self.generation_specs.items()
            if modoforge.get(source_name, spec.default) is not None
        }
        missing = missing_required_kwargs(
            self.provider_signature,
            {"video": None, "audio": None, "output": None, **kwargs},
        )
        if missing:
            raise InvalidRequestError(
                f"missing required Lip Sync generation options: {missing}"
            )
        validate = getattr(self.engine, "validate_generation_options", None)
        if callable(validate):
            try:
                validate(**kwargs)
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


class GenerationService:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        handler: LipSyncGenerationHandler,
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

    async def create_generation(
        self,
        request: LipSyncGenerationRequest,
    ) -> GenerationState:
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
        request: LipSyncGenerationRequest,
        *,
        generation_id: str,
        session_id: str | None,
        utterance_id: str | None,
    ) -> Any:
        del session_id, utterance_id
        return self.handler(request, generation_id=generation_id)


__all__ = [
    "EngineSession", "GenerationService", "GenerationState", "GenerationStore",
    "LipSyncGenerationHandler",
]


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
    if spec.action in {"boolean_optional", "store_true"}:
        if not isinstance(value, bool):
            raise InvalidRequestError(f"Lip Sync generation option {name} must be boolean")
    elif spec.type is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise InvalidRequestError(f"Lip Sync generation option {name} must be an integer")
    elif spec.type is float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise InvalidRequestError(f"Lip Sync generation option {name} must be numeric")
        value = float(value)
    elif spec.type is str and not isinstance(value, str):
        raise InvalidRequestError(f"Lip Sync generation option {name} must be a string")
    if spec.choices is not None and value not in spec.choices:
        raise InvalidRequestError(
            f"Lip Sync generation option {name} must be one of {list(spec.choices)}"
        )
    return value
