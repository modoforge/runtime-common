"""Finite Generation queue shared by avatar-video server implementations."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.request import missing_required_kwargs, split_modoforge_section

from modoforge_runtime_server_common.core.errors import (
    ConflictError,
    InvalidRequestError,
    ModelMismatchError,
    NotFoundError,
)

from .schema import AvatarGenerationRequest

GenerationStatus = Literal["queued", "running", "completed", "cancelled", "failed"]


class AvatarGenerationHandler(Protocol):
    def __call__(
        self,
        request: Any,
        *,
        generation_id: str,
        session_id: str | None,
        utterance_id: str | None,
    ) -> Any: ...


class EngineSession:
    """Adapt one preloaded inline-material engine to the Avatar protocol."""

    def __init__(
        self,
        *,
        provider_name: str,
        model: str,
        engine: Any,
        params: Mapping[str, ParamSpec],
        material_kind: Literal["image", "video"] | tuple[Literal["image", "video"], ...],
        material_arg: str,
        allow_materialless: bool = False,
    ) -> None:
        self.provider_name = provider_name
        self.model = model
        self.engine = engine
        self.params = params
        self.material_kind = material_kind
        self.material_arg = material_arg
        self.allow_materialless = allow_materialless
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
        request: AvatarGenerationRequest,
        *,
        generation_id: str,
        session_id: str | None,
        utterance_id: str | None,
    ) -> Any:
        del generation_id, session_id, utterance_id
        return self.engine.generate(**{
            **self._base_kwargs(request),
            **self.validate(request),
        })

    def validate(self, request: AvatarGenerationRequest) -> dict[str, Any]:
        self._validate_request_shape(request)
        try:
            modoforge, extra_inference_args = split_modoforge_section(
                request.extra_body
            )
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc
        if extra_inference_args:
            raise InvalidRequestError(
                "Avatar engine does not accept extra inference arguments"
            )
        supported_modoforge = {
            name
            for spec in self.generation_specs
            for scope, name in _request_sources(spec)
            if scope == "modoforge"
        }
        unknown = sorted(set(modoforge) - supported_modoforge)
        if unknown:
            raise InvalidRequestError(
                f"unsupported Avatar generation options: {unknown}"
            )
        kwargs: dict[str, Any] = {}
        for spec in self.generation_specs:
            resolved = _request_value(spec, request, modoforge)
            if resolved is not None:
                kwargs[spec.provider_arg] = resolved
        base_kwargs = self._base_kwargs(request)
        missing = missing_required_kwargs(
            self.provider_signature,
            {**base_kwargs, **kwargs},
        )
        if missing:
            raise InvalidRequestError(
                f"missing required Avatar generation options: {missing}"
            )
        validate = getattr(self.engine, "validate_generation_options", None)
        if callable(validate):
            try:
                validate(**_accepted_kwargs(validate, {**base_kwargs, **kwargs}))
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

    def _validate_request_shape(self, request: AvatarGenerationRequest) -> None:
        if request.avatar_id is not None:
            raise InvalidRequestError("Avatar engine requires inline material")
        if request.material is None:
            if not self.allow_materialless:
                raise InvalidRequestError("Avatar engine requires inline material")
        else:
            material_kinds = (
                (self.material_kind,)
                if isinstance(self.material_kind, str)
                else self.material_kind
            )
            if request.material.kind not in material_kinds:
                expected = " or ".join(material_kinds)
                raise InvalidRequestError(
                    f"Avatar engine requires {expected} material"
                )
        self._validate_speech_shape(request)

    def _validate_speech_shape(self, request: AvatarGenerationRequest) -> None:
        supports_additional_speeches = "additional_speeches" in self.provider_signature
        if request.additional_speeches and not supports_additional_speeches:
            raise InvalidRequestError("Avatar engine accepts one speech track")
        if request.speaker_count > 1 and not supports_additional_speeches:
            raise InvalidRequestError("Avatar engine supports one speaker")
        speech_count = 1 + len(request.additional_speeches)
        supports_audio_slots = "speaker_audio_slots" in self.provider_signature
        if request.speaker_audio_slots:
            if not supports_audio_slots:
                raise InvalidRequestError("unsupported Avatar request fields")
            if len(request.speaker_audio_slots) != speech_count:
                raise InvalidRequestError(
                    "speaker_audio_slots must contain one slot per speech track"
                )
            if len(set(request.speaker_audio_slots)) != speech_count:
                raise InvalidRequestError("speaker_audio_slots must be unique")
            if any(
                slot < 0 or slot >= request.speaker_count
                for slot in request.speaker_audio_slots
            ):
                raise InvalidRequestError(
                    "speaker_audio_slots must reference an existing speaker"
                )
        elif request.speaker_count != speech_count:
            raise InvalidRequestError(
                "speaker_count must match the number of speech tracks"
            )
        if (
            request.background_speaker_bboxes
            and "background_speaker_bboxes" not in self.provider_signature
        ):
            raise InvalidRequestError(
                "Avatar engine does not support background speaker bboxes"
            )
        if request.speaker_bboxes and "speaker_bboxes" not in self.provider_signature:
            raise InvalidRequestError("Avatar engine does not support speaker bboxes")
        if (
            request.speaker_audio_mode is not None
            and "speaker_audio_mode" not in self.provider_signature
        ):
            raise InvalidRequestError("Avatar engine does not support speaker audio mode")
        declared_top = {
            name
            for spec in self.generation_specs
            for scope, name in _request_sources(spec)
            if scope == "top"
        }
        unsupported_top = [
            name
            for name in (
                "prompt", "negative_prompt", "width", "height", "resolution", "fps",
            )
            if getattr(request, name) is not None and name not in declared_top
        ]
        if unsupported_top:
            raise InvalidRequestError(
                f"unsupported Avatar request fields: {unsupported_top}"
            )

    def _base_kwargs(self, request: AvatarGenerationRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "audio": Path(request.speech.audio_path),
            "output": Path(request.output_path),
        }
        if self.material_arg in self.provider_signature:
            kwargs[self.material_arg] = (
                Path(request.material.path) if request.material is not None else None
            )
        optional = {
            "material_kind": (
                request.material.kind if request.material is not None else None
            ),
            "additional_speeches": tuple(
                Path(speech.audio_path) for speech in request.additional_speeches
            ),
            "speaker_audio_mode": request.speaker_audio_mode,
            "speaker_audio_slots": tuple(request.speaker_audio_slots),
            "speaker_bboxes": tuple(
                (bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max)
                if bbox is not None else None
                for bbox in request.speaker_bboxes
            ),
            "background_speaker_bboxes": tuple(
                (bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max)
                for bbox in request.background_speaker_bboxes
            ),
        }
        kwargs.update(
            (name, value)
            for name, value in optional.items()
            if name in self.provider_signature
        )
        return kwargs


class ExecutionQueue:
    """A runtime-owned bounded worker pool shareable by multiple domains."""

    def __init__(self, *, max_workers: int = 1, thread_name_prefix: str = "runtime") -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix=thread_name_prefix,
        )

    def submit(self, function: Any, *args: Any) -> Future[Any]:
        return self._executor.submit(function, *args)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


@dataclass
class GenerationState:
    generation_id: str
    provider: str
    model: str
    status: GenerationStatus
    output_path: str
    session_id: str | None = None
    utterance_id: str | None = None
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    error: dict[str, Any] | None = None


class GenerationStore:
    def __init__(self, directory: Path | None = None) -> None:
        self.directory = Path(directory).expanduser().resolve() if directory else None
        self._lock = threading.Lock()
        self._records: dict[str, GenerationState] = {}
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._restore()

    def add(self, state: GenerationState) -> None:
        with self._lock:
            self._records[state.generation_id] = state
            self._write(state)

    def get(self, generation_id: str) -> GenerationState:
        with self._lock:
            try:
                return self._records[generation_id]
            except KeyError as exc:
                raise NotFoundError(
                    f"unknown generation: {generation_id}",
                    code="generation_not_found",
                    error_type="AvatarGenerationError",
                ) from exc

    def update(self, state: GenerationState, **updates: Any) -> GenerationState:
        with self._lock:
            for key, value in updates.items():
                setattr(state, key, value)
            state.updated_at = time.time()
            self._write(state)
            return state

    def payload(self, generation_id: str) -> dict[str, Any]:
        return asdict(self.get(generation_id))

    def values(self) -> tuple[GenerationState, ...]:
        with self._lock:
            return tuple(self._records.values())

    def _restore(self) -> None:
        assert self.directory is not None
        for path in self.directory.glob("generation_*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                state = GenerationState(**payload)
            except Exception:
                continue
            if state.status in {"queued", "running"}:
                state.status = "failed"
                state.error = {
                    "type": "ServerRestarted",
                    "code": "server_restarted",
                    "message": "generation was interrupted by a server restart",
                }
                state.updated_at = time.time()
                self._write(state)
            self._records[state.generation_id] = state

    def _write(self, state: GenerationState) -> None:
        if self.directory is None:
            return
        target = self.directory / f"{state.generation_id}.json"
        fd, raw_temp = tempfile.mkstemp(prefix=f".{target.name}.", dir=self.directory)
        temp = Path(raw_temp)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(asdict(state), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)


class GenerationService:
    """Serialize finite generations through one worker by default."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        handler: AvatarGenerationHandler,
        store: GenerationStore | None = None,
        max_workers: int = 1,
        execution_queue: ExecutionQueue | None = None,
        close_execution_queue: bool | None = None,
        request_validator: Any | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.handler = handler
        self.request_validator = request_validator
        self.store = store or GenerationStore()
        self._tasks: dict[str, Future[None]] = {}
        self.execution_queue = execution_queue or ExecutionQueue(
            max_workers=max_workers,
            thread_name_prefix=f"{provider}-generation",
        )
        self._close_execution_queue = (
            execution_queue is None
            if close_execution_queue is None
            else close_execution_queue
        )
        self._lock = asyncio.Lock()
        self.accepting = True

    async def create_generation(
        self,
        request: Any,
        *,
        session_id: str | None = None,
        utterance_id: str | None = None,
    ) -> GenerationState:
        self.validate_model(request.model)
        if not self.accepting:
            raise ConflictError(
                "generation queue is stopping",
                code="server_stopping",
                error_type="AvatarGenerationError",
            )
        if self.request_validator is not None:
            result = self.request_validator(request)
            if inspect.isawaitable(result):
                raise TypeError("generation request validators must be synchronous")
        generation_id = f"generation_{uuid.uuid4().hex}"
        state = GenerationState(
            generation_id=generation_id,
            provider=self.provider,
            model=self.model,
            status="queued",
            output_path=request.output_path,
            session_id=session_id,
            utterance_id=utterance_id,
        )
        async with self._lock:
            self.store.add(state)
            self._tasks[generation_id] = self.execution_queue.submit(
                self._execute,
                state,
                request,
            )
        return state

    async def cancel_generation(self, generation_id: str) -> bool:
        state = self.store.get(generation_id)
        if state.status == "cancelled":
            return True
        if state.status != "queued":
            raise ConflictError(
                f"generation cannot be cancelled while {state.status}",
                code="generation_not_cancellable",
                error_type="AvatarGenerationError",
                details={"generation_id": generation_id, "status": state.status},
            )
        task = self._tasks.get(generation_id)
        if task is None or not task.cancel():
            raise ConflictError(
                "generation is already running",
                code="generation_not_cancellable",
                error_type="AvatarGenerationError",
                details={"generation_id": generation_id, "status": "running"},
            )
        self.store.update(state, status="cancelled")
        self._remove_partial_output(state)
        return True

    def generation_payload(self, generation_id: str) -> dict[str, Any]:
        return self.store.payload(generation_id)

    def validate_model(self, model: str) -> None:
        if model != self.model:
            raise ModelMismatchError(
                f"request model {model!r} does not match server model {self.model!r}",
                details={"request_model": model, "server_model": self.model},
            )

    def begin_shutdown(self) -> None:
        self.accepting = False
        for state in self.store.values():
            if state.status != "queued":
                continue
            task = self._tasks.get(state.generation_id)
            if task is not None and task.cancel():
                self.store.update(
                    state,
                    status="cancelled",
                    error={
                        "type": "ServerShutdown",
                        "code": "server_shutdown",
                        "message": "generation cancelled during server shutdown",
                    },
                )
                self._remove_partial_output(state)

    def close(self) -> None:
        self.begin_shutdown()
        if self._close_execution_queue:
            self.execution_queue.close()

    def _execute(
        self,
        state: GenerationState,
        request: Any,
    ) -> None:
        try:
            self.store.update(state, status="running")
            result = self.handler(
                request,
                generation_id=state.generation_id,
                session_id=state.session_id,
                utterance_id=state.utterance_id,
            )
            if inspect.isawaitable(result):
                raise TypeError("generation handlers must be synchronous")
            output = Path(state.output_path)
            if not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError(f"generation did not produce a non-empty output: {output}")
            self.store.update(state, status="completed", progress=1.0, error=None)
        except Exception as exc:  # noqa: BLE001
            self._remove_partial_output(state)
            self.store.update(
                state,
                status="failed",
                error={
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            )

    @staticmethod
    def _remove_partial_output(state: GenerationState) -> None:
        Path(state.output_path).unlink(missing_ok=True)


__all__ = [
    "AvatarGenerationHandler", "EngineSession", "ExecutionQueue", "GenerationService",
    "GenerationState", "GenerationStatus", "GenerationStore",
]


def _generation_specs(
    params: Mapping[str, ParamSpec],
    provider_signature: Mapping[str, inspect.Parameter],
) -> tuple[ParamSpec, ...]:
    excluded = {
        "model", "device", "image", "video", "material", "material_kind",
        "audio", "additional_speeches", "speaker_audio_mode",
        "speaker_audio_slots", "speaker_bboxes",
        "background_speaker_bboxes", "output",
    }
    return tuple(
        spec
        for spec in params.values()
        if spec.provider_arg
        and spec.provider_arg in provider_signature
        and spec.provider_arg not in excluded
        and any(scope in {"top", "modoforge"} for scope, _name in _request_sources(spec))
    )


def _request_sources(spec: ParamSpec) -> tuple[tuple[str, str], ...]:
    return tuple(
        (scope, name)
        for token in spec.request_sources
        for scope, separator, name in (token.partition("."),)
        if separator and name
    )


def _request_value(
    spec: ParamSpec,
    request: AvatarGenerationRequest,
    modoforge: Mapping[str, Any],
) -> Any:
    value = None
    source_name = spec.provider_arg or spec.key
    for scope, name in _request_sources(spec):
        if scope == "top" and hasattr(request, name):
            candidate = getattr(request, name)
            if candidate is not None:
                value = candidate
                source_name = name
                break
        if scope == "modoforge" and name in modoforge:
            value = modoforge[name]
            source_name = name
            break
    if value is None:
        value = spec.default
    return _validated_value(spec, value, source_name)


def _validated_value(spec: ParamSpec, value: Any, name: str) -> Any:
    if value is None:
        return None
    if spec.action in {"boolean_optional", "store_true"}:
        if not isinstance(value, bool):
            raise InvalidRequestError(f"Avatar generation option {name} must be boolean")
    elif spec.type is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise InvalidRequestError(
                f"Avatar generation option {name} must be an integer"
            )
    elif spec.type is float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise InvalidRequestError(f"Avatar generation option {name} must be numeric")
        value = float(value)
    elif spec.type is str and not isinstance(value, str):
        raise InvalidRequestError(f"Avatar generation option {name} must be a string")
    if spec.choices is not None and value not in spec.choices:
        raise InvalidRequestError(
            f"Avatar generation option {name} must be one of {list(spec.choices)}"
        )
    return value


def _accepted_kwargs(function: Any, values: Mapping[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(function).parameters
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return dict(values)
    return {name: value for name, value in values.items() if name in parameters}
