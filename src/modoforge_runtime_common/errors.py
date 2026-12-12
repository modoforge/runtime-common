"""Standard runtime CLI errors, exit codes, and JSON envelopes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal


ErrorEnvelopeType = Literal[
    "missing_dependency",
    "provider_execution",
    "invalid_argument",
    "timeout",
]


class RuntimeError_(Exception):
    """Base class for expected runtime failures.

    Subclasses define stable process exit codes and coarse envelope ``type``
    values. ``reason`` is the machine-readable, runtime-specific detail; the
    human-readable exception message may change without changing that detail.
    """

    exit_code: int = 1
    envelope_type: ErrorEnvelopeType = "provider_execution"
    reason: str = "runtime_error"
    hint: str | None = None

    def __init__(
        self,
        message: str = "",
        *,
        reason: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        if reason is not None:
            self.reason = reason
        if hint is not None:
            self.hint = hint


class MissingDependencyError(RuntimeError_):
    """A required package, executable, model component, or backend is absent."""

    exit_code = 10
    envelope_type: ErrorEnvelopeType = "missing_dependency"
    reason = "missing_dependency"


class InvalidArgumentError(RuntimeError_):
    """A parsed command value violates the runtime's operational contract."""

    exit_code = 20
    envelope_type: ErrorEnvelopeType = "invalid_argument"
    reason = "invalid_argument"


class UnsupportedOperationError(InvalidArgumentError):
    """The requested operation is unsupported by the runtime or provider."""

    exit_code = 40
    reason = "unsupported_operation"


class ProviderExecutionError(RuntimeError_):
    """Provider loading or inference failed after request validation."""

    exit_code = 30
    envelope_type: ErrorEnvelopeType = "provider_execution"
    reason = "provider_error"


class TimeoutRuntimeError(RuntimeError_):
    """A runtime-controlled operation exceeded its deadline."""

    exit_code = 40
    envelope_type: ErrorEnvelopeType = "timeout"
    reason = "timeout"


@dataclass(frozen=True)
class RuntimeErrorEnvelope:
    """Stable stderr representation of an expected runtime failure."""

    type: ErrorEnvelopeType
    reason: str
    message: str
    hint: str | None = None

    def to_json(self) -> str:
        return json.dumps({"error": asdict(self)}, ensure_ascii=False)


def envelope_from_exc(exc: RuntimeError_) -> RuntimeErrorEnvelope:
    """Convert an expected runtime failure without writing to any stream."""
    return RuntimeErrorEnvelope(
        type=exc.envelope_type,
        reason=exc.reason,
        message=str(exc),
        hint=exc.hint,
    )


__all__ = [
    "RuntimeError_",
    "MissingDependencyError",
    "InvalidArgumentError",
    "UnsupportedOperationError",
    "ProviderExecutionError",
    "TimeoutRuntimeError",
    "RuntimeErrorEnvelope",
    "envelope_from_exc",
]
