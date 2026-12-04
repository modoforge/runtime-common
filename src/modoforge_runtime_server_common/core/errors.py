"""Shared runtime server exceptions and JSON error envelopes."""

from __future__ import annotations

from typing import Any

from modoforge_runtime_protocol.server import ERROR_KEY


class RuntimeServerError(Exception):
    status_code = 500
    code = "provider_execution_error"
    error_type = "ProviderExecutionError"

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        status_code: int | None = None,
        code: str | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.details = details or {}
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        if error_type is not None:
            self.error_type = error_type


class InvalidRequestError(RuntimeServerError):
    status_code = 400
    code = "invalid_argument"
    error_type = "InvalidArgumentError"


class ModelMismatchError(RuntimeServerError):
    status_code = 409
    code = "model_mismatch"
    error_type = "ModelMismatch"


class UnauthorizedError(RuntimeServerError):
    status_code = 401
    code = "unauthorized"
    error_type = "Unauthorized"


class NotFoundError(RuntimeServerError):
    status_code = 404
    code = "not_found"
    error_type = "RuntimeResourceError"


class ConflictError(RuntimeServerError):
    status_code = 409
    code = "conflict"
    error_type = "RuntimeResourceError"


def error_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, RuntimeServerError):
        return {
            ERROR_KEY: {
                "code": exc.code,
                "message": str(exc),
                "type": exc.error_type,
                "details": exc.details,
            }
        }
    code = (
        getattr(exc, "reason", None)
        or getattr(exc, "envelope_type", None)
        or "provider_execution_error"
    )
    return {
        ERROR_KEY: {
            "code": str(code),
            "message": str(exc),
            "type": type(exc).__name__,
            "details": {},
        }
    }


__all__ = [
    "ConflictError", "InvalidRequestError", "ModelMismatchError",
    "NotFoundError", "RuntimeServerError", "UnauthorizedError", "error_payload",
]
