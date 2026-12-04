"""Shared path validation and naming helpers for runtime commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional


PathValidator = Callable[[Any, str], Path]
OptionalPathValidator = Callable[[Any, str], Optional[Path]]


def make_path_validators(
    error_cls: type[Exception],
) -> tuple[PathValidator, PathValidator, OptionalPathValidator]:
    """Return absolute-path validators bound to a runtime error class."""

    def require_absolute(value: Any, label: str) -> Path:
        path = Path(str(value))
        if not path.is_absolute():
            raise error_cls(f"{label} must be an absolute path: {value}")
        return path

    def require_file(value: Any, label: str) -> Path:
        path = require_absolute(value, label)
        if not path.is_file():
            raise error_cls(f"{label} does not exist: {path}")
        return path

    def optional_file(value: Any, label: str) -> Path | None:
        if value is None:
            return None
        return require_file(value, label)

    return require_absolute, require_file, optional_file


def safe_segment_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


__all__ = [
    "PathValidator",
    "OptionalPathValidator",
    "make_path_validators",
    "safe_segment_name",
]
