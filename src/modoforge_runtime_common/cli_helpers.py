"""Shared argument validation and naming helpers for runtime commands.

Labels are the user-facing flag or field names (for example ``--output``) and
appear verbatim in :class:`InvalidArgumentError` messages.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .errors import InvalidArgumentError


def require_absolute(value: Any, label: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        raise InvalidArgumentError(f"{label} must be an absolute path: {value}")
    return path


def require_file(value: Any, label: str) -> Path:
    path = require_absolute(value, label)
    if not path.is_file():
        raise InvalidArgumentError(f"{label} does not exist: {path}")
    return path


def optional_file(value: Any, label: str) -> Path | None:
    if value is None:
        return None
    return require_file(value, label)


def parse_kv_pairs(items: Iterable[str] | None, *, label: str) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` strings into a dict keyed by Python identifiers.

    Dashes in keys become underscores. Each VALUE is parsed as JSON when
    possible (``2``, ``true``, ``null``, ``[1,2]``) and kept verbatim otherwise,
    so plain identifiers need no quoting.
    """
    result: dict[str, Any] = {}
    for raw in items or ():
        if "=" not in raw:
            raise InvalidArgumentError(f"{label} expects KEY=VALUE, got: {raw!r}")
        key, value = raw.split("=", 1)
        key = key.strip().replace("-", "_")
        if not key.isidentifier():
            raise InvalidArgumentError(f"{label} key must be a Python identifier: {raw!r}")
        try:
            result[key] = json.loads(value)
        except json.JSONDecodeError:
            result[key] = value
    return result


def safe_segment_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


__all__ = [
    "optional_file",
    "parse_kv_pairs",
    "require_absolute",
    "require_file",
    "safe_segment_name",
]
