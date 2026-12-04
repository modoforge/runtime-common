"""How option values are written as runtime CLI arguments."""

from __future__ import annotations

from typing import Any


def option_flag(key: str) -> str:
    """Return the flag of an option key: ``chunk_size`` becomes ``--chunk-size``."""
    return "--" + key.replace("_", "-")


def negated_option_flag(key: str) -> str:
    """Return the flag that turns a boolean option off: ``--no-chunk-size``."""
    return "--no-" + key.replace("_", "-")


def option_args(key: str, value: Any, *, false_flag: str | None = None) -> list[str]:
    """Return the arguments that carry one option value.

    ``None`` is omitted. ``True`` is the bare flag; ``False`` is ``false_flag``
    when the option has one and is omitted otherwise. A list or tuple is the
    flag followed by one argument per item.
    """
    if value is None:
        return []
    flag = option_flag(key)
    if isinstance(value, bool):
        if value:
            return [flag]
        return [false_flag] if false_flag else []
    if isinstance(value, (list, tuple)):
        return [flag, *(str(item) for item in value)]
    return [flag, str(value)]


__all__ = ["negated_option_flag", "option_args", "option_flag"]
