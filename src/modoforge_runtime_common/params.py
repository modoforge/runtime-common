"""Shared parameter registry primitives for standalone ModoForge runtimes."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ParamSpec:
    """Static facts about one CLI, manifest, or request parameter.

    ``key`` is the kebab-case CLI/manifest name. ``request_sources`` contains
    ordered ``scope.name`` lookups; the first value that is not ``None`` wins,
    so explicit falsy values such as ``False`` and ``0`` are preserved.
    ``provider_arg`` forwards the value directly while ``engine_options_key``
    places it in a provider options mapping. Path flags describe validation
    intent; callers choose the concrete validators for their transport.
    """

    key: str
    description: str
    example: Any = None
    default: Any = None
    type: Callable[[str], Any] | None = None
    action: str | None = None
    choices: tuple[Any, ...] | None = None
    path_like_file: bool = False
    path_like_dir: bool = False
    request_sources: tuple[str, ...] = ()
    provider_arg: str | None = None
    engine_options_key: str | None = None

    def __post_init__(self) -> None:
        if self.provider_arg and self.engine_options_key:
            raise ValueError(
                f"ParamSpec {self.key!r}: provider_arg and engine_options_key "
                "are mutually exclusive"
            )
        if self.path_like_file and self.path_like_dir:
            raise ValueError(
                f"ParamSpec {self.key!r}: path_like_file and path_like_dir "
                "are mutually exclusive"
            )

    @property
    def path_like(self) -> bool:
        return self.path_like_file or self.path_like_dir


def dest_of(key: str) -> str:
    """Return argparse's conventional destination for a kebab-case key."""
    return key.replace("-", "_")


def register_arguments(
    parser: argparse.ArgumentParser,
    command: str,
    *,
    params: Mapping[str, ParamSpec],
    command_args: Mapping[str, tuple[tuple[str, bool], ...]],
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Register flags for ``command`` from a runtime-owned parameter table."""
    cmd_overrides = (overrides or {}).get(command, {})
    for key, required in command_args[command]:
        spec = params[key]
        kwargs: dict[str, Any] = {"help": spec.description}
        if required and key != "device":
            kwargs["required"] = True
        if spec.action == "boolean_optional":
            kwargs["action"] = argparse.BooleanOptionalAction
            kwargs["default"] = None if key == "device" else spec.default
        elif spec.action == "store_true":
            kwargs["action"] = "store_true"
            kwargs["default"] = bool(spec.default)
        elif spec.action == "append":
            kwargs["action"] = "append"
            kwargs["metavar"] = "PATH" if spec.path_like else "KEY=VALUE"
            kwargs["default"] = list(spec.default) if spec.default else []
        else:
            if spec.type is not None:
                kwargs["type"] = spec.type
            if spec.choices is not None:
                kwargs["choices"] = list(spec.choices)
            kwargs["default"] = spec.default
        if key in cmd_overrides:
            kwargs["default"] = cmd_overrides[key]
        parser.add_argument(f"--{spec.key}", **kwargs)


def engine_option_specs(params: Mapping[str, ParamSpec]) -> tuple[ParamSpec, ...]:
    """Return declarations promoted into a provider's engine options bag."""
    return tuple(spec for spec in params.values() if spec.engine_options_key)


def resolve_request_value(
    spec: ParamSpec,
    bags: Mapping[str, Mapping[str, Any]],
) -> Any:
    """Return the first non-``None`` value from ``spec.request_sources``."""
    for token in spec.request_sources:
        scope, _, name = token.partition(".")
        bag = bags.get(scope)
        if not bag:
            continue
        value = bag.get(name)
        if value is not None:
            return value
    return None


__all__ = [
    "ParamSpec",
    "dest_of",
    "register_arguments",
    "engine_option_specs",
    "resolve_request_value",
]
