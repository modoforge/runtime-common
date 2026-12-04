"""Shared ParamSpec request adaptation helpers for audio EngineSession adapters."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.request import missing_required_kwargs, split_modoforge_section

from modoforge_runtime_server_common.core.errors import InvalidRequestError


def generation_specs(
    params: Mapping[str, ParamSpec],
    provider_signature: Mapping[str, inspect.Parameter],
    *,
    excluded: set[str],
) -> tuple[ParamSpec, ...]:
    return tuple(
        spec
        for spec in params.values()
        if spec.provider_arg
        and spec.provider_arg in provider_signature
        and spec.provider_arg not in excluded
        and any(scope in {"top", "modoforge"} for scope, _name in request_sources(spec))
    )


def resolve_generation_kwargs(
    *,
    label: str,
    specs: tuple[ParamSpec, ...],
    request: Any,
) -> dict[str, Any]:
    try:
        modoforge, extra_inference_args = split_modoforge_section(
            request.extra_body
        )
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from exc
    if extra_inference_args:
        raise InvalidRequestError(
            f"{label} engine does not accept extra inference arguments"
        )
    supported_modoforge = {
        name
        for spec in specs
        for scope, name in request_sources(spec)
        if scope == "modoforge"
    }
    unknown = sorted(set(modoforge) - supported_modoforge)
    if unknown:
        raise InvalidRequestError(
            f"unsupported {label} generation options: {unknown}"
        )
    kwargs: dict[str, Any] = {}
    for spec in specs:
        resolved = request_value(spec, request, modoforge)
        if resolved is not None:
            kwargs[spec.provider_arg] = resolved
    return kwargs


def validate_required_and_runtime_options(
    *,
    label: str,
    provider_signature: Mapping[str, inspect.Parameter],
    engine: Any,
    values: Mapping[str, Any],
) -> None:
    missing = missing_required_kwargs(provider_signature, values)
    if missing:
        raise InvalidRequestError(
            f"missing required {label} generation options: {missing}"
        )
    validate = getattr(engine, "validate_generation_options", None)
    if callable(validate):
        try:
            validate(**accepted_kwargs(validate, values))
        except InvalidRequestError:
            raise
        except (InvalidArgumentError, ValueError) as exc:
            raise InvalidRequestError(str(exc)) from exc


def request_sources(spec: ParamSpec) -> tuple[tuple[str, str], ...]:
    return tuple(
        (scope, name)
        for token in spec.request_sources
        for scope, separator, name in (token.partition("."),)
        if separator and name
    )


def request_value(
    spec: ParamSpec,
    request: Any,
    modoforge: Mapping[str, Any],
) -> Any:
    value = None
    source_name = spec.provider_arg or spec.key
    for scope, name in request_sources(spec):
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
    return validated_value(spec, value, source_name)


def validated_value(spec: ParamSpec, value: Any, name: str) -> Any:
    if value is None:
        return None
    if spec.action in {"boolean_optional", "store_true"}:
        if not isinstance(value, bool):
            raise InvalidRequestError(f"Audio generation option {name} must be boolean")
    elif spec.type is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise InvalidRequestError(
                f"Audio generation option {name} must be an integer"
            )
    elif spec.type is float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise InvalidRequestError(f"Audio generation option {name} must be numeric")
        value = float(value)
    elif spec.type is str and not isinstance(value, str):
        raise InvalidRequestError(f"Audio generation option {name} must be a string")
    if spec.choices is not None and value not in spec.choices:
        raise InvalidRequestError(
            f"Audio generation option {name} must be one of {list(spec.choices)}"
        )
    return value


def accepted_kwargs(function: Any, values: Mapping[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(function).parameters
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return dict(values)
    return {name: value for name, value in values.items() if name in parameters}


__all__ = [
    "accepted_kwargs", "generation_specs", "resolve_generation_kwargs",
    "request_sources", "request_value", "validate_required_and_runtime_options",
    "validated_value",
]
