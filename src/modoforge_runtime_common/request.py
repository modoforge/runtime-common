"""Provider keyword resolution driven by runtime-owned parameter declarations."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping
from typing import Any, Callable

from modoforge_runtime_protocol.server import EXTRA_INFERENCE_ARGS, MODOFORGE_SECTION

from .params import ParamSpec, resolve_request_value


log = logging.getLogger(__name__)
PathValidator = Callable[[Any, str], Any]
PathValidators = Mapping[str, PathValidator]


def split_modoforge_section(
    extra_body: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return validated runtime options and explicit provider passthrough values."""
    body = extra_body or {}
    for key in body:
        if key != MODOFORGE_SECTION:
            log.warning("ignored extra_body key: %s", key)
    section = body.get(MODOFORGE_SECTION)
    if section is None:
        return {}, {}
    if not isinstance(section, Mapping):
        raise ValueError("extra_body.modoforge must be an object")
    modoforge = dict(section)
    extra_inference_args = modoforge.pop(EXTRA_INFERENCE_ARGS, None)
    if extra_inference_args is None:
        extra_inference_args = {}
    if not isinstance(extra_inference_args, Mapping):
        raise ValueError("extra_body.modoforge.extra_inference_args must be an object")
    return modoforge, dict(extra_inference_args)


def build_request_bags(
    *,
    top: Mapping[str, Any],
    modoforge: Mapping[str, Any],
    extra_inference_args: Mapping[str, Any],
    load_options: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Copy request scopes into the normalized bags consumed by declarations."""
    return {
        "top": dict(top),
        "modoforge": dict(modoforge),
        "load_options": dict(load_options or {}),
        "extra_inference_args": dict(extra_inference_args),
    }


def assemble_provider_kwargs(
    params: Mapping[str, ParamSpec],
    bags: Mapping[str, Mapping[str, Any]],
    *,
    fixed: Mapping[str, Any],
    provider_signature: Mapping[str, inspect.Parameter],
    path_validators: PathValidators | None = None,
) -> dict[str, Any]:
    """Resolve declared request sources into kwargs accepted by a provider.

    TODO(runtime-common): revisit signature handling before server transports
    adopt this helper broadly. In particular, define policy for positional-only
    parameters, providers exposing only ``**kwargs``, and missing path validator
    keys. The first CLI adopter intentionally uses explicit keyword providers.
    """
    validators = path_validators or {}
    kwargs: dict[str, Any] = {}
    engine_options: dict[str, Any] = {}
    fixed_keys = set(fixed)
    consumed_modoforge_keys: set[str] = set()

    for spec in params.values():
        for token in spec.request_sources:
            scope, _, name = token.partition(".")
            if scope == "modoforge" and name:
                consumed_modoforge_keys.add(name)
        if spec.provider_arg in fixed_keys and not spec.engine_options_key:
            continue
        value = resolve_request_value(spec, bags)
        if value is None:
            continue
        if spec.path_like_file:
            value = validators["file"](value, spec.key)
            if value is None:
                continue
        elif spec.path_like_dir:
            value = validators["dir"](value, spec.key)
            if value is None:
                continue
        if spec.provider_arg:
            kwargs[spec.provider_arg] = value
        if spec.engine_options_key:
            engine_options[spec.engine_options_key] = value

    modoforge_bag = bags.get("modoforge") or {}
    for key in sorted(item for item in modoforge_bag if item not in consumed_modoforge_keys):
        log.warning("unknown modoforge key ignored: %s", key)

    kwargs.update(fixed)
    accepts_var_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in provider_signature.values()
    )
    forwards_engine_options = bool(engine_options) and (
        "engine_options" in provider_signature or accepts_var_kwargs
    )
    if forwards_engine_options:
        kwargs["engine_options"] = engine_options

    extra_inference_args = dict(bags.get("extra_inference_args") or {})
    if engine_options and not forwards_engine_options and (
        "extra_inference_args" in provider_signature or accepts_var_kwargs
    ):
        extra_inference_args.update(engine_options)
    if "extra_inference_args" in provider_signature:
        if extra_inference_args:
            kwargs["extra_inference_args"] = extra_inference_args
    elif extra_inference_args:
        log.warning(
            "provider does not accept extra_inference_args; dropped keys: %s",
            sorted(extra_inference_args),
        )

    if not accepts_var_kwargs:
        kwargs = {key: value for key, value in kwargs.items() if key in provider_signature}
    return kwargs


def missing_required_kwargs(
    provider_signature: Mapping[str, inspect.Parameter],
    kwargs: Mapping[str, Any],
) -> list[str]:
    """Return required provider parameters absent from ``kwargs``.

    TODO(runtime-common): positional-only parameters currently appear in this
    result even though :func:`assemble_provider_kwargs` only builds keyword
    arguments. Resolve that contract together with the signature policy above.
    """
    missing: list[str] = []
    for name, parameter in provider_signature.items():
        if name == "self":
            continue
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if parameter.default is inspect.Signature.empty and name not in kwargs:
            missing.append(name)
    return missing


__all__ = [
    "PathValidator",
    "PathValidators",
    "split_modoforge_section",
    "build_request_bags",
    "assemble_provider_kwargs",
    "missing_required_kwargs",
]
