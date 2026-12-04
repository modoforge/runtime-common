"""Runtime-neutral manifest rendering primitives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

CATALOGUE_KEYS = ("supported_models", "supported_components")


def build_provider_manifest(
    providers: Sequence[Mapping[str, Any]],
    runtime_name: str,
    *,
    kind: str,
    provider: str,
    include_supported_models: bool = False,
) -> dict[str, Any]:
    """Render runtime/provider metadata.

    Provider-owned feature metadata is preserved. Static model and component rows
    are omitted by default because ``models list`` is the authoritative local-state view.
    """
    if not providers:
        raise ValueError("provider manifest requires at least one provider")
    matches = [
        metadata for metadata in providers
        if metadata.get("kind") == kind and metadata.get("provider") == provider
    ]
    if not matches:
        raise KeyError(f"unknown provider identity: {(kind, provider)!r}")
    if len(matches) > 1:
        raise ValueError(f"duplicate provider identity: {(kind, provider)!r}")
    meta = matches[0]
    payload: dict[str, Any] = {
        "runtime": runtime_name,
        "kind": kind,
        "provider": provider,
    }
    for key, value in meta.items():
        if key not in {"kind", "provider", *CATALOGUE_KEYS}:
            payload[key] = deepcopy(value)
    if include_supported_models:
        payload["supported_models"] = deepcopy(list(meta.get("supported_models", [])))
        if "supported_components" in meta:
            payload["supported_components"] = deepcopy(list(meta["supported_components"]))
    return payload


__all__ = [
    "build_provider_manifest",
]
