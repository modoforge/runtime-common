"""TTS-specific dtype resolution after generic device selection."""

from __future__ import annotations

from modoforge_runtime_common.device import device_family


def resolve_dtype(requested: str | None, resolved_device: str) -> str:
    """Resolve automatic dtype only after the execution device is known."""
    if requested and requested != "auto":
        return requested
    return "bfloat16" if device_family(resolved_device) == "cuda" else "float32"


__all__ = ["resolve_dtype"]
