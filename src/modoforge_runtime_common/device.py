"""Dependency-light execution device discovery shared by local runtimes."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .errors import InvalidArgumentError


DEFAULT_SUPPORTED_DEVICES = frozenset({"cpu", "cuda", "mps"})


def device_family(device: str) -> str:
    """Return the backend family for a resolved device such as ``cuda:1``.

    TODO(runtime-common): this intentionally parses only the family. Device
    index syntax and availability validation are deferred until runtimes agree
    on whether indexes are physical, visible, or provider-remapped.
    """
    return device.split(":", 1)[0].strip().lower()


def torch_devices() -> tuple[bool, bool]:
    """Return ``(cuda_available, mps_available)`` without requiring Torch."""
    try:
        import torch
    except (ImportError, OSError):
        return False, False
    cuda = getattr(torch, "cuda", None)
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(cuda is not None and cuda.is_available()), bool(mps is not None and mps.is_available())


def check_torch_cuda(
    torch_module: Any,
    *,
    environment_only: bool = False,
) -> tuple[bool, str | None]:
    """Check Torch CUDA availability, allowing GPU-less CUDA wheels in ``environment_only`` mode."""
    cuda_module = getattr(torch_module, "cuda", None)
    if cuda_module is not None and bool(cuda_module.is_available()):
        return True, None
    cuda_version = getattr(getattr(torch_module, "version", None), "cuda", None)
    if not cuda_version:
        return False, "CUDA-enabled PyTorch is required"
    if environment_only:
        return True, f"CUDA {cuda_version} build; no GPU detected"
    return False, "CUDA is not available"


def available_device_families() -> frozenset[str]:
    """Return device families currently available to the process."""
    cuda_available, mps_available = torch_devices()
    available = {"cpu"}
    if cuda_available:
        available.add("cuda")
    if mps_available:
        available.add("mps")
    return frozenset(available)


def resolve_device(
    requested: str | None,
    supported_devices: Iterable[str] = DEFAULT_SUPPORTED_DEVICES,
) -> str:
    """Resolve a request against the devices supported by one runtime."""
    supported = frozenset(str(item).strip().lower() for item in supported_devices)
    if not supported:
        raise ValueError("runtime must declare at least one supported device")
    if requested and requested != "auto":
        device = requested.strip().lower()
        if device_family(device) not in supported:
            choices = ", ".join(sorted(supported))
            raise ValueError(
                f"unsupported device {requested!r}; runtime supports: {choices}"
            )
        if device_family(device) not in available_device_families():
            raise RuntimeError(f"requested device {device!r} is not available")
        return device

    available = available_device_families()
    if "cuda" in supported and "cuda" in available:
        return "cuda"
    if "mps" in supported and "mps" in available:
        return "mps"
    if "cpu" in supported:
        return "cpu"
    choices = ", ".join(sorted(supported))
    raise RuntimeError(f"no supported execution device is available ({choices})")


def resolve_runtime_device(requested: str | None, supported_devices: Iterable[str]) -> str:
    """Resolve a CLI device request, reporting failures as invalid arguments."""
    try:
        return resolve_device(requested, supported_devices)
    except (RuntimeError, ValueError) as exc:
        raise InvalidArgumentError(str(exc), reason="device_unavailable") from exc


__all__ = [
    "DEFAULT_SUPPORTED_DEVICES",
    "device_family",
    "torch_devices",
    "check_torch_cuda",
    "available_device_families",
    "resolve_device",
    "resolve_runtime_device",
]
