"""Memory a generation runtime may use on this machine, probed rather than assumed.

- The device budget is what this process may hold on the compute device right now: memory
  other processes occupy is excluded, and a margin stays outside the torch allocator.
  CPU and unified-memory devices (MPS) draw from host RAM, so their budget is the host one.
- The host budget is system-available RAM, or less under a cgroup limit (containers), where
  the machine-wide figure would overstate what the process may take. ``host_cache_bytes``
  is the part of it weights may occupy; the rest stays with the process's working set.
- ``oversubscribes`` marks drivers that page device memory to host RAM instead of failing an
  allocation (WDDM: native Windows and WSL2). There a run that does not fit never raises, it
  just slows down by an order of magnitude; ``guard_device_memory`` caps the torch allocator
  at the budget so every platform reports out-of-memory the same way.
- ``shared_bytes`` is the part of that paging a run is told it may use (``--shared-gpu-memory``).
  The driver places there whatever is allocated once the device is full and never moves it back,
  so it buys admission, not speed: a request is admitted against the device budget plus this
  amount, and what ends up in it runs an order of magnitude slower.

Torch and psutil are imported inside functions; the cgroup arithmetic is pure file reading.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.params import ParamSpec

GIB = 1024**3
SIZE_UNITS = {"M": 1024**2, "MB": 1024**2, "G": GIB, "GB": GIB}
# Left outside the torch allocator: CUDA context growth, kernel workspaces, other processes' drift.
DEVICE_MARGIN_BYTES = 768 * 1024**2
# Host RAM left to the process itself: decoded frames, tokenizers, pipeline state, one tensor in transit.
HOST_MARGIN_BYTES = 4 * 1024**3
CGROUP_MEMBERSHIP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")
# The WSL2 paravirtual GPU device; its presence means the Windows driver manages device memory.
WDDM_DEVICE = Path("/dev/dxg")


@dataclass(frozen=True)
class MemoryEnvironment:
    device: str
    device_bytes: int
    device_total_bytes: int
    host_bytes: int
    oversubscribes: bool
    # The device draws from host RAM (CPU, MPS): there is no second pool to cache weights in.
    unified: bool
    # Host RAM the driver may lend the run beyond ``device_bytes`` (``--shared-gpu-memory``).
    shared_bytes: int = 0

    @property
    def host_cache_bytes(self) -> int:
        return 0 if self.unified else max(self.host_bytes - HOST_MARGIN_BYTES, 0)


def parse_memory_size(text: str) -> int:
    """Bytes of a size such as ``8G``, ``8GB``, ``512M`` or ``512MB``: binary units, fractions allowed."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(MB?|GB?)", str(text).strip(), re.IGNORECASE)
    if match is None:
        raise InvalidArgumentError(
            f"memory size {text!r} must be a number followed by M, MB, G or GB", reason="invalid_memory_size",
        )
    return int(float(match[1]) * SIZE_UNITS[match[2].upper()])


SHARED_GPU_MEMORY_PARAM = ParamSpec(
    key="shared-gpu-memory",
    description=(
        "host RAM the WDDM driver (Windows, WSL2) may lend this run as shared GPU memory, such as 8G or 512M: "
        "a request the device budget cannot hold is admitted against the budget plus this amount instead of "
        "being refused; whatever overflows into it runs far slower"
    ),
    example="8G",
    request_sources=("load_options.shared_gpu_memory",),
    provider_arg="shared_gpu_memory",
)


def probe_memory(device: str, shared_bytes: int = 0) -> MemoryEnvironment:
    """Budgets for ``device`` as of now; call again per request, other processes come and go.

    ``shared_bytes`` is refused where no driver would lend it: there an allocation past the device fails.
    """
    import torch

    host = host_available_bytes()
    target = torch.device(device)
    oversubscribes = target.type == "cuda" and device_oversubscribes()
    if shared_bytes and not oversubscribes:
        raise InvalidArgumentError(
            "--shared-gpu-memory needs a driver that pages device memory to host RAM (WDDM: Windows, WSL2); "
            f"{device} has none",
            reason="shared_gpu_memory_unsupported",
        )
    if target.type != "cuda":
        return MemoryEnvironment(device, host, host, host, oversubscribes=False, unified=True)
    free, total = torch.cuda.mem_get_info(target)
    # What this process already reserved is part of its own budget.
    budget = int(free) + torch.cuda.memory_reserved(target) - DEVICE_MARGIN_BYTES
    return MemoryEnvironment(device, max(budget, 0), int(total), host, oversubscribes, unified=False, shared_bytes=shared_bytes)


def guard_device_memory(environment: MemoryEnvironment) -> None:
    """Cap the torch allocator at what the run may reserve where the driver would page instead of failing."""
    if not environment.oversubscribes:
        return
    import torch

    # An index of ``None`` (plain "cuda") addresses the current device.
    index = torch.device(environment.device).index
    fraction = (environment.device_bytes + environment.shared_bytes) / environment.device_total_bytes
    # torch cannot cap above the device's own memory: past it only the driver bounds the process.
    if fraction <= 1.0:
        torch.cuda.set_per_process_memory_fraction(fraction, index)
    elif torch.cuda.get_per_process_memory_fraction(index) < 1.0:
        torch.cuda.set_per_process_memory_fraction(1.0, index)


def device_oversubscribes() -> bool:
    return sys.platform == "win32" or WDDM_DEVICE.exists()


def check_memory(_args: argparse.Namespace) -> int:
    """``doctor`` check: the device and host budgets ``--memory-plan`` places a model's components against."""
    try:
        import torch
    except ImportError:
        print("memory: torch unavailable")
        return 0
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        print("memory: no CUDA device")
        return 0
    environment = probe_memory("cuda")
    print(f"device budget: {environment.device_bytes / GIB:.1f} of {environment.device_total_bytes / GIB:.1f} GiB")
    print(
        f"host budget: {environment.host_bytes / GIB:.1f} GiB "
        f"({environment.host_cache_bytes / GIB:.1f} GiB may hold streamed transformer blocks)"
    )
    if environment.oversubscribes:
        print(
            "driver pages device memory to host RAM (WDDM); the torch allocator is capped at the device budget, "
            "--shared-gpu-memory lends a run part of that host RAM"
        )
    return 0


def check_plan_requirements(label: str, requirements: Mapping[str, Mapping[str, int]]) -> int:
    """``doctor`` check: what each plan level of a model needs (a manifest's ``memory`` table) against this machine."""
    try:
        import torch

        cuda = getattr(torch, "cuda", None)
        environment = probe_memory("cuda") if cuda is not None and cuda.is_available() else None
    except ImportError:
        environment = None
    for level, need in requirements.items():
        line = f"{label} {level}: {need['vram_mib'] / 1024:.1f} GiB VRAM, {need['ram_mib'] / 1024:.1f} GiB RAM"
        if environment is not None:
            device = need["vram_mib"] * 1024**2 <= environment.device_bytes + DEVICE_MARGIN_BYTES
            host = need["ram_mib"] * 1024**2 <= environment.host_bytes
            line += " - " + ("fits" if device and host else "VRAM short" if not device else "RAM short (reads from disk per step)")
        print(line)
    return 0


def host_available_bytes() -> int:
    import psutil

    available = int(psutil.virtual_memory().available)
    limited = cgroup_available_bytes(CGROUP_MEMBERSHIP, CGROUP_ROOT)
    return available if limited is None else min(available, limited)


def cgroup_available_bytes(membership: Path, root: Path) -> int | None:
    """Bytes left under the tightest memory limit on this process's cgroup ancestry; ``None`` without one.

    ``membership`` is ``/proc/self/cgroup``: ``0::<path>`` names the cgroup v2 path, a line
    listing the ``memory`` controller names the v1 one. Page cache counts as available: the
    kernel reclaims it before the limit bites, and streamed weights live there.
    """
    if not membership.is_file():
        return None
    tightest: int | None = None
    for line in membership.read_text(encoding="utf-8").splitlines():
        hierarchy, controllers, path = line.split(":", 2)
        if hierarchy == "0" and not controllers:
            base, limit_name, usage_name, cache_key = root, "memory.max", "memory.current", "file"
        elif "memory" in controllers.split(","):
            base, limit_name, usage_name, cache_key = root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "cache"
        else:
            continue
        # Inside a container the path may name the host's view; levels that do not exist here are skipped.
        directory = base / path.strip("/")
        while True:
            limit = _read(directory / limit_name)
            if limit is not None and limit != "max":
                used = int(_read(directory / usage_name) or 0) - _stat(directory / "memory.stat", cache_key)
                left = int(limit) - used
                tightest = left if tightest is None else min(tightest, left)
            if directory == base:
                break
            directory = directory.parent
    return tightest


def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def _stat(path: Path, key: str) -> int:
    for line in (_read(path) or "").splitlines():
        name, _, value = line.partition(" ")
        if name == key:
            return int(value)
    return 0


__all__ = [
    "DEVICE_MARGIN_BYTES", "GIB", "HOST_MARGIN_BYTES", "SHARED_GPU_MEMORY_PARAM", "MemoryEnvironment",
    "cgroup_available_bytes", "check_memory", "check_plan_requirements", "device_oversubscribes", "guard_device_memory",
    "host_available_bytes", "parse_memory_size", "probe_memory",
]
