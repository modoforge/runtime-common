"""Contract tests for the memory environment probe (cgroup arithmetic and device budgets)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from modoforge_runtime_common import memory_env
from modoforge_runtime_common.errors import InvalidArgumentError

GIB = 1024**3


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class _FakeCuda:
    def __init__(self) -> None:
        self.cap: tuple[float, int | None] | None = None

    def mem_get_info(self, _device):
        return 20 * GIB, 24 * GIB

    def memory_reserved(self, _device) -> int:
        return 2 * GIB

    def set_per_process_memory_fraction(self, fraction: float, index: int | None) -> None:
        self.cap = (fraction, index)

    def get_per_process_memory_fraction(self, _index: int | None) -> float:
        return 1.0 if self.cap is None else self.cap[0]


def _fake_device(name: str):
    family, _, index = name.partition(":")
    return types.SimpleNamespace(type=family, index=int(index) if index else None)


def _patch_probe_env(
    monkeypatch,
    *,
    host_bytes: int = 30 * GIB,
    oversubscribes: bool | None = None,
) -> _FakeCuda:
    cuda = _FakeCuda()
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(device=_fake_device, cuda=cuda))
    monkeypatch.setattr(memory_env, "host_available_bytes", lambda: host_bytes)
    if oversubscribes is not None:
        monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: oversubscribes)
    return cuda


def test_cgroup_v2_takes_the_tightest_ancestor_and_counts_page_cache_as_available(tmp_path: Path) -> None:
    membership = tmp_path / "cgroup"
    root = tmp_path / "fs"
    _write(membership, "0::/system.slice/run.scope\n")
    _write(root / "system.slice" / "run.scope" / "memory.max", "max\n")
    _write(root / "system.slice" / "memory.max", f"{16 * GIB}\n")
    _write(root / "system.slice" / "memory.current", f"{10 * GIB}\n")
    _write(root / "system.slice" / "memory.stat", f"anon {4 * GIB}\nfile {6 * GIB}\n")
    assert memory_env.cgroup_available_bytes(membership, root) == 12 * GIB
    _write(root / "system.slice" / "run.scope" / "memory.max", f"{8 * GIB}\n")
    _write(root / "system.slice" / "run.scope" / "memory.current", f"{3 * GIB}\n")
    assert memory_env.cgroup_available_bytes(membership, root) == 5 * GIB


def test_cgroup_v1_reads_the_memory_controller_even_when_the_path_names_the_host_view(tmp_path: Path) -> None:
    membership = tmp_path / "cgroup"
    root = tmp_path / "fs"
    _write(membership, "12:cpu,cpuacct:/docker/abc\n7:memory:/docker/abc\n")
    _write(root / "memory" / "memory.limit_in_bytes", f"{32 * GIB}\n")
    _write(root / "memory" / "memory.usage_in_bytes", f"{20 * GIB}\n")
    _write(root / "memory" / "memory.stat", f"cache {8 * GIB}\nrss {12 * GIB}\n")
    assert memory_env.cgroup_available_bytes(membership, root) == 20 * GIB


def test_no_cgroup_limit_reports_none(tmp_path: Path) -> None:
    assert memory_env.cgroup_available_bytes(tmp_path / "absent", tmp_path) is None
    membership = tmp_path / "cgroup"
    _write(membership, "0::/\n")
    _write(tmp_path / "fs" / "memory.max", "max\n")
    assert memory_env.cgroup_available_bytes(membership, tmp_path / "fs") is None


def test_host_budget_is_capped_by_the_cgroup(monkeypatch) -> None:
    psutil = types.SimpleNamespace(virtual_memory=lambda: types.SimpleNamespace(available=24 * GIB))
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    monkeypatch.setattr(memory_env, "cgroup_available_bytes", lambda _membership, _root: None)
    assert memory_env.host_available_bytes() == 24 * GIB
    monkeypatch.setattr(memory_env, "cgroup_available_bytes", lambda _membership, _root: 6 * GIB)
    assert memory_env.host_available_bytes() == 6 * GIB


def test_device_budget_excludes_other_processes_and_keeps_a_margin(monkeypatch) -> None:
    cuda = _patch_probe_env(monkeypatch, oversubscribes=True)
    environment = memory_env.probe_memory("cuda:0")
    # 20 GiB free plus the 2 GiB this process already reserved, minus the margin.
    assert environment.device_bytes == 22 * GIB - memory_env.DEVICE_MARGIN_BYTES
    assert (environment.device_total_bytes, environment.host_bytes, environment.oversubscribes) == (24 * GIB, 30 * GIB, True)
    assert not environment.unified
    assert environment.host_cache_bytes == 30 * GIB - memory_env.HOST_MARGIN_BYTES
    memory_env.guard_device_memory(environment)
    assert cuda.cap == (environment.device_bytes / (24 * GIB), 0)


def test_only_oversubscribing_drivers_get_an_allocator_cap(monkeypatch) -> None:
    cuda = _patch_probe_env(monkeypatch, oversubscribes=False)
    memory_env.guard_device_memory(memory_env.probe_memory("cuda"))
    assert cuda.cap is None
    monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: True)
    memory_env.guard_device_memory(memory_env.probe_memory("cuda"))
    assert cuda.cap is not None and cuda.cap[1] is None


def test_memory_sizes_are_binary_and_need_a_unit() -> None:
    assert memory_env.parse_memory_size("8G") == memory_env.parse_memory_size("8gb") == 8 * GIB
    assert memory_env.parse_memory_size("512M") == memory_env.parse_memory_size(" 512 MB ") == 512 * 1024**2
    assert memory_env.parse_memory_size("1.5G") == 3 * GIB // 2
    for bad in ("8", "8T", "G", "-1G", ""):
        with pytest.raises(InvalidArgumentError) as caught:
            memory_env.parse_memory_size(bad)
        assert caught.value.reason == "invalid_memory_size"


def test_shared_gpu_memory_raises_the_cap_only_as_far_as_torch_can_set_one(monkeypatch) -> None:
    cuda = _patch_probe_env(monkeypatch, oversubscribes=True)
    environment = memory_env.probe_memory("cuda:0", GIB)
    assert (environment.device_bytes, environment.shared_bytes) == (22 * GIB - memory_env.DEVICE_MARGIN_BYTES, GIB)
    memory_env.guard_device_memory(environment)
    assert cuda.cap == ((23 * GIB - memory_env.DEVICE_MARGIN_BYTES) / (24 * GIB), 0)

    cuda.cap = None
    memory_env.guard_device_memory(memory_env.probe_memory("cuda:0", 8 * GIB))
    assert cuda.cap is None
    cuda.cap = (0.5, 0)
    memory_env.guard_device_memory(memory_env.probe_memory("cuda:0", 8 * GIB))
    assert cuda.cap == (1.0, 0)


def test_shared_gpu_memory_is_refused_where_no_driver_lends_it(monkeypatch) -> None:
    _patch_probe_env(monkeypatch, oversubscribes=False)
    with pytest.raises(InvalidArgumentError) as caught:
        memory_env.probe_memory("cuda", GIB)
    assert caught.value.reason == "shared_gpu_memory_unsupported"

    monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: True)
    with pytest.raises(InvalidArgumentError):
        memory_env.probe_memory("cpu", GIB)


def test_host_memory_devices_share_the_host_budget(monkeypatch) -> None:
    _patch_probe_env(monkeypatch)
    for device in ("cpu", "mps"):
        environment = memory_env.probe_memory(device)
        assert (environment.device_bytes, environment.host_bytes, environment.oversubscribes) == (30 * GIB, 30 * GIB, False)
        assert environment.unified and environment.host_cache_bytes == 0


def test_wddm_is_detected_by_platform_or_the_paravirtual_device(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(memory_env, "WDDM_DEVICE", tmp_path / "dxg")
    monkeypatch.setattr(sys, "platform", "linux")
    assert not memory_env.device_oversubscribes()
    (tmp_path / "dxg").touch()
    assert memory_env.device_oversubscribes()
    monkeypatch.setattr(memory_env, "WDDM_DEVICE", tmp_path / "absent")
    monkeypatch.setattr(sys, "platform", "win32")
    assert memory_env.device_oversubscribes()


def test_doctor_memory_checks_handle_missing_namespace_and_cuda_torch(monkeypatch, capsys) -> None:
    import argparse

    args = argparse.Namespace()
    requirements = {
        "resident": {"vram_mib": 16 * 1024, "ram_mib": 8 * 1024},
        "heavy": {"vram_mib": 32 * 1024, "ram_mib": 8 * 1024},
        "ram_heavy": {"vram_mib": 8 * 1024, "ram_mib": 64 * 1024},
    }

    # Missing torch.
    monkeypatch.setitem(sys.modules, "torch", None)
    assert memory_env.check_memory(args) == 0
    assert "torch unavailable" in capsys.readouterr().out
    assert memory_env.check_plan_requirements("demo", requirements) == 0
    out_missing = capsys.readouterr().out
    assert "demo resident: 16.0 GiB VRAM, 8.0 GiB RAM" in out_missing
    assert " - " not in out_missing

    # Namespace torch without cuda attribute.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    assert memory_env.check_memory(args) == 0
    assert "no CUDA device" in capsys.readouterr().out
    assert memory_env.check_plan_requirements("demo", requirements) == 0
    assert " - " not in capsys.readouterr().out

    # Working CUDA device with WDDM oversubscription.
    cuda = _patch_probe_env(monkeypatch, oversubscribes=True)
    cuda.is_available = lambda: True
    assert memory_env.check_memory(args) == 0
    mem_out = capsys.readouterr().out
    assert "device budget:" in mem_out
    assert "host budget:" in mem_out
    assert "WDDM" in mem_out

    assert memory_env.check_plan_requirements("demo", requirements) == 0
    plan_out = capsys.readouterr().out
    assert "demo resident: 16.0 GiB VRAM, 8.0 GiB RAM - fits" in plan_out
    assert "demo heavy: 32.0 GiB VRAM, 8.0 GiB RAM - VRAM short" in plan_out
    assert "demo ram_heavy: 8.0 GiB VRAM, 64.0 GiB RAM - RAM short" in plan_out
