"""Contract tests for the memory environment probe (cgroup arithmetic and device budgets)."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMON_SRC = ROOT / "src"
sys.path.insert(0, str(COMMON_SRC))
for module_name in list(sys.modules):
    if module_name == "modoforge_runtime_common" or module_name.startswith("modoforge_runtime_common."):
        sys.modules.pop(module_name, None)
importlib.invalidate_caches()

from modoforge_runtime_common import memory_env  # noqa: E402
from modoforge_runtime_common.errors import InvalidArgumentError  # noqa: E402

GIB = 1024**3


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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


def _fake_torch(cuda: _FakeCuda):
    return types.SimpleNamespace(device=_fake_device, cuda=cuda)


def test_device_budget_excludes_other_processes_and_keeps_a_margin(monkeypatch) -> None:
    cuda = _FakeCuda()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda))
    monkeypatch.setattr(memory_env, "host_available_bytes", lambda: 30 * GIB)
    monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: True)
    environment = memory_env.probe_memory("cuda:0")
    # 20 GiB free plus the 2 GiB this process already reserved, minus the margin.
    assert environment.device_bytes == 22 * GIB - memory_env.DEVICE_MARGIN_BYTES
    assert (environment.device_total_bytes, environment.host_bytes, environment.oversubscribes) == (24 * GIB, 30 * GIB, True)
    # Weights may occupy the host budget less the process's own margin.
    assert not environment.unified and environment.host_cache_bytes == 30 * GIB - memory_env.HOST_MARGIN_BYTES
    memory_env.guard_device_memory(environment)
    assert cuda.cap == (environment.device_bytes / (24 * GIB), 0)


def test_only_oversubscribing_drivers_get_an_allocator_cap(monkeypatch) -> None:
    cuda = _FakeCuda()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda))
    monkeypatch.setattr(memory_env, "host_available_bytes", lambda: 30 * GIB)
    monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: False)
    memory_env.guard_device_memory(memory_env.probe_memory("cuda"))
    assert cuda.cap is None
    monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: True)
    memory_env.guard_device_memory(memory_env.probe_memory("cuda"))
    # Plain "cuda" carries no index: the cap goes to the current device.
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
    cuda = _FakeCuda()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda))
    monkeypatch.setattr(memory_env, "host_available_bytes", lambda: 30 * GIB)
    monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: True)
    environment = memory_env.probe_memory("cuda:0", GIB)
    # The device budget itself is unchanged: shared memory is counted beside it.
    assert (environment.device_bytes, environment.shared_bytes) == (22 * GIB - memory_env.DEVICE_MARGIN_BYTES, GIB)
    memory_env.guard_device_memory(environment)
    assert cuda.cap == ((23 * GIB - memory_env.DEVICE_MARGIN_BYTES) / (24 * GIB), 0)
    # torch cannot cap above the 24 GiB device: no cap is set, and an earlier one is lifted as far as it goes.
    cuda.cap = None
    memory_env.guard_device_memory(memory_env.probe_memory("cuda:0", 8 * GIB))
    assert cuda.cap is None
    cuda.cap = (0.5, 0)
    memory_env.guard_device_memory(memory_env.probe_memory("cuda:0", 8 * GIB))
    assert cuda.cap == (1.0, 0)


def test_shared_gpu_memory_is_refused_where_no_driver_lends_it(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(_FakeCuda()))
    monkeypatch.setattr(memory_env, "host_available_bytes", lambda: 30 * GIB)
    monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: False)
    with pytest.raises(InvalidArgumentError) as caught:
        memory_env.probe_memory("cuda", GIB)
    assert caught.value.reason == "shared_gpu_memory_unsupported"
    # A host-memory device has nothing to borrow even under a paging driver.
    monkeypatch.setattr(memory_env, "device_oversubscribes", lambda: True)
    with pytest.raises(InvalidArgumentError):
        memory_env.probe_memory("cpu", GIB)


def test_host_memory_devices_share_the_host_budget(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(_FakeCuda()))
    monkeypatch.setattr(memory_env, "host_available_bytes", lambda: 30 * GIB)
    for device in ("cpu", "mps"):
        environment = memory_env.probe_memory(device)
        assert (environment.device_bytes, environment.host_bytes, environment.oversubscribes) == (30 * GIB, 30 * GIB, False)
        assert environment.unified and environment.host_cache_bytes == 0


def test_wddm_is_detected_by_platform_or_the_paravirtual_device(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(memory_env, "WDDM_DEVICE", tmp_path / "dxg")
    monkeypatch.setattr(memory_env, "sys", types.SimpleNamespace(platform="linux"))
    assert not memory_env.device_oversubscribes()
    (tmp_path / "dxg").touch()
    assert memory_env.device_oversubscribes()
    monkeypatch.setattr(memory_env, "WDDM_DEVICE", tmp_path / "absent")
    monkeypatch.setattr(memory_env, "sys", types.SimpleNamespace(platform="win32"))
    assert memory_env.device_oversubscribes()
