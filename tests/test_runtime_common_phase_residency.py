"""Contract tests for ``PhaseResidency`` (need torch and safetensors)."""

from __future__ import annotations

from pathlib import Path

import pytest

from modoforge_runtime_common import phase_residency
from modoforge_runtime_common.block_layout import block_layout
from modoforge_runtime_common.block_stream import BlockStreamer, same_names
from modoforge_runtime_common.comfy_quant import WeightFiles
from modoforge_runtime_common.errors import InvalidArgumentError, ProviderExecutionError
from modoforge_runtime_common.memory_env import HOST_MARGIN_BYTES, MemoryEnvironment
from modoforge_runtime_common.memory_plan import PLAN_LEVELS, stack_memory

pytest.importorskip("torch.nn")
torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

WIDTH = 8
LINEAR_BYTES = (WIDTH * WIDTH + WIDTH) * 4
STACK = {"memory_plans": PLAN_LEVELS, "memory": stack_memory(1, 3, 1, 1)}


class Stack(torch.nn.Module):
    def __init__(self, blocks: int = 3) -> None:
        super().__init__()
        self.embed = torch.nn.Linear(WIDTH, WIDTH)
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(WIDTH, WIDTH) for _ in range(blocks))
        self.head = torch.nn.Linear(WIDTH, WIDTH)

    def forward(self, hidden):
        hidden = self.embed(hidden)
        for block in self.blocks:
            hidden = torch.tanh(block(hidden))
        return self.head(hidden)


def _block_index(key: str) -> int | None:
    parts = key.split(".")
    return int(parts[1]) if parts[0] == "blocks" else None


def _stack(tmp_path: Path, name: str = "stack", seed: int = 0) -> tuple[Stack, Stack, BlockStreamer]:
    torch.manual_seed(seed)
    reference = Stack().eval()
    path = tmp_path / f"{name}.safetensors"
    safetensors_torch.save_file(reference.state_dict(), str(path))
    shell = Stack().to("meta").eval()
    files = WeightFiles([path])
    streamer = BlockStreamer(
        shell,
        list(shell.blocks),
        files,
        block_layout(files.header, _block_index),
        translate=same_names,
        compute_dtype=torch.float32,
        device="cpu",
    )
    return reference, shell, streamer


def _residency(
    monkeypatch, budget: int, plan: str = "auto", host: int = 0, shared: int = 0,
) -> phase_residency.PhaseResidency:
    environment = MemoryEnvironment(
        "cpu", budget, budget, host + HOST_MARGIN_BYTES, oversubscribes=False, unified=False, shared_bytes=shared,
    )
    monkeypatch.setattr(phase_residency, "probe_memory", lambda _device, _shared: environment)
    return phase_residency.PhaseResidency(device="cpu", plan=plan, shared_gpu_memory=shared)


def _refused(size: str) -> ProviderExecutionError:
    error = torch.OutOfMemoryError(f"CUDA out of memory. Tried to allocate {size}. GPU 0 has a total capacity")
    failure = ProviderExecutionError("generation failed", reason="generation_failed")
    failure.__cause__ = error
    return failure


def test_units_load_on_first_use_and_idle_ones_give_room(tmp_path: Path, monkeypatch) -> None:
    encoder_reference, encoder, encoder_streamer = _stack(tmp_path, "encoder", seed=1)
    denoiser_reference, denoiser, denoiser_streamer = _stack(tmp_path, "denoiser", seed=2)
    residency = _residency(monkeypatch, 9 * LINEAR_BYTES)
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)

    assert encoder_streamer.resident is None
    assert denoiser_streamer.resident is None
    report = residency.preview()
    assert report["memory_plan"] == "staged"
    assert report["device_budget_bytes"] == 9 * LINEAR_BYTES
    assert report["units"]["transformer"] == {"bytes": 5 * LINEAR_BYTES, "blocks": 3, "resident_blocks": 3}
    assert report["warnings"] == []
    assert encoder_streamer.resident is None

    entered = []
    residency.observer = lambda unit: entered.append(unit and (unit.name, unit.resident))
    torch.manual_seed(3)
    sample = torch.randn(2, WIDTH)

    assert torch.equal(encoder(sample), encoder_reference(sample))
    assert (encoder_streamer.resident, denoiser_streamer.resident) == (3, None)
    assert torch.equal(denoiser(sample), denoiser_reference(sample))
    assert (encoder_streamer.resident, denoiser_streamer.resident) == (2, 3)
    with residency.request():
        assert torch.equal(encoder(sample), encoder_reference(sample))
    assert (encoder_streamer.resident, denoiser_streamer.resident) == (0, 3)
    assert entered == [None, ("text_encoder", 3), None, ("transformer", 3), None, ("text_encoder", 0)]


def test_weights_that_depart_from_the_declaration_are_refused(tmp_path: Path, monkeypatch) -> None:
    _reference, shell, _streamer = _stack(tmp_path)
    residency = _residency(monkeypatch, 64 * LINEAR_BYTES)
    stale = {"memory_plans": PLAN_LEVELS, "memory": stack_memory(1, 4, 1, 1)}
    with pytest.raises(ProviderExecutionError, match="blocks is declared 4, the files give 3") as raised:
        residency.add("transformer", shell, demand="claim", activation_bytes=0, declaration=stale)
    assert raised.value.reason == "memory_declaration_mismatch"


def test_a_component_declared_whole_only_never_streams(tmp_path: Path, monkeypatch) -> None:
    _reference, shell, streamer = _stack(tmp_path)
    residency = _residency(monkeypatch, 4 * LINEAR_BYTES)
    whole = {"memory_plans": PLAN_LEVELS[:2], "memory": STACK["memory"]}
    residency.add("transformer", shell, demand="claim", activation_bytes=0, declaration=whole)
    with pytest.raises(InvalidArgumentError, match="transformer runs under resident, staged") as raised:
        residency.preview()
    assert raised.value.reason == "memory_plan_unfit"
    assert streamer.resident is None


def test_shared_gpu_memory_admits_a_unit_and_the_report_says_what_overflows(tmp_path: Path, monkeypatch) -> None:
    _reference, encoder, _streamer = _stack(tmp_path, "encoder", seed=1)
    _reference, denoiser, _streamer = _stack(tmp_path, "denoiser", seed=2)
    residency = _residency(monkeypatch, 6 * LINEAR_BYTES, shared=5 * LINEAR_BYTES)
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=LINEAR_BYTES, declaration=STACK)
    report = residency.preview()
    assert report["memory_plan"] == "staged"
    assert report["shared_gpu_memory_bytes"] == 5 * LINEAR_BYTES
    assert report["units"]["transformer"]["resident_blocks"] == 3
    assert report["warnings"] == []

    _reference, vae, _streamer = _stack(tmp_path, "vae", seed=3)
    residency = _residency(monkeypatch, 4 * LINEAR_BYTES, shared=2 * LINEAR_BYTES)
    residency.add("vae", vae, demand="whole", activation_bytes=0, declaration=STACK)
    warnings = residency.preview()["warnings"]
    assert len(warnings) == 1
    assert warnings[0].startswith("vae keeps")
    assert "shared GPU memory" in warnings[0]


def test_a_unit_is_entered_through_its_direct_children(tmp_path: Path, monkeypatch) -> None:
    reference, shell, streamer = _stack(tmp_path)
    residency = _residency(monkeypatch, 64 * LINEAR_BYTES)
    residency.add("vae", shell, demand="whole", activation_bytes=0, declaration=STACK)
    torch.manual_seed(4)
    sample = torch.randn(2, WIDTH)
    assert torch.equal(shell.embed(sample), reference.embed(sample))
    assert streamer.resident == 3


def test_a_named_plan_fails_before_anything_moves(tmp_path: Path, monkeypatch) -> None:
    _reference, encoder, encoder_streamer = _stack(tmp_path, "encoder", seed=1)
    _reference, denoiser, _streamer = _stack(tmp_path, "denoiser", seed=2)
    residency = _residency(monkeypatch, 6 * LINEAR_BYTES, plan="resident")
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    with pytest.raises(InvalidArgumentError, match="memory plan 'resident' cannot hold transformer"):
        residency.preview()
    torch.manual_seed(5)
    encoder(torch.randn(1, WIDTH))
    with pytest.raises(InvalidArgumentError):
        denoiser(torch.randn(1, WIDTH))
    assert encoder_streamer.resident == 3


def test_a_request_the_device_cannot_hold_is_refused_before_anything_loads(tmp_path: Path, monkeypatch) -> None:
    _reference, denoiser, streamer = _stack(tmp_path)
    residency = _residency(monkeypatch, 8 * LINEAR_BYTES)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    with pytest.raises(InvalidArgumentError, match="cannot hold transformer") as raised:
        with residency.request(lambda _environment: {"transformer": 5 * LINEAR_BYTES}):
            raise AssertionError("the request must not start")
    assert raised.value.reason == "memory_plan_unfit"
    assert streamer.resident is None
    with residency.request(lambda _environment: {"transformer": 4 * LINEAR_BYTES}):
        residency.activate("transformer")
    assert streamer.resident == 0


def test_a_request_that_runs_out_of_device_memory_fails_as_out_of_memory(tmp_path: Path, monkeypatch) -> None:
    _reference, denoiser, _streamer = _stack(tmp_path)
    residency = _residency(monkeypatch, 64 * LINEAR_BYTES)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    with pytest.raises(ProviderExecutionError, match="device memory ran out while transformer ran") as raised:
        with residency.request():
            residency.activate("transformer")
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
    assert raised.value.reason == "out_of_memory"
    assert "Tried to allocate" not in str(raised.value)

    with pytest.raises(ProviderExecutionError, match=r"device memory ran out \(device budget") as raised:
        with residency.request():
            raise _refused("2.00 GiB")
    assert raised.value.reason == "out_of_memory"

    with pytest.raises(ProviderExecutionError) as raised:
        with residency.request():
            raise ProviderExecutionError("generation failed", reason="generation_failed")
    assert raised.value.reason == "generation_failed"


def test_a_request_that_runs_out_is_run_again_with_the_unit_admitted_on_more(tmp_path: Path, monkeypatch, caplog) -> None:
    encoder_reference, encoder, encoder_streamer = _stack(tmp_path, "encoder", seed=1)
    denoiser_reference, denoiser, denoiser_streamer = _stack(tmp_path, "denoiser", seed=2)
    monkeypatch.setattr(phase_residency, "RETRY_MARGIN_BYTES", LINEAR_BYTES)
    residency = _residency(monkeypatch, 10 * LINEAR_BYTES)
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    torch.manual_seed(6)
    sample = torch.randn(2, WIDTH)
    placements = []

    def attempt():
        encoded = encoder(sample)
        denoised = denoiser(encoded)
        placements.append((encoder_streamer.resident, denoiser_streamer.resident))
        if len(placements) == 1:
            raise _refused("1.00 KiB")
        return denoised

    with caplog.at_level("WARNING"):
        result = residency.run(lambda _environment: {"transformer": 0}, attempt)
    assert torch.equal(result, denoiser_reference(encoder_reference(sample)))
    assert placements == [(3, 3), (None, 3)]
    messages = [record.getMessage() for record in caplog.records]
    assert any("transformer" in msg and "out of device memory" in msg for msg in messages)
    assert any("retry 1" in msg for msg in messages)
    assert residency.shortfall("transformer") == LINEAR_BYTES
    assert residency.shortfall("text_encoder") == 0

    residency.run(lambda _environment: {"transformer": 0}, attempt)
    assert placements[-1] == (2, 3)
    assert residency.shortfall("transformer") == LINEAR_BYTES


def test_a_request_that_keeps_running_out_fails_and_leaves_the_shortfalls_as_it_found_them(tmp_path: Path, monkeypatch) -> None:
    _reference, denoiser, _streamer = _stack(tmp_path)
    monkeypatch.setattr(phase_residency, "RETRY_MARGIN_BYTES", LINEAR_BYTES)
    residency = _residency(monkeypatch, 64 * LINEAR_BYTES)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    attempts = []

    def attempt():
        attempts.append(residency.shortfall("transformer"))
        residency.activate("transformer")
        raise _refused("288 bytes")

    with pytest.raises(ProviderExecutionError, match="device memory ran out while transformer ran") as raised:
        residency.run(lambda _environment: {"transformer": 0}, attempt)
    assert raised.value.reason == "out_of_memory"
    assert attempts == [0, LINEAR_BYTES, 2 * LINEAR_BYTES]
    assert residency.shortfall("transformer") == 0

    def fail():
        attempts.append(None)
        raise ProviderExecutionError("generation failed", reason="generation_failed")

    with pytest.raises(ProviderExecutionError) as raised:
        residency.run(lambda _environment: {"transformer": 0}, fail)
    assert raised.value.reason == "generation_failed"
    assert attempts[3:] == [None]


def test_a_unit_that_runs_out_on_all_the_device_can_give_it_is_not_run_again(tmp_path: Path, monkeypatch) -> None:
    _reference, denoiser, streamer = _stack(tmp_path)
    monkeypatch.setattr(phase_residency, "RETRY_MARGIN_BYTES", LINEAR_BYTES)
    residency = _residency(monkeypatch, 8 * LINEAR_BYTES)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    attempts = []

    def attempt():
        residency.activate("transformer")
        attempts.append(streamer.resident)
        raise _refused("1.00 KiB")

    with pytest.raises(ProviderExecutionError, match="device memory ran out while transformer ran") as raised:
        residency.run(lambda _environment: {"transformer": 0}, attempt)
    assert raised.value.reason == "out_of_memory"
    assert attempts == [3, 0]
    assert residency.shortfall("transformer") == 0


def test_a_retry_the_plan_cannot_place_fails_as_out_of_memory(tmp_path: Path, monkeypatch) -> None:
    _reference, encoder, _streamer = _stack(tmp_path, "encoder", seed=1)
    _reference, denoiser, _streamer = _stack(tmp_path, "denoiser", seed=2)
    monkeypatch.setattr(phase_residency, "RETRY_MARGIN_BYTES", LINEAR_BYTES)
    residency = _residency(monkeypatch, 10 * LINEAR_BYTES, plan="resident")
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    attempts = []
    torch.manual_seed(7)
    sample = torch.randn(2, WIDTH)

    def attempt():
        attempts.append(None)
        denoiser(encoder(sample))
        raise _refused("1.00 KiB")

    with pytest.raises(ProviderExecutionError, match="device memory ran out while transformer ran.*cannot hold transformer") as raised:
        residency.run(lambda _environment: {"transformer": 0}, attempt)
    assert raised.value.reason == "out_of_memory"
    assert len(attempts) == 1
    assert residency.shortfall("transformer") == 0


def test_settle_parks_adapters_of_unloaded_units_and_a_request_takes_estimates(tmp_path: Path, monkeypatch) -> None:
    _reference, denoiser, streamer = _stack(tmp_path)
    residency = _residency(monkeypatch, 64 * LINEAR_BYTES)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    denoiser.blocks[0].lora_up = torch.nn.Parameter(torch.zeros(4, WIDTH))
    residency.settle()
    assert streamer.resident is None
    with residency.request(lambda environment: {"transformer": environment.device_bytes - 5 * LINEAR_BYTES}):
        residency.activate("transformer")
    assert streamer.resident == 0
    assert residency.preview()["units"]["transformer"]["resident_blocks"] == 0


def test_streamed_blocks_of_an_iterating_unit_stay_in_host_memory_within_the_budget(tmp_path: Path, monkeypatch) -> None:
    reference, denoiser, streamer = _stack(tmp_path, "denoiser", seed=1)
    _reference, encoder, encoder_streamer = _stack(tmp_path, "encoder", seed=2)
    residency = _residency(monkeypatch, 6 * LINEAR_BYTES, host=2 * LINEAR_BYTES)
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=2 * LINEAR_BYTES, declaration=STACK)
    with residency.request():
        assert len(residency.warnings) == 1
        assert residency.warnings[0].startswith("transformer streams")

    torch.manual_seed(8)
    sample = torch.randn(2, WIDTH)
    assert torch.equal(denoiser(sample), reference(sample))
    assert (streamer.resident, streamer.host_bytes) == (0, 2 * LINEAR_BYTES)
    kept = streamer.files.get_tensor("blocks.0.weight")
    assert streamer.files.get_tensor("blocks.0.weight") is kept
    assert streamer.files.get_tensor("blocks.1.bias") is streamer.files.get_tensor("blocks.1.bias")
    assert streamer.files.get_tensor("blocks.2.weight") is not streamer.files.get_tensor("blocks.2.weight")
    assert torch.equal(denoiser(sample), reference(sample))

    encoder(sample)
    assert (encoder_streamer.resident, encoder_streamer.host_bytes) == (0, 0)
    assert streamer.files.get_tensor("blocks.0.weight") is kept
    streamer.unload()
    assert streamer.host_bytes == 0
    assert streamer.files.get_tensor("blocks.0.weight") is not kept
