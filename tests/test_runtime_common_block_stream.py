"""Contract tests for ``BlockStreamer`` and ``PhaseResidency`` (need a real torch and safetensors)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMON_SRC = ROOT / "src"
sys.path.insert(0, str(COMMON_SRC))
for module_name in list(sys.modules):
    if module_name == "modoforge_runtime_common" or module_name.startswith("modoforge_runtime_common."):
        sys.modules.pop(module_name, None)
importlib.invalidate_caches()

torch = pytest.importorskip("torch")
if not hasattr(torch, "arange"):
    pytest.skip("real torch not installed in this environment", allow_module_level=True)
safetensors_torch = pytest.importorskip("safetensors.torch")

from modoforge_runtime_common import phase_residency  # noqa: E402
from modoforge_runtime_common.block_layout import block_layout  # noqa: E402
from modoforge_runtime_common.block_stream import BlockStreamer, same_names, stream_module  # noqa: E402
from modoforge_runtime_common.comfy_quant import PLACEHOLDER_FLAG, WeightFiles  # noqa: E402
from modoforge_runtime_common.errors import InvalidArgumentError, ProviderExecutionError  # noqa: E402
from modoforge_runtime_common.memory_env import HOST_MARGIN_BYTES, MemoryEnvironment  # noqa: E402
from modoforge_runtime_common.memory_plan import PLAN_LEVELS, stack_memory  # noqa: E402

WIDTH = 8
# One Linear(8, 8) in float32: weight 256 bytes + bias 32 bytes.
LINEAR_BYTES = (WIDTH * WIDTH + WIDTH) * 4
# Manifest entry of a ``Stack``: every size rounds up to one MiB.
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


def _stubbed(parameter) -> bool:
    return getattr(parameter, PLACEHOLDER_FLAG, False)


def _stack(tmp_path: Path, name: str = "stack") -> tuple[Stack, Stack, BlockStreamer]:
    """A reference model, and a meta shell of it backed by the reference's checkpoint."""
    torch.manual_seed(len(name))
    reference = Stack().eval()
    path = tmp_path / f"{name}.safetensors"
    safetensors_torch.save_file(reference.state_dict(), str(path))
    shell = Stack().to("meta").eval()
    files = WeightFiles([path])
    streamer = BlockStreamer(
        shell, list(shell.blocks), files, block_layout(files.header, _block_index), translate=same_names,
        compute_dtype=torch.float32, device="cpu",
    )
    return reference, shell, streamer


def test_nothing_is_read_until_load_and_stubs_report_device_and_dtype(tmp_path: Path) -> None:
    _reference, shell, streamer = _stack(tmp_path)
    assert shell.block_streamer is streamer and streamer.resident is None
    assert all(_stubbed(parameter) for parameter in shell.parameters())
    weight = shell.embed.weight
    assert (weight.device.type, weight.dtype, tuple(weight.shape)) == ("cpu", torch.float32, (WIDTH, WIDTH))
    assert torch.isnan(weight).all()
    assert streamer.fixed_bytes == 2 * LINEAR_BYTES and streamer.layout.block_bytes == (LINEAR_BYTES,) * 3
    # What a manifest declares for it: trunk, block count, largest block and all blocks in whole MiB.
    assert streamer.memory() == {"trunk_mib": 1, "blocks": 3, "block_mib": 1, "stack_mib": 1}


def test_resident_blocks_stay_and_the_tail_streams_per_forward(tmp_path: Path) -> None:
    reference, shell, streamer = _stack(tmp_path)
    sample = torch.randn(2, WIDTH)
    streamer.load(1)
    assert not _stubbed(shell.embed.weight) and not _stubbed(shell.blocks[0].weight)
    assert _stubbed(shell.blocks[1].weight) and _stubbed(shell.blocks[2].bias)
    assert torch.equal(shell(sample), reference(sample))
    # Streamed blocks are dropped again after their forward.
    assert _stubbed(shell.blocks[1].weight) and _stubbed(shell.blocks[2].weight)
    streamer.load(3)
    assert not any(_stubbed(parameter) for parameter in shell.parameters())
    assert torch.equal(shell(sample), reference(sample))
    streamer.load(0)
    assert not _stubbed(shell.head.weight) and all(_stubbed(block.weight) for block in shell.blocks)
    assert torch.equal(shell(sample), reference(sample))
    streamer.unload()
    assert streamer.resident is None and all(_stubbed(parameter) for parameter in shell.parameters())


def test_a_streamed_block_gives_its_weights_back_when_its_forward_fails(tmp_path: Path) -> None:
    _reference, shell, streamer = _stack(tmp_path)
    streamer.load(1)

    def fail(_hidden):
        raise RuntimeError("forward failed")

    shell.blocks[2].forward = fail
    with pytest.raises(RuntimeError, match="forward failed"):
        shell(torch.randn(2, WIDTH))
    assert _stubbed(shell.blocks[1].weight) and _stubbed(shell.blocks[2].weight)
    assert not _stubbed(shell.blocks[0].weight)


def test_adapters_count_as_fixed_bytes_and_follow_the_unit(tmp_path: Path) -> None:
    _reference, shell, streamer = _stack(tmp_path)
    shell.blocks[2].lora_up = torch.nn.Parameter(torch.zeros(4, WIDTH))
    assert streamer.fixed_bytes == 2 * LINEAR_BYTES + 4 * WIDTH * 4
    streamer.load(0)
    assert not _stubbed(shell.blocks[2].lora_up) and _stubbed(shell.blocks[2].weight)
    streamer.unload()
    assert not _stubbed(shell.blocks[2].lora_up)


def test_tensors_cast_on_the_way_count_in_the_dtype_they_end_up_in(tmp_path: Path) -> None:
    reference = Stack().eval()
    path = tmp_path / "float32.safetensors"
    safetensors_torch.save_file(reference.state_dict(), str(path))
    shell = Stack().to("meta").to(torch.bfloat16)
    files = WeightFiles([path])
    streamer = BlockStreamer(
        shell, list(shell.blocks), files, block_layout(files.header, _block_index), translate=same_names,
        compute_dtype=torch.bfloat16, device="cpu", cast_to_model_dtype=True,
    )
    # The float32 file holds twice what the bfloat16 model will; the unit is sized before anything is read.
    assert streamer.resident is None and streamer.fixed_bytes == LINEAR_BYTES
    streamer.load(0)
    assert shell.embed.weight.dtype == torch.bfloat16
    assert streamer.fixed_bytes == sum(int(parameter.nbytes) for parameter in (*shell.embed.parameters(), *shell.head.parameters()))


def test_tied_parameters_are_relinked_whenever_the_trunk_changes(tmp_path: Path) -> None:
    reference = Stack().eval()
    path = tmp_path / "tied.safetensors"
    safetensors_torch.save_file({key: value for key, value in reference.state_dict().items() if not key.startswith("head.")}, str(path))
    shell = Stack().to("meta").eval()

    def tie() -> None:
        shell.head._parameters["weight"] = shell.embed._parameters["weight"]
        shell.head._parameters["bias"] = shell.embed._parameters["bias"]

    files = WeightFiles([path])
    streamer = BlockStreamer(
        shell, list(shell.blocks), files, block_layout(files.header, _block_index),
        translate=same_names, compute_dtype=torch.float32, device="cpu", tie=tie,
    )
    assert shell.head.weight is shell.embed.weight and _stubbed(shell.head.weight)
    streamer.load(3)
    assert shell.head.weight is shell.embed.weight and torch.equal(shell.head.weight, reference.embed.weight)
    streamer.unload()
    assert shell.head.weight is shell.embed.weight and _stubbed(shell.head.weight)


def test_a_checkpoint_that_leaves_parameters_unfilled_or_names_unknown_ones_is_refused(tmp_path: Path) -> None:
    reference = Stack()
    path = tmp_path / "partial.safetensors"
    safetensors_torch.save_file({key: value for key, value in reference.state_dict().items() if not key.startswith("head.")}, str(path))
    files = WeightFiles([path])
    layout = block_layout(files.header, _block_index)
    shell = Stack().to("meta")
    with pytest.raises(ValueError, match="leaves 2 parameters unfilled: head.bias, head.weight"):
        BlockStreamer(shell, list(shell.blocks), files, layout, translate=same_names, compute_dtype=torch.float32, device="cpu")
    shell = Stack().to("meta")
    with pytest.raises(KeyError, match="no parameter or buffer"):
        BlockStreamer(
            shell, list(shell.blocks), files, layout, compute_dtype=torch.float32, device="cpu",
            translate=lambda key: (key.replace("embed.weight", "embed.gain"),),
        )
    with pytest.raises(ValueError, match="holds 3 blocks, the model 2"):
        BlockStreamer(shell, list(shell.blocks)[:2], files, layout, translate=same_names, compute_dtype=torch.float32, device="cpu")


def test_weight_files_read_every_dtype_across_shards(tmp_path: Path) -> None:
    first = {"a.weight": torch.randn(3, 5), "a.steps": torch.arange(7, dtype=torch.int64), "a.flag": torch.tensor(True)}
    second = {"b.weight": torch.randn(4, 2).to(torch.bfloat16), "b.codes": torch.arange(6, dtype=torch.int8).reshape(2, 3), "b.empty": torch.zeros(0)}
    safetensors_torch.save_file(first, str(tmp_path / "first.safetensors"), metadata={"format": "pt"})
    safetensors_torch.save_file(second, str(tmp_path / "second.safetensors"))
    files = WeightFiles([tmp_path / "first.safetensors", tmp_path / "second.safetensors"])
    assert set(files.keys()) == set(first) | set(second) and files.metadata() == {"format": "pt"}
    assert files.header["b.codes"]["shape"] == [2, 3]
    for key, expected in (first | second).items():
        actual = files.get_tensor(key)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape and torch.equal(actual, expected)
    with pytest.raises(ValueError, match="more than one weight file"):
        WeightFiles([tmp_path / "first.safetensors", tmp_path / "first.safetensors"])


def test_stream_module_backs_a_model_as_one_piece(tmp_path: Path) -> None:
    reference = Stack().eval()
    path = tmp_path / "whole.safetensors"
    safetensors_torch.save_file(reference.state_dict(), str(path))
    shell = stream_module(Stack().to("meta").train(), [path], compute_dtype=torch.float32, device="cpu")
    assert not shell.training and shell.block_streamer.layout.blocks == 0
    assert shell.block_streamer.memory() == {"mib": 1}
    shell.block_streamer.load(0)
    sample = torch.randn(2, WIDTH)
    assert torch.equal(shell(sample), reference(sample))


def test_checkpoint_buffers_are_read_at_construction(tmp_path: Path) -> None:
    class Normalizer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(WIDTH, WIDTH)
            self.register_buffer("mean", torch.zeros(WIDTH))

    reference = Normalizer()
    reference.mean.fill_(3.0)
    path = tmp_path / "normalizer.safetensors"
    safetensors_torch.save_file(reference.state_dict(), str(path))
    shell = Normalizer()
    shell.proj.to("meta")
    stream_module(shell, [path], compute_dtype=torch.float32, device="cpu")
    # Pipelines read latent statistics off a VAE that has not run yet.
    assert shell.block_streamer.resident is None and _stubbed(shell.proj.weight)
    assert torch.equal(shell.mean, reference.mean)


def _residency(
    monkeypatch, budget: int, plan: str = "auto", host: int = 0, shared: int = 0,
) -> phase_residency.PhaseResidency:
    environment = MemoryEnvironment(
        "cpu", budget, budget, host + HOST_MARGIN_BYTES, oversubscribes=False, unified=False, shared_bytes=shared,
    )
    monkeypatch.setattr(phase_residency, "probe_memory", lambda _device, _shared: environment)
    return phase_residency.PhaseResidency(device="cpu", plan=plan, shared_gpu_memory=shared)


def test_units_load_on_first_use_and_idle_ones_give_room(tmp_path: Path, monkeypatch) -> None:
    encoder_reference, encoder, encoder_streamer = _stack(tmp_path, "encoder")
    denoiser_reference, denoiser, denoiser_streamer = _stack(tmp_path, "denoiser")
    # Room for one whole unit (5 Linears) plus a trunk and the two blocks a streaming stack keeps in flight.
    residency = _residency(monkeypatch, 9 * LINEAR_BYTES)
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    assert encoder_streamer.resident is None and denoiser_streamer.resident is None
    report = residency.preview()
    assert report["memory_plan"] == "staged" and report["device_budget_bytes"] == 9 * LINEAR_BYTES
    assert report["units"]["transformer"] == {"bytes": 5 * LINEAR_BYTES, "blocks": 3, "resident_blocks": 3}
    assert report["warnings"] == [] and encoder_streamer.resident is None
    entered = []
    residency.observer = lambda unit: entered.append(unit and (unit.name, unit.resident))

    sample = torch.randn(2, WIDTH)
    assert torch.equal(encoder(sample), encoder_reference(sample))
    assert (encoder_streamer.resident, denoiser_streamer.resident) == (3, None)
    assert torch.equal(denoiser(sample), denoiser_reference(sample))
    # The denoiser claimed the device: the idle encoder gave up the one block that was in the way.
    assert (encoder_streamer.resident, denoiser_streamer.resident) == (2, 3)
    with residency.request():
        assert torch.equal(encoder(sample), encoder_reference(sample))
    # A single-pass unit streams through the leftover instead of evicting the denoiser.
    assert (encoder_streamer.resident, denoiser_streamer.resident) == (0, 3)
    # The observer hears of every activation twice: before anything moves, and once the unit is in place.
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
    # Trunk and two blocks in flight would fit, but the component does not declare the streamed plan.
    with pytest.raises(InvalidArgumentError, match="transformer runs under resident, staged") as raised:
        residency.preview()
    assert raised.value.reason == "memory_plan_unfit" and streamer.resident is None


def test_shared_gpu_memory_admits_a_unit_and_the_report_says_what_overflows(tmp_path: Path, monkeypatch) -> None:
    _reference, encoder, _streamer = _stack(tmp_path, "encoder")
    _reference, denoiser, _streamer = _stack(tmp_path, "denoiser")
    residency = _residency(monkeypatch, 6 * LINEAR_BYTES, shared=5 * LINEAR_BYTES)
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=LINEAR_BYTES, declaration=STACK)
    report = residency.preview()
    # Units that fit the device are placed as without it: the idle encoder still gives the denoiser its room.
    assert report["memory_plan"] == "staged" and report["shared_gpu_memory_bytes"] == 5 * LINEAR_BYTES
    assert report["units"]["transformer"]["resident_blocks"] == 3 and report["warnings"] == []
    # A unit the device cannot hold is admitted, and the report says what that costs.
    _reference, vae, _streamer = _stack(tmp_path, "vae")
    residency = _residency(monkeypatch, 4 * LINEAR_BYTES, shared=2 * LINEAR_BYTES)
    residency.add("vae", vae, demand="whole", activation_bytes=0, declaration=STACK)
    warnings = residency.preview()["warnings"]
    assert len(warnings) == 1 and warnings[0].startswith("vae keeps") and "shared GPU memory" in warnings[0]


def test_a_unit_is_entered_through_its_direct_children(tmp_path: Path, monkeypatch) -> None:
    reference, shell, streamer = _stack(tmp_path)
    residency = _residency(monkeypatch, 64 * LINEAR_BYTES)
    residency.add("vae", shell, demand="whole", activation_bytes=0, declaration=STACK)
    sample = torch.randn(2, WIDTH)
    # Pipelines call a VAE's encoder or a text encoder's inner model, never the unit's own forward.
    assert torch.equal(shell.embed(sample), reference.embed(sample))
    assert streamer.resident == 3


def test_a_named_plan_fails_before_anything_moves(tmp_path: Path, monkeypatch) -> None:
    _reference, encoder, encoder_streamer = _stack(tmp_path, "encoder")
    _reference, denoiser, _streamer = _stack(tmp_path, "denoiser")
    residency = _residency(monkeypatch, 6 * LINEAR_BYTES, plan="resident")
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    with pytest.raises(InvalidArgumentError, match="memory plan 'resident' cannot hold transformer"):
        residency.preview()
    encoder(torch.randn(1, WIDTH))
    with pytest.raises(InvalidArgumentError):
        denoiser(torch.randn(1, WIDTH))
    assert encoder_streamer.resident == 3


def test_a_request_the_device_cannot_hold_is_refused_before_anything_loads(tmp_path: Path, monkeypatch) -> None:
    _reference, denoiser, streamer = _stack(tmp_path)
    residency = _residency(monkeypatch, 8 * LINEAR_BYTES)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    # Trunk, two blocks in flight and these activations need 9 Linears of an 8-Linear budget.
    with pytest.raises(InvalidArgumentError, match="cannot hold transformer") as raised:
        with residency.request(lambda _environment: {"transformer": 5 * LINEAR_BYTES}):
            raise AssertionError("the request must not start")
    assert raised.value.reason == "memory_plan_unfit" and streamer.resident is None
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
    assert raised.value.reason == "out_of_memory" and "Tried to allocate" not in str(raised.value)
    # A store that reported the allocator's error as its own failure is still told apart.
    with pytest.raises(ProviderExecutionError, match="device memory ran out \\(device budget") as raised:
        with residency.request():
            try:
                raise torch.OutOfMemoryError("CUDA out of memory")
            except Exception as error:
                raise ProviderExecutionError("generation failed", reason="generation_failed") from error
    assert raised.value.reason == "out_of_memory"
    with pytest.raises(ProviderExecutionError) as raised:
        with residency.request():
            raise ProviderExecutionError("generation failed", reason="generation_failed")
    assert raised.value.reason == "generation_failed"


def _refused(size: str) -> ProviderExecutionError:
    """The allocator's error as a store reports it."""
    try:
        raise torch.OutOfMemoryError(f"CUDA out of memory. Tried to allocate {size}. GPU 0 has a total capacity")
    except torch.OutOfMemoryError as error:
        failure = ProviderExecutionError("generation failed", reason="generation_failed")
        failure.__cause__ = error
        return failure


def test_a_request_that_runs_out_is_run_again_with_the_unit_admitted_on_more(tmp_path: Path, monkeypatch, caplog) -> None:
    encoder_reference, encoder, encoder_streamer = _stack(tmp_path, "encoder")
    denoiser_reference, denoiser, denoiser_streamer = _stack(tmp_path, "denoiser")
    monkeypatch.setattr(phase_residency, "RETRY_MARGIN_BYTES", LINEAR_BYTES)
    # Both units fit whole while the denoiser's estimate is nothing.
    residency = _residency(monkeypatch, 10 * LINEAR_BYTES)
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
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
    # The retry admits the denoiser on the refused allocation and the margin: the idle encoder leaves the device.
    assert placements == [(3, 3), (None, 3)]
    messages = [record.getMessage() for record in caplog.records]
    assert messages[0].startswith("transformer ran out of device memory")
    assert messages[1:] == [
        "running the request again (retry 1 of 2)",
        "request completed on retry 1; later requests keep raised estimates: transformer +0 MiB",
    ]
    # Later requests keep the margin of it: the denoiser is admitted on one Linear more, the encoder gives a block.
    assert residency.shortfall("transformer") == LINEAR_BYTES and residency.shortfall("text_encoder") == 0
    residency.run(lambda _environment: {"transformer": 0}, attempt)
    assert placements[-1] == (2, 3) and residency.shortfall("transformer") == LINEAR_BYTES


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
    # Every retry raised the estimate by the margin; the failure takes all of it back.
    assert raised.value.reason == "out_of_memory" and attempts == [0, LINEAR_BYTES, 2 * LINEAR_BYTES]
    assert residency.shortfall("transformer") == 0

    def fail():
        attempts.append(None)
        raise ProviderExecutionError("generation failed", reason="generation_failed")

    # Only running out of device memory is worth another run.
    with pytest.raises(ProviderExecutionError) as raised:
        residency.run(lambda _environment: {"transformer": 0}, fail)
    assert raised.value.reason == "generation_failed" and attempts[3:] == [None]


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
    # The shortfall is more than the 8-Linear budget leaves beside the trunk and two blocks in flight: the retry
    # runs on all of that, every block streamed, and running out there ends the request.
    assert raised.value.reason == "out_of_memory" and attempts == [3, 0]
    assert residency.shortfall("transformer") == 0


def test_a_retry_the_plan_cannot_place_fails_as_out_of_memory(tmp_path: Path, monkeypatch) -> None:
    _reference, encoder, _streamer = _stack(tmp_path, "encoder")
    _reference, denoiser, _streamer = _stack(tmp_path, "denoiser")
    monkeypatch.setattr(phase_residency, "RETRY_MARGIN_BYTES", LINEAR_BYTES)
    residency = _residency(monkeypatch, 10 * LINEAR_BYTES, plan="resident")
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=0, declaration=STACK)
    attempts = []

    def attempt():
        attempts.append(None)
        denoiser(encoder(torch.randn(2, WIDTH)))
        raise _refused("1.00 KiB")

    # The raised estimate needs the encoder's room, which the named plan does not give.
    with pytest.raises(ProviderExecutionError, match="device memory ran out while transformer ran.*cannot hold transformer") as raised:
        residency.run(lambda _environment: {"transformer": 0}, attempt)
    assert raised.value.reason == "out_of_memory" and len(attempts) == 1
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
    # 64 - 2 trunk - adapter - 59 activation leaves room for the two blocks in flight only: the stack streams entirely.
    assert streamer.resident == 0
    assert residency.preview()["units"]["transformer"]["resident_blocks"] == 0


def test_streamed_blocks_of_an_iterating_unit_stay_in_host_memory_within_the_budget(tmp_path: Path, monkeypatch) -> None:
    reference, denoiser, streamer = _stack(tmp_path, "denoiser")
    _reference, encoder, encoder_streamer = _stack(tmp_path, "encoder")
    # Device: both trunks plus the denoiser's activations and blocks in flight; host: two of its three streamed blocks.
    residency = _residency(monkeypatch, 6 * LINEAR_BYTES, host=2 * LINEAR_BYTES)
    residency.add("text_encoder", encoder, demand="yield", activation_bytes=0, declaration=STACK)
    residency.add("transformer", denoiser, demand="claim", activation_bytes=2 * LINEAR_BYTES, declaration=STACK)
    # Host RAM short of the streamed blocks is reported, not refused.
    with residency.request():
        assert len(residency.warnings) == 1 and residency.warnings[0].startswith("transformer streams")
    sample = torch.randn(2, WIDTH)
    assert torch.equal(denoiser(sample), reference(sample))
    assert (streamer.resident, streamer.host_bytes) == (0, 2 * LINEAR_BYTES)
    kept = streamer.files.get_tensor("blocks.0.weight")
    assert streamer.files.get_tensor("blocks.0.weight") is kept and streamer.files.get_tensor("blocks.1.bias") is not None
    assert streamer.files.get_tensor("blocks.2.weight") is not streamer.files.get_tensor("blocks.2.weight")
    assert torch.equal(denoiser(sample), reference(sample))
    # A single-pass unit reads each block once: nothing of it is kept, and the denoiser keeps what it has.
    encoder(sample)
    assert (encoder_streamer.resident, encoder_streamer.host_bytes) == (0, 0)
    assert streamer.files.get_tensor("blocks.0.weight") is kept
    streamer.unload()
    assert streamer.host_bytes == 0 and streamer.files.get_tensor("blocks.0.weight") is not kept
