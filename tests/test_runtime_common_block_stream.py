"""Contract tests for ``BlockStreamer`` and ``stream_module`` (need torch and safetensors)."""

from __future__ import annotations

from pathlib import Path

import pytest

from modoforge_runtime_common.block_layout import block_layout
from modoforge_runtime_common.block_stream import BlockStreamer, same_names, stream_module
from modoforge_runtime_common.comfy_quant import PLACEHOLDER_FLAG, WeightFiles

pytest.importorskip("torch.nn")
torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

WIDTH = 8
LINEAR_BYTES = (WIDTH * WIDTH + WIDTH) * 4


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


def _stack(tmp_path: Path, name: str = "stack", seed: int = 0) -> tuple[Stack, Stack, BlockStreamer]:
    """Build a reference model and a meta shell backed by the reference's checkpoint."""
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


def test_nothing_is_read_until_load_and_stubs_report_device_and_dtype(tmp_path: Path) -> None:
    _reference, shell, streamer = _stack(tmp_path)
    assert shell.block_streamer is streamer
    assert streamer.resident is None
    assert all(_stubbed(parameter) for parameter in shell.parameters())
    weight = shell.embed.weight
    assert (weight.device.type, weight.dtype, tuple(weight.shape)) == ("cpu", torch.float32, (WIDTH, WIDTH))
    assert torch.isnan(weight).all()
    assert streamer.fixed_bytes == 2 * LINEAR_BYTES
    assert streamer.layout.block_bytes == (LINEAR_BYTES,) * 3
    assert streamer.memory() == {"trunk_mib": 1, "blocks": 3, "block_mib": 1, "stack_mib": 1}


def test_resident_blocks_stay_and_the_tail_streams_per_forward(tmp_path: Path) -> None:
    reference, shell, streamer = _stack(tmp_path)
    torch.manual_seed(1)
    sample = torch.randn(2, WIDTH)

    streamer.load(1)
    assert not _stubbed(shell.embed.weight)
    assert not _stubbed(shell.blocks[0].weight)
    assert _stubbed(shell.blocks[1].weight)
    assert _stubbed(shell.blocks[2].bias)
    assert torch.equal(shell(sample), reference(sample))
    assert _stubbed(shell.blocks[1].weight)
    assert _stubbed(shell.blocks[2].weight)

    streamer.load(3)
    assert not any(_stubbed(parameter) for parameter in shell.parameters())
    assert torch.equal(shell(sample), reference(sample))

    streamer.load(0)
    assert not _stubbed(shell.head.weight)
    assert all(_stubbed(block.weight) for block in shell.blocks)
    assert torch.equal(shell(sample), reference(sample))

    streamer.unload()
    assert streamer.resident is None
    assert all(_stubbed(parameter) for parameter in shell.parameters())


def test_a_streamed_block_gives_its_weights_back_when_its_forward_fails(tmp_path: Path, monkeypatch) -> None:
    _reference, shell, streamer = _stack(tmp_path)
    streamer.load(1)
    torch.manual_seed(2)

    def fail(_hidden):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(shell.blocks[2], "forward", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        shell(torch.randn(2, WIDTH))
    assert _stubbed(shell.blocks[1].weight)
    assert _stubbed(shell.blocks[2].weight)
    assert not _stubbed(shell.blocks[0].weight)


def test_adapters_count_as_fixed_bytes_and_follow_the_unit(tmp_path: Path) -> None:
    _reference, shell, streamer = _stack(tmp_path)
    shell.blocks[2].lora_up = torch.nn.Parameter(torch.zeros(4, WIDTH))
    assert streamer.fixed_bytes == 2 * LINEAR_BYTES + 4 * WIDTH * 4
    streamer.load(0)
    assert not _stubbed(shell.blocks[2].lora_up)
    assert _stubbed(shell.blocks[2].weight)
    streamer.unload()
    assert not _stubbed(shell.blocks[2].lora_up)


def test_tensors_cast_on_the_way_count_in_the_dtype_they_end_up_in(tmp_path: Path) -> None:
    torch.manual_seed(3)
    reference = Stack().eval()
    path = tmp_path / "float32.safetensors"
    safetensors_torch.save_file(reference.state_dict(), str(path))
    shell = Stack().to("meta").to(torch.bfloat16)
    files = WeightFiles([path])
    streamer = BlockStreamer(
        shell,
        list(shell.blocks),
        files,
        block_layout(files.header, _block_index),
        translate=same_names,
        compute_dtype=torch.bfloat16,
        device="cpu",
        cast_to_model_dtype=True,
    )
    assert streamer.resident is None
    assert streamer.fixed_bytes == LINEAR_BYTES
    streamer.load(0)
    assert shell.embed.weight.dtype == torch.bfloat16
    assert streamer.fixed_bytes == sum(int(parameter.nbytes) for parameter in (*shell.embed.parameters(), *shell.head.parameters()))


def test_tied_parameters_are_relinked_whenever_the_trunk_changes(tmp_path: Path) -> None:
    torch.manual_seed(4)
    reference = Stack().eval()
    path = tmp_path / "tied.safetensors"
    safetensors_torch.save_file(
        {key: value for key, value in reference.state_dict().items() if not key.startswith("head.")},
        str(path),
    )
    shell = Stack().to("meta").eval()

    def tie() -> None:
        shell.head.weight = shell.embed.weight
        shell.head.bias = shell.embed.bias

    files = WeightFiles([path])
    streamer = BlockStreamer(
        shell,
        list(shell.blocks),
        files,
        block_layout(files.header, _block_index),
        translate=same_names,
        compute_dtype=torch.float32,
        device="cpu",
        tie=tie,
    )
    assert shell.head.weight is shell.embed.weight
    assert _stubbed(shell.head.weight)
    streamer.load(3)
    assert shell.head.weight is shell.embed.weight
    assert torch.equal(shell.head.weight, reference.embed.weight)
    streamer.unload()
    assert shell.head.weight is shell.embed.weight
    assert _stubbed(shell.head.weight)


def test_a_checkpoint_that_leaves_parameters_unfilled_or_names_unknown_ones_is_refused(tmp_path: Path) -> None:
    torch.manual_seed(5)
    reference = Stack()
    path = tmp_path / "partial.safetensors"
    safetensors_torch.save_file(
        {key: value for key, value in reference.state_dict().items() if not key.startswith("head.")},
        str(path),
    )
    files = WeightFiles([path])
    layout = block_layout(files.header, _block_index)

    shell = Stack().to("meta")
    with pytest.raises(ValueError, match="leaves 2 parameters unfilled: head.bias, head.weight"):
        BlockStreamer(shell, list(shell.blocks), files, layout, translate=same_names, compute_dtype=torch.float32, device="cpu")

    shell = Stack().to("meta")
    with pytest.raises(KeyError, match="no parameter or buffer"):
        BlockStreamer(
            shell,
            list(shell.blocks),
            files,
            layout,
            compute_dtype=torch.float32,
            device="cpu",
            translate=lambda key: (key.replace("embed.weight", "embed.gain"),),
        )

    with pytest.raises(ValueError, match="holds 3 blocks, the model 2"):
        BlockStreamer(shell, list(shell.blocks)[:2], files, layout, translate=same_names, compute_dtype=torch.float32, device="cpu")


def test_stream_module_backs_a_model_as_one_piece(tmp_path: Path) -> None:
    torch.manual_seed(6)
    reference = Stack().eval()
    path = tmp_path / "whole.safetensors"
    safetensors_torch.save_file(reference.state_dict(), str(path))
    shell = stream_module(Stack().to("meta").train(), [path], compute_dtype=torch.float32, device="cpu")
    assert not shell.training
    assert shell.block_streamer.layout.blocks == 0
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

    torch.manual_seed(7)
    reference = Normalizer()
    reference.mean.fill_(3.0)
    path = tmp_path / "normalizer.safetensors"
    safetensors_torch.save_file(reference.state_dict(), str(path))
    shell = Normalizer()
    shell.proj.to("meta")
    stream_module(shell, [path], compute_dtype=torch.float32, device="cpu")
    assert shell.block_streamer.resident is None
    assert _stubbed(shell.proj.weight)
    assert torch.equal(shell.mean, reference.mean)
