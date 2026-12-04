"""Block layout of a checkpoint: which keys form which repeated block, and what each costs.

Checkpoints hold one block stack (transformer blocks, decoder layers) next to a trunk
(embedders, output heads). The safetensors headers alone tell how many bytes each block
costs on the device (quantized bytes on disk equal bytes in memory), so residency is planned
before any tensor is read and ``BlockStreamer`` gets the per-block key groups. Pure Python;
``cast_parameters`` is the torch-touching helper every loader needs on a meta-initialised
model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BlockLayout:
    """A checkpoint split into trunk keys and per-block key groups, with on-disk bytes per block."""

    trunk_keys: tuple[str, ...]
    block_keys: tuple[tuple[str, ...], ...]
    block_bytes: tuple[int, ...]
    trunk_bytes: int

    @property
    def blocks(self) -> int:
        return len(self.block_keys)

    @property
    def total_bytes(self) -> int:
        return self.trunk_bytes + sum(self.block_bytes)


def block_layout(header: Mapping[str, Mapping[str, Any]], index_of: Callable[[str], int | None]) -> BlockLayout:
    """Group a checkpoint header (``WeightFiles.header``) by ``index_of``; keys it maps to ``None`` form the trunk."""
    groups: dict[int, list[str]] = {}
    sizes: dict[int, int] = {}
    trunk: list[str] = []
    trunk_bytes = 0
    for key, entry in header.items():
        start, end = entry["data_offsets"]
        index = index_of(key)
        if index is None:
            trunk.append(key)
            trunk_bytes += int(end) - int(start)
            continue
        groups.setdefault(index, []).append(key)
        sizes[index] = sizes.get(index, 0) + int(end) - int(start)
    if groups and set(groups) != set(range(len(groups))):
        raise ValueError("checkpoint does not hold a contiguous block stack")
    ordered = [tuple(groups[index]) for index in range(len(groups))]
    return BlockLayout(tuple(trunk), tuple(ordered), tuple(sizes[index] for index in range(len(groups))), trunk_bytes)


def cast_parameters(module: Any, dtype: Any, *, keep_fp32: Sequence[str] = ()) -> None:
    """Give meta parameters their compute dtype; names containing a ``keep_fp32`` part stay float32.

    Buffers (rotary tables) are untouched, matching how diffusers honours ``_keep_in_fp32_modules``.
    """
    import torch

    for name, parameter in module.named_parameters():
        if not parameter.is_floating_point():
            continue
        target = torch.float32 if any(part in keep_fp32 for part in name.split(".")) else dtype
        parameter.data = parameter.data.to(target)


__all__ = ["BlockLayout", "block_layout", "cast_parameters"]
