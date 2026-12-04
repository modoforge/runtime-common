"""Contract tests for the shared checkpoint block layout (pure Python)."""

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

from modoforge_runtime_common import block_layout as bl  # noqa: E402


def _index(key: str) -> int | None:
    parts = key.split(".")
    return int(parts[1]) if parts[0] == "blocks" else None


def test_block_layout_groups_keys_and_sums_bytes() -> None:
    header = {
        "trunk.table": {"data_offsets": [0, 100]},
        "refiner.0.weight": {"data_offsets": [100, 150]},
        "blocks.0.attn.weight": {"data_offsets": [150, 450]},
        "blocks.0.attn.weight_scale": {"data_offsets": [450, 460]},
        "blocks.1.attn.weight": {"data_offsets": [460, 760]},
        "blocks.2.attn.weight": {"data_offsets": [760, 1060]},
    }
    layout = bl.block_layout(header, _index)
    assert layout.trunk_keys == ("trunk.table", "refiner.0.weight")
    assert layout.trunk_bytes == 150
    assert layout.block_bytes == (310, 300, 300)
    assert layout.block_keys[0] == ("blocks.0.attn.weight", "blocks.0.attn.weight_scale")
    assert layout.blocks == 3 and layout.total_bytes == 1060
    with pytest.raises(ValueError, match="contiguous"):
        bl.block_layout({"blocks.0.a": {"data_offsets": [0, 1]}, "blocks.2.a": {"data_offsets": [1, 2]}}, _index)


def test_layout_without_a_block_stack_is_all_trunk() -> None:
    layout = bl.block_layout({"encoder.weight": {"data_offsets": [0, 40]}, "decoder.weight": {"data_offsets": [40, 100]}}, lambda _key: None)
    assert (layout.blocks, layout.trunk_bytes, layout.block_bytes) == (0, 100, ())
    assert layout.trunk_keys == ("encoder.weight", "decoder.weight")
