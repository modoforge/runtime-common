"""Contract tests for the shared comfy-kitchen checkpoint reader and ``WeightFiles``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modoforge_runtime_common import comfy_quant


class _Handle:
    def __init__(self, tensors: dict, metadata: dict | None = None) -> None:
        self.tensors = tensors
        self._metadata = metadata or {}

    def keys(self) -> list[str]:
        return list(self.tensors)

    def get_tensor(self, key: str):
        return self.tensors[key]

    def metadata(self) -> dict:
        return self._metadata


@pytest.fixture
def torch_mod():
    pytest.importorskip("torch.nn")
    import torch

    return torch


@pytest.fixture
def comfy_kitchen_env(torch_mod):
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.tensor import QuantizedTensor

    int8 = torch_mod.tensor([[1, -2, 3, -4], [5, -6, 7, -8]], dtype=torch_mod.int8)
    scale = torch_mod.tensor([[0.5], [0.25]], dtype=torch_mod.float32)
    descriptor = torch_mod.frombuffer(bytearray(b'{"format": "int8_tensorwise"}'), dtype=torch_mod.uint8)
    return torch_mod, QuantizedTensor, int8, scale, descriptor


def test_group_entries_collects_quantized_roles_and_plain_keys() -> None:
    keys = [
        "blocks.0.attn.qkv_proj.weight", "blocks.0.attn.qkv_proj.weight_scale",
        "blocks.0.attn.qkv_proj.comfy_quant", "blocks.0.mlp.fc1.weight", "blocks.0.mlp.fc1.weight_s_rel",
        "blocks.0.mlp.fc1.weight_s_channel", "blocks.0.mlp.fc1.comfy_quant", "blocks.0.norm1.weight",
        "blocks.0.attn.comfy_attention.config",
    ]
    groups, plain = comfy_quant.group_entries(keys)
    assert set(groups) == {"blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1"}
    assert groups["blocks.0.attn.qkv_proj"] == {
        "weight": "blocks.0.attn.qkv_proj.weight",
        "weight_scale": "blocks.0.attn.qkv_proj.weight_scale",
        "comfy_quant": "blocks.0.attn.qkv_proj.comfy_quant",
    }
    assert set(groups["blocks.0.mlp.fc1"]) == {"weight", "weight_s_rel", "weight_s_channel", "comfy_quant"}
    assert plain == ("blocks.0.norm1.weight",)


def test_group_entries_rejects_descriptor_without_weight() -> None:
    with pytest.raises(ValueError, match="no weight"):
        comfy_quant.group_entries(["blocks.0.mlp.fc2.comfy_quant", "blocks.0.mlp.fc2.weight_scale"])


def test_parse_comfy_quant_and_side_tensor_roles() -> None:
    config = comfy_quant.parse_comfy_quant(b'{"format": "w6a8_int8", "group_size": 32, "convrot": true}')
    assert config["group_size"] == 32
    assert comfy_quant.side_tensor_roles(config) == ("weight_s_rel", "weight_s_channel")
    assert comfy_quant.side_tensor_roles({"format": "int8_tensorwise"}) == ("weight_scale",)
    assert comfy_quant.side_tensor_roles({"format": "float8_e4m3fn"}) == ("weight_scale",)
    assert comfy_quant.side_tensor_roles({"format": "mxfp8"}) == ("weight_scale",)
    assert comfy_quant.side_tensor_roles({"format": "nvfp4"}) == ("weight_scale", "weight_scale_2")
    with pytest.raises(ValueError, match="unsupported comfy_quant format"):
        comfy_quant.side_tensor_roles({"format": "svdquant_w4a4"})
    with pytest.raises(ValueError):
        comfy_quant.parse_comfy_quant(b"[1, 2]")


def test_group_entries_keeps_fp8_input_scale_and_nvfp4_tensor_scale() -> None:
    keys = [
        "blocks.0.attn.out_proj.weight", "blocks.0.attn.out_proj.weight_scale", "blocks.0.attn.out_proj.input_scale",
        "blocks.0.attn.out_proj.comfy_quant", "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight_scale", "model.layers.0.self_attn.q_proj.weight_scale_2",
        "model.layers.0.self_attn.q_proj.comfy_quant",
    ]
    groups, plain = comfy_quant.group_entries(keys)
    assert plain == ()
    assert set(groups["blocks.0.attn.out_proj"]) == {"weight", "weight_scale", "input_scale", "comfy_quant"}
    assert set(groups["model.layers.0.self_attn.q_proj"]) == {"weight", "weight_scale", "weight_scale_2", "comfy_quant"}
    assert "input_scale" in comfy_quant.OPTIONAL_ROLES
    assert set(comfy_quant.ACTIVATION_QUANT_FORMATS) == {"float8_e4m3fn", "mxfp8", "nvfp4"}
    assert comfy_quant.ROW_ALIGNMENT == {"nvfp4": 16, "mxfp8": 32}


def test_row_bounds_helpers() -> None:
    assert comfy_quant.even_bounds(21504, 3) == ((0, 7168), (7168, 14336), (14336, 21504))
    assert comfy_quant.swap_halves(28672) == ((14336, 28672), (0, 14336))
    with pytest.raises(ValueError):
        comfy_quant.even_bounds(10, 3)
    with pytest.raises(ValueError):
        comfy_quant.swap_halves(7)


def test_layout_table_covers_every_supported_format() -> None:
    assert set(comfy_quant.LAYOUT_FOR_FORMAT) == set(comfy_quant.SUPPORTED_FORMATS) == set(comfy_quant.SIDE_TENSORS)
    assert comfy_quant.LAYOUT_FOR_FORMAT["float8_e4m3fn"] == "TensorCoreFP8Layout"
    assert comfy_quant.LAYOUT_FOR_FORMAT["mxfp8"] == "TensorCoreMXFP8Layout"
    assert comfy_quant.LAYOUT_FOR_FORMAT["nvfp4"] == "TensorCoreNVFP4Layout"


def test_header_declared_quantization_groups_modules_without_comfy_quant_tensors() -> None:
    declared = comfy_quant.declared_quantization({
        "_quantization_metadata": json.dumps({"layers": {"single_blocks.0.q_proj": {"format": "nvfp4"}}}),
        "format": "pt",
    })
    assert declared == {"single_blocks.0.q_proj": {"format": "nvfp4"}}
    assert comfy_quant.declared_quantization(None) == {}
    assert comfy_quant.declared_quantization({"format": "pt"}) == {}

    keys = [
        "single_blocks.0.q_proj.weight", "single_blocks.0.q_proj.weight_scale", "single_blocks.0.q_proj.weight_scale_2",
        "single_blocks.0.q_proj.input_scale", "single_blocks.1.q_proj.weight", "txt_in.weight",
    ]
    groups, plain = comfy_quant.group_entries(keys, declared)
    assert set(groups) == {"single_blocks.0.q_proj"}
    assert set(groups["single_blocks.0.q_proj"]) == {"weight", "weight_scale", "weight_scale_2", "input_scale"}
    assert plain == ("single_blocks.1.q_proj.weight", "txt_in.weight")

    groups, plain = comfy_quant.group_entries(["txt_in.weight"], declared)
    assert groups == {}
    assert plain == ("txt_in.weight",)
    with pytest.raises(ValueError, match="lacks a string format"):
        comfy_quant.declared_quantization({"_quantization_metadata": json.dumps({"layers": {"x": {}}})})


def test_awq_input_scale_is_a_side_tensor_of_its_quantized_module() -> None:
    keys = [
        "model.layers.0.mlp.down_proj.weight", "model.layers.0.mlp.down_proj.weight_scale",
        "model.layers.0.mlp.down_proj.weight_scale_2", "model.layers.0.mlp.down_proj.pre_quant_scale",
        "model.layers.0.mlp.down_proj.comfy_quant", "model.layers.0.input_layernorm.weight",
    ]
    groups, plain = comfy_quant.group_entries(keys)
    assert plain == ("model.layers.0.input_layernorm.weight",)
    assert "pre_quant_scale" in groups["model.layers.0.mlp.down_proj"]
    assert "pre_quant_scale" in comfy_quant.OPTIONAL_ROLES
    assert "pre_quant_scale" not in comfy_quant.ROW_ROLES


def test_split_and_reorder_rows_share_tensor_wide_scales(torch_mod) -> None:
    torch = torch_mod
    weight = torch.arange(32, dtype=torch.int8).reshape(8, 4)
    per_row = torch.arange(8, dtype=torch.float32).reshape(8, 1)
    shared = torch.tensor(0.5)
    tensors = {"weight": weight, "weight_scale": per_row, "input_scale": shared}

    parts = comfy_quant.split_rows({"format": "int8_tensorwise"}, tensors, ((0, 4), (4, 8)))
    assert torch.equal(parts[1]["weight"], weight[4:])
    assert torch.equal(parts[1]["weight_scale"], per_row[4:])
    assert parts[0]["input_scale"] is shared
    assert parts[1]["input_scale"] is shared

    swapped = comfy_quant.reorder_rows({"format": "float8_e4m3fn"}, {"weight": weight, "weight_scale": shared}, ((4, 8), (0, 4)))
    assert torch.equal(swapped["weight"], torch.cat([weight[4:], weight[:4]]))
    assert swapped["weight_scale"] is shared
    with pytest.raises(ValueError, match="align to 16"):
        comfy_quant.split_rows({"format": "nvfp4"}, tensors, ((0, 4), (4, 8)))


def test_weight_files_read_every_dtype_across_shards(tmp_path: Path, torch_mod) -> None:
    torch = torch_mod
    safetensors_torch = pytest.importorskip("safetensors.torch")
    torch.manual_seed(0)

    first = {"a.weight": torch.randn(3, 5), "a.steps": torch.arange(7, dtype=torch.int64), "a.flag": torch.tensor(True)}
    second = {"b.weight": torch.randn(4, 2).to(torch.bfloat16), "b.codes": torch.arange(6, dtype=torch.int8).reshape(2, 3), "b.empty": torch.zeros(0)}
    safetensors_torch.save_file(first, str(tmp_path / "first.safetensors"), metadata={"format": "pt"})
    safetensors_torch.save_file(second, str(tmp_path / "second.safetensors"))

    files = comfy_quant.WeightFiles([tmp_path / "first.safetensors", tmp_path / "second.safetensors"])
    assert set(files.keys()) == set(first) | set(second)
    assert files.metadata() == {"format": "pt"}
    assert files.header["b.codes"]["shape"] == [2, 3]
    for key, expected in (first | second).items():
        actual = files.get_tensor(key)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="more than one weight file"):
        comfy_quant.WeightFiles([tmp_path / "first.safetensors", tmp_path / "first.safetensors"])


def test_quantized_linear_declared_fp32_is_dequantized_to_fp32(comfy_kitchen_env) -> None:
    torch, QuantizedTensor, int8, scale, descriptor = comfy_kitchen_env
    model = torch.nn.ModuleDict({"proj_out": torch.nn.Linear(4, 2), "head": torch.nn.Linear(4, 2)})
    model["proj_out"].to(torch.float32)
    model["head"].to(torch.bfloat16)
    handle = _Handle({
        f"{name}.{role}": tensor
        for name in ("proj_out", "head")
        for role, tensor in (("weight", int8), ("weight_scale", scale), ("comfy_quant", descriptor))
    })

    report = comfy_quant.load_tensors(
        model, handle, handle.keys(), translate=lambda key: (key,), compute_dtype=torch.bfloat16,
        cast_to_model_dtype=True,
    )
    assert (report.quantized, report.dequantized) == (1, 1)
    assert not isinstance(model["proj_out"].weight, QuantizedTensor)
    assert model["proj_out"].weight.dtype == torch.float32
    assert torch.equal(model["proj_out"].weight, int8.to(torch.float32) * scale)
    assert isinstance(model["head"].weight, QuantizedTensor)


def test_header_declared_descriptors_fill_every_module_of_a_key_batch(comfy_kitchen_env) -> None:
    torch, QuantizedTensor, int8, scale, _descriptor = comfy_kitchen_env
    model = torch.nn.ModuleDict({"first": torch.nn.Linear(4, 2), "second": torch.nn.Linear(4, 2)}).to(torch.bfloat16)
    layers = {name: {"format": "int8_tensorwise"} for name in ("first", "second")}
    handle = _Handle(
        {f"{name}.{role}": tensor for name in layers for role, tensor in (("weight", int8), ("weight_scale", scale))},
        {"_quantization_metadata": json.dumps({"layers": layers})},
    )

    report = comfy_quant.load_tensors(
        model, handle, handle.keys(), translate=lambda key: (key,), compute_dtype=torch.bfloat16,
        cast_to_model_dtype=True,
    )
    assert report.quantized == 2
    assert all(isinstance(model[name].weight, QuantizedTensor) for name in layers)


def test_awq_input_scale_multiplies_the_input_or_folds_into_a_dense_weight(comfy_kitchen_env) -> None:
    torch, QuantizedTensor, int8, scale, descriptor = comfy_kitchen_env
    model = torch.nn.ModuleDict({
        "kept": torch.nn.Linear(4, 2, bias=False),
        "dense": torch.nn.Linear(4, 2, bias=False),
        "table": torch.nn.Embedding(2, 4),
    })
    model["kept"].to(torch.bfloat16)
    model["table"].to(torch.bfloat16)
    channels = torch.tensor([2.0, 0.5, 4.0, 1.0], dtype=torch.bfloat16)
    tensors = {
        f"{name}.{role}": tensor
        for name in ("kept", "dense")
        for role, tensor in (
            ("weight", int8), ("weight_scale", scale), ("pre_quant_scale", channels), ("comfy_quant", descriptor),
        )
    }
    tensors |= {"table.weight": int8, "table.weight_scale": scale, "table.comfy_quant": descriptor}
    handle = _Handle(tensors)
    load = dict(translate=lambda key: (key,), compute_dtype=torch.bfloat16, cast_to_model_dtype=True)

    report = comfy_quant.load_tensors(model, handle, handle.keys(), **load)
    assert (report.quantized, report.dequantized) == (1, 2)
    plain = int8.to(torch.float32) * scale
    assert torch.equal(model["dense"].weight, plain * channels.float())
    assert "pre_quant_scale" not in dict(model["dense"].named_buffers())
    assert isinstance(model["kept"].weight, QuantizedTensor)
    assert torch.equal(model["kept"].pre_quant_scale, channels)
    assert torch.equal(model["table"].weight, plain.to(torch.bfloat16))

    sample = torch.tensor([[1.0, 2.0, -1.0, 0.5], [0.0, 1.0, 1.0, -2.0]])
    expected = model["dense"](sample)
    assert torch.allclose(model["kept"](sample.to(torch.bfloat16)).float(), expected, rtol=0.05, atol=0.05)

    # Reloading streamed weights must remain idempotent (must not multiply pre_quant_scale twice).
    comfy_quant.load_tensors(model, handle, [key for key in handle.keys() if key.startswith("kept.")], **load)
    assert torch.allclose(model["kept"](sample.to(torch.bfloat16)).float(), expected, rtol=0.05, atol=0.05)
