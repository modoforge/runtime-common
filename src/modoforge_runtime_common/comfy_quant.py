"""Load comfy-kitchen quantized safetensors into torch modules.

Comfy-Org publishes quantized checkpoints in ComfyUI's ``comfy_quant`` convention: next to a
module's ``weight`` sits a ``<module>.comfy_quant`` uint8 tensor holding a JSON description
(``{"format": ..., ...}``) plus format-specific side tensors (``weight_scale`` for INT8 and
FP8, ``weight_s_rel`` / ``weight_s_channel`` / ``weight_codebook`` for grouped W4A8 / W6A8,
E8M0 block scales for MXFP8, ``weight_scale`` block scales + ``weight_scale_2`` tensor scale
for NVFP4). Newer files (BFL's FLUX 3 Comfy release) declare the same descriptors once in the
safetensors header instead: ``__metadata__["_quantization_metadata"]`` holds
``{"layers": {module_prefix: {"format": ...}}}`` and no ``comfy_quant`` tensors exist.
comfy-kitchen supplies the ``QuantizedTensor`` subclass and kernels but no file loader, so
this module rebuilds the tensors and installs them as ``nn.Linear`` weights; quantized
embeddings are dequantized because they are gathered, not multiplied.

INT8 and W4A8/W6A8 kernels quantize the activation themselves. FP8, MXFP8 and NVFP4 tensor-core
kernels multiply two quantized operands, so for those formats the loader installs an
``ActivationQuantizer`` hook on the Linear that quantizes the input per call (FP8 with the
checkpoint's static ``input_scale``, NVFP4 dynamically). A descriptor flagged
``full_precision_matrix_mult`` asks for weight-only compression: no hook, comfy-kitchen
dequantizes the weight inside the matmul. On GPUs below a layout's ``MIN_SM_VERSION`` the
hook is skipped as well, since comfy-kitchen would only dequantize both operands again.

AWQ-calibrated files scale input channels before quantizing: most scales are folded into the
norm in front of a projection, the rest ship as ``<module>.pre_quant_scale`` and the stored
weight expects its input multiplied by that vector. The loader keeps it as a buffer of the
Linear and applies it per call; a weight that is dequantized takes the scale itself.

Checkpoints in ComfyUI's own module layout are mapped onto diffusers/transformers modules
through two callbacks: ``translate`` names the model targets of a file key (several targets
split a fused projection evenly along dim 0), ``reorder`` permutes row blocks first (for
example SwiGLU halves stored in the opposite order). Per-row scales make both exact.

The header-level helpers (``group_entries``, ``parse_comfy_quant``) are pure Python so the
runtime CLI and tests work without torch; everything that touches tensors imports torch
and comfy-kitchen inside the function.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from modoforge_runtime_common.lora import read_safetensors_header

COMFY_QUANT_SUFFIX = ".comfy_quant"
# safetensors ``__metadata__`` key carrying file-level descriptors (``{"layers": {prefix: config}}``).
QUANT_METADATA_KEY = "_quantization_metadata"
FORMAT_INT8 = "int8_tensorwise"
FORMAT_W4A8 = "asym_w4a8_int8"
FORMAT_W6A8 = "w6a8_int8"
FORMAT_FP8 = "float8_e4m3fn"
FORMAT_MXFP8 = "mxfp8"
FORMAT_NVFP4 = "nvfp4"
GROUPED_FORMATS = (FORMAT_W4A8, FORMAT_W6A8)
# Formats whose tensor-core kernel multiplies two quantized operands (activation quantized per call).
ACTIVATION_QUANT_FORMATS = (FORMAT_FP8, FORMAT_MXFP8, FORMAT_NVFP4)
SUPPORTED_FORMATS = (FORMAT_INT8, *GROUPED_FORMATS, *ACTIVATION_QUANT_FORMATS)
SIDE_TENSORS = {
    FORMAT_INT8: ("weight_scale",),
    FORMAT_W4A8: ("weight_s_rel", "weight_s_channel", "weight_codebook"),
    FORMAT_W6A8: ("weight_s_rel", "weight_s_channel"),
    FORMAT_FP8: ("weight_scale",),
    FORMAT_MXFP8: ("weight_scale",),
    FORMAT_NVFP4: ("weight_scale", "weight_scale_2"),
}
LAYOUT_FOR_FORMAT = {
    FORMAT_INT8: "TensorWiseINT8Layout",
    FORMAT_W4A8: "AsymW4A8Int8Layout",
    FORMAT_W6A8: "AsymW4A8Int8Layout",
    FORMAT_FP8: "TensorCoreFP8Layout",
    FORMAT_MXFP8: "TensorCoreMXFP8Layout",
    FORMAT_NVFP4: "TensorCoreNVFP4Layout",
}
# Side tensors a checkpoint may omit: W4A8 codebook/correction, FP8 static activation scale, AWQ input scale.
OPTIONAL_ROLES = ("weight_codebook", "weight_correction", "input_scale", "pre_quant_scale")
QUANT_ROLES = (
    "comfy_quant", "weight", "weight_scale", "weight_scale_2", "weight_s_rel", "weight_s_channel",
    "weight_codebook", "weight_correction", "input_scale", "pre_quant_scale",
)
# Side tensors that may be indexed by output row (sliced with the weight); tensor-wide scalars stay shared.
ROW_ROLES = ("weight", "weight_scale", "weight_s_rel", "weight_s_channel")
# ComfyUI attention bookkeeping stored beside the weights; not model state.
IGNORED_KEY_SUFFIXES = (".comfy_attention.config",)
# Attribute marking the stub a ``BlockStreamer`` leaves in place of an unloaded parameter.
PLACEHOLDER_FLAG = "_modoforge_streamed_placeholder"
DEFAULT_CONVROT_GROUPSIZE = 256
DEFAULT_W4A8_GROUP_SIZE = 16
# Block-scaled formats pack scales per this many rows; fused projections split on these boundaries.
ROW_ALIGNMENT = {FORMAT_NVFP4: 16, FORMAT_MXFP8: 32}
# safetensors dtype names -> torch dtype names.
SAFETENSORS_DTYPES = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
    "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8",
    "U64": "uint64", "U32": "uint32", "U16": "uint16", "U8": "uint8", "BOOL": "bool",
}

# Maps one file key (or quantized module prefix) to the model names it fills; ``()`` drops it.
Translate = Callable[[str], tuple[str, ...]]
# Row blocks ``(start, end)`` of a file tensor in the order the model wants them; ``None`` keeps it.
Reorder = Callable[[str], Sequence[tuple[int, int]] | None]


def parse_comfy_quant(raw: bytes) -> dict[str, Any]:
    payload = json.loads(bytes(raw).decode("utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("format"), str):
        raise ValueError("comfy_quant must be a JSON object with a string format")
    return payload


def declared_quantization(metadata: Mapping[str, str] | None) -> dict[str, dict[str, Any]]:
    """Module prefix -> descriptor from a safetensors header's ``_quantization_metadata`` (empty when absent)."""
    raw = (metadata or {}).get(QUANT_METADATA_KEY)
    if not raw:
        return {}
    payload = json.loads(raw)
    layers = payload.get("layers") if isinstance(payload, dict) else None
    if not isinstance(layers, dict):
        raise ValueError(f"{QUANT_METADATA_KEY} must hold a 'layers' object")
    declared = {}
    for prefix, config in layers.items():
        if not isinstance(config, dict) or not isinstance(config.get("format"), str):
            raise ValueError(f"{QUANT_METADATA_KEY} entry {prefix!r} lacks a string format")
        declared[str(prefix)] = dict(config)
    return declared


def group_entries(
    keys: Iterable[str], declared: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, str]], tuple[str, ...]]:
    """Split file keys into quantized module groups and plain tensor keys.

    Returns ``({module_prefix: {role: key}}, plain_keys)`` where roles are ``comfy_quant``,
    ``weight`` and the format's side tensors. A module is quantized when it has a
    ``comfy_quant`` tensor or a ``declared`` header descriptor. ComfyUI bookkeeping keys are
    dropped.
    """
    ordered = [key for key in keys if not key.endswith(IGNORED_KEY_SUFFIXES)]
    prefixes = {key[: -len(COMFY_QUANT_SUFFIX)] for key in ordered if key.endswith(COMFY_QUANT_SUFFIX)}
    present = {key.rpartition(".")[0] for key in ordered}
    prefixes.update(prefix for prefix in (declared or {}) if prefix in present)
    groups: dict[str, dict[str, str]] = {prefix: {} for prefix in sorted(prefixes)}
    plain: list[str] = []
    for key in ordered:
        prefix, _, role = key.rpartition(".")
        if prefix in groups and role in QUANT_ROLES:
            groups[prefix][role] = key
        else:
            plain.append(key)
    for prefix, members in groups.items():
        if "weight" not in members:
            raise ValueError(f"quantized module {prefix!r} has a descriptor but no weight")
    return groups, tuple(plain)


def side_tensor_roles(config: Mapping[str, Any]) -> tuple[str, ...]:
    fmt = str(config["format"])
    if fmt not in SIDE_TENSORS:
        raise ValueError(f"unsupported comfy_quant format {fmt!r}; supported: {list(SUPPORTED_FORMATS)}")
    return SIDE_TENSORS[fmt]


def even_bounds(total: int, parts: int) -> tuple[tuple[int, int], ...]:
    if parts <= 0 or total % parts:
        raise ValueError(f"cannot split {total} rows into {parts} equal parts")
    step = total // parts
    return tuple((index * step, (index + 1) * step) for index in range(parts))


def swap_halves(total: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Row order that exchanges the two halves of a fused projection (SwiGLU gate/value)."""
    if total % 2:
        raise ValueError(f"cannot swap halves of {total} rows")
    half = total // 2
    return ((half, total), (0, half))


@dataclass
class LoadReport:
    """What a weight load touched."""

    assigned: int = 0
    quantized: int = 0
    dequantized: int = 0
    dropped: list[str] = field(default_factory=list)


def kernel_report() -> dict[str, Any]:
    """Backends comfy-kitchen registered and which quantization formats have native kernels here.

    ``native`` formats run their tensor-core kernel on this GPU; ``fallback`` formats still load
    but comfy-kitchen dequantizes inside every matmul (memory savings only).
    """
    import comfy_kitchen as ck
    from comfy_kitchen.tensor import get_cuda_capability, get_layout_class

    try:
        version: str | None = importlib.metadata.version("comfy-kitchen")
    except importlib.metadata.PackageNotFoundError:
        version = None
    backends = ck.list_backends()
    fast = {fmt: bool(get_layout_class(name).supports_fast_matmul()) for fmt, name in LAYOUT_FOR_FORMAT.items()}
    minimum = {fmt: get_layout_class(name).MIN_SM_VERSION for fmt, name in LAYOUT_FOR_FORMAT.items()}
    return {
        "version": version,
        "backends": {str(name): _backend_available(state) for name, state in dict(backends).items()},
        "cuda_capability": get_cuda_capability(),
        "min_sm_version": {fmt: None if sm is None else list(sm) for fmt, sm in minimum.items()},
        "native": [fmt for fmt, ok in fast.items() if ok],
        "fallback": [fmt for fmt, ok in fast.items() if not ok],
    }


def _backend_available(state: Any) -> bool:
    # list_backends() reports {"available": bool, "disabled": bool, ...} per backend.
    if isinstance(state, Mapping):
        return bool(state.get("available")) and not state.get("disabled")
    return bool(state)


def build_quantized_tensor(
    config: Mapping[str, Any],
    tensors: Mapping[str, Any],
    *,
    orig_dtype: Any,
    orig_shape: tuple[int, int],
) -> Any:
    """Wrap raw ``weight`` + side tensors of one Linear as a comfy-kitchen ``QuantizedTensor``."""
    import torch
    from comfy_kitchen.tensor import QuantizedTensor, get_layout_class

    fmt = str(config["format"])
    layout_name = LAYOUT_FOR_FORMAT[fmt]
    layout = get_layout_class(layout_name)
    weight = tensors["weight"]
    if fmt == FORMAT_FP8:
        if weight.dtype == torch.uint8:
            weight = weight.view(torch.float8_e4m3fn)
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{fmt} weights must be float8_e4m3fn, got {weight.dtype}")
        if tuple(weight.shape) != tuple(orig_shape):
            raise ValueError(f"fp8 weight shape {tuple(weight.shape)} != module shape {orig_shape}")
        params = layout.Params(
            scale=tensors["weight_scale"].to(torch.float32).reshape(()),
            orig_dtype=orig_dtype,
            orig_shape=tuple(orig_shape),
        )
        return QuantizedTensor(weight.contiguous(), layout_name, params)
    if fmt == FORMAT_MXFP8:
        if weight.dtype == torch.uint8:
            weight = weight.view(torch.float8_e4m3fn)
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{fmt} weights must be float8_e4m3fn, got {weight.dtype}")
        if tuple(weight.shape) != tuple(layout.get_storage_shape(tuple(orig_shape))):
            raise ValueError(f"mxfp8 weight {tuple(weight.shape)} does not match module shape {orig_shape}")
        block_scale = tensors["weight_scale"]
        if block_scale.dtype == torch.uint8:
            block_scale = block_scale.view(torch.float8_e8m0fnu)
        params = layout.Params(scale=block_scale.contiguous(), orig_dtype=orig_dtype, orig_shape=tuple(orig_shape))
        return QuantizedTensor(weight.contiguous(), layout_name, params)
    if fmt == FORMAT_NVFP4:
        if weight.dtype != torch.uint8:
            raise ValueError(f"{fmt} weights must be uint8 (packed E2M1 pairs), got {weight.dtype}")
        if tuple(weight.shape) != tuple(layout.get_storage_shape(tuple(orig_shape))):
            raise ValueError(f"nvfp4 packed weight {tuple(weight.shape)} does not match module shape {orig_shape}")
        block_scale = tensors["weight_scale"]
        if block_scale.dtype == torch.uint8:
            block_scale = block_scale.view(torch.float8_e4m3fn)
        params = layout.Params(
            scale=tensors["weight_scale_2"].to(torch.float32).reshape(()),
            orig_dtype=orig_dtype,
            orig_shape=tuple(orig_shape),
            block_scale=block_scale.contiguous(),
        )
        return QuantizedTensor(weight.contiguous(), layout_name, params)
    if weight.dtype != torch.int8:
        raise ValueError(f"{fmt} weights must be int8, got {weight.dtype}")
    if fmt == FORMAT_INT8:
        if tuple(weight.shape) != tuple(orig_shape):
            raise ValueError(f"int8 weight shape {tuple(weight.shape)} != module shape {orig_shape}")
        params = layout.Params(
            scale=tensors["weight_scale"].to(torch.float32),
            orig_dtype=orig_dtype,
            orig_shape=tuple(orig_shape),
            convrot=bool(config.get("convrot", False)),
            convrot_groupsize=int(config.get("convrot_groupsize", DEFAULT_CONVROT_GROUPSIZE)),
        )
        return QuantizedTensor(weight.contiguous(), layout_name, params)
    bits = 4 if fmt == FORMAT_W4A8 else 6
    if weight.shape[0] != orig_shape[0] or weight.shape[1] * 8 != orig_shape[1] * bits:
        raise ValueError(
            f"{fmt} packed weight {tuple(weight.shape)} does not match module shape {orig_shape} at {bits} bits"
        )
    s_rel = tensors["weight_s_rel"]
    if s_rel.dtype == torch.uint8:
        s_rel = s_rel.view(torch.float8_e4m3fn)
    codebook = tensors.get("weight_codebook")
    params = layout.Params(
        scale=s_rel.contiguous(),
        s_channel=tensors["weight_s_channel"].to(torch.float32).contiguous(),
        codebook=None if codebook is None else codebook.to(torch.float32).contiguous(),
        correction=tensors.get("weight_correction"),
        orig_dtype=orig_dtype,
        orig_shape=tuple(orig_shape),
        group_size=int(config.get("group_size", DEFAULT_W4A8_GROUP_SIZE)),
        convrot_groupsize=int(config.get("convrot_groupsize", DEFAULT_CONVROT_GROUPSIZE)),
    )
    return QuantizedTensor(weight.contiguous(), layout_name, params)


def _row_indexed(role: str, tensor: Any, rows: int) -> bool:
    """Whether a side tensor carries one entry per output row (tensor-wide scalars are shared)."""
    return role in ROW_ROLES and tensor.dim() >= 1 and int(tensor.shape[0]) == rows


def _check_row_blocks(config: Mapping[str, Any], blocks: Sequence[tuple[int, int]]) -> None:
    alignment = ROW_ALIGNMENT.get(str(config["format"]))
    if alignment and any(start % alignment or end % alignment for start, end in blocks):
        raise ValueError(f"{config['format']} row blocks must align to {alignment} rows (block scales are packed per row group)")


def split_rows(config: Mapping[str, Any], tensors: Mapping[str, Any], bounds: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
    """Slice a fused quantized projection into per-target row blocks.

    Per-row scales travel with their rows and tensor-wide scales apply to every block, so the
    split is exact for every supported format.
    """
    _check_row_blocks(config, bounds)
    rows = int(tensors["weight"].shape[0])
    parts: list[dict[str, Any]] = []
    for start, end in bounds:
        part = {role: tensor[start:end] for role, tensor in tensors.items() if _row_indexed(role, tensor, rows)}
        part.update({role: tensor for role, tensor in tensors.items() if not _row_indexed(role, tensor, rows)})
        parts.append(part)
    return parts


def reorder_rows(config: Mapping[str, Any] | None, tensors: Mapping[str, Any], order: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Concatenate row blocks of every row-indexed tensor in ``order``."""
    import torch

    if config is not None:
        _check_row_blocks(config, order)
    rows = int(tensors["weight"].shape[0])
    out: dict[str, Any] = {}
    for role, tensor in tensors.items():
        out[role] = torch.cat([tensor[start:end] for start, end in order], dim=0) if _row_indexed(role, tensor, rows) else tensor
    return out


def dequantize_weight(config: Mapping[str, Any], tensors: Mapping[str, Any], *, orig_dtype: Any, orig_shape: tuple[int, int], device: Any) -> Any:
    """The dense weight of a quantized module, dequantized on ``device`` (rotations over an embedding table are slow on the host)."""
    import torch

    moved = {role: tensor.to(device) for role, tensor in tensors.items()}
    quantized = build_quantized_tensor(config, moved, orig_dtype=orig_dtype, orig_shape=orig_shape)
    with torch.no_grad():
        dense = quantized.dequantize()
        # AWQ: the stored weight expects scaled input channels; a dense weight takes the scale itself.
        scale = moved.get("pre_quant_scale")
        return (dense if scale is None else dense * scale.to(dense.dtype)).to(orig_dtype)


def keeps_quantized(module: Any, target_dtype: Any, compute_dtype: Any) -> bool:
    """Whether a quantized weight stays a ``QuantizedTensor``: only on a Linear that runs in the compute dtype.

    Embeddings are gathered, not multiplied, and Linears the model keeps in another dtype
    (``_keep_in_fp32_modules`` heads whose sibling heads the file left in float32) take the dense weight.
    """
    import torch

    return isinstance(module, torch.nn.Linear) and target_dtype == compute_dtype


class WeightFiles:
    """The tensors of one checkpoint, read from one or several safetensors files (shards).

    ``header`` maps every tensor to its safetensors entry (dtype, shape, ``data_offsets``
    relative to its own file) and costs no tensor read. ``get_tensor`` reads into fresh host
    memory with plain file reads rather than through a memory mapping: faulting a mapping in
    page by page is an order of magnitude slower on network and paravirtual filesystems (9p
    under WSL2: 30 MB/s against 320 MB/s for reads) and no faster anywhere else. Those
    filesystems do not cache reads either, so tensors that are read again and again are kept
    explicitly: ``retain`` names the keys whose tensors stay in host memory once read.
    """

    def __init__(self, paths: Sequence[Path]) -> None:
        self.header: dict[str, dict[str, Any]] = {}
        self._sources: dict[str, tuple[Any, int]] = {}
        self._metadata: dict[str, str] = {}
        self._retain: frozenset[str] = frozenset()
        self._retained: dict[str, Any] = {}
        layers: dict[str, Any] = {}
        for path in paths:
            entries, metadata = read_safetensors_header(Path(path))
            file = Path(path).open("rb", buffering=0)
            # Tensor data follows the 8-byte length prefix and the JSON header.
            data_start = 8 + struct.unpack("<Q", file.read(8))[0]
            for key, entry in entries.items():
                if key in self.header:
                    raise ValueError(f"tensor {key!r} appears in more than one weight file")
                self.header[key] = entry
                self._sources[key] = (file, data_start)
            for key, value in metadata.items():
                if key == QUANT_METADATA_KEY:
                    layers.update(declared_quantization({key: value}))
                else:
                    self._metadata.setdefault(key, value)
        if layers:
            self._metadata[QUANT_METADATA_KEY] = json.dumps({"layers": layers})

    def keys(self) -> list[str]:
        return list(self.header)

    def metadata(self) -> dict[str, str]:
        """Header metadata of all files; ``_quantization_metadata`` layer tables are merged."""
        return self._metadata

    def retain(self, keys: Iterable[str]) -> None:
        """Keep the tensors behind ``keys`` in host memory from their next read on; every other one is forgotten."""
        self._retain = frozenset(keys)
        self._retained = {key: tensor for key, tensor in self._retained.items() if key in self._retain}

    def get_tensor(self, key: str) -> Any:
        import torch

        if key in self._retained:
            return self._retained[key]
        entry = self.header[key]
        file, data_start = self._sources[key]
        start, end = entry["data_offsets"]
        raw = torch.empty(end - start, dtype=torch.uint8)
        if end > start:
            buffer = memoryview((ctypes.c_ubyte * (end - start)).from_address(raw.data_ptr())).cast("B")
            file.seek(data_start + start)
            filled = 0
            while filled < len(buffer):
                count = file.readinto(buffer[filled:])
                if not count:
                    raise EOFError(f"weight file ends inside tensor {key!r}")
                filled += count
        tensor = raw.view(getattr(torch, SAFETENSORS_DTYPES[entry["dtype"]])).reshape(entry["shape"])
        if key in self._retain:
            self._retained[key] = tensor
        return tensor


def load_tensors(
    model: Any,
    handle: Any,
    keys: Sequence[str],
    *,
    translate: Translate,
    compute_dtype: Any,
    reorder: Reorder | None = None,
    device: Any = "cpu",
    cast_to_model_dtype: bool = False,
) -> LoadReport:
    """Fill part of a module tree from the tensors behind ``keys`` of one open safetensors ``handle``.

    ``translate`` maps a file key (plain tensors) or a quantized module prefix to the model
    names it fills; ``reorder`` may permute row blocks first. Tensors land on ``device`` one
    at a time, so host memory never holds more than one. Quantized Linear weights become
    ``QuantizedTensor`` parameters; quantized embeddings, and Linears that ``cast_to_model_dtype``
    finds declared in a dtype other than ``compute_dtype``, take the dequantized weight. Plain
    tensors keep the dtype stored in the file unless ``cast_to_model_dtype`` adopts the dtype the
    model declared for that parameter (how diffusers honours ``_keep_in_fp32_modules``).
    """
    import torch

    report = LoadReport()
    report.dropped.extend(key for key in keys if key.endswith(IGNORED_KEY_SUFFIXES))
    declared = declared_quantization(handle.metadata())
    groups, plain = group_entries(keys, declared)
    for key in plain:
        targets = translate(key)
        if not targets:
            report.dropped.append(key)
            continue
        tensor = handle.get_tensor(key)
        order = reorder(key) if reorder is not None else None
        if order is not None:
            tensor = reorder_rows(None, {"weight": tensor}, order)["weight"]
        blocks = [tensor] if len(targets) == 1 else list(tensor.chunk(len(targets), dim=0))
        for target, block in zip(targets, blocks):
            _assign(model, target, block.to(device), cast=cast_to_model_dtype)
            report.assigned += 1
    for prefix, members in groups.items():
        targets = translate(prefix)
        if not targets:
            report.dropped.extend(members.values())
            continue
        if "comfy_quant" in members:
            config = parse_comfy_quant(handle.get_tensor(members["comfy_quant"]).numpy().tobytes())
        else:
            config = declared[prefix]
        roles = ("weight", *side_tensor_roles(config))
        missing_roles = [role for role in roles if role not in members and role not in OPTIONAL_ROLES]
        if missing_roles:
            raise ValueError(f"quantized module {prefix!r} lacks {missing_roles}")
        tensors = {role: handle.get_tensor(members[role]) for role in members if role != "comfy_quant"}
        order = reorder(prefix) if reorder is not None else None
        if order is not None:
            tensors = reorder_rows(config, tensors, order)
        if len(targets) == 1:
            parts = [tensors]
        else:
            parts = split_rows(config, tensors, even_bounds(int(tensors["weight"].shape[0]), len(targets)))
        for target, part in zip(targets, parts):
            module, _attribute = parameter_owner(model, f"{target}.weight")
            shape = _declared_shape(module, target)
            target_dtype = module._parameters["weight"].dtype if cast_to_model_dtype else compute_dtype
            if keeps_quantized(module, target_dtype, compute_dtype):
                placed = {role: tensor.to(device) for role, tensor in part.items()}
                value = build_quantized_tensor(config, placed, orig_dtype=compute_dtype, orig_shape=shape)
                report.quantized += 1
                # The kernel emits ``compute_dtype``; a bias the model declared in another dtype must follow.
                bias = module._parameters.get("bias")
                if bias is not None and not _unfilled(bias) and bias.dtype != compute_dtype:
                    module._parameters["bias"] = torch.nn.Parameter(bias.to(compute_dtype), requires_grad=False)
                install_input_scale(module, placed.get("pre_quant_scale"))
                install_activation_quantizer(module, config, placed.get("input_scale"))
            else:
                value = dequantize_weight(config, part, orig_dtype=target_dtype, orig_shape=shape, device=device)
                report.dequantized += 1
            _set_parameter(module, "weight", value, cast=False, name=f"{target}.weight")
            report.assigned += 1
    return report


def move_module(module: Any, device: Any) -> None:
    """Move a module whose Linear weights may be ``QuantizedTensor`` parameters.

    Unfilled parameters (meta tensors, or the stubs of weights a ``BlockStreamer`` has not
    loaded) stay put.
    """
    import torch

    for child in module.modules():
        for name, parameter in list(child._parameters.items()):
            if parameter is None or _unfilled(parameter):
                continue
            moved = parameter.to(device)
            if moved is not parameter:
                child._parameters[name] = torch.nn.Parameter(moved, requires_grad=False)
        for name, buffer in list(child._buffers.items()):
            if buffer is not None and buffer.device.type != "meta":
                child._buffers[name] = buffer.to(device)


def _unfilled(parameter: Any) -> bool:
    return parameter.device.type == "meta" or getattr(parameter, PLACEHOLDER_FLAG, False)


class ActivationQuantizer:
    """Forward hooks that hand a Linear's FP8/NVFP4 tensor-core kernel a quantized 2-D activation.

    The pre-hook flattens the input to ``(tokens, in_features)`` and quantizes it with the
    checkpoint's static ``scale`` (FP8 ``input_scale``) or dynamically when ``scale`` is
    ``None`` (NVFP4); the forward hook restores the leading dimensions of the output.
    """

    def __init__(self, layout_name: str, scale: Any) -> None:
        self.layout_name = layout_name
        self.scale = scale
        self._lead: tuple[int, ...] = ()

    def before(self, _module: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
        from comfy_kitchen.tensor import QuantizedTensor

        hidden = args[0]
        self._lead = tuple(hidden.shape[:-1])
        flat = hidden.reshape(-1, hidden.shape[-1])
        scale = None if self.scale is None else self.scale.to(flat.device)
        return (QuantizedTensor.from_float(flat, self.layout_name, scale=scale), *args[1:])

    def after(self, _module: Any, _args: Any, output: Any) -> Any:
        return output.reshape(*self._lead, output.shape[-1])


def install_activation_quantizer(module: Any, config: Mapping[str, Any], input_scale: Any) -> ActivationQuantizer | None:
    """Attach ``ActivationQuantizer`` hooks to a Linear when its format's fast kernel needs them.

    Skipped for formats whose kernel quantizes activations itself, for descriptors flagged
    ``full_precision_matrix_mult`` (weight-only compression) and on GPUs without the layout's
    native kernel. Idempotent: streamed weights are loaded again and again.
    """
    from comfy_kitchen.tensor import get_layout_class

    fmt = str(config["format"])
    existing = getattr(module, "activation_quantizer", None)
    if existing is not None:
        return existing
    if fmt not in ACTIVATION_QUANT_FORMATS or config.get("full_precision_matrix_mult"):
        return None
    layout_name = LAYOUT_FOR_FORMAT[fmt]
    if not get_layout_class(layout_name).supports_fast_matmul():
        return None
    quantizer = ActivationQuantizer(layout_name, None if input_scale is None else input_scale.reshape(()))
    module.register_forward_pre_hook(quantizer.before)
    module.register_forward_hook(quantizer.after)
    module.activation_quantizer = quantizer
    return quantizer


def install_input_scale(module: Any, scale: Any) -> None:
    """Multiply a Linear's input by AWQ's per-channel ``pre_quant_scale`` on every call.

    The scale is a buffer, so it follows the module between devices. Idempotent: streamed
    weights are loaded again and again.
    """
    if scale is None:
        return
    installed = "pre_quant_scale" in module._buffers
    module.register_buffer("pre_quant_scale", scale, persistent=False)
    if not installed:
        # Ahead of an activation quantizer: the kernel must see the scaled input.
        module.register_forward_pre_hook(_scale_input, prepend=True)


def _scale_input(module: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
    return (args[0] * module.pre_quant_scale.to(args[0].dtype), *args[1:])


def parameter_owner(model: Any, name: str) -> tuple[Any, str]:
    """The module holding parameter or buffer ``name`` and its attribute there.

    Adapter wrappers are unwrapped: PEFT ``lora.Linear`` keeps the original Linear as ``base_layer``.
    """
    import torch

    module_name, _, attribute = name.rpartition(".")
    try:
        module = model.get_submodule(module_name)
    except AttributeError as exc:
        raise KeyError(f"model has no module {module_name!r}") from exc
    while isinstance(getattr(module, "base_layer", None), torch.nn.Module):
        module = module.base_layer
    return module, attribute


def _declared_shape(module: Any, name: str) -> tuple[int, int]:
    import torch

    if isinstance(module, torch.nn.Linear):
        return int(module.out_features), int(module.in_features)
    if isinstance(module, torch.nn.Embedding):
        return int(module.num_embeddings), int(module.embedding_dim)
    raise TypeError(f"quantized weights can only fill Linear or Embedding modules; {name!r} is {type(module).__name__}")


def _assign(model: Any, name: str, value: Any, *, cast: bool) -> None:
    module, attribute = parameter_owner(model, name)
    _set_parameter(module, attribute, value, cast=cast, name=name)


def _set_parameter(module: Any, attribute: str, value: Any, *, cast: bool, name: str) -> None:
    import torch

    if attribute in module._parameters:
        current = module._parameters[attribute]
        if current is not None and tuple(current.shape) != tuple(value.shape):
            raise ValueError(f"{name}: file shape {tuple(value.shape)} != model shape {tuple(current.shape)}")
        if cast and current is not None and current.is_floating_point() and value.is_floating_point():
            value = value.to(dtype=current.dtype)
        module._parameters[attribute] = torch.nn.Parameter(value, requires_grad=False)
    elif attribute in module._buffers:
        current = module._buffers[attribute]
        if current is not None and tuple(current.shape) != tuple(value.shape):
            raise ValueError(f"{name}: file shape {tuple(value.shape)} != buffer shape {tuple(current.shape)}")
        module._buffers[attribute] = value.to(dtype=current.dtype) if current is not None else value
    else:
        raise KeyError(f"model has no parameter or buffer {name!r}")


__all__ = [
    "ACTIVATION_QUANT_FORMATS", "ActivationQuantizer", "COMFY_QUANT_SUFFIX", "FORMAT_FP8",
    "FORMAT_INT8", "FORMAT_MXFP8", "FORMAT_NVFP4", "FORMAT_W4A8", "FORMAT_W6A8", "GROUPED_FORMATS",
    "LAYOUT_FOR_FORMAT", "LoadReport", "OPTIONAL_ROLES", "PLACEHOLDER_FLAG", "QUANT_METADATA_KEY", "ROW_ALIGNMENT",
    "Reorder", "ROW_ROLES", "SIDE_TENSORS", "SUPPORTED_FORMATS", "Translate", "WeightFiles", "build_quantized_tensor",
    "declared_quantization", "dequantize_weight", "even_bounds", "group_entries", "install_activation_quantizer",
    "install_input_scale", "kernel_report", "keeps_quantized", "load_tensors", "move_module", "parameter_owner",
    "parse_comfy_quant", "reorder_rows", "side_tensor_roles", "split_rows", "swap_halves",
]
