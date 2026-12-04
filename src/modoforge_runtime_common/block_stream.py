"""Hold a module's weights on the device only while, and as far as, they are needed.

A ``BlockStreamer`` owns the parameters one checkpoint fills in a module tree: a trunk and
an optional stack of repeated blocks (transformer blocks, decoder layers). Nothing is read
at construction. ``load(resident)`` brings the trunk and the first ``resident`` blocks onto
the device; every later block is read in its forward pre-hook and dropped again in its
forward hook, so a partially resident stack costs its resident part plus the block in
flight. ``unload()`` drops everything.

Dropped weights are not parked in host RAM; they are read again from the checkpoint when
the unit comes back. The exception is what streaming re-reads on every forward: ``load``
takes a host byte budget and keeps that many streamed blocks in host memory after their
first read, so a denoiser that does not fit the device touches the disk once, not once per
step. Reading the checkpoint is also the only way to move comfy-kitchen ``QuantizedTensor``
parameters, which accelerate and diffusers offload hooks cannot carry.

An unloaded parameter is a stub: one NaN element on the device, expanded to the parameter's
shape. The module therefore reports its device and dtype before anything is loaded, and a
weight used without being loaded poisons the output instead of passing for zeros. Buffers
the checkpoint holds (latent normalisation statistics, rotary tables) are tiny and are read
at construction, because pipelines read them without running the module.

Adapters attached to the model later (LoRA) are not in the checkpoint; they follow the unit
as a whole: on the device while it is loaded, on the host otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_layout import BlockLayout, block_layout, cast_parameters
from modoforge_runtime_common.comfy_quant import (
    PLACEHOLDER_FLAG,
    Reorder,
    Translate,
    WeightFiles,
    declared_quantization,
    group_entries,
    keeps_quantized,
    load_tensors,
    move_module,
    parameter_owner,
)
from modoforge_runtime_common.memory_plan import mebibytes

# PEFT keeps a wrapped Linear as ``base_layer``; checkpoint names never contain that level.
ADAPTER_BASE_LEVEL = ".base_layer"


def same_names(key: str) -> tuple[str, ...]:
    """``Translate`` for checkpoints that already carry the model's parameter names."""
    return (key,)


class BlockStreamer:
    """Loads, streams and unloads the weights ``layout`` assigns to ``model``.

    ``blocks`` are the repeated sub-modules in execution order, ``layout.block_keys[i]`` the
    keys of ``files`` that fill ``blocks[i]``. ``tie`` re-links parameters the model shares
    (``tie_weights``) whenever the trunk changes. The streamer registers itself as
    ``model.block_streamer`` and fails when the checkpoint leaves parameters unfilled.
    """

    def __init__(
        self,
        model: Any,
        blocks: Sequence[Any],
        files: WeightFiles,
        layout: BlockLayout,
        *,
        translate: Translate,
        compute_dtype: Any,
        device: Any,
        reorder: Reorder | None = None,
        cast_to_model_dtype: bool = False,
        tie: Callable[[], None] | None = None,
    ) -> None:
        if len(blocks) != layout.blocks:
            raise ValueError(f"checkpoint holds {layout.blocks} blocks, the model {len(blocks)}")
        self.model = model
        self.files = files
        self.layout = layout
        self.device = device
        self.resident: int | None = None
        # Bytes of streamed blocks kept in host memory.
        self.host_bytes = 0
        self._tie = tie
        self._load = dict(
            translate=translate, compute_dtype=compute_dtype, device=device, reorder=reorder,
            cast_to_model_dtype=cast_to_model_dtype,
        )
        self._stubs: dict[str, Any] = {}
        self._stub_values: dict[Any, Any] = {}
        buffer_keys: list[str] = []
        declared = declared_quantization(files.metadata())
        self._trunk = self._adopt(layout.trunk_keys, declared, buffer_keys)
        self._blocks = [self._adopt(keys, declared, buffer_keys) for keys in layout.block_keys]
        self.trunk_bytes = self._loaded_bytes(layout.trunk_keys, declared)
        self._relink()
        missing = sorted(name for name, parameter in model.named_parameters() if parameter.device.type == "meta")
        if missing:
            raise ValueError(f"checkpoint leaves {len(missing)} parameters unfilled: {', '.join(missing[:6])}")
        load_tensors(model, files, buffer_keys, **{**self._load, "device": "cpu"})
        for index, block in enumerate(blocks):
            block.register_forward_pre_hook(partial(self._enter, index))
            # A block whose forward fails gives its weights back too.
            block.register_forward_hook(partial(self._leave, index), always_call=True)
        model.block_streamer = self

    @property
    def fixed_bytes(self) -> int:
        """Device bytes the unit holds whenever it is loaded: the trunk plus adapters attached to the model."""
        adapters = sum(
            int(parameter.nbytes) for name, parameter in self.model.named_parameters()
            if name.replace(ADAPTER_BASE_LEVEL, "") not in self._stubs
        )
        return self.trunk_bytes + adapters

    def memory(self) -> dict[str, int]:
        """The weights' ledger entry as manifests declare it: loaded sizes in MiB, rounded up."""
        blocks = self.layout.block_bytes
        if not blocks:
            return {"mib": mebibytes(self.trunk_bytes)}
        return {
            "trunk_mib": mebibytes(self.trunk_bytes), "blocks": len(blocks),
            "block_mib": mebibytes(max(blocks)), "stack_mib": mebibytes(sum(blocks)),
        }

    def load(self, resident: int, host_bytes: int = 0) -> None:
        """Hold the trunk and the first ``resident`` blocks on the device; later blocks stream per forward.

        The streamed blocks that fit in ``host_bytes``, counted from the first one, stay in host memory once read.
        """
        held = self.resident
        if held is None:
            self._fill(self.layout.trunk_keys)
            self._relink()
            held = 0
        for index in range(held, resident):
            self._fill(self.layout.block_keys[index])
        for index in range(resident, held):
            self._drop(self._blocks[index])
        self.resident = resident
        kept: list[str] = []
        self.host_bytes = 0
        for keys, size in zip(self.layout.block_keys[resident:], self.layout.block_bytes[resident:]):
            if self.host_bytes + size > host_bytes:
                break
            self.host_bytes += size
            kept.extend(keys)
        self.files.retain(kept)
        move_module(self.model, self.device)

    def unload(self) -> None:
        """Take every weight off the device and out of host memory; adapters wait on the host."""
        if self.resident is not None:
            for names in self._blocks[: self.resident]:
                self._drop(names)
            self._drop(self._trunk)
            self._relink()
            self.resident = None
        self.files.retain(())
        self.host_bytes = 0
        move_module(self.model, "cpu")

    def _adopt(
        self, keys: Sequence[str], declared: Mapping[str, Mapping[str, Any]], buffer_keys: list[str],
    ) -> tuple[str, ...]:
        """Stub the parameters ``keys`` fill and return their names; keys that fill buffers go to ``buffer_keys``."""
        translate = self._load["translate"]
        groups, plain = group_entries(keys, declared)
        targets = [(key, name) for key in plain for name in translate(key)]
        targets += [(None, f"{name}.weight") for prefix in groups for name in translate(prefix)]
        names = []
        for key, name in targets:
            module, attribute = parameter_owner(self.model, name)
            if attribute in module._parameters:
                self._stubs[name] = self._stub(module._parameters[attribute])
                module._parameters[attribute] = self._stubs[name]
                names.append(name)
            elif key is not None and attribute in module._buffers:
                buffer_keys.append(key)
            else:
                raise KeyError(f"model has no parameter or buffer {name!r}")
        return tuple(names)

    def _stub(self, parameter: Any) -> Any:
        import torch

        value = self._stub_values.get(parameter.dtype)
        if value is None:
            fill = float("nan") if parameter.is_floating_point() else 0
            value = self._stub_values[parameter.dtype] = torch.full((), fill, dtype=parameter.dtype, device=self.device)
        stub = torch.nn.Parameter(value.expand(tuple(parameter.shape)), requires_grad=False)
        setattr(stub, PLACEHOLDER_FLAG, True)
        return stub

    def _loaded_bytes(self, keys: Sequence[str], declared: Mapping[str, Mapping[str, Any]]) -> int:
        """Device bytes ``keys`` take once loaded: tensors that are cast or dequantized count in the dtype they end up in."""
        translate, cast = self._load["translate"], self._load["cast_to_model_dtype"]
        compute_dtype = self._load["compute_dtype"]
        groups, plain = group_entries(keys, declared)
        total = 0
        for key in plain:
            stubs = [self._stubs[name] for name in translate(key) if name in self._stubs]
            if stubs:
                total += sum(int(stub.nbytes) for stub in stubs) if cast else self._file_bytes([key])
        for prefix, members in groups.items():
            names = translate(prefix)
            for name in names:
                module, _attribute = parameter_owner(self.model, f"{name}.weight")
                stub = self._stubs[f"{name}.weight"]
                target_dtype = stub.dtype if cast else compute_dtype
                if keeps_quantized(module, target_dtype, compute_dtype):
                    total += self._file_bytes(members.values()) // len(names)
                else:
                    total += stub.numel() * target_dtype.itemsize
        return total

    def _file_bytes(self, keys: Iterable[str]) -> int:
        return sum(end - start for start, end in (self.files.header[key]["data_offsets"] for key in keys))

    def _fill(self, keys: Sequence[str]) -> None:
        load_tensors(self.model, self.files, keys, **self._load)

    def _drop(self, names: Sequence[str]) -> None:
        for name in names:
            module, attribute = parameter_owner(self.model, name)
            module._parameters[attribute] = self._stubs[name]

    def _relink(self) -> None:
        if self._tie is not None:
            self._tie()

    def _enter(self, index: int, _module: Any, _args: Any) -> None:
        if index >= self.resident:
            self._fill(self.layout.block_keys[index])

    def _leave(self, index: int, _module: Any, _args: Any, _output: Any) -> None:
        if index >= self.resident:
            self._drop(self._blocks[index])


def stream_module(
    model: Any,
    paths: Sequence[Path],
    *,
    compute_dtype: Any,
    device: Any,
    translate: Translate = same_names,
    **options: Any,
) -> Any:
    """Back a meta-initialised ``model`` by its weight files as one piece, without a block stack.

    For models that only run whole (VAEs, autoregressive prompt models). ``options`` are
    ``BlockStreamer``'s; returns the model in eval mode.
    """
    files = WeightFiles(paths)
    kept = {key: entry for key, entry in files.header.items() if translate(key)}
    BlockStreamer(
        model, (), files, block_layout(kept, lambda _key: None), translate=translate,
        compute_dtype=compute_dtype, device=device, **options,
    )
    return model.eval()


def stream_diffusers_model(
    model_class: Any, config_dir: Path, paths: Sequence[Path], *, compute_dtype: Any, device: Any,
) -> Any:
    """Build a diffusers model from its config and back it by its diffusers-layout weight files as one piece."""
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        model = model_class.from_config(model_class.load_config(str(config_dir)))
    cast_parameters(model, compute_dtype, keep_fp32=tuple(model_class._keep_in_fp32_modules or ()))
    return stream_module(model, paths, compute_dtype=compute_dtype, device=device, cast_to_model_dtype=True)


__all__ = ["BlockStreamer", "same_names", "stream_diffusers_model", "stream_module"]
