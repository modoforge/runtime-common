"""Contract tests for the canonical managed-LoRA module and its CLI group."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

from modoforge_runtime_common.errors import InvalidArgumentError, ProviderExecutionError
from modoforge_runtime_common.lora import (
    LoraAnalysis,
    LoraCatalog,
    LoraRecord,
    LoraSource,
    lora_module_names,
    lora_rank,
    read_safetensors_header,
    sniff_lora_format,
)
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec, create_runtime
from modoforge_runtime_common.runtime_cli import RuntimeCLI

_DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal safetensors file with zero-filled tensors."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    blobs: list[bytes] = []
    for name, (dtype, shape) in tensors.items():
        size = _DTYPE_ITEMSIZE[dtype]
        for dim in shape:
            size *= dim
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        blobs.append(b"\0" * size)
        offset += size
    encoded = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for blob in blobs:
            handle.write(blob)


COMFY_TENSORS = {
    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": ("BF16", [32, 5376]),
    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": ("BF16", [21504, 32]),
}
PEFT_TENSORS = {
    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": ("BF16", [128, 5376]),
    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": ("BF16", [7168, 128]),
}


def _record(lora_id: str = "fal-realism", **overrides) -> LoraRecord:
    values = dict(
        id=lora_id,
        display_name="Realism",
        role="composable",
        category="style",
        workflows=("fl2va", "ref2va"),
        source=LoraSource(repo="fal/x", revision="abc", filename="realism.safetensors"),
        trigger_words=("r34l1sm",),
    )
    values.update(overrides)
    return LoraRecord(**values)


def _catalog(root: Path, *builtin: LoraRecord, download=None) -> LoraCatalog:
    kwargs = {"download": download} if download is not None else {}
    return LoraCatalog(
        root=root,
        builtin=builtin,
        categories=("style", "distillation"),
        workflows=("fl2va", "ref2va"),
        **kwargs,
    )


def _lora_cli(tmp_path: Path, *builtin: LoraRecord) -> RuntimeCLI:
    runtime = create_runtime(
        name="demo-lora",
        package="modoforge_demo_lora_runtime",
        description="demo",
        providers=({"kind": "video-generation", "provider": "demo"},),
        params={"prompt": ParamSpec(key="prompt", description="p")},
        commands={"generate": CommandSpec(parameters=(CommandParameter("prompt", True),))},
    )
    catalog = _catalog(tmp_path / "loras", *builtin)
    cli = RuntimeCLI(runtime, prog="demo")
    cli.register_loras(lambda: catalog)
    return cli


def test_header_reader_and_format_sniffing(tmp_path: Path) -> None:
    comfy = tmp_path / "comfy.safetensors"
    write_safetensors(comfy, COMFY_TENSORS)
    header, metadata = read_safetensors_header(comfy)
    assert metadata == {"format": "pt"}
    assert set(header) == set(COMFY_TENSORS)
    assert sniff_lora_format(tuple(header)) == "comfy"
    assert lora_rank(header) == 32
    assert lora_module_names(tuple(header)) == ("diffusion_model.blocks.0.attn.qkv_proj",)
    assert sniff_lora_format(tuple(PEFT_TENSORS)) == "peft"
    assert sniff_lora_format(("lora_unet_blocks_0.lora_down.weight",)) == "kohya"
    assert sniff_lora_format(()) == "unknown"


def test_record_validation_and_json_round_trip(tmp_path: Path) -> None:
    record = _record(scale_range=(0.6, 1.0), steps=None, tags=("realism",))
    assert LoraRecord.from_json(json.loads(json.dumps(record.to_json()))) == record
    with pytest.raises(ValueError):
        _record(role="style")
    with pytest.raises(ValueError):
        _record(workflows=())
    with pytest.raises(ValueError):
        LoraRecord(id="x", display_name="x", role="composable", category="style", workflows=("fl2va",))
    with pytest.raises(InvalidArgumentError):
        _catalog(tmp_path / "unused", _record(category="motion"))


def test_catalog_merges_builtin_registry_and_marker_records(tmp_path: Path) -> None:
    builtin = _record()
    catalog = _catalog(tmp_path / "loras", builtin)
    assert catalog.records() == ((builtin, "builtin"),)

    registered = _record("my-style", source=LoraSource(repo="me/x", revision="r", filename="s.safetensors"))
    catalog.register(registered)
    with pytest.raises(InvalidArgumentError):
        catalog.register(_record())
    with pytest.raises(InvalidArgumentError):
        catalog.register(registered)

    custom_dir = tmp_path / "loras" / "orphan"
    write_safetensors(custom_dir / "orphan.safetensors", PEFT_TENSORS)
    orphan = _record("orphan", source=None, filename="orphan.safetensors")
    (custom_dir / "lora.json").write_text(
        json.dumps({"record": orphan.to_json(), "size": 1, "sha256": "x", "analysis": {}}),
        encoding="utf-8",
    )
    statuses = {record.id: status for record, status in catalog.records()}
    assert statuses == {"fal-realism": "builtin", "my-style": "registered", "orphan": "custom"}
    assert catalog.downloaded(builtin) is False
    assert catalog.unregister("my-style") is True
    assert catalog.unregister("my-style") is False
    with pytest.raises(InvalidArgumentError):
        catalog.record("missing")


def test_pull_verifies_size_and_sha_and_writes_marker(tmp_path: Path) -> None:
    payload_path = tmp_path / "source.safetensors"
    write_safetensors(payload_path, COMFY_TENSORS)
    data = payload_path.read_bytes()
    record = _record(
        source=LoraSource(
            repo="fal/x", revision="abc", filename="realism.safetensors",
            sha256=hashlib.sha256(data).hexdigest(), size=len(data),
        ),
    )
    calls: list[Path] = []

    def fake_download(rec: LoraRecord, target: Path) -> None:
        del rec
        calls.append(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def analyze(header):
        return LoraAnalysis(format="comfy", rank=32, key_count=len(header), targets=("attention",))

    catalog = LoraCatalog(
        root=tmp_path / "loras", builtin=(record,), categories=("style",),
        workflows=("fl2va", "ref2va"), analyze=analyze, download=fake_download,
    )
    path = catalog.pull(record.id)
    assert path == tmp_path / "loras" / record.id / "realism.safetensors"
    assert calls == [path]
    assert catalog.downloaded(record) is True
    marker = catalog.marker(record.id)
    assert marker["analysis"]["targets"] == ["attention"]
    assert marker["sha256"] == record.source.sha256
    entry = catalog.entry(record, "builtin")
    assert entry["downloaded"] is True
    assert entry["analysis"]["rank"] == 32
    assert catalog.pull(record.id) == path
    assert calls == [path]
    assert catalog.verify(record.id) == (True, "sha256 ok")

    # A file placed by hand is adopted without re-downloading.
    (tmp_path / "loras" / record.id / "lora.json").unlink()
    assert catalog.downloaded(record) is False
    assert catalog.pull(record.id) == path
    assert calls == [path]
    assert catalog.downloaded(record) is True
    inspected = catalog.inspect(record.id)
    assert inspected["analysis"]["format"] == "comfy"
    assert inspected["metadata"] == {"format": "pt"}

    bad = _record(
        "bad",
        source=LoraSource(repo="fal/x", revision="abc", filename="bad.safetensors", sha256="0" * 64),
    )
    bad_catalog = LoraCatalog(
        root=tmp_path / "loras2", builtin=(bad,), categories=("style",),
        workflows=("fl2va", "ref2va"), download=fake_download,
    )
    with pytest.raises(ProviderExecutionError):
        bad_catalog.pull("bad")
    assert not bad_catalog.file_path(bad).exists()


def test_import_registers_local_file_and_remove_cleans_up(tmp_path: Path) -> None:
    source = tmp_path / "in" / "brand.safetensors"
    write_safetensors(source, PEFT_TENSORS)
    catalog = _catalog(tmp_path / "loras")
    record = _record("brand", source=None, filename="brand.safetensors")
    path = catalog.import_file(record, source)
    assert path.is_file()
    stored, status = catalog.record("brand")
    assert status == "registered"
    assert stored.filename == "brand.safetensors"
    assert catalog.downloaded(stored) is True
    assert catalog.verify("brand") == (True, "sha256 ok")
    with pytest.raises(InvalidArgumentError):
        catalog.import_file(record, source)

    catalog.remove("brand", keep_files=True, unregister=True)
    assert path.is_file()
    assert catalog.record("brand")[1] == "custom"
    catalog.remove("brand")
    assert not path.exists()
    with pytest.raises(InvalidArgumentError):
        catalog.record("brand")


def test_runtime_cli_loras_list_add_and_pull_validation(tmp_path: Path, capsys) -> None:
    cli = _lora_cli(tmp_path, _record())

    assert cli.run(["loras", "list", "--role", "composable"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["loras"][0]["id"] == "fal-realism"
    assert payload["loras"][0]["status"] == "builtin"
    assert payload["loras"][0]["downloaded"] is False

    assert cli.run([
        "loras", "add", "--id", "remote", "--repo", "a/b", "--revision", "r",
        "--filename", "f.safetensors", "--category", "style", "--workflow", "ref2va",
    ]) == 0
    added = json.loads(capsys.readouterr().out)
    assert added["source"] == {"repo": "a/b", "revision": "r", "filename": "f.safetensors"}

    assert cli.run(["loras", "pull"]) == 20


def test_runtime_cli_loras_import_verify_inspect_and_remove(tmp_path: Path, capsys) -> None:
    cli = _lora_cli(tmp_path, _record())
    source = tmp_path / "x.safetensors"
    write_safetensors(source, PEFT_TENSORS)

    assert cli.run([
        "loras", "import", "--id", "mine", "--file", str(source), "--category", "style",
        "--workflow", "fl2va", "--trigger-word", "tw", "--default-scale", "0.8",
    ]) == 0
    imported = json.loads(capsys.readouterr().out)
    assert imported["status"] == "registered"
    assert imported["downloaded"] is True
    assert imported["trigger_words"] == ["tw"]
    assert imported["default_scale"] == 0.8

    assert cli.run(["loras", "verify"]) == 0
    assert "mine\tOK" in capsys.readouterr().out

    assert cli.run(["loras", "inspect", "--id", "mine"]) == 0
    assert json.loads(capsys.readouterr().out)["analysis"]["format"] == "peft"

    assert cli.run(["loras", "remove", "--id", "mine", "--unregister"]) == 0
    assert cli.run(["loras", "list", "--downloaded"]) == 0
    assert json.loads(capsys.readouterr().out)["loras"] == []
