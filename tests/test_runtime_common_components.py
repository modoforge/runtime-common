"""Contract tests for the component catalogue and the ``models`` download commands built on it."""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import pytest

from modoforge_runtime_common import component_command
from modoforge_runtime_common.components import (
    ComponentCatalog,
    check_components,
    component_roles,
)
from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec, create_runtime
from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_runtime_protocol.commands import MODELS_PULL, Command


def _source(repo: str, subfolder: str, *files: str) -> dict[str, object]:
    return {"repo": repo, "revision": f"{repo}@pinned", "subfolder": subfolder, "files": files}


COMPONENTS = {
    "dit-int8": {
        "kind": "transformer",
        "sources": (
            _source("org/quant", "diffusion_models", "dit_int8.safetensors"),
            _source("org/base", "transformer", "config.json"),
        ),
    },
    "dit-bf16": {"kind": "transformer", "sources": (_source("org/base", "transformer", "config.json", "dit.safetensors"),)},
    "rewriter-t2i": {"kind": "prompt_rewriter", "task": "t2i", "sources": (_source("org/pe", "", "t2i.safetensors"),)},
    "rewriter-i2i": {"kind": "prompt_rewriter", "task": "i2i", "sources": (_source("org/pe", "", "i2i.safetensors"),)},
    "vae": {"kind": "vae", "sources": (_source("org/base", "vae", "vae.safetensors"),)},
}
MODEL = {
    "id": "demo",
    "components": ("vae",),
    "component_options": {
        "transformer": {
            "parameters": ("model_precision",),
            "choices": (("int8", ("dit-int8",)), ("bf16", ("dit-bf16",))),
        },
        "prompt_enhancer": {
            "parameters": ("prompt_enhancer",),
            "choices": (("off", ()), ("official", ("rewriter-t2i", "rewriter-i2i"))),
        },
    },
}
OTHER_MODEL = {"id": "other", "components": ("rewriter-i2i",)}
IDENTITY = ("image-generation", "demo")


def _catalog(root: Path) -> ComponentCatalog:
    return ComponentCatalog(root=root, components=COMPONENTS, models={"demo": MODEL})


def _materialize(catalog: ComponentCatalog, *component_ids: str) -> None:
    for component_id in component_ids:
        directory = catalog.directory(component_id)
        directory.mkdir(parents=True, exist_ok=True)
        for name in catalog.files(component_id):
            (directory / name).write_bytes(b"x")


def _install_fake_hub(monkeypatch, handler) -> None:
    module = types.ModuleType("huggingface_hub")
    module.hf_hub_download = handler
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


@pytest.fixture
def requested(monkeypatch) -> list[tuple[str, str, str]]:
    """Replace Hugging Face download with a pure-Python stub that records calls."""
    calls: list[tuple[str, str, str]] = []

    def fake_download(*, repo_id: str, filename: str, revision: str, local_dir: Path) -> str:
        calls.append((repo_id, filename, revision))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    _install_fake_hub(monkeypatch, fake_download)
    return calls


def test_a_component_is_ready_once_every_declared_file_is_there(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    directory = catalog.directory("dit-int8")
    assert directory == tmp_path / "components" / "dit-int8"
    assert catalog.files("dit-int8") == ("dit_int8.safetensors", "config.json")
    assert catalog.weight_files("dit-int8") == (directory / "dit_int8.safetensors",)
    assert catalog.weight_files("dit-bf16") == (catalog.directory("dit-bf16") / "dit.safetensors",)

    directory.mkdir(parents=True)
    (directory / "dit_int8.safetensors").write_bytes(b"x")
    (directory / "config.json").write_bytes(b"")
    assert not catalog.ready("dit-int8")
    assert catalog.scan_rule().local_path_for("dit-int8") is None

    (directory / "config.json").write_bytes(b"{}")
    assert catalog.ready("dit-int8")
    assert catalog.scan_rule().local_path_for("dit-int8") == directory
    assert catalog.missing(("dit-int8", "vae", "dit-bf16")) == ("vae", "dit-bf16")
    with pytest.raises(ValueError, match="unknown component: 'dit-fp8'"):
        catalog.directory("dit-fp8")


def test_a_model_is_ready_with_any_choice_of_every_option(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    _materialize(catalog, "dit-bf16")
    assert not catalog.model_ready("demo")
    _materialize(catalog, "vae")
    assert catalog.model_ready("demo")
    with pytest.raises(
        MissingDependencyError,
        match=r"model 'demo' is missing components \['dit-int8'\]; run `models pull --component dit-int8`",
    ):
        catalog.require("demo", catalog.select("demo", {})[1].values())
    catalog.require("demo", catalog.select("demo", {"model_precision": "bf16"})[1].values())


def test_select_completes_the_options_and_names_the_components_by_role(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    assert catalog.select("demo", {}) == (
        {"model_precision": "int8", "prompt_enhancer": "off"},
        {"transformer": "dit-int8", "vae": "vae"},
    )
    values, components = catalog.select("demo", {"model_precision": "bf16", "prompt_enhancer": "official"})
    assert values == {"model_precision": "bf16", "prompt_enhancer": "official"}
    assert components == {
        "transformer": "dit-bf16",
        "prompt_rewriter_t2i": "rewriter-t2i",
        "prompt_rewriter_i2i": "rewriter-i2i",
        "vae": "vae",
    }
    assert component_roles(COMPONENTS, ("vae", "rewriter-i2i")) == {
        "vae": "vae",
        "prompt_rewriter_i2i": "rewriter-i2i",
    }
    with pytest.raises(InvalidArgumentError, match="unknown model 'other'") as unknown:
        catalog.select("other", {})
    assert unknown.value.reason == "unsupported_model"
    with pytest.raises(InvalidArgumentError, match=r"no model_precision='fp8'; available: \['int8', 'bf16'\]") as unsupported:
        catalog.select("demo", {"model_precision": "fp8"})
    assert unsupported.value.reason == "unsupported_component_option"


def test_pull_fetches_what_is_missing_from_every_source(tmp_path: Path, requested: list) -> None:
    catalog = _catalog(tmp_path)
    _materialize(catalog, "vae")
    directory = catalog.directory("dit-int8")
    directory.mkdir(parents=True)
    (directory / "config.json").write_bytes(b"{}")
    messages: list[str] = []

    assert catalog.pull(("dit-int8", "vae", "rewriter-t2i"), log=messages.append) == ("dit-int8", "rewriter-t2i")
    assert requested == [
        ("org/quant", "diffusion_models/dit_int8.safetensors", "org/quant@pinned"),
        ("org/pe", "t2i.safetensors", "org/pe@pinned"),
    ]
    assert messages == [
        "dit-int8: org/quant/diffusion_models/dit_int8.safetensors",
        "rewriter-t2i: org/pe/t2i.safetensors",
    ]
    assert (directory / "config.json").read_bytes() == b"{}"
    assert catalog.ready("dit-int8")
    assert sorted(path.name for path in (tmp_path / "components").iterdir()) == ["dit-int8", "rewriter-t2i", "vae"]
    assert catalog.pull(("dit-int8", "vae", "rewriter-t2i")) == ()
    assert len(requested) == 2


def test_a_failed_download_is_a_provider_error_and_leaves_no_staging(tmp_path: Path, monkeypatch) -> None:
    def failing_download(**_kwargs: object) -> str:
        raise OSError("connection reset")

    _install_fake_hub(monkeypatch, failing_download)
    catalog = _catalog(tmp_path)
    with pytest.raises(ProviderExecutionError, match="failed to download vae: connection reset") as failure:
        catalog.pull(("vae",))
    assert failure.value.reason == "model_download_failed"
    assert "gated" not in str(failure.value)
    assert [path.name for path in (tmp_path / "components").iterdir()] == ["vae"]
    assert not catalog.ready("vae")

    gated = ComponentCatalog(root=tmp_path, components={"vae": {**COMPONENTS["vae"], "gated": True}}, models={})
    with pytest.raises(ProviderExecutionError, match="its repository is gated: accept the license .* HF_TOKEN"):
        gated.pull(("vae",))


def test_a_download_that_differs_from_its_pinned_sha256_is_refused(tmp_path: Path, requested: list) -> None:
    digest = hashlib.sha256(b"x").hexdigest()

    def pinned(sha256: str) -> ComponentCatalog:
        source = {**_source("org/lora", "", "adapter.safetensors", "notes.txt"), "sha256": {"adapter.safetensors": sha256}}
        return ComponentCatalog(root=tmp_path, components={"adapter": {"kind": "sampler_adapter", "sources": (source,)}}, models={})

    with pytest.raises(ProviderExecutionError, match="adapter.safetensors does not match its pinned sha256 0000") as failure:
        pinned("0000").pull(("adapter",))
    assert failure.value.reason == "model_download_failed"
    assert not pinned("0000").ready("adapter")
    assert list(pinned("0000").directory("adapter").iterdir()) == []

    assert pinned(digest).pull(("adapter",)) == ("adapter",)
    assert pinned(digest).ready("adapter")
    assert [name for _repo, name, _revision in requested] == ["adapter.safetensors", "adapter.safetensors", "notes.txt"]


def test_pull_links_what_a_linked_root_holds_and_downloads_the_rest(tmp_path: Path, requested: list) -> None:
    held = tmp_path / "sibling_runtime" / "components"
    for component_id, name, content in (
        ("vae", "vae.safetensors", b"weights"),
        ("dit-bf16", "config.json", b"{}"),
        ("rewriter-t2i", "t2i.safetensors", b""),
        ("dit-int8", "dit_int8.safetensors", b"not linked"),
    ):
        (held / component_id).mkdir(parents=True)
        (held / component_id / name).write_bytes(content)
    catalog = ComponentCatalog(
        root=tmp_path / "runtime",
        components=COMPONENTS,
        models={"demo": MODEL},
        linked_roots=dict.fromkeys(("vae", "dit-bf16", "rewriter-t2i"), tmp_path / "sibling_runtime"),
    )
    messages: list[str] = []
    assert catalog.pull(("vae", "dit-bf16", "rewriter-t2i", "dit-int8"), log=messages.append) == (
        "vae", "dit-bf16", "rewriter-t2i", "dit-int8",
    )
    linked = catalog.directory("vae") / "vae.safetensors"
    assert linked.read_bytes() == b"weights"
    assert linked.samefile(held / "vae" / "vae.safetensors")
    assert messages[:2] == [
        "vae: linked vae.safetensors from sibling_runtime",
        "dit-bf16: linked config.json from sibling_runtime",
    ]
    assert [name for _repo, name, _revision in requested] == [
        "transformer/dit.safetensors",
        "t2i.safetensors",
        "diffusion_models/dit_int8.safetensors",
        "transformer/config.json",
    ]
    assert (catalog.directory("dit-bf16") / "config.json").read_bytes() == b"{}"
    assert (catalog.directory("dit-int8") / "dit_int8.safetensors").read_bytes() == b"x"


def _cli(tmp_path: Path, monkeypatch, models: tuple = (MODEL,)) -> tuple[RuntimeCLI, ComponentCatalog]:
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    runtime = create_runtime(
        name="demo-runtime",
        package="modoforge_demo_runtime",
        description="demo runtime",
        providers=({
            "kind": IDENTITY[0], "provider": IDENTITY[1], "default_model": "demo",
            "supported_models": models,
            "supported_components": tuple({"id": name, **spec} for name, spec in COMPONENTS.items()),
        },),
        params={
            "model-precision": ParamSpec(key="model-precision", description="precision", choices=("int8", "bf16")),
            "prompt-enhancer": ParamSpec(key="prompt-enhancer", description="enhancer", choices=("off", "official")),
        },
        commands={"models-pull": CommandSpec(
            parameters=(CommandParameter("model-precision"), CommandParameter("prompt-enhancer")),
            providers=(IDENTITY,),
        )},
    )
    catalog = ComponentCatalog(
        root=runtime.models_root, components=COMPONENTS, models={model["id"]: model for model in models},
    )
    cli = RuntimeCLI(runtime, prog="demo")
    cli.register_component_models(catalog)
    return cli, catalog


def _downloaded(catalog: ComponentCatalog) -> list[str]:
    return [name for name in COMPONENTS if catalog.ready(name)]


def test_models_pull_downloads_what_the_options_select_and_named_components(
    tmp_path: Path, monkeypatch, requested: list, capsys,
) -> None:
    cli, catalog = _cli(tmp_path, monkeypatch)
    assert cli.run(["models", "pull", "--model", "demo", "--model-precision", "bf16", "--component", "rewriter-i2i"]) == 0
    assert _downloaded(catalog) == ["dit-bf16", "rewriter-i2i", "vae"]
    out = capsys.readouterr().out
    assert "fetched 3 asset(s)" in out
    assert "OK ready" in out

    count = len(requested)
    assert cli.run(["models", "pull", "--model", "demo", "--model-precision", "bf16"]) == 0
    assert cli.run(["models", "pull", "--component", "rewriter-i2i"]) == 0
    assert len(requested) == count
    assert capsys.readouterr().out.count("OK ready") == 2

    assert cli.run(["models", "pull", "--model", "demo", "--prompt-enhancer", "official"]) == 0
    assert _downloaded(catalog) == list(COMPONENTS)

    assert cli.run(["models", "pull"]) == 20
    assert cli.run(["models", "pull", "--model", "other"]) == 20
    assert cli.run(["models", "pull", "--model-precision", "bf16"]) == 20
    with pytest.raises(SystemExit) as exc:
        cli.parser.parse_args(["models", "pull", "--component", "dit-fp8"])
    assert exc.value.code == 2


@pytest.mark.usefixtures("requested")
def test_models_prefetch_downloads_the_default_options_of_the_default_or_every_model(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    cli, catalog = _cli(tmp_path, monkeypatch, models=(OTHER_MODEL, MODEL))
    assert cli.run(["models", "prefetch"]) == 0
    assert _downloaded(catalog) == ["dit-int8", "vae"]
    out = capsys.readouterr().out
    assert "fetched 2 asset(s)" in out

    assert cli.run(["models", "prefetch", "--kind", "image-generation", "--provider", "demo", "--all"]) == 0
    assert _downloaded(catalog) == ["dit-int8", "rewriter-i2i", "vae"]
    lines = capsys.readouterr().out.splitlines()
    assert any("models" in line and "2" in line for line in lines)
    assert [line for line in lines if line.startswith("[")] == ["[1/2] demo", "[2/2] demo"]

    for removed in (["--providers", "image-generation:demo"], ["--model", "demo"], ["--provider", "nope"]):
        with pytest.raises(SystemExit) as exit_info:
            cli.run(["models", "prefetch", *removed])
        assert exit_info.value.code == 2


def test_component_pull_command_accepts_protocol_and_component_flags(tmp_path: Path, monkeypatch) -> None:
    cli, _catalog = _cli(tmp_path, monkeypatch)
    parsed = cli.parser.parse_args([
        "models", "pull", "--kind", "image-generation", "--provider", "demo",
        "--model", "demo", "--model-precision", "bf16", "--prompt-enhancer", "official",
        "--component", "vae",
    ])
    assert (parsed.model, parsed.model_precision, parsed.prompt_enhancer, parsed.component) == (
        "demo", "bf16", "official", ["vae"],
    )

    monkeypatch.setattr(component_command, "MODELS_PULL", Command(("models", "fetch"), MODELS_PULL.flags))
    moved = _cli(tmp_path, monkeypatch)[0]
    assert moved.parser.parse_args(["models", "fetch", "--model", "demo"]).model == "demo"


@pytest.mark.usefixtures("requested")
def test_doctor_names_the_components_a_model_still_lacks(tmp_path: Path, monkeypatch, capsys) -> None:
    cli, catalog = _cli(tmp_path, monkeypatch)
    assert cli.run(["models", "prefetch"]) == 0
    capsys.readouterr()

    catalog.directory("vae").joinpath("vae.safetensors").unlink()
    assert check_components(catalog) == 0
    assert capsys.readouterr().out.splitlines() == [
        "model demo: MISSING vae",
        "component dit-int8: READY",
        "component dit-bf16: MISSING",
        "component rewriter-t2i: MISSING",
        "component rewriter-i2i: MISSING",
        "component vae: MISSING",
    ]
    _materialize(catalog, "vae")
    assert check_components(catalog) == 0
    assert capsys.readouterr().out.splitlines()[0] == "model demo: READY"
