"""Direct contract tests for the canonical dependency-light runtime SDK."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import types
from pathlib import Path

import pytest

from modoforge_runtime_common import cli_helpers, device
from modoforge_runtime_common import runtime as runtime_module
from modoforge_runtime_common.audit import write_request_audit
from modoforge_runtime_common.cli import make_common_parser, run_cli
from modoforge_runtime_common.environment import (
    MODOFORGE_HOME_ENV,
    MODOFORGE_MODELS_DIR_ENV,
    modoforge_home,
    modoforge_models_root,
    runtime_install_dir,
    third_party_root,
)
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.manifest import build_provider_manifest
from modoforge_runtime_common.media_tools import find_media_tool
from modoforge_runtime_common.model_scan import (
    ModelScanRule,
    build_models_manifest,
    scan_modelscope_cache_custom,
    scan_runtime_models,
)
from modoforge_runtime_common.params import (
    ParamSpec,
    register_arguments,
    resolve_request_value,
)
from modoforge_runtime_common.request import (
    assemble_provider_kwargs,
    build_request_bags,
)
from modoforge_runtime_common.runtime import (
    CommandParameter,
    CommandSpec,
    Runtime,
    RuntimeParameterSpec,
    create_runtime,
)
from modoforge_runtime_common.runtime_cli import RuntimeCLI


def _parser(func) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    command = parser.add_subparsers(dest="command", required=True).add_parser(
        "run", parents=[make_common_parser()],
    )
    command.set_defaults(func=func)
    return parser


def _runtime_spec() -> Runtime:
    params = {
        "provider": ParamSpec(
            key="provider", description="provider", request_sources=("top.provider",),
        ),
        "model": ParamSpec(
            key="model", description="model", request_sources=("top.model",),
            provider_arg="model",
        ),
        "audio": ParamSpec(
            key="audio", description="audio", request_sources=("top.audio",),
            provider_arg="audio",
        ),
        "segments": ParamSpec(
            key="segments", description="segments", request_sources=("top.segments",),
            provider_arg="segments",
        ),
    }
    commands = {
        "transcribe": CommandSpec(
            parameters=(
                CommandParameter("provider"),
                CommandParameter("model", True),
                CommandParameter("audio", True),
            ),
            defaults={"provider": "demo", "model": "org/model"},
            providers=(("asr", "demo"),),
        ),
    }
    return create_runtime(
        name="demo-runtime",
        package="modoforge_demo_runtime",
        description="demo runtime",
        providers=(
            {
                "provider": "demo", "kind": "asr", "default_model": "org/model",
                "supported_models": ({"id": "org/model", "voices": ({"speaker": "demo"},)},),
                "features": {
                    "primary": True,
                    "profiles": {"linux": ("cpu", "cuda")},
                },
            },
            {
                "provider": "aligner", "kind": "alignment",
                "default_model": "org/aligner",
                "supported_models": ({"id": "org/aligner"},),
            },
        ),
        params=params,
        commands=commands,
        model_domain="demo",
    )


def _model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        identity: ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda _model_id: None,
            cache_kinds=("huggingface",),
        )
        for identity in (("asr", "demo"), ("alignment", "aligner"))
    }


def _assembled_runtime(*, models=None, components=None, params=None) -> Runtime:
    model = {
        "id": "demo", "components": ("vae",),
        "component_options": {"transformer": {
            "parameters": ("model_precision",),
            "choices": (("int8", ("dit-int8",)), ("bf16", ("dit-bf16",))),
        }},
    }
    default_components = ({"id": "dit-int8", "size_gb": 7.3}, {"id": "dit-bf16"}, {"id": "vae"})
    return create_runtime(
        name="demo-runtime",
        package="modoforge_demo_runtime",
        description="demo runtime",
        providers=({
            "kind": "image-generation", "provider": "demo", "default_model": "demo",
            "supported_models": (model,) if models is None else models,
            "supported_components": default_components if components is None else components,
        },),
        params={"model-precision": ParamSpec(key="model-precision", description="precision")} if params is None else params,
        commands={},
    )


def test_environment_setup_is_inside_stderr_envelope_boundary(capsys) -> None:
    def configure() -> None:
        raise InvalidArgumentError("bad model root", reason="invalid_model_root")

    rc = run_cli(_parser(lambda _args: 0), ["run", "--envelope-error"], configure_environment=configure)

    captured = capsys.readouterr()
    assert rc == 20
    assert captured.out == ""
    assert json.loads(captured.err)["error"] == {
        "type": "invalid_argument",
        "reason": "invalid_model_root",
        "message": "bad model root",
        "hint": None,
    }


def test_environment_setup_uses_plain_stderr_without_envelope(capsys) -> None:
    def configure() -> None:
        raise InvalidArgumentError("bad root")

    rc = run_cli(_parser(lambda _args: 0), ["run"], configure_environment=configure)

    captured = capsys.readouterr()
    assert rc == 20
    assert captured.out == ""
    assert captured.err == "error: bad root\n"


def test_parse_kv_pairs_normalizes_keys_and_decodes_json_values() -> None:
    parsed = cli_helpers.parse_kv_pairs(
        ["top-k=2", "flag=true", "name=plain", "items=[1,2]"], label="--extra",
    )

    assert parsed == {"top_k": 2, "flag": True, "name": "plain", "items": [1, 2]}
    for bad in ("novalue", "=1", "1bad=1"):
        with pytest.raises(InvalidArgumentError, match="--extra"):
            cli_helpers.parse_kv_pairs([bad], label="--extra")


def test_torch_devices_handles_missing_and_namespace_torch(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    assert device.torch_devices() == (False, False)

    # Namespace/partial torch package without cuda or backends must not crash.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    assert device.torch_devices() == (False, False)

    full_torch = types.ModuleType("torch")
    full_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    full_torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: True),
    )
    monkeypatch.setitem(sys.modules, "torch", full_torch)
    assert device.torch_devices() == (True, True)


def test_resolve_device_honors_explicit_and_available_hardware(monkeypatch) -> None:
    monkeypatch.setattr(device, "torch_devices", lambda: (True, True))
    assert device.resolve_device("cpu") == "cpu"
    assert device.resolve_device("cuda:1") == "cuda:1"
    assert device.resolve_device("mps") == "mps"
    assert device.resolve_device(None) == "cuda"
    assert device.resolve_device("auto") == "cuda"

    monkeypatch.setattr(device, "torch_devices", lambda: (False, True))
    assert device.resolve_device(None) == "mps"
    with pytest.raises(RuntimeError, match="not available"):
        device.resolve_device("cuda")

    monkeypatch.setattr(device, "torch_devices", lambda: (False, False))
    assert device.resolve_device(None) == "cpu"
    with pytest.raises(ValueError, match="runtime supports: cuda"):
        device.resolve_device("cpu", {"cuda"})


def test_resolve_runtime_device_reports_invalid_argument(monkeypatch) -> None:
    monkeypatch.setattr(device, "available_device_families", lambda: frozenset({"cpu"}))

    assert device.resolve_runtime_device(None, {"cpu", "cuda"}) == "cpu"
    for requested in ("cuda", "mps"):
        with pytest.raises(InvalidArgumentError) as excinfo:
            device.resolve_runtime_device(requested, {"cpu", "cuda"})
        assert excinfo.value.reason == "device_unavailable"


def test_check_torch_cuda_distinguishes_live_gpu_cuda_wheel_and_cpu_wheel() -> None:
    live_gpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        version=types.SimpleNamespace(cuda="12.8"),
    )
    assert device.check_torch_cuda(live_gpu) == (True, None)
    assert device.check_torch_cuda(live_gpu, environment_only=True) == (True, None)

    cuda_wheel_no_gpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        version=types.SimpleNamespace(cuda="12.8"),
    )
    assert device.check_torch_cuda(cuda_wheel_no_gpu) == (False, "CUDA is not available")
    assert device.check_torch_cuda(cuda_wheel_no_gpu, environment_only=True) == (
        True,
        "CUDA 12.8 build; no GPU detected",
    )

    cpu_wheel = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        version=types.SimpleNamespace(cuda=None),
    )
    assert device.check_torch_cuda(cpu_wheel) == (False, "CUDA-enabled PyTorch is required")
    assert device.check_torch_cuda(cpu_wheel, environment_only=True) == (
        False,
        "CUDA-enabled PyTorch is required",
    )


def test_request_resolution_preserves_explicit_falsy_values() -> None:
    spec = ParamSpec(
        key="enabled", description="flag", default=True,
        request_sources=("top.enabled",), provider_arg="enabled",
    )
    bags = build_request_bags(
        top={"enabled": False}, modoforge={}, extra_inference_args={}, load_options=None,
    )

    assert resolve_request_value(spec, bags) is False


def test_request_assembly_filters_to_explicit_provider_signature() -> None:
    def provider(*, model: str, enabled: bool = True) -> None:
        return None

    params = {
        "model": ParamSpec(
            key="model", description="model", request_sources=("top.model",),
            provider_arg="model",
        ),
        "enabled": ParamSpec(
            key="enabled", description="enabled", request_sources=("top.enabled",),
            provider_arg="enabled",
        ),
        "unused": ParamSpec(
            key="unused", description="unused", request_sources=("top.unused",),
            provider_arg="unused",
        ),
    }
    bags = build_request_bags(
        top={"model": "demo", "enabled": False, "unused": "drop"},
        modoforge={}, extra_inference_args={}, load_options=None,
    )

    kwargs = assemble_provider_kwargs(
        params, bags, fixed={}, provider_signature=inspect.signature(provider).parameters,
    )

    assert kwargs == {"model": "demo", "enabled": False}


def test_provider_manifest_preserves_provider_metadata_without_models() -> None:
    providers = (
        {
            "provider": "demo",
            "kind": "asr",
            "default_model": "org/model",
            "features": {"word_timestamps": True},
            "supported_models": [{"id": "org/model"}],
        },
    )

    payload = build_provider_manifest(
        providers, "demo-runtime", kind="asr", provider="demo",
    )

    assert payload == {
        "runtime": "demo-runtime",
        "provider": "demo",
        "kind": "asr",
        "default_model": "org/model",
        "features": {"word_timestamps": True},
    }


@pytest.mark.parametrize("bad", [{}, []])
def test_provider_manifest_rejects_empty_provider_declarations(bad) -> None:
    with pytest.raises(ValueError, match="at least one provider"):
        build_provider_manifest(bad, "demo", kind="asr", provider="demo")


def test_modelscope_disk_scan_supports_current_snapshot_layout(tmp_path: Path) -> None:
    cache_root = tmp_path / "_cache"
    snapshot = cache_root / "modelscope" / "models" / "iic--SenseVoiceSmall" / "snapshots" / "master"
    snapshot.mkdir(parents=True)
    (snapshot / "model.pt").write_bytes(b"model")
    rule = ModelScanRule(
        domain_root=tmp_path,
        cache_root=cache_root,
        local_path_for=lambda _model_id: None,
        cache_kinds=("modelscope",),
    )

    result = scan_runtime_models(rule, ("iic/SenseVoiceSmall",))

    assert result.validated_paths == {"iic/SenseVoiceSmall": snapshot}
    assert scan_modelscope_cache_custom(cache_root / "modelscope") == {
        "iic/SenseVoiceSmall": snapshot,
    }


def test_build_models_manifest_scans_hf_cache_and_explicit_dir_precedence(tmp_path: Path) -> None:
    def seed_hf_cache(hub_dir: Path, repo_id: str) -> None:
        owner, name = repo_id.split("/", 1)
        snapshot = hub_dir / f"models--{owner}--{name.replace('/', '--')}" / "snapshots" / "main"
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "weights.bin").write_bytes(b"x")

    domain_root = tmp_path / "tts_demo"
    cache_root = domain_root / "_cache"
    hub = cache_root / "huggingface" / "hub"
    seed_hf_cache(hub, "Demo/Validated")
    seed_hf_cache(hub, "Demo/Custom")

    providers = (
        {
            "provider": "demo",
            "kind": "tts",
            "default_model": "Demo/Validated",
            "supported_models": (
                {"id": "Demo/Validated", "status": "supported", "license": "Apache-2.0"},
            ),
        },
    )
    cache_rule = ModelScanRule(
        domain_root=domain_root,
        cache_root=cache_root,
        local_path_for=lambda _id: None,
        cache_kinds=("huggingface",),
    )

    payload = build_models_manifest(
        runtime_name="tts-demo",
        providers=providers,
        rules={("tts", "demo"): cache_rule},
        kind="tts",
        provider="demo",
        models_root=tmp_path,
    )
    assert [m["id"] for m in payload["models"]] == ["Demo/Validated", "Demo/Custom"]
    validated, custom = payload["models"]
    assert validated["status"] == "validated"
    assert validated["downloaded"] is True
    assert validated["license"] == "Apache-2.0"
    assert validated["path"].startswith("tts_demo/_cache/huggingface/hub/")
    assert custom == {
        "id": "Demo/Custom",
        "downloaded": True,
        "path": validated["path"].replace("Validated", "Custom"),
        "source": "https://huggingface.co/Demo/Custom",
    }

    validated_only = build_models_manifest(
        runtime_name="tts-demo",
        providers=providers,
        rules={("tts", "demo"): cache_rule},
        kind="tts",
        provider="demo",
        include_validated=True,
        include_custom=False,
        models_root=tmp_path,
    )
    assert [m["id"] for m in validated_only["models"]] == ["Demo/Validated"]

    explicit = domain_root / "Validated"
    explicit.mkdir(parents=True)
    (explicit / "weights.bin").write_bytes(b"x")
    override_rule = ModelScanRule(
        domain_root=domain_root,
        cache_root=cache_root,
        local_path_for=lambda _id: explicit,
        cache_kinds=("huggingface",),
    )
    overridden = build_models_manifest(
        runtime_name="tts-demo",
        providers=providers,
        rules={("tts", "demo"): override_rule},
        kind="tts",
        provider="demo",
        include_custom=False,
        models_root=tmp_path,
    )
    assert overridden["models"][0]["path"] == "tts_demo/Validated"


def test_model_scan_keeps_distinct_custom_id_at_validated_path(tmp_path: Path) -> None:
    cache_root = tmp_path / "_cache"
    snapshot = (
        cache_root / "modelscope" / "models"
        / "OpenDataLab--PDF-Extract-Kit-1.0" / "snapshots" / "master"
    )
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"model")
    rule = ModelScanRule(
        domain_root=tmp_path,
        cache_root=cache_root,
        local_path_for=lambda model_id: snapshot if model_id == "pipeline" else None,
        cache_kinds=("modelscope",),
    )

    result = scan_runtime_models(rule, ("pipeline",))

    assert result.validated_paths == {"pipeline": snapshot}
    assert result.custom == {"OpenDataLab/PDF-Extract-Kit-1.0": snapshot}


def test_audit_respects_an_explicit_empty_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / "ambient"))
    monkeypatch.setenv("MODOFORGE_REQUEST_AUDIT", "1")

    disabled = write_request_audit(
        runtime_name="demo",
        payload={"command": "run"},
        env={"MODOFORGE_HOME": str(tmp_path / "explicit"), "MODOFORGE_REQUEST_AUDIT": "0"},
    )
    assert disabled is None
    assert not (tmp_path / "ambient" / "requests").exists()

    # An explicit empty dict must not fall back to os.environ (which points at ambient).
    monkeypatch.setattr("modoforge_runtime_common.audit.modoforge_home", lambda env: tmp_path / "fallback" if env == {} else tmp_path / "ambient")
    path = write_request_audit(runtime_name="demo", payload={"command": "run"}, env={})
    assert path is not None and path.is_relative_to(tmp_path / "fallback")
    assert not (tmp_path / "ambient" / "requests").exists()


def test_common_owns_modoforge_home_and_models_root_settings(tmp_path: Path) -> None:
    explicit_home = tmp_path / "home"
    explicit_models = tmp_path / "models"

    assert modoforge_home({MODOFORGE_HOME_ENV: str(explicit_home)}) == explicit_home
    assert modoforge_models_root({
        MODOFORGE_HOME_ENV: str(explicit_home),
        MODOFORGE_MODELS_DIR_ENV: str(explicit_models),
    }) == explicit_models
    assert modoforge_models_root({MODOFORGE_HOME_ENV: str(explicit_home)}) == explicit_home / "models"


def test_common_derives_runtime_install_and_third_party_environment_names(tmp_path: Path) -> None:
    install_dir = tmp_path / "runtime"
    checkout_dir = tmp_path / "sources"
    env = {
        "MODOFORGE_TTS_GPT_SOVITS_HOME": str(install_dir),
        "MODOFORGE_TTS_GPT_SOVITS_THIRD_PARTY": str(checkout_dir),
    }

    assert runtime_install_dir("tts-gpt-sovits", env) == install_dir
    assert third_party_root("tts-gpt-sovits", env) == checkout_dir
    assert third_party_root("tts-gpt-sovits", {
        "MODOFORGE_TTS_GPT_SOVITS_HOME": str(install_dir),
    }) == install_dir / "third_party"


def test_runtime_spec_registers_command_defaults_and_exposes_provider_params() -> None:
    runtime = _runtime_spec()
    parser = argparse.ArgumentParser()

    runtime.parameters.register_arguments(parser, "transcribe")
    args = parser.parse_args([
        "--model", "org/explicit-model", "--audio", "/tmp/input.wav",
    ])

    assert args.provider == "demo"
    assert args.model == "org/explicit-model"
    assert set(runtime.parameters.provider_param_specs("transcribe")) == {"model", "audio"}
    assert runtime.provider_names(kind="alignment") == ("aligner",)
    assert runtime.model_ids("asr", "demo") == ("org/model",)
    assert runtime.version == "0+unknown"
    assert runtime.package == "modoforge-demo-runtime"
    assert runtime.description == "demo runtime"


def test_repeatable_path_arguments_use_path_metavar() -> None:
    parser = argparse.ArgumentParser()
    register_arguments(
        parser,
        "process",
        params={
            "input": ParamSpec(
                key="input", description="input path", action="append",
                path_like_file=True,
            ),
            "param": ParamSpec(
                key="param", description="processor option", action="append",
            ),
        },
        command_args={"process": (("input", True), ("param", False))},
    )

    help_text = parser.format_help()
    assert "--input PATH" in help_text
    assert "--param KEY=VALUE" in help_text


def test_runtime_spec_builds_provider_manifest_without_parameter_catalogue() -> None:
    runtime = _runtime_spec()

    asr = runtime.build_provider_manifest(kind="asr", provider="demo")
    aligner = runtime.build_provider_manifest(kind="alignment", provider="aligner")

    assert "parameters" not in asr
    assert "parameters" not in aligner


def test_runtime_spec_deep_freezes_provider_metadata_and_defaults() -> None:
    runtime = _runtime_spec()

    with pytest.raises(TypeError):
        runtime.providers[0]["kind"] = "changed"
    with pytest.raises(TypeError):
        runtime.parameters.commands["transcribe"].defaults["model"] = "changed"


def test_runtime_resolves_paths_dynamically_without_creating_directories(
    tmp_path: Path, monkeypatch,
) -> None:
    runtime = _runtime_spec()
    models_a = tmp_path / "models-a"
    models_b = tmp_path / "models-b"
    install_dir = tmp_path / "runtime"
    third_party_dir = tmp_path / "sources"

    monkeypatch.setenv(MODOFORGE_MODELS_DIR_ENV, str(models_a))
    monkeypatch.setenv("MODOFORGE_DEMO_RUNTIME_HOME", str(install_dir))
    monkeypatch.setenv("MODOFORGE_DEMO_RUNTIME_THIRD_PARTY", str(third_party_dir))

    assert runtime.models_root == models_a / "demo"
    assert not runtime.models_root.exists()
    assert runtime.runtime_install_dir == install_dir
    assert runtime.third_party_root == third_party_dir

    monkeypatch.setenv(MODOFORGE_MODELS_DIR_ENV, str(models_b))
    assert runtime.models_root == models_b / "demo"


def test_create_runtime_derives_model_domain_from_name(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(MODOFORGE_MODELS_DIR_ENV, str(tmp_path))

    runtime = create_runtime(
        name="demo-runtime",
        package="modoforge_demo_runtime",
        description="demo runtime",
        providers=({
            "provider": "demo",
            "kind": "asr",
            "default_model": "org/model",
            "supported_models": ({"id": "org/model"},),
        },),
        params={},
        commands={},
    )

    assert runtime.model_domain == "demo_runtime"
    assert runtime.models_root == tmp_path / "demo_runtime"


def test_create_runtime_accepts_provider_without_models() -> None:
    runtime = create_runtime(
        name="logo-analysis",
        package="modoforge_logo_analysis_runtime",
        description="model-free logo analysis runtime",
        providers=({
            "provider": "opencv-logo",
            "kind": "logo-analysis",
            "features": {"template_detection": True},
        },),
        params={},
        commands={},
    )

    assert runtime.model_ids("logo-analysis", "opencv-logo") == ()
    assert runtime.build_provider_manifest(
        kind="logo-analysis", provider="opencv-logo",
    ) == {
        "runtime": "logo-analysis",
        "kind": "logo-analysis",
        "provider": "opencv-logo",
        "features": {"template_detection": True},
    }


def test_create_runtime_resolves_distribution_name_and_version(monkeypatch) -> None:
    monkeypatch.setattr(
        runtime_module.importlib_metadata,
        "packages_distributions",
        lambda: {"modoforge_demo_runtime": ["z-runtime", "Demo-Runtime"]},
    )
    monkeypatch.setattr(
        runtime_module.importlib_metadata,
        "version",
        lambda name: f"1.2.3:{name}",
    )

    runtime = _runtime_spec()

    assert runtime.package == "Demo-Runtime"
    assert runtime.version == "1.2.3:Demo-Runtime"


def test_runtime_spec_rejects_unknown_parameter_and_provider_references() -> None:
    with pytest.raises(ValueError, match="unknown parameters"):
        RuntimeParameterSpec(
            params={},
            commands={"run": CommandSpec(parameters=(CommandParameter("missing"),))},
        )

    parameters = RuntimeParameterSpec(
        params={},
        commands={
            "run": CommandSpec(
                parameters=(), providers=(("asr", "missing"),),
            ),
        },
    )
    with pytest.raises(ValueError, match="unknown providers"):
        Runtime(
            name="demo",
            package="modoforge-demo-runtime",
            version="1.0",
            description="demo runtime",
            providers=(
                {
                    "provider": "actual", "kind": "asr", "default_model": "org/model",
                    "supported_models": ({"id": "org/model"},),
                },
            ),
            parameters=parameters,
            model_domain="demo",
        )


def test_runtime_cli_registers_only_explicit_commands(capsys) -> None:
    runtime = _runtime_spec()
    cli = RuntimeCLI(runtime, prog="demo")
    cli.register_providers_list()
    cli.register_model_list(_model_scan_rules(runtime.models_root))

    with pytest.raises(SystemExit) as exc:
        cli.parser.parse_args(["doctor"])
    assert exc.value.code == 2
    capsys.readouterr()
    assert cli.run(["providers", "list"]) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [record["provider"] for record in records] == ["demo", "aligner"]
    assert set(records[0]) == {"provider", "kind", "models", "features"}
    assert records[0]["features"] == {
        "primary": True,
        "profiles": {"linux": ["cpu", "cuda"]},
    }


def test_runtime_cli_model_paths_are_relative_to_global_models_root(
    tmp_path: Path, capsys, monkeypatch,
) -> None:
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path / "models"))
    runtime = _runtime_spec()
    model_dir = runtime.models_root / "org--model"
    model_dir.mkdir(parents=True)
    (model_dir / "weights.bin").write_bytes(b"x")
    cli = RuntimeCLI(runtime, prog="demo")
    cli.register_model_list({
        ("asr", "demo"): ModelScanRule(
            domain_root=runtime.models_root,
            cache_root=runtime.models_root / "_cache",
            local_path_for=lambda _model_id: model_dir,
            cache_kinds=("huggingface",),
        ),
        ("alignment", "aligner"): ModelScanRule(
            domain_root=runtime.models_root,
            cache_root=runtime.models_root / "_cache",
            local_path_for=lambda _model_id: None,
            cache_kinds=("huggingface",),
        ),
    })

    assert cli.run([
        "models", "list", "--kind", "asr", "--provider", "demo", "--validated",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "asr"
    assert payload["models"][0]["path"] == "demo/org--model"
    assert payload["models"][0]["voices"] == [{"speaker": "demo"}]


def test_models_list_reports_components_and_derives_the_models_assembled_from_them(
    tmp_path: Path, capsys, monkeypatch,
) -> None:
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    runtime = _assembled_runtime()
    root = runtime.models_root
    cli = RuntimeCLI(runtime, prog="demo")
    cli.register_manifest_provider()
    cli.register_model_list({("image-generation", "demo"): ModelScanRule(
        domain_root=root, cache_root=root / "_cache",
        local_path_for=lambda component_id: root / component_id if (root / component_id).is_dir() else None,
    )})

    def listed() -> dict:
        assert cli.run(["models", "list"]) == 0
        return json.loads(capsys.readouterr().out)

    def download(component_id: str) -> None:
        (root / component_id).mkdir(parents=True)
        (root / component_id / "weights.bin").write_bytes(b"x")

    download("vae")
    payload = listed()
    assert [(item["id"], item["downloaded"]) for item in payload["components"]] == [
        ("dit-int8", False), ("dit-bf16", False), ("vae", True),
    ]
    assert payload["components"][0]["size_gb"] == 7.3
    assert "path" not in payload["components"][0]
    assert payload["components"][2]["path"] == "demo_runtime/vae"
    assert payload["models"][0]["downloaded"] is False
    assert "path" not in payload["models"][0]
    # Any row of a slot makes the model usable, not only the default one.
    download("dit-bf16")
    assert listed()["models"][0]["downloaded"] is True
    assert cli.run(["models", "list", "--custom"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "runtime": "demo-runtime", "kind": "image-generation", "provider": "demo", "models": [],
    }
    assert cli.run(["manifest", "provider"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == {"runtime", "kind", "provider", "default_model"}
    assert cli.run(["manifest", "provider", "--include-supported-models"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert [item["id"] for item in manifest["supported_components"]] == ["dit-int8", "dit-bf16", "vae"]
    assert manifest["supported_models"][0]["component_options"]["transformer"]["choices"][0] == ["int8", ["dit-int8"]]


@pytest.mark.parametrize(("overrides", "message"), [
    ({"components": ({"id": "vae"}, {"id": "vae"})}, "declares a component twice"),
    ({"components": ({"id": "dit-int8"}, {"id": "vae"})}, r"undeclared components: \['dit-bf16'\]"),
    ({"params": {}}, "declared parameter of one slot"),
    ({"models": ({"id": "demo", "component_options": {"transformer": {
        "parameters": ("model_precision",), "choices": (("int8",),),
    }}},)}, "one value per parameter"),
    ({"models": ({"id": "demo", "component_options": {"transformer": {
        "parameters": ("model_precision",), "choices": (("int8", ("dit-int8",)), ("int8", ("dit-bf16",))),
    }}},)}, "repeats a row of values"),
    ({"models": ({"id": "demo", "component_options": {
        "transformer": {"parameters": ("model_precision",), "choices": (("int8", ("dit-int8",)),)},
        "decoder": {"parameters": ("model_precision",), "choices": (("int8", ("vae",)),)},
    }},)}, "declared parameter of one slot"),
])
def test_runtime_rejects_inconsistent_component_options(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        _assembled_runtime(**overrides)


def test_runtime_allows_same_provider_name_under_different_kinds() -> None:
    runtime = create_runtime(
        name="demo-runtime",
        package="modoforge_demo_runtime",
        description="demo runtime",
        providers=(
            {
                "kind": "asr", "provider": "shared", "default_model": "org/asr",
                "supported_models": ({"id": "org/asr"},),
            },
            {
                "kind": "alignment", "provider": "shared",
                "default_model": "org/alignment",
                "supported_models": ({"id": "org/alignment"},),
            },
        ),
        params={},
        commands={},
    )

    assert runtime.model_ids("asr", "shared") == ("org/asr",)
    assert runtime.model_ids("alignment", "shared") == ("org/alignment",)


def test_runtime_rejects_duplicate_provider_identity() -> None:
    provider = {
        "kind": "asr", "provider": "duplicate", "default_model": "org/model",
        "supported_models": ({"id": "org/model"},),
    }

    with pytest.raises(ValueError, match="duplicate provider identity"):
        create_runtime(
            name="demo-runtime",
            package="modoforge_demo_runtime",
            description="demo runtime",
            providers=(provider, provider),
            params={},
            commands={},
        )


def test_single_provider_manifest_accepts_omitted_or_explicit_kind(capsys) -> None:
    runtime = create_runtime(
        name="single-runtime",
        package="modoforge_single_runtime",
        description="single runtime",
        providers=({
            "kind": "asr", "provider": "single", "default_model": "org/model",
            "supported_models": ({"id": "org/model"},),
        },),
        params={},
        commands={},
    )
    cli = RuntimeCLI(runtime, prog="single")
    cli.register_manifest_provider()

    assert cli.run(["manifest", "provider"]) == 0
    omitted = json.loads(capsys.readouterr().out)
    assert cli.run(["manifest", "provider", "--kind", "asr", "--provider", "single"]) == 0
    explicit = json.loads(capsys.readouterr().out)

    assert omitted == explicit
    assert explicit["kind"] == "asr"


def test_doctor_environment_only_preserves_check_failures() -> None:
    cli = RuntimeCLI(_runtime_spec(), prog="demo-cmd")
    cli.register_doctor((lambda args: 1,), environment_checks=(lambda args: 0,))
    assert cli.run(["doctor", "--environment-only"]) == 0
    assert cli.run(["doctor"]) == 1

    cli = RuntimeCLI(_runtime_spec(), prog="demo-cmd")
    cli.register_doctor((), environment_checks=(lambda args: 2,))
    assert cli.run(["doctor", "--environment-only"]) == 2


def test_runtime_cli_doctor_prints_common_header_and_runs_checks(capsys) -> None:
    runtime = _runtime_spec()
    calls: list[str] = []
    cli = RuntimeCLI(runtime, prog="demo-cmd")

    def first(args: argparse.Namespace) -> None:
        calls.append(args.command)
        print("first check")

    def second(args: argparse.Namespace) -> int:
        calls.append(args.command)
        print("second check")
        return 2

    cli.register_doctor((first, second))

    assert cli.run(["doctor"]) == 2
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "demo-cmd 0+unknown"
    assert lines[1].startswith(f"python {sys.version.split()[0]} on ")
    assert lines[2:] == ["first check", "second check"]
    assert calls == ["doctor", "doctor"]


def test_runtime_cli_default_manifest_install(tmp_path: Path) -> None:
    runtime = _runtime_spec()
    cli = RuntimeCLI(runtime, prog="demo")
    cli.register_manifest_provider()
    cli.register_manifest_install()
    source = tmp_path / "base.json"
    output = tmp_path / "installed.json"
    source.write_text('{"schemaVersion": 1}', encoding="utf-8")

    assert cli.run([
        "manifest", "install", "--input", str(source), "--output", str(output),
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schemaVersion"] == 1
    assert payload["modelsRoot"] == str(runtime.models_root)
    assert payload["runtime"] == {
        "name": "demo-runtime",
        "package": "modoforge-demo-runtime",
        "version": "0+unknown",
    }
    assert isinstance(payload["dependencies"], list)


def test_media_tool_discovery_rejects_unowned_executables(monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: f"/tools/{name}")

    assert find_media_tool("ffmpeg") == "/tools/ffmpeg"
    assert find_media_tool("ffprobe") == "/tools/ffprobe"
    with pytest.raises(ValueError, match="unsupported media tool"):
        find_media_tool("convert")
