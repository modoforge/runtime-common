"""Contract tests for commands registered from their protocol declaration and the model downloads built on it."""

from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import pytest

from modoforge_runtime_common import manifest_command, model_command, runtime_cli
from modoforge_runtime_common.command_arguments import (
    add_command_arguments,
    provider_identity_options,
)
from modoforge_runtime_common.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_runtime_common.model_scan import ModelScanRule
from modoforge_runtime_common.runtime import create_runtime
from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_runtime_protocol.commands import (
    MODELS_PREFETCH,
    MODELS_PULL,
    Command,
    Flag,
)


def _provider(kind: str, provider: str, default: str | None, *models: str) -> dict:
    declared = {} if default is None else {
        "default_model": default, "supported_models": tuple({"id": model} for model in models),
    }
    return {"kind": kind, "provider": provider, **declared}


BASE = (
    _provider("asr", "alpha", "a-default", "a-extra", "a-default"),
    _provider("vad", "alpha", "v-default", "v-default"),
    _provider("asr", "beta", "b-default", "b-default"),
)
WITHOUT_VAD_MODELS = (BASE[0], _provider("vad", "alpha", None), BASE[2])
SOLE = (BASE[2],)


def _runtime(providers=BASE):
    return create_runtime(
        name="demo-runtime", package="modoforge_demo_runtime", description="demo runtime",
        providers=providers, params={}, commands={},
    )


def _cli(providers=BASE, fail_on: int | None = None, error: Exception | None = None):
    calls: list[tuple[str, str, str]] = []

    def download(request: model_command.ModelDownload) -> None:
        calls.append((request.kind, request.provider, request.model))
        if fail_on is not None and len(calls) == fail_on:
            assert error is not None
            raise error
        request.progress(f"stored {request.model}")

    cli = RuntimeCLI(_runtime(providers), prog="demo")
    cli.register_model_downloads(download)
    return cli, calls


def _envelope(capsys) -> dict:
    return json.loads(capsys.readouterr().err)["error"]


DEMO = Command(("demo", "run"), (Flag("--name", required=True), Flag("--tag"), Flag("--fast", switch=True)))


def test_arguments_take_their_structure_from_the_declaration() -> None:
    parser = argparse.ArgumentParser()
    add_command_arguments(parser, DEMO, tag={"choices": ("a", "b"), "default": "a"})

    args = parser.parse_args(["--name", "x", "--fast"])
    assert (args.name, args.tag, args.fast) == ("x", "a", True)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--fast"])
    assert exc.value.code == 2

    optional = argparse.ArgumentParser()
    add_command_arguments(optional, DEMO, name={"required": False})
    assert optional.parse_args([]).name is None


@pytest.mark.parametrize(("key", "keyword"), [
    ("name", "action"), ("name", "nargs"), ("name", "dest"), ("name", "type"), ("name", "const"),
    ("name", "metavar"), ("fast", "choices"), ("fast", "required"), ("fast", "default"), ("fast", "action"),
    ("undeclared", "help"),
])
def test_arguments_cannot_restructure_or_extend_the_declaration(key: str, keyword: str) -> None:
    with pytest.raises(ValueError):
        add_command_arguments(argparse.ArgumentParser(), DEMO, **{key: {keyword: None}})


def test_identity_options_infer_a_sole_provider_and_filter_without_requiring() -> None:
    sole = provider_identity_options(_runtime(SOLE), select_one=True)
    assert (sole["kind"]["required"], sole["kind"]["default"], sole["provider"]["default"]) == (False, "asr", "beta")

    several = provider_identity_options(_runtime(), select_one=True)
    assert several["kind"]["required"] and several["provider"]["required"]
    assert (several["kind"]["choices"], several["provider"]["choices"]) == (["asr", "vad"], ["alpha", "beta"])

    filters = provider_identity_options(_runtime(), select_one=False)
    assert all(set(option) == {"choices", "help"} for option in filters.values())


def _replacement(command: Command) -> Command:
    return Command(("models", "fetch"), (
        *command.flags, Flag("--sentinel", switch=True), Flag("--required-sentinel", required=True),
    ))


def _scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("asr", "beta"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda _model_id: None,
        ),
    }


@pytest.mark.parametrize(("module", "name", "register", "arguments"), [
    (manifest_command, "MODELS_LIST", lambda cli: cli.register_model_list(_scan_rules(cli.runtime.models_root)), []),
    (model_command, "MODELS_PULL", lambda cli: cli.register_model_downloads(lambda request: None), ["--model", "m"]),
    (model_command, "MODELS_PREFETCH", lambda cli: cli.register_model_downloads(lambda request: None), []),
])
def test_generated_commands_follow_a_changed_declaration(monkeypatch, module, name, register, arguments) -> None:
    declared = getattr(module, name)
    monkeypatch.setattr(module, name, _replacement(declared))
    cli = RuntimeCLI(_runtime(SOLE), prog="demo")
    register(cli)

    args = cli.parser.parse_args(["models", "fetch", *arguments, "--required-sentinel", "x", "--sentinel"])
    assert args.sentinel is True
    for rejected in (["models", "fetch", *arguments], ["models", declared.path[1], *arguments]):
        with pytest.raises(SystemExit) as exit_info:
            cli.parser.parse_args(rejected)
        assert exit_info.value.code == 2


@pytest.mark.parametrize(("name", "register"), [("MODELS_PULL", "register_model_pull"), ("MODELS_PREFETCH", "register_model_prefetch")])
def test_runtime_supplied_commands_run_under_the_declared_path(monkeypatch, name: str, register: str) -> None:
    calls: list[str] = []
    handler = types.SimpleNamespace(
        add_arguments=lambda parser: parser.add_argument("--custom", required=True),
        run=lambda args: calls.append(args.custom) or 0,
    )
    cli = RuntimeCLI(_runtime(SOLE), prog="demo")
    getattr(cli, register)(handler)
    assert cli.run([*getattr(runtime_cli, name).path, "--custom", "x"]) == 0
    assert calls == ["x"]
    with pytest.raises(ValueError, match="already registered"):
        getattr(cli, register)(handler)

    monkeypatch.setattr(runtime_cli, name, Command(("models", "fetch")))
    moved = RuntimeCLI(_runtime(SOLE), prog="demo")
    getattr(moved, register)(handler)
    assert moved.run(["models", "fetch", "--custom", "y"]) == 0
    assert calls == ["x", "y"]


def test_a_command_outside_the_known_groups_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(runtime_cli, "MODELS_PULL", Command(("nope", "run")))
    cli = RuntimeCLI(_runtime(SOLE), prog="demo")
    handler = types.SimpleNamespace(add_arguments=lambda _p: None, run=lambda _a: 0)
    with pytest.raises(ValueError, match="no command group"):
        cli.register_model_pull(handler)


def test_download_commands_reject_undeclared_flags() -> None:
    cli, _calls = _cli()
    for bad_argv in (
        ["models", "pull", "--kind", "asr", "--provider", "beta", "--model", "b-default", "--device", "cpu"],
        ["models", "prefetch", "--device", "cpu"],
        ["models", "prefetch", "--model", "b-default"],
    ):
        with pytest.raises(SystemExit) as exit_info:
            cli.parser.parse_args(bad_argv)
        assert exit_info.value.code == 2


def test_pull_downloads_the_selected_model_of_the_selected_provider(capsys) -> None:
    cli, calls = _cli()
    arguments = MODELS_PULL.argv(kind="asr", provider="beta", model="b-default")

    assert cli.run(arguments) == 0
    assert calls == [("asr", "beta", "b-default")]
    assert not hasattr(cli.parser.parse_args(arguments), "device")
    lines = capsys.readouterr().out.splitlines()
    assert "  providers asr:beta" in lines
    assert "[1/1] beta" in lines
    assert "  detail   stored b-default" in lines
    assert any(line.startswith("  status   OK ready") for line in lines)


def test_pull_rejects_what_the_runtime_does_not_declare(capsys) -> None:
    cli, calls = _cli()

    assert cli.run(["models", "pull", "--envelope-error", "--kind", "asr", "--provider", "beta", "--model", "nope"]) == 20
    assert _envelope(capsys)["reason"] == "unsupported_model"
    assert cli.run(["models", "pull", "--envelope-error", "--kind", "vad", "--provider", "beta", "--model", "b-default"]) == 20
    assert _envelope(capsys)["reason"] == "unknown_provider"
    for usage_error in (["--model", "b-default"], ["--kind", "asr", "--provider", "beta"]):
        with pytest.raises(SystemExit) as exit_info:
            cli.run(["models", "pull", *usage_error])
        assert exit_info.value.code == 2
    assert calls == []


@pytest.mark.parametrize(("arguments", "expected"), [
    ({}, [("asr", "alpha", "a-default"), ("vad", "alpha", "v-default"), ("asr", "beta", "b-default")]),
    ({"all": True}, [
        ("asr", "alpha", "a-extra"), ("asr", "alpha", "a-default"),
        ("vad", "alpha", "v-default"), ("asr", "beta", "b-default"),
    ]),
    ({"kind": "asr"}, [("asr", "alpha", "a-default"), ("asr", "beta", "b-default")]),
    ({"provider": "alpha"}, [("asr", "alpha", "a-default"), ("vad", "alpha", "v-default")]),
    ({"kind": "asr", "provider": "beta"}, [("asr", "beta", "b-default")]),
])
def test_prefetch_downloads_the_default_or_every_model_of_the_selected_providers(arguments, expected, capsys) -> None:
    cli, calls = _cli()

    assert cli.run(MODELS_PREFETCH.argv(**arguments)) == 0
    assert calls == expected
    lines = capsys.readouterr().out.splitlines()
    assert f"  models    {len(expected)}" in lines
    assert [line for line in lines if line.startswith("[")] == [
        f"[{index}/{len(expected)}] {provider}" for index, (_kind, provider, _model) in enumerate(expected, start=1)
    ]
    if not arguments:
        assert "  providers asr:alpha, vad:alpha, asr:beta" in lines


def test_prefetch_rejects_an_unknown_selection_before_downloading(capsys) -> None:
    cli, calls = _cli()

    for unknown in (["--kind", "nope"], ["--provider", "nope"]):
        with pytest.raises(SystemExit) as exit_info:
            cli.run(["models", "prefetch", *unknown])
        assert exit_info.value.code == 2
    capsys.readouterr()
    assert cli.run(["models", "prefetch", "--envelope-error", "--kind", "vad", "--provider", "beta"]) == 20
    assert _envelope(capsys)["reason"] == "unknown_provider"
    assert calls == []


def test_prefetch_validates_every_default_before_the_first_download(capsys) -> None:
    cli, calls = _cli((BASE[0], _provider("vad", "alpha", "missing", "v-default")))

    assert cli.run(["models", "prefetch", "--envelope-error"]) == 20
    assert _envelope(capsys)["reason"] == "unsupported_model"
    assert calls == []


def test_prefetch_skips_a_provider_without_models(capsys) -> None:
    cli, calls = _cli(WITHOUT_VAD_MODELS)

    assert cli.run(["models", "prefetch"]) == 0
    assert calls == [("asr", "alpha", "a-default"), ("asr", "beta", "b-default")]
    lines = capsys.readouterr().out.splitlines()
    assert "  providers asr:alpha, vad:alpha, asr:beta" in lines
    assert "  models    2" in lines
    assert [line for line in lines if line.startswith(("[", "SKIP"))] == [
        "[1/2] alpha", "SKIP alpha  no models declared", "[2/2] beta",
    ]


@pytest.mark.parametrize(("providers", "arguments"), [
    (WITHOUT_VAD_MODELS, ["--kind", "vad"]),
    (tuple(_provider(kind, provider, None) for kind, provider in (("asr", "alpha"), ("vad", "alpha"))), ["--all"]),
])
def test_prefetch_with_nothing_to_download_succeeds(providers, arguments, capsys) -> None:
    cli, calls = _cli(providers)

    assert cli.run(["models", "prefetch", *arguments]) == 0
    assert calls == []
    lines = capsys.readouterr().out.splitlines()
    assert "  models    0" in lines
    assert not [line for line in lines if line.startswith("[")]


@pytest.mark.parametrize("selection", [[], ["--provider", "alpha"]])
@pytest.mark.parametrize(("error", "exit_code"), [
    (MissingDependencyError("extra is absent", reason="absent_extra"), 10),
    (ProviderExecutionError("download broke", reason="broken_download"), 30),
    (RuntimeError("unexpected failure"), 2),
])
def test_prefetch_stops_at_the_first_failed_download(selection, error, exit_code, capsys) -> None:
    cli, calls = _cli(fail_on=2, error=error)

    assert cli.run(["models", "prefetch", "--envelope-error", "--all", *selection]) == exit_code
    assert calls == [("asr", "alpha", "a-extra"), ("asr", "alpha", "a-default")]
    captured = capsys.readouterr()
    if exit_code == 2:
        assert "Traceback" in captured.err
        assert "unexpected failure" in captured.err
    else:
        envelope = json.loads(captured.err)["error"]
        assert (envelope["reason"], envelope["message"]) == (error.reason, str(error))
