from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import modoforge_runtime_protocol
from modoforge_runtime_common.cli import make_common_parser
from modoforge_runtime_common.manifest_command import make_models_list_command
from modoforge_runtime_protocol.commands import (
    DOCTOR, ENVELOPE_ERROR_FLAG, MODELS_LIST, MODELS_PREFETCH, MODELS_PULL, SERVER_RUN, Command, Flag,
)


def test_argv_follows_declaration_order_and_omits_unset_flags() -> None:
    assert DOCTOR.argv() == ["doctor"]
    assert MODELS_PULL.argv(model="org/model", provider="demo") == [
        "models", "pull", "--provider", "demo", "--model", "org/model",
    ]
    assert MODELS_LIST.argv(provider="demo", kind="asr", validated=True, custom=False) == [
        "models", "list", "--provider", "demo", "--kind", "asr", "--validated",
    ]
    assert MODELS_PREFETCH.argv(provider="demo", kind="asr", all=True) == [
        "models", "prefetch", "--kind", "asr", "--provider", "demo", "--all",
    ]
    assert MODELS_PREFETCH.argv(all=False) == ["models", "prefetch"]


def test_model_downloads_name_a_model_and_no_device() -> None:
    with pytest.raises(ValueError, match="requires --model"):
        MODELS_PULL.argv(provider="demo")
    for command in (MODELS_PULL, MODELS_PREFETCH):
        with pytest.raises(ValueError, match="has no flag for: device"):
            command.argv(model="org/model", device="cpu")


def test_argv_writes_values_as_text() -> None:
    args = SERVER_RUN.argv(
        provider="demo", model="org/model", batch_size=2, transport="tcp",
        state_file=Path("/run/state.json"), parent_pid=42, host="127.0.0.1", port=0,
    )

    assert args == [
        "server", "run", "--provider", "demo", "--model", "org/model", "--batch-size", "2",
        "--transport", "tcp", "--state-file", "/run/state.json", "--parent-pid", "42",
        "--host", "127.0.0.1", "--port", "0",
    ]


def test_argv_rejects_undeclared_and_missing_required_flags() -> None:
    command = Command(("demo",), (Flag("--state-file", required=True),))

    with pytest.raises(ValueError, match="has no flag for: output"):
        command.argv(state_file="state.json", output="x")
    with pytest.raises(ValueError, match="requires --state-file"):
        command.argv()


def test_argv_places_the_envelope_flag_after_the_subcommand() -> None:
    assert MODELS_PULL.argv(envelope_error=True, model="org/model") == [
        "models", "pull", ENVELOPE_ERROR_FLAG, "--model", "org/model",
    ]


def test_models_list_declaration_matches_the_runtime_parser() -> None:
    runtime = SimpleNamespace(provider_identities=lambda: (("asr", "demo"), ("vad", "demo")))
    parser = argparse.ArgumentParser(parents=[make_common_parser()])
    make_models_list_command(runtime, {}).add_arguments(parser)
    argv = MODELS_LIST.argv(provider="demo", kind="vad", validated=True, custom=True)

    args = parser.parse_args([*argv[len(MODELS_LIST.path):], ENVELOPE_ERROR_FLAG])

    assert (args.provider, args.kind, args.validated, args.custom) == ("demo", "vad", True, True)
    assert args.envelope_error is True


def test_protocol_sources_use_python_3_8_syntax() -> None:
    root = Path(modoforge_runtime_protocol.__file__).parent
    for path in sorted(root.rglob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 8))


def test_protocol_sources_import_only_the_standard_library() -> None:
    root = Path(modoforge_runtime_protocol.__file__).parent
    imported = set()
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names | {"modoforge_runtime_protocol"}
