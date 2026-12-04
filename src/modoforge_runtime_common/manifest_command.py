"""Generic manifest and model-list command factories."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

from modoforge_runtime_protocol.commands import MODELS_LIST

from .command_arguments import DeclaredCommand, add_command_arguments, provider_identity_options
from .errors import InvalidArgumentError
from .model_scan import ModelScanRule, build_models_manifest
from .runtime import ProviderIdentity, Runtime


def emit_json(payload: Mapping[str, Any]) -> int:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2))
    sys.stdout.write("\n")
    return 0


def add_install_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the standard installed-manifest input and output paths."""
    parser.add_argument("--input", required=True, help="base manifest JSON input path")
    parser.add_argument("--output", required=True, help="manifest JSON output path")


def run_manifest_install(runtime: Runtime, args: argparse.Namespace) -> int:
    """Write installed runtime metadata into a base manifest JSON object."""
    input_path = Path(args.input)
    output = Path(args.output)
    if not input_path.is_file():
        raise InvalidArgumentError(
            f"install manifest input does not exist: {input_path}",
            reason="manifest_input_missing",
        )
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InvalidArgumentError(
            f"install manifest input is not valid UTF-8 JSON: {input_path}: {exc}",
            reason="manifest_input_invalid",
        ) from exc
    if not isinstance(payload, dict):
        raise InvalidArgumentError(
            f"install manifest input must be a JSON object: {input_path}",
            reason="manifest_input_invalid",
        )
    payload.update({
        "modelsRoot": str(runtime.models_root),
        "runtime": {
            "name": runtime.name,
            "package": runtime.package,
            "version": runtime.version,
        },
        "dependencies": _dependencies(),
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


def make_provider_manifest_command(
    runtime: Runtime,
) -> tuple[Callable[[argparse.ArgumentParser], None], Callable[[argparse.Namespace], int]]:
    """Return ``(add_arguments, run)`` for ``manifest provider``."""
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        add_provider_identity_arguments(parser, runtime)
        parser.add_argument(
            "--include-supported-models",
            action="store_true",
            help="include the provider's static supported_models list",
        )

    def run(args: argparse.Namespace) -> int:
        kind, provider = runtime.resolve_provider(
            kind=args.kind, provider=args.provider,
        )
        return emit_json(
            runtime.build_provider_manifest(
                kind=kind,
                provider=provider,
                include_supported_models=args.include_supported_models,
            )
        )

    return add_arguments, run


def make_install_manifest_command(
    runtime: Runtime,
) -> tuple[Callable[[argparse.ArgumentParser], None], Callable[[argparse.Namespace], int]]:
    """Return ``(add_arguments, run)`` for ``manifest install``."""
    def run(args: argparse.Namespace) -> int:
        return run_manifest_install(runtime, args)

    return add_install_arguments, run


def make_models_list_command(
    runtime: Runtime,
    rules: Mapping[ProviderIdentity, ModelScanRule],
) -> DeclaredCommand:
    """Return the ``models list`` command."""
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        add_command_arguments(
            parser, MODELS_LIST,
            **provider_identity_options(runtime, select_one=True),
            custom={"help": "include only locally discovered models outside the validated manifest"},
            validated={"help": "include only models declared in the runtime's validated manifest"},
        )

    def run_models(args: argparse.Namespace) -> int:
        kind, provider = runtime.resolve_provider(
            kind=args.kind, provider=args.provider,
        )
        include_validated = args.validated or not args.custom
        include_custom = args.custom or not args.validated
        return emit_json(
            build_models_manifest(
                runtime_name=runtime.name,
                providers=runtime.providers,
                rules=rules,
                kind=kind,
                provider=provider,
                include_validated=include_validated,
                include_custom=include_custom,
                models_root=runtime.models_root.parent,
            )
        )

    return DeclaredCommand(
        MODELS_LIST, "list provider models and local state", add_arguments, run_models,
    )


def add_provider_identity_arguments(
    parser: argparse.ArgumentParser,
    runtime: Runtime,
) -> None:
    """Register explicit kind/provider selection, inferring only a sole identity."""
    for key, option in provider_identity_options(runtime, select_one=True).items():
        parser.add_argument(MODELS_LIST.flag(key), **option)


def _dependencies() -> list[str]:
    rows = [
        f"{name}=={distribution.version}"
        for distribution in metadata.distributions()
        if (name := distribution.metadata.get("Name"))
    ]
    return sorted(rows, key=str.lower)


__all__ = [
    "add_install_arguments", "add_provider_identity_arguments", "emit_json", "make_install_manifest_command",
    "make_models_list_command", "make_provider_manifest_command",
    "run_manifest_install",
]
