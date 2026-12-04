"""Explicit command registry and parser builder for standalone runtimes."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Callable, Sequence
from typing import Optional, Protocol

from .cli import ConfigureEnvironment, PrepareArguments, make_common_parser, run_cli
from .component_command import make_component_model_commands
from .components import ComponentCatalog
from .lora_command import CatalogFactory, make_lora_commands
from .manifest_command import (
    make_install_manifest_command,
    make_models_list_command,
    make_provider_manifest_command,
)
from .model_scan import ModelScanRule
from .runtime import ProviderIdentity, Runtime


AddArguments = Callable[[argparse.ArgumentParser], None]
RunCommand = Callable[[argparse.Namespace], int]
DoctorCheck = Callable[[argparse.Namespace], Optional[int]]


class CommandHandler(Protocol):
    """Structural command-module contract accepted by explicit registries."""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None: ...

    def run(self, args: argparse.Namespace) -> int: ...


class RuntimeCLI:
    """Build a runtime CLI only from commands explicitly registered by its owner."""

    def __init__(
        self,
        runtime: Runtime,
        *,
        prog: str,
        configure_environment: ConfigureEnvironment | None = None,
        prepare_arguments: PrepareArguments | None = None,
    ) -> None:
        self.runtime = runtime
        self.configure_environment = configure_environment
        self.prepare_arguments = prepare_arguments
        self.parser = argparse.ArgumentParser(
            prog=prog,
            description=runtime.description,
        )
        self.parser.add_argument(
            "--version", action="version", version=runtime.version,
        )
        self._common = make_common_parser()
        self._commands = self.parser.add_subparsers(dest="command", required=True)
        self._registered: set[tuple[str, ...]] = set()

    def register_command(
        self,
        name: str,
        *,
        add_arguments: AddArguments,
        run: RunCommand,
        help: str,
    ) -> None:
        """Register one custom top-level command."""
        parser = self._add_leaf(self._commands, (name,), name, help)
        add_arguments(parser)
        parser.set_defaults(func=run)

    def register_doctor(
        self,
        checks: Sequence[DoctorCheck],
    ) -> None:
        self.register_command(
            "doctor", add_arguments=lambda _parser: None,
            run=lambda args: self._run_doctor(args, checks),
            help="health-check the runtime",
        )

    def register_manifest_provider(self) -> None:
        """Register the common ``manifest provider`` command."""
        group = self._group(
            "manifest", help="provider and installation manifest commands",
            dest="manifest_command",
        )
        add_arguments, run = make_provider_manifest_command(self.runtime)
        parser = self._add_leaf(
            group, ("manifest", "provider"), "provider",
            "emit provider/runtime metadata as JSON",
        )
        add_arguments(parser)
        parser.set_defaults(func=run)

    def register_manifest_install(self) -> None:
        """Register the common ``manifest install`` command."""
        group = self._group(
            "manifest", help="provider and installation manifest commands",
            dest="manifest_command",
        )
        add_arguments, run = make_install_manifest_command(self.runtime)
        parser = self._add_leaf(
            group, ("manifest", "install"), "install",
            "write installed runtime manifest metadata",
        )
        add_arguments(parser)
        parser.set_defaults(func=run)

    def register_providers_list(self) -> None:
        """Register the common NDJSON provider catalogue."""
        group = self._group(
            "providers", help="provider inspection commands",
            dest="providers_command",
        )
        parser = self._add_leaf(
            group, ("providers", "list"), "list", "list supported providers",
        )
        parser.set_defaults(func=self._run_providers_list)

    def register_model_list(
        self,
        rules: dict[ProviderIdentity, ModelScanRule],
    ) -> None:
        """Register the common local model-state command."""
        group = self._group(
            "models", help="model lifecycle commands", dest="models_command",
        )
        add_arguments, run = make_models_list_command(
            self.runtime, self._validate_model_scan_rules(rules),
        )
        parser = self._add_leaf(
            group, ("models", "list"), "list", "list provider models and local state",
        )
        add_arguments(parser)
        parser.set_defaults(func=run)

    def register_model_pull(
        self,
        command: CommandHandler,
    ) -> None:
        group = self._group(
            "models", help="model lifecycle commands", dest="models_command",
        )
        parser = self._add_leaf(
            group, ("models", "pull"), "pull", "download a model",
        )
        command.add_arguments(parser)
        parser.set_defaults(func=command.run)

    def register_model_prefetch(
        self,
        command: CommandHandler,
    ) -> None:
        group = self._group(
            "models", help="model lifecycle commands", dest="models_command",
        )
        parser = self._add_leaf(
            group, ("models", "prefetch"), "prefetch",
            "download supported models for one or more providers",
        )
        command.add_arguments(parser)
        parser.set_defaults(func=command.run)

    def register_model_subcommand(
        self,
        name: str,
        command: CommandHandler,
        *,
        help: str,
    ) -> None:
        """Register a runtime-specific ``models <name>`` leaf beside the standard ones."""
        group = self._group(
            "models", help="model lifecycle commands", dest="models_command",
        )
        parser = self._add_leaf(group, ("models", name), name, help)
        command.add_arguments(parser)
        parser.set_defaults(func=command.run)

    def register_component_models(self, catalog: ComponentCatalog) -> None:
        """Register ``models pull`` and ``models prefetch`` for models assembled from a component catalogue."""
        group = self._group(
            "models", help="model lifecycle commands", dest="models_command",
        )
        for name, (help_text, add_arguments, run) in make_component_model_commands(
            self.runtime, catalog,
        ).items():
            parser = self._add_leaf(group, ("models", name), name, help_text)
            add_arguments(parser)
            parser.set_defaults(func=run)

    def register_loras(self, catalog_factory: CatalogFactory) -> None:
        """Register the common ``loras`` lifecycle group over a LoRA catalogue."""
        group = self._group(
            "loras", help="LoRA asset lifecycle commands", dest="loras_command",
        )
        for name, (help_text, add_arguments, run) in make_lora_commands(
            self.runtime, catalog_factory,
        ).items():
            parser = self._add_leaf(group, ("loras", name), name, help_text)
            add_arguments(parser)
            parser.set_defaults(func=run)

    def run(self, argv: Sequence[str] | None = None) -> int:
        """Execute this explicitly assembled registry through the common boundary."""
        return run_cli(
            self.parser,
            argv,
            configure_environment=self.configure_environment,
            prepare_arguments=self.prepare_arguments,
        )

    def _group(
        self,
        name: str,
        *,
        help: str,
        dest: str,
    ) -> argparse._SubParsersAction:
        attribute = f"_{name}_subcommands"
        existing = getattr(self, attribute, None)
        if existing is not None:
            return existing
        self._claim((name,))
        parser = self._commands.add_parser(name, help=help)
        subcommands = parser.add_subparsers(dest=dest, required=True)
        setattr(self, attribute, subcommands)
        return subcommands

    def _add_leaf(
        self,
        parent: argparse._SubParsersAction,
        path: tuple[str, ...],
        name: str,
        help: str,
    ) -> argparse.ArgumentParser:
        self._claim(path)
        return parent.add_parser(name, parents=[self._common], help=help)

    def _claim(self, path: tuple[str, ...]) -> None:
        if path in self._registered:
            raise ValueError(f"runtime CLI command already registered: {' '.join(path)}")
        self._registered.add(path)

    def _validate_model_scan_rules(
        self,
        rules: dict[ProviderIdentity, ModelScanRule],
    ) -> dict[ProviderIdentity, ModelScanRule]:
        provider_identities = set(self.runtime.provider_identities())
        missing = provider_identities - rules.keys()
        unknown = rules.keys() - provider_identities
        if missing or unknown:
            raise ValueError(
                "model scan rule providers do not match runtime providers: "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        return dict(rules)

    def _run_doctor(
        self,
        args: argparse.Namespace,
        checks: Sequence[DoctorCheck],
    ) -> int:
        print(f"{self.parser.prog} {self.runtime.version}")
        print(f"python {sys.version.split()[0]} on {platform.platform()}")
        result = 0
        for check in checks:
            check_result = check(args)
            if result == 0 and check_result:
                result = check_result
        return result

    def _run_providers_list(
        self,
        _args: argparse.Namespace,
    ) -> int:
        for metadata in self.runtime.providers:
            kind = str(metadata["kind"])
            provider = str(metadata["provider"])
            provider_metadata = self.runtime.provider_metadata_dict(kind, provider)
            record = {
                "kind": kind,
                "provider": provider,
                "models": list(self.runtime.model_ids(kind, provider)),
                "features": provider_metadata.get("features", {}),
            }
            sys.stdout.write(json.dumps(record, ensure_ascii=False) + "\n")
        return 0


__all__ = ["CommandHandler", "DoctorCheck", "RuntimeCLI"]
