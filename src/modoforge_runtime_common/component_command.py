"""``models pull`` and ``models prefetch`` for a runtime whose models are assembled from components."""

from __future__ import annotations

import argparse

from modoforge_runtime_protocol.commands import MODELS_PULL

from .command_arguments import (
    DeclaredCommand,
    add_command_arguments,
    provider_identity_options,
)
from .components import ComponentCatalog
from .errors import InvalidArgumentError
from .model_command import ModelDownload, make_prefetch_command, require_model
from .model_download_output import ModelDownloadReporter
from .params import dest_of
from .runtime import Runtime

# The runtime declares its component options as the parameters of this command.
PULL_COMMAND = "models-pull"


def make_component_model_commands(runtime: Runtime, catalog: ComponentCatalog) -> tuple[DeclaredCommand, ...]:
    """Return the download subcommands of ``models``."""

    def add_pull(parser: argparse.ArgumentParser) -> None:
        # Beyond the standard flags a model need not be named: components can be pulled by id.
        add_command_arguments(
            parser, MODELS_PULL,
            **provider_identity_options(runtime, select_one=True),
            model={"required": False, "help": "model whose components to download"},
        )
        runtime.parameters.register_arguments(parser, PULL_COMMAND)
        parser.add_argument(
            "--component", action="append", default=[], choices=tuple(catalog.components),
            help="component to download by id (repeatable)",
        )

    def run_pull(args: argparse.Namespace) -> int:
        kind, provider = runtime.resolve_provider(kind=args.kind, provider=args.provider)
        component_options = {
            dest_of(parameter.key): getattr(args, dest_of(parameter.key))
            for parameter in runtime.parameters.command(PULL_COMMAND).parameters
        }
        wanted = list(args.component)
        if args.model is None:
            if any(value is not None for value in component_options.values()):
                raise InvalidArgumentError("component options select a model's weights; pass --model", reason="model_required")
            if not wanted:
                raise InvalidArgumentError("pass --model and/or --component", reason="model_required")
        else:
            require_model(runtime, (kind, provider), args.model)
            wanted = [*catalog.select(args.model, component_options)[1].values(), *wanted]
        reporter = ModelDownloadReporter(
            runtime=runtime.name, action="pull", providers=[f"{kind}:{provider}"], total=1,
        )
        reporter.header()
        span = reporter.start(index=1, provider=provider, model=args.model or ",".join(args.component))
        _pull(catalog, wanted, lambda message: reporter.progress(span, message))
        reporter.done(span)
        return 0

    def download_default_options(request: ModelDownload) -> None:
        _pull(catalog, catalog.select(request.model, {})[1].values(), request.progress)

    return (
        DeclaredCommand(MODELS_PULL, "download a model", add_pull, run_pull),
        make_prefetch_command(runtime, download_default_options),
    )


def _pull(catalog: ComponentCatalog, components, progress) -> None:
    fetched = catalog.pull(components, log=progress)
    if fetched:
        progress(f"fetched {len(fetched)} asset(s)")


__all__ = ["PULL_COMMAND", "make_component_model_commands"]
