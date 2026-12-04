"""``models pull`` and ``models prefetch`` for a runtime whose models are assembled from components."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from .components import ComponentCatalog
from .errors import InvalidArgumentError
from .manifest_command import add_provider_identity_arguments
from .model_download_output import ModelDownloadReporter
from .params import dest_of
from .runtime import ProviderIdentity, Runtime

AddArguments = Callable[[argparse.ArgumentParser], None]
RunCommand = Callable[[argparse.Namespace], int]

# The runtime declares its component options as the parameters of this command.
PULL_COMMAND = "models-pull"


def make_component_model_commands(
    runtime: Runtime,
    catalog: ComponentCatalog,
) -> dict[str, tuple[str, AddArguments, RunCommand]]:
    """Return ``{name: (help, add_arguments, run)}`` for the download subcommands of ``models``."""

    def add_pull(parser: argparse.ArgumentParser) -> None:
        add_provider_identity_arguments(parser, runtime)
        parser.add_argument("--model", default=None, help="model whose components to download")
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
            _require_model(runtime, (kind, provider), args.model)
            wanted = [*catalog.select(args.model, component_options)[1].values(), *wanted]
        reporter = ModelDownloadReporter(
            runtime=runtime.name, action="pull", providers=[f"{kind}:{provider}"], total=1,
        )
        reporter.header()
        span = reporter.start(index=1, provider=provider, model=args.model or ",".join(args.component))
        fetched = catalog.pull(wanted, log=lambda message: reporter.progress(span, message))
        reporter.done(span, "ready" if not fetched else f"fetched {len(fetched)} asset(s)")
        return 0

    def add_prefetch(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--providers", default=None,
            help="comma-separated kind:provider identities; defaults to all known providers",
        )
        parser.add_argument(
            "--model", default=None, help="model to prefetch; defaults to each provider's default model",
        )

    def run_prefetch(args: argparse.Namespace) -> int:
        identities = _parse_identities(runtime, args.providers)
        models = [args.model or str(runtime.provider_metadata(*identity)["default_model"]) for identity in identities]
        for identity, model in zip(identities, models):
            _require_model(runtime, identity, model)
        reporter = ModelDownloadReporter(
            runtime=runtime.name, action="prefetch",
            providers=[f"{kind}:{provider}" for kind, provider in identities], total=len(identities),
        )
        reporter.header()
        for index, ((_kind, provider), model) in enumerate(zip(identities, models), start=1):
            span = reporter.start(index=index, provider=provider, model=model)
            fetched = catalog.pull(
                catalog.select(model, {})[1].values(), log=lambda message: reporter.progress(span, message),
            )
            reporter.done(span, "ready" if not fetched else f"fetched {len(fetched)} asset(s)")
        return 0

    return {
        "pull": ("download a model", add_pull, run_pull),
        "prefetch": ("download supported models for one or more providers", add_prefetch, run_prefetch),
    }


def _require_model(runtime: Runtime, identity: ProviderIdentity, model: str) -> None:
    if model not in runtime.model_ids(*identity):
        raise InvalidArgumentError(f"unsupported model {model!r} for {identity!r}", reason="unsupported_model")


def _parse_identities(runtime: Runtime, raw: str | None) -> list[ProviderIdentity]:
    supported = runtime.provider_identities()
    if raw is None:
        return list(supported)
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise InvalidArgumentError(
            "--providers must include at least one kind:provider identity", reason="provider_identity_required",
        )
    identities: list[ProviderIdentity] = []
    for value in values:
        kind, separator, provider = value.partition(":")
        if not separator:
            raise InvalidArgumentError(
                f"provider selection {value!r} must use kind:provider", reason="provider_identity_required",
            )
        if (kind, provider) not in supported:
            raise InvalidArgumentError(
                f"unknown provider identity {(kind, provider)!r}; supported: {supported!r}", reason="unknown_provider",
            )
        identities.append((kind, provider))
    return identities


__all__ = ["PULL_COMMAND", "make_component_model_commands"]
