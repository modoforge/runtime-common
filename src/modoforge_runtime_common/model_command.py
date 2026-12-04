"""``models pull`` and ``models prefetch`` for a runtime that downloads one model at a time."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

from modoforge_runtime_protocol.commands import MODELS_PREFETCH, MODELS_PULL

from .command_arguments import (
    DeclaredCommand,
    add_command_arguments,
    provider_identity_options,
)
from .errors import InvalidArgumentError
from .model_download_output import ModelDownloadReporter
from .runtime import ProviderIdentity, Runtime


@dataclass(frozen=True)
class ModelDownload:
    """One model a runtime is asked to make available locally."""

    kind: str
    provider: str
    model: str
    progress: Callable[[str], None]


DownloadModel = Callable[[ModelDownload], None]


def make_pull_command(runtime: Runtime, download: DownloadModel) -> DeclaredCommand:
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        add_command_arguments(
            parser, MODELS_PULL,
            **provider_identity_options(runtime, select_one=True),
            model={"help": "model to download"},
        )

    def run(args: argparse.Namespace) -> int:
        kind, provider = runtime.resolve_provider(kind=args.kind, provider=args.provider)
        require_model(runtime, (kind, provider), args.model)
        reporter = ModelDownloadReporter(
            runtime=runtime.name, action="pull", providers=[f"{kind}:{provider}"], total=1,
        )
        reporter.header()
        span = reporter.start(index=1, provider=provider, model=args.model)
        download(ModelDownload(kind, provider, args.model, lambda message: reporter.progress(span, message)))
        reporter.done(span)
        return 0

    return DeclaredCommand(MODELS_PULL, "download a model", add_arguments, run)


def make_prefetch_command(runtime: Runtime, download: DownloadModel) -> DeclaredCommand:
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        add_command_arguments(
            parser, MODELS_PREFETCH,
            **provider_identity_options(runtime, select_one=False),
            all={"help": "download every supported model instead of each provider's default"},
        )

    def run(args: argparse.Namespace) -> int:
        selected = _select_models(runtime, kind=args.kind, provider=args.provider, every=args.all)
        reporter = ModelDownloadReporter(
            runtime=runtime.name, action="prefetch",
            providers=[f"{kind}:{provider}" for (kind, provider), _models in selected],
            total=sum(len(models) for _identity, models in selected),
        )
        reporter.header()
        index = 0
        for (kind, provider), models in selected:
            if not models:
                reporter.skip(provider, "no models declared")
            for model in models:
                index += 1
                span = reporter.start(index=index, provider=provider, model=model)
                download(ModelDownload(
                    kind, provider, model, lambda message, span=span: reporter.progress(span, message),
                ))
                reporter.done(span)
        return 0

    return DeclaredCommand(
        MODELS_PREFETCH, "download the default or every model of the selected providers", add_arguments, run,
    )


def require_model(runtime: Runtime, identity: ProviderIdentity, model: str) -> None:
    if model not in runtime.model_ids(*identity):
        raise InvalidArgumentError(f"unsupported model {model!r} for {identity!r}", reason="unsupported_model")


def _select_models(
    runtime: Runtime,
    *,
    kind: str | None,
    provider: str | None,
    every: bool,
) -> list[tuple[ProviderIdentity, tuple[str, ...]]]:
    """Return the models to download per selected provider, all validated before any download."""
    identities = [
        identity for identity in runtime.provider_identities()
        if kind in (None, identity[0]) and provider in (None, identity[1])
    ]
    if not identities:
        raise InvalidArgumentError(
            f"unknown provider identity kind={kind!r}, provider={provider!r}; "
            f"supported: {list(runtime.provider_identities())!r}",
            reason="unknown_provider",
        )
    selected = []
    for identity in identities:
        if every:
            models = runtime.model_ids(*identity)
        else:
            default = runtime.provider_metadata(*identity).get("default_model")
            models = () if default is None else (str(default),)
            for model in models:
                require_model(runtime, identity, model)
        selected.append((identity, models))
    return selected


__all__ = [
    "DownloadModel", "ModelDownload", "make_prefetch_command", "make_pull_command", "require_model",
]
