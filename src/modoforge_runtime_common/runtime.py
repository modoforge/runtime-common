"""Runtime identity, declarations, model behavior, and construction."""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import metadata as _stdlib_metadata
from pathlib import Path
from types import MappingProxyType
from typing import Any

if hasattr(_stdlib_metadata, "packages_distributions"):
    importlib_metadata = _stdlib_metadata
else:
    import importlib_metadata

from .errors import InvalidArgumentError
from .environment import (
    modoforge_models_root,
    runtime_install_dir,
    third_party_root,
)
from .manifest import build_provider_manifest
from .params import ParamSpec, dest_of, register_arguments


_RUNTIME_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
ProviderIdentity = tuple[str, str]


@dataclass(frozen=True)
class CommandParameter:
    """One parameter subscription inside a command declaration."""

    key: str
    required: bool = False


@dataclass(frozen=True)
class CommandSpec:
    """Static parameter surface and defaults for one runtime command."""

    parameters: tuple[CommandParameter, ...]
    defaults: Mapping[str, Any] = field(default_factory=dict)
    providers: tuple[ProviderIdentity, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "defaults", _freeze_mapping(self.defaults))
        object.__setattr__(self, "providers", tuple(self.providers))


@dataclass(frozen=True)
class RuntimeParameterSpec:
    """Single source of truth for runtime command parameter declarations."""

    params: Mapping[str, ParamSpec]
    commands: Mapping[str, CommandSpec]

    def __post_init__(self) -> None:
        params = MappingProxyType(dict(self.params))
        commands = MappingProxyType(dict(self.commands))
        _validate_parameter_declarations(params, commands)
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "commands", commands)

    def register_arguments(self, parser: argparse.ArgumentParser, command: str) -> None:
        """Register a declared command's flags on ``parser``."""
        spec = self.command(command)
        register_arguments(
            parser,
            command,
            params=self.params,
            command_args={
                command: tuple(
                    (parameter.key, parameter.required)
                    for parameter in spec.parameters
                )
            },
            overrides={command: spec.defaults},
        )

    def command(self, command: str) -> CommandSpec:
        """Return one command declaration with a precise unknown-command error."""
        try:
            return self.commands[command]
        except KeyError as exc:
            raise KeyError(f"unknown runtime command declaration: {command!r}") from exc

    def provider_param_specs(self, command: str) -> Mapping[str, ParamSpec]:
        """Return provider-bound parameters subscribed by ``command``."""
        return MappingProxyType({
            parameter.key: self.params[parameter.key]
            for parameter in self.command(command).parameters
            if self.params[parameter.key].provider_arg
            or self.params[parameter.key].engine_options_key
        })

@dataclass(frozen=True)
class Runtime:
    """Validated immutable contract and behavior for one standalone runtime."""

    name: str
    package: str
    version: str
    description: str
    providers: tuple[Mapping[str, Any], ...]
    parameters: RuntimeParameterSpec
    model_domain: str
    _provider_index: Mapping[ProviderIdentity, Mapping[str, Any]] = field(
        init=False, repr=False,
    )

    @property
    def models_root(self) -> Path:
        """Resolve this runtime's model domain directory from the active environment."""
        return modoforge_models_root() / self.model_domain

    @property
    def runtime_install_dir(self) -> Path:
        """Resolve this runtime's installation directory from the active environment."""
        return runtime_install_dir(self.name)

    @property
    def third_party_root(self) -> Path:
        """Resolve this runtime's third-party root from the active environment."""
        return third_party_root(self.name)

    def __post_init__(self) -> None:
        if not _RUNTIME_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(f"invalid runtime name: {self.name!r}")
        if not self.package:
            raise ValueError("runtime package must not be empty")
        providers = tuple(
            _freeze_mapping(deepcopy(dict(metadata)))
            for metadata in self.providers
        )
        _validate_providers(providers)
        _validate_provider_references(providers, self.parameters)
        _validate_component_options(providers, self.parameters)
        if not self.model_domain or Path(self.model_domain).name != self.model_domain:
            raise ValueError(f"invalid model domain: {self.model_domain!r}")
        object.__setattr__(self, "providers", providers)
        object.__setattr__(self, "_provider_index", MappingProxyType({
            (str(metadata["kind"]), str(metadata["provider"])): metadata
            for metadata in providers
        }))

    def provider_identities(self) -> tuple[ProviderIdentity, ...]:
        """Return provider identities in declaration order."""
        return tuple(
            (str(metadata["kind"]), str(metadata["provider"]))
            for metadata in self.providers
        )

    def provider_names(self, *, kind: str) -> tuple[str, ...]:
        """Return provider names of one kind in declaration order."""
        return tuple(
            str(metadata["provider"])
            for metadata in self.providers
            if metadata["kind"] == kind
        )

    def resolve_provider(
        self,
        *,
        kind: str | None,
        provider: str | None,
    ) -> ProviderIdentity:
        """Resolve CLI provider selection, inferring only a sole identity."""
        if len(self.providers) == 1:
            sole = self.provider_identities()[0]
            kind = kind or sole[0]
            provider = provider or sole[1]
        elif not kind or not provider:
            raise InvalidArgumentError(
                "--kind and --provider are required when the runtime exposes "
                "multiple providers",
                reason="provider_identity_required",
            )
        identity = (kind or "", provider or "")
        if identity not in self._provider_index:
            raise InvalidArgumentError(
                f"unknown provider identity kind={identity[0]!r}, "
                f"provider={identity[1]!r}; supported: "
                f"{list(self.provider_identities())!r}",
                reason="unknown_provider",
            )
        return identity

    def provider_metadata(self, kind: str, provider: str) -> Mapping[str, Any]:
        """Return immutable metadata for one provider."""
        try:
            return self._provider_index[(kind, provider)]
        except KeyError as exc:
            raise KeyError(
                f"unknown provider identity {(kind, provider)!r} "
                f"for runtime {self.name!r}"
            ) from exc

    def provider_metadata_dict(self, kind: str, provider: str) -> dict[str, Any]:
        """Return mutable JSON-compatible metadata for one provider."""
        return _thaw(self.provider_metadata(kind, provider))

    def model_ids(self, kind: str, provider: str) -> tuple[str, ...]:
        """Return static model identifiers declared by one provider."""
        return tuple(
            str(item["id"]) if isinstance(item, Mapping) else str(item)
            for item in self.provider_metadata(kind, provider).get("supported_models", ())
        )

    def build_provider_manifest(
        self,
        *,
        kind: str,
        provider: str,
        include_supported_models: bool = False,
    ) -> dict[str, Any]:
        """Render one provider manifest from this runtime's static contract."""
        return build_provider_manifest(
            _thaw(self.providers),
            self.name,
            kind=kind,
            provider=provider,
            include_supported_models=include_supported_models,
        )


def create_runtime(
    *,
    name: str,
    package: str,
    description: str,
    providers: Sequence[Mapping[str, Any]],
    params: Mapping[str, ParamSpec],
    commands: Mapping[str, CommandSpec],
    model_domain: str | None = None,
) -> Runtime:
    """Build one validated runtime from constants declared across modules."""
    package_name, version = _runtime_distribution(package)
    resolved_model_domain = name.replace("-", "_") if model_domain is None else model_domain
    return Runtime(
        name=name,
        package=package_name,
        version=version,
        description=description,
        providers=tuple(providers),
        parameters=RuntimeParameterSpec(
            params=params,
            commands=commands,
        ),
        model_domain=resolved_model_domain,
    )


def _runtime_distribution(module_package: str) -> tuple[str, str]:
    top_level_package = module_package.partition(".")[0]
    if not top_level_package:
        raise ValueError("runtime module package must not be empty")
    distributions = importlib_metadata.packages_distributions().get(top_level_package) or []
    if distributions:
        package_name = sorted(distributions, key=str.lower)[0]
    else:
        package_name = top_level_package.replace("_", "-")
    try:
        version = importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        version = "0+unknown"
    return package_name, version


def _validate_parameter_declarations(
    params: Mapping[str, ParamSpec],
    commands: Mapping[str, CommandSpec],
) -> None:
    for key, spec in params.items():
        if key != spec.key:
            raise ValueError(f"parameter key {key!r} does not match ParamSpec.key {spec.key!r}")
    for command_name, command in commands.items():
        keys = tuple(parameter.key for parameter in command.parameters)
        if len(keys) != len(set(keys)):
            raise ValueError(f"command {command_name!r} declares duplicate parameters")
        unknown = set(keys) - params.keys()
        if unknown:
            raise ValueError(f"command {command_name!r} references unknown parameters: {sorted(unknown)}")
        unknown_defaults = set(command.defaults) - set(keys)
        if unknown_defaults:
            raise ValueError(
                f"command {command_name!r} overrides unsubscribed parameters: "
                f"{sorted(unknown_defaults)}"
            )


def _validate_providers(providers: Sequence[Mapping[str, Any]]) -> None:
    if not providers:
        raise ValueError("runtime requires at least one provider")
    identities: set[ProviderIdentity] = set()
    for metadata in providers:
        for required in ("kind", "provider"):
            if required not in metadata:
                raise ValueError(f"provider metadata is missing {required!r}")
        kind = metadata["kind"]
        provider = metadata["provider"]
        if not isinstance(kind, str) or not kind:
            raise ValueError("provider kind must be a non-empty string")
        if not isinstance(provider, str) or not provider:
            raise ValueError("provider name must be a non-empty string")
        identity = (kind, provider)
        if identity in identities:
            raise ValueError(f"duplicate provider identity: {identity!r}")
        identities.add(identity)
        has_default_model = "default_model" in metadata
        has_supported_models = "supported_models" in metadata
        if has_default_model != has_supported_models:
            raise ValueError(
                f"provider {identity!r} must declare default_model and supported_models together"
            )
        if not has_supported_models:
            continue
        supported_models = metadata["supported_models"]
        if not isinstance(supported_models, tuple):
            raise ValueError(f"provider {identity!r} supported_models must be a tuple")
        for model in supported_models:
            if isinstance(model, Mapping) and "id" not in model:
                raise ValueError(f"provider {identity!r} has a model without an id")


def _validate_provider_references(
    providers: Sequence[Mapping[str, Any]],
    parameters: RuntimeParameterSpec,
) -> None:
    identities = {
        (str(metadata["kind"]), str(metadata["provider"]))
        for metadata in providers
    }
    for command_name, command in parameters.commands.items():
        unknown = set(command.providers) - identities
        if unknown:
            raise ValueError(
                f"command {command_name!r} references unknown providers: {sorted(unknown)}"
            )
        provider_default = command.defaults.get("provider")
        if provider_default is not None:
            candidates = command.providers or tuple(identities)
            matches = [identity for identity in candidates if identity[1] == provider_default]
            if not matches:
                raise ValueError(
                    f"command {command_name!r} defaults to unknown provider "
                    f"{provider_default!r}"
                )
            if len(matches) > 1:
                raise ValueError(
                    f"command {command_name!r} has ambiguous default provider "
                    f"{provider_default!r}; scope the command to one provider identity"
                )


def _validate_component_options(
    providers: Sequence[Mapping[str, Any]],
    parameters: RuntimeParameterSpec,
) -> None:
    """Check each model's component tables against the provider's components and the declared parameters."""
    options = {dest_of(key) for key in parameters.params}
    for metadata in providers:
        if "supported_components" not in metadata:
            continue
        components = [str(item["id"]) for item in metadata["supported_components"]]
        if len(components) != len(set(components)):
            raise ValueError(f"provider {metadata['provider']!r} declares a component twice")
        for model in metadata.get("supported_models", ()):
            if not isinstance(model, Mapping):
                continue
            label = f"provider {metadata['provider']!r} model {model['id']!r}"
            keys: list[str] = []
            used = set(model.get("components", ()))
            for name, slot in model.get("component_options", {}).items():
                rows = slot["choices"]
                keys.extend(slot["parameters"])
                if not rows or any(len(row) != len(slot["parameters"]) + 1 for row in rows):
                    raise ValueError(f"{label} slot {name!r} needs rows of one value per parameter and their components")
                if len({row[:-1] for row in rows}) != len(rows):
                    raise ValueError(f"{label} slot {name!r} repeats a row of values")
                used.update(component for row in rows for component in row[-1])
            if len(keys) != len(set(keys)) or not set(keys) <= options:
                raise ValueError(f"{label} component options must each be a declared parameter of one slot: {keys}")
            if not used <= set(components):
                raise ValueError(f"{label} references undeclared components: {sorted(used - set(components))}")


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_thaw(item) for item in value]
    return value


__all__ = [
    "CommandParameter",
    "CommandSpec",
    "ProviderIdentity",
    "Runtime",
    "RuntimeParameterSpec",
    "create_runtime",
]
