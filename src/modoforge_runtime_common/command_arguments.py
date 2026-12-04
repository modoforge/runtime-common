"""Register the arguments of a command from its protocol declaration."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from modoforge_runtime_protocol.commands import Command

from .runtime import Runtime

AddArguments = Callable[[argparse.ArgumentParser], None]
RunCommand = Callable[[argparse.Namespace], int]

# What a caller may add to a declared flag. The flag's structure is the declaration's alone.
_VALUE_OPTIONS = frozenset({"help", "choices", "default", "required"})
_SWITCH_OPTIONS = frozenset({"help"})


@dataclass(frozen=True)
class DeclaredCommand:
    """A command a runtime exposes under the path its protocol declaration gives."""

    command: Command
    help: str
    add_arguments: AddArguments
    run: RunCommand


def add_command_arguments(
    parser: argparse.ArgumentParser,
    command: Command,
    **options: Mapping[str, Any],
) -> None:
    """Register every flag ``command`` declares.

    Arity and requiredness come from the declaration. ``options[key]`` supplies
    the argparse keywords that depend on the runtime: ``help``, ``choices``,
    ``default``, and ``required`` where a runtime can infer the value.
    """
    undeclared = sorted(set(options) - {flag.key for flag in command.flags})
    if undeclared:
        raise ValueError(f"{' '.join(command.path)} has no flag for: {', '.join(undeclared)}")
    for flag in command.flags:
        keywords = dict(options.get(flag.key, {}))
        rejected = sorted(set(keywords) - (_SWITCH_OPTIONS if flag.switch else _VALUE_OPTIONS))
        if rejected:
            raise ValueError(f"{flag.name} is declared by the protocol; cannot set: {', '.join(rejected)}")
        if flag.switch:
            parser.add_argument(flag.name, action="store_true", **keywords)
        else:
            parser.add_argument(flag.name, **{"required": flag.required, **keywords})


def provider_identity_options(runtime: Runtime, *, select_one: bool) -> dict[str, dict[str, Any]]:
    """Return the ``kind`` and ``provider`` options for a command of ``runtime``.

    A command that acts on one provider requires both unless the runtime has a
    sole identity to infer; a command that filters providers requires neither.
    """
    identities = runtime.provider_identities()
    options: dict[str, dict[str, Any]] = {
        "kind": {"choices": sorted({kind for kind, _provider in identities}), "help": "provider kind"},
        "provider": {"choices": sorted({provider for _kind, provider in identities}), "help": "provider name"},
    }
    if not select_one:
        return options
    sole = identities[0] if len(identities) == 1 else None
    for option, value in zip(options.values(), sole or (None, None)):
        option["required"] = sole is None
        option["default"] = value
        if sole:
            option["help"] += " (default: %(default)s)"
    return options


__all__ = [
    "AddArguments", "DeclaredCommand", "RunCommand", "add_command_arguments",
    "provider_identity_options",
]
