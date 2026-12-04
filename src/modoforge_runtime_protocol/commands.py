"""Commands every runtime exposes, declared once for both sides of the CLI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Flag:
    """One flag of a standard command; a ``switch`` takes no value."""

    name: str
    required: bool = False
    switch: bool = False

    @property
    def key(self) -> str:
        return self.name[2:].replace("-", "_")


@dataclass(frozen=True)
class Command:
    """A standard command: its subcommand path and the flags it accepts."""

    path: tuple[str, ...]
    flags: tuple[Flag, ...] = ()

    def flag(self, key: str) -> str:
        """Return the name of the flag declared for ``key``."""
        for flag in self.flags:
            if flag.key == key:
                return flag.name
        raise KeyError(f"{' '.join(self.path)} has no flag for: {key}")

    def argv(self, *, envelope_error: bool = False, **values: Any) -> list[str]:
        """Return the command line for ``values``, keyed by flag name in snake_case.

        Flags appear in declaration order. A value of ``None`` and a switch
        that is not truthy are left out. ``envelope_error`` adds
        ``ENVELOPE_ERROR_FLAG`` directly after the subcommand path.
        """
        unknown = sorted(set(values) - {flag.key for flag in self.flags})
        if unknown:
            raise ValueError(f"{' '.join(self.path)} has no flag for: {', '.join(unknown)}")
        args = list(self.path)
        if envelope_error:
            args.append(ENVELOPE_ERROR_FLAG)
        for flag in self.flags:
            value = values.get(flag.key)
            if flag.switch:
                if value:
                    args.append(flag.name)
            elif value is not None:
                args.extend([flag.name, str(value)])
            elif flag.required:
                raise ValueError(f"{' '.join(self.path)} requires {flag.name}")
        return args


# Accepted by every leaf command: known failures become one JSON object on stderr.
ENVELOPE_ERROR_FLAG = "--envelope-error"

DOCTOR = Command(("doctor",))

MODELS_LIST = Command(("models", "list"), (
    Flag("--provider"), Flag("--kind"),
    Flag("--validated", switch=True), Flag("--custom", switch=True),
))

MODELS_PULL = Command(("models", "pull"), (
    Flag("--kind"), Flag("--provider"), Flag("--model", required=True),
))

# Without ``--all`` each selected provider's default model is downloaded.
MODELS_PREFETCH = Command(("models", "prefetch"), (
    Flag("--kind"), Flag("--provider"), Flag("--all", switch=True),
))

SERVER_RUN = Command(("server", "run"), (
    Flag("--provider"), Flag("--model"), Flag("--load-options-file"), Flag("--batch-size"),
    Flag("--transport"), Flag("--state-file", required=True), Flag("--parent-pid", required=True),
    Flag("--orphan-check-interval-sec"), Flag("--device"), Flag("--socket-path"),
    Flag("--host"), Flag("--port"), Flag("--auth-token"),
))


__all__ = [
    "Command", "DOCTOR", "ENVELOPE_ERROR_FLAG", "Flag",
    "MODELS_LIST", "MODELS_PREFETCH", "MODELS_PULL", "SERVER_RUN",
]
