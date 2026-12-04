"""Shared parser helpers and execution policy for standalone runtime CLIs."""

from __future__ import annotations

import argparse
import sys
import traceback
from collections.abc import Callable, Sequence
from typing import Any

from modoforge_runtime_protocol.commands import ENVELOPE_ERROR_FLAG

from .errors import RuntimeError_, envelope_from_exc


PrepareArguments = Callable[[argparse.Namespace], None]
ConfigureEnvironment = Callable[[], Any]


def make_common_parser() -> argparse.ArgumentParser:
    """Return the parent parser containing runtime-wide leaf-command flags."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        ENVELOPE_ERROR_FLAG,
        action="store_true",
        help="Emit known failures as a JSON error envelope on stderr.",
    )
    return parser


def run_cli(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    *,
    configure_environment: ConfigureEnvironment | None = None,
    prepare_arguments: PrepareArguments | None = None,
) -> int:
    """Parse and dispatch a runtime command with one runtime error boundary.

    ``argparse`` usage errors intentionally retain their native ``SystemExit``
    behavior. Once parsing succeeds, environment setup, argument preparation,
    and command execution all share the same structured failure policy. Known
    :class:`RuntimeError_` failures may be emitted as one JSON object on stderr;
    stdout is reserved for successful command output.
    """
    args = parser.parse_args(argv)
    envelope_error = bool(getattr(args, "envelope_error", False))

    try:
        if configure_environment is not None:
            configure_environment()
        if prepare_arguments is not None:
            prepare_arguments(args)
        return int(args.func(args) or 0)
    except RuntimeError_ as exc:
        if envelope_error:
            sys.stderr.write(envelope_from_exc(exc).to_json() + "\n")
        else:
            sys.stderr.write(f"error: {exc}\n")
        return exc.exit_code
    except KeyboardInterrupt:
        sys.stderr.write("interrupted\n")
        return 130
    except Exception:
        traceback.print_exc()
        return 2


__all__ = ["make_common_parser", "run_cli"]
