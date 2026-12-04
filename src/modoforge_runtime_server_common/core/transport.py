"""Uvicorn transport and parent-process watchdog helpers."""

from __future__ import annotations

import os
import signal
import threading
import time
from argparse import ArgumentParser, Namespace
from typing import Any

from modoforge_runtime_protocol.commands import SERVER_RUN
from modoforge_runtime_protocol.server import TCP, UDS

from .errors import InvalidRequestError


def add_transport_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(SERVER_RUN.flag("transport"), choices=(UDS, TCP), default=UDS)
    parser.add_argument(SERVER_RUN.flag("host"), default="127.0.0.1")
    parser.add_argument(SERVER_RUN.flag("port"), type=int, default=0)
    parser.add_argument(SERVER_RUN.flag("socket_path"))
    parser.add_argument(SERVER_RUN.flag("state_file"), required=True)
    parser.add_argument(SERVER_RUN.flag("parent_pid"), type=int, required=True)
    parser.add_argument(SERVER_RUN.flag("orphan_check_interval_sec"), type=float, default=2.0)
    parser.add_argument(SERVER_RUN.flag("auth_token"))


def endpoint_from_args(args: Namespace) -> dict[str, Any]:
    if args.transport == UDS and not args.socket_path:
        raise InvalidRequestError("--socket-path is required for UDS transport")
    return {
        "transport": args.transport,
        "host": args.host,
        "port": args.port,
        "socket_path": args.socket_path,
    }


def run_uvicorn(app: Any, endpoint: dict[str, Any]) -> None:
    import uvicorn

    kwargs: dict[str, Any] = {
        "host": endpoint["host"],
        "port": endpoint["port"],
        "log_level": "info",
    }
    if endpoint["transport"] == UDS:
        kwargs["uds"] = endpoint["socket_path"]
    server = uvicorn.Server(uvicorn.Config(app, **kwargs))
    app.state.runtime_shutdown_callback = lambda: setattr(server, "should_exit", True)
    server.run()


def start_parent_watchdog(parent_pid: int, interval_sec: float) -> threading.Thread | None:
    if parent_pid <= 0:
        return None

    def watch() -> None:
        while True:
            time.sleep(max(interval_sec, 0.1))
            try:
                os.kill(parent_pid, 0)
            except OSError:
                os.kill(os.getpid(), signal.SIGTERM)
                return

    thread = threading.Thread(
        target=watch,
        name="runtime-parent-watchdog",
        daemon=True,
    )
    thread.start()
    return thread


__all__ = [
    "add_transport_arguments", "endpoint_from_args", "run_uvicorn",
    "start_parent_watchdog",
]
