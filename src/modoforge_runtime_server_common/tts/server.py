"""FastAPI/uvicorn HTTP server assembly shared by local TTS runtimes."""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

from modoforge_runtime_protocol.commands import SERVER_RUN

from modoforge_runtime_server_common.core.app import create_runtime_app
from modoforge_runtime_server_common.core.errors import (
    InvalidRequestError,
    error_payload,
)
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.core.state import (
    ServerStateStore,
    build_state_payload,
)
from modoforge_runtime_server_common.core.transport import (
    endpoint_from_args,
    run_uvicorn,
    start_parent_watchdog,
)

from .router import create_tts_router
from .service import EngineSession


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="server_command", required=True)
    run_parser = sub.add_parser("run", help="run the runtime HTTP TTS server")
    _add_run_arguments(run_parser)
    run_parser.set_defaults(func=run)


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(SERVER_RUN.flag("provider"), required=True)
    parser.add_argument(SERVER_RUN.flag("model"), required=True)
    parser.add_argument(SERVER_RUN.flag("device"), default=None)
    parser.add_argument(SERVER_RUN.flag("load_options_file"), type=Path, default=None)
    parser.add_argument(SERVER_RUN.flag("transport"), choices=["uds", "tcp"], default="uds")
    parser.add_argument(SERVER_RUN.flag("host"), default="127.0.0.1")
    parser.add_argument(SERVER_RUN.flag("port"), type=int, default=0)
    parser.add_argument(SERVER_RUN.flag("socket_path"), default=None)
    parser.add_argument(SERVER_RUN.flag("state_file"), type=Path, required=True)
    parser.add_argument(SERVER_RUN.flag("parent_pid"), type=int, required=True)
    parser.add_argument(SERVER_RUN.flag("orphan_check_interval_sec"), type=float, default=2.0)
    parser.add_argument(SERVER_RUN.flag("auth_token"), default=None)
    parser.add_argument(SERVER_RUN.flag("batch_size"), type=int, default=1)


def run(args: argparse.Namespace) -> int:
    if getattr(args, "server_command", None) != "run":
        raise InvalidRequestError("unsupported server command")
    load_options = _read_load_options(args.load_options_file)
    start_parent_watchdog(args.parent_pid, args.orphan_check_interval_sec)
    session = EngineSession(
        provider_name=args.provider,
        model=args.model,
        device=args.device,
        load_options=load_options,
        batch_size=args.batch_size,
    )
    endpoint = endpoint_from_args(args)
    app = create_app(
        session,
        auth_token=args.auth_token,
        state_file=args.state_file,
        endpoint=endpoint,
        parent_pid=args.parent_pid,
    )
    run_uvicorn(app, endpoint)
    return 0


def create_app(
    session: EngineSession,
    *,
    auth_token: str | None,
    state_file: Path,
    endpoint: dict[str, Any],
    parent_pid: int,
) -> Any:
    state_store = ServerStateStore(
        state_file,
        build_state_payload(
            runtime=session.runtime_name,
            provider=session.provider_name,
            model=session.model,
            requested_device=session.requested_device,
            resolved_device=session.device,
            parent_pid=parent_pid,
            endpoint=endpoint,
        ),
    )
    return create_runtime_app(
        title="ModoForge TTS Runtime Server",
        model_info=session.model_info,
        state_store=state_store,
        lifecycle=ServerLifecycle(),
        auth_token=auth_token,
        routers=(create_tts_router(session),),
        preserve_validation_errors=True,
        shutdown_thread_factory=threading.Thread,
        track_requests=False,
        mark_stopping_on_lifespan_exit=False,
    )


def _read_load_options(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise InvalidRequestError("load-options-file must contain a JSON object")
    return data


def _write_state(
    path: Path,
    session: EngineSession,
    endpoint: dict[str, Any],
    parent_pid: int,
    status: str,
) -> None:
    store = ServerStateStore(
        path,
        build_state_payload(
            runtime=session.runtime_name,
            provider=session.provider_name,
            model=session.model,
            requested_device=session.requested_device,
            resolved_device=session.device,
            parent_pid=parent_pid,
            endpoint=endpoint,
        ),
    )
    store.write(status=status)


_error_payload = error_payload


__all__ = [
    "add_arguments", "create_app", "run",
]
