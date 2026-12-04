"""Optional standard HTTP server assembly for avatar-video runtimes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_runtime_server_common.core.app import create_runtime_app
from modoforge_runtime_server_common.core.errors import InvalidRequestError
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.core.state import (
    ServerStateStore,
    build_state_payload,
)
from modoforge_runtime_server_common.core.transport import (
    add_transport_arguments,
    endpoint_from_args,
    run_uvicorn,
    start_parent_watchdog,
)

from .router import create_avatar_router
from .service import EngineSession, GenerationService, GenerationStore
from .session import SessionService


def add_arguments(
    parser: argparse.ArgumentParser,
    *,
    register_runtime_arguments: Any,
) -> None:
    subparsers = parser.add_subparsers(dest="server_command", required=True)
    run_parser = subparsers.add_parser(
        "run", help="run the runtime HTTP Avatar Video server",
    )
    register_runtime_arguments(run_parser)
    run_parser.add_argument("--load-options-file", type=Path)
    run_parser.add_argument("--batch-size", type=int, default=1)
    add_transport_arguments(run_parser)


def create_app(
    service: GenerationService,
    *,
    runtime: str,
    requested_device: str | None,
    resolved_device: str,
    state_file: Path,
    endpoint: Mapping[str, Any],
    parent_pid: int,
    sessions: SessionService | None = None,
    auth_token: str | None = None,
    title: str = "ModoForge Avatar Video Runtime Server",
    lifecycle: ServerLifecycle | None = None,
    extra_routers: tuple[Any, ...] = (),
    served_provider_identities: tuple[str, ...] = (),
    protocols: tuple[str, ...] = (),
    service_bundle: str | None = None,
    model_info: Mapping[str, Any] | Any | None = None,
    load_options: Mapping[str, Any] | None = None,
    concurrency: int = 1,
) -> Any:
    """Create the standard avatar server while allowing runtime composition.

    Runtimes with custom HTTP behavior may use ``create_runtime_app`` directly.
    Multi-domain runtimes can pass extra routers, metadata, and a lifecycle that
    coordinates all shared services.
    """
    identities = served_provider_identities or (
        f"avatar-video:{service.provider}",
    )
    domain_protocols = protocols or ("avatar-generation-v1",)
    bundle = service_bundle or "|".join(
        f"{identity}@{protocol}"
        for identity, protocol in zip(identities, domain_protocols)
    )
    state_store = ServerStateStore(
        state_file,
        build_state_payload(
            runtime=runtime,
            provider=service.provider,
            model=service.model,
            requested_device=requested_device,
            resolved_device=resolved_device,
            parent_pid=parent_pid,
            endpoint=endpoint,
            served_provider_identities=identities,
            protocols=domain_protocols,
            concurrency=concurrency,
            service_bundle=bundle,
        ),
    )
    info = model_info or {
        "runtime": runtime,
        "provider": service.provider,
        "model": service.model,
        "device": resolved_device,
        "served_provider_identities": list(identities),
        "protocols": list(domain_protocols),
        "capabilities": {
            "generation_cancellation": True,
            "prepared_avatar_sessions": sessions is not None,
            "concurrency": concurrency,
        },
        "load_options": dict(load_options or {}),
    }
    server_lifecycle = lifecycle or ServerLifecycle(
        shutdown_hooks=(service.begin_shutdown,),
        close_hooks=(service.close,),
    )
    return create_runtime_app(
        title=title,
        model_info=info,
        state_store=state_store,
        lifecycle=server_lifecycle,
        auth_token=auth_token,
        routers=(
            create_avatar_router(service, sessions=sessions),
            *extra_routers,
        ),
    )


def run(
    service: GenerationService,
    *,
    runtime: str,
    requested_device: str | None,
    resolved_device: str,
    state_file: Path,
    endpoint: Mapping[str, Any],
    parent_pid: int,
    orphan_check_interval_sec: float = 2.0,
    **app_options: Any,
) -> int:
    """Run the standard avatar server for an already initialized service."""
    app = create_app(
        service,
        runtime=runtime,
        requested_device=requested_device,
        resolved_device=resolved_device,
        state_file=state_file,
        endpoint=endpoint,
        parent_pid=parent_pid,
        **app_options,
    )
    start_parent_watchdog(parent_pid, orphan_check_interval_sec)
    run_uvicorn(app, dict(endpoint))
    return 0


def run_session(
    session: EngineSession,
    *,
    runtime: str,
    requested_device: str | None,
    resolved_device: str,
    state_file: Path,
    endpoint: Mapping[str, Any],
    parent_pid: int,
    orphan_check_interval_sec: float = 2.0,
    auth_token: str | None = None,
    title: str = "ModoForge Avatar Video Runtime Server",
    load_options: Mapping[str, Any] | None = None,
    generations_directory: Path | None = None,
) -> int:
    """Run a standard single-domain Avatar Engine session."""
    try:
        service = session.create_service(
            store=GenerationStore(generations_directory),
        )
    except BaseException:
        session.close()
        raise
    lifecycle = ServerLifecycle(
        shutdown_hooks=(service.begin_shutdown,),
        close_hooks=(service.close, session.close),
    )
    try:
        return run(
            service,
            runtime=runtime,
            requested_device=requested_device,
            resolved_device=resolved_device,
            state_file=state_file,
            endpoint=endpoint,
            parent_pid=parent_pid,
            orphan_check_interval_sec=orphan_check_interval_sec,
            auth_token=auth_token,
            title=title,
            lifecycle=lifecycle,
            load_options=load_options,
        )
    except BaseException:
        service.close()
        session.close()
        raise


def run_server(
    args: argparse.Namespace,
    session: EngineSession,
    *,
    runtime: str,
    resolved_device: str,
    title: str = "ModoForge Avatar Video Runtime Server",
    load_options: Mapping[str, Any] | None = None,
    generations_directory: Path | None = None,
) -> int:
    """Run a standard Avatar session from the shared server CLI namespace."""
    if getattr(args, "server_command", None) != "run":
        raise InvalidRequestError("unsupported server command")
    return run_session(
        session,
        runtime=runtime,
        requested_device=args.device,
        resolved_device=resolved_device,
        state_file=Path(args.state_file),
        endpoint=endpoint_from_args(args),
        parent_pid=args.parent_pid,
        orphan_check_interval_sec=args.orphan_check_interval_sec,
        auth_token=args.auth_token,
        title=title,
        load_options=load_options,
        generations_directory=generations_directory,
    )


def read_load_options(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise InvalidRequestError("load-options-file must contain a JSON object")
    return payload


__all__ = [
    "add_arguments", "create_app", "read_load_options", "run", "run_server",
    "run_session",
]
