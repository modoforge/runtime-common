"""A long-lived runtime server: how a caller finds it, checks it, stops it and reads its errors."""

from __future__ import annotations

from typing import Any, TypedDict


HEALTH_PATH = "/health"
MODEL_PATH = "/v1/modoforge/runtime/model"
SHUTDOWN_PATH = "/v1/modoforge/runtime/shutdown"

UDS = "uds"
TCP = "tcp"

STARTING = "starting"
READY = "ready"
STOPPING = "stopping"
FAILED = "failed"

# ``status`` in the response of SHUTDOWN_PATH.
SHUTTING_DOWN = "shutting_down"

AUTHORIZATION_HEADER = "Authorization"

# Key of the ``ServerError`` object in every unsuccessful response body.
ERROR_KEY = "error"

# A request's ``extra_body[MODOFORGE_SECTION]`` holds the runtime's own options.
MODOFORGE_SECTION = "modoforge"
# Entry of the modoforge section that is handed to the model untouched.
EXTRA_INFERENCE_ARGS = "extra_inference_args"


def bearer_authorization(token: str) -> str:
    """Return the AUTHORIZATION_HEADER value for a server started with ``--auth-token``."""
    return "Bearer " + token


class ServerEndpoint(TypedDict, total=False):
    """Where the server listens: ``socket_path`` for UDS, ``host`` and ``port`` for TCP."""

    transport: str
    host: str
    port: int
    socket_path: str | None


class ServerState(TypedDict, total=False):
    """The file at ``--state-file``, rewritten by the server whenever ``status`` changes.

    ``device`` is what the caller requested and ``resolved_device`` what the
    server runs on. The last four fields appear only for servers that serve
    several providers or protocols.
    """

    schema_version: int
    runtime: str
    provider: str
    model: str
    device: str | None
    resolved_device: str
    pid: int
    parent_pid: int
    endpoint: ServerEndpoint
    status: str
    started_at: int
    last_request_at: int | None
    served_provider_identities: list[str]
    protocols: list[str]
    concurrency: int
    service_bundle: str


class ServerError(TypedDict, total=False):
    code: str
    message: str
    type: str
    details: dict[str, Any]


__all__ = [
    "AUTHORIZATION_HEADER", "ERROR_KEY", "EXTRA_INFERENCE_ARGS", "FAILED", "HEALTH_PATH",
    "MODEL_PATH", "MODOFORGE_SECTION", "READY", "SHUTDOWN_PATH", "SHUTTING_DOWN", "STARTING",
    "STOPPING", "ServerEndpoint", "ServerError", "ServerState", "TCP", "UDS",
    "bearer_authorization",
]
