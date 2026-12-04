from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from modoforge_runtime_protocol.commands import SERVER_RUN
from modoforge_runtime_protocol.server import (
    AUTHORIZATION_HEADER, ERROR_KEY, HEALTH_PATH, MODEL_PATH, READY, SHUTDOWN_PATH, SHUTTING_DOWN,
    STARTING, STOPPING, TCP, UDS, ServerEndpoint, ServerError, ServerState, bearer_authorization,
)
from modoforge_runtime_server_common.core.app import create_runtime_app
from modoforge_runtime_server_common.core.errors import InvalidRequestError, error_payload
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.core.state import ServerStateStore, build_state_payload
from modoforge_runtime_server_common.core.transport import add_transport_arguments, endpoint_from_args
from modoforge_runtime_server_common.tts import server as tts_server


def _state(endpoint: dict, **extra: object) -> dict:
    return build_state_payload(
        runtime="demo", provider="demo", model="org/model", requested_device=None,
        resolved_device="cpu", parent_pid=1, endpoint=endpoint, **extra,
    )


def _server_run_argv() -> list[str]:
    return SERVER_RUN.argv(
        provider="demo", model="org/model", load_options_file="/run/load.json", batch_size=2,
        transport=TCP, state_file="/run/state.json", parent_pid=42, orphan_check_interval_sec=1.5,
        device="cpu", socket_path="/run/server.sock", host="127.0.0.1", port=8123, auth_token="secret",
    )


def test_state_file_carries_exactly_the_declared_fields() -> None:
    parser = argparse.ArgumentParser()
    add_transport_arguments(parser)
    endpoint = endpoint_from_args(parser.parse_args([
        "--transport", UDS, "--socket-path", "/run/server.sock",
        "--state-file", "/run/state.json", "--parent-pid", "1",
    ]))
    extended = _state(
        endpoint, served_provider_identities=("lip-sync:demo",), protocols=("lip-sync-generation-v1",),
        concurrency=1, service_bundle="demo",
    )

    assert set(endpoint) == set(ServerEndpoint.__annotations__)
    assert set(extended) == set(ServerState.__annotations__)
    assert set(_state(endpoint)) <= set(ServerState.__annotations__)
    assert _state(endpoint)["status"] == STARTING


def test_error_body_carries_exactly_the_declared_fields() -> None:
    known = error_payload(InvalidRequestError("bad request"))
    unknown = error_payload(RuntimeError("boom"))

    assert set(known) == set(unknown) == {ERROR_KEY}
    assert set(known[ERROR_KEY]) == set(unknown[ERROR_KEY]) == set(ServerError.__annotations__)


def test_control_endpoints_follow_the_declared_paths_and_statuses(tmp_path: Path) -> None:
    state_file = tmp_path / "state.json"
    endpoint = {"transport": TCP, "host": "127.0.0.1", "port": 8123, "socket_path": None}
    app = create_runtime_app(
        title="demo",
        model_info={"model": "org/model"},
        state_store=ServerStateStore(state_file, _state(endpoint)),
        lifecycle=ServerLifecycle(),
        auth_token="secret",
    )
    headers = {AUTHORIZATION_HEADER: bearer_authorization("secret")}

    with TestClient(app) as client:
        rejected = client.get(HEALTH_PATH)
        health = client.get(HEALTH_PATH, headers=headers)
        model = client.get(MODEL_PATH, headers=headers)
        shutdown = client.post(SHUTDOWN_PATH, headers=headers)

    assert rejected.status_code == 401
    assert rejected.json()[ERROR_KEY]["code"] == "unauthorized"
    assert health.json() == {"status": READY, "model": "org/model"}
    assert model.json() == {"model": "org/model"}
    assert shutdown.json() == {"status": SHUTTING_DOWN}
    assert json.loads(state_file.read_text(encoding="utf-8"))["status"] == STOPPING


def test_server_run_declaration_matches_the_tts_and_transport_parsers() -> None:
    argv = _server_run_argv()
    tts_parser = argparse.ArgumentParser()
    tts_server.add_arguments(tts_parser)
    transport_parser = argparse.ArgumentParser()
    add_transport_arguments(transport_parser)

    tts_args = tts_parser.parse_args(argv[1:])
    transport_args, kind_specific = transport_parser.parse_known_args(argv[2:])

    assert (tts_args.provider, tts_args.model, tts_args.device, tts_args.batch_size) == (
        "demo", "org/model", "cpu", 2,
    )
    assert tts_args.load_options_file == Path("/run/load.json")
    for args in (tts_args, transport_args):
        assert (args.transport, args.host, args.port, args.socket_path) == (
            TCP, "127.0.0.1", 8123, "/run/server.sock",
        )
        assert (str(args.state_file), args.parent_pid, args.orphan_check_interval_sec, args.auth_token) == (
            "/run/state.json", 42, 1.5, "secret",
        )
    assert kind_specific == [
        "--provider", "demo", "--model", "org/model", "--load-options-file", "/run/load.json",
        "--batch-size", "2", "--device", "cpu",
    ]
