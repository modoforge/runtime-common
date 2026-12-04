"""Atomic runtime server state-file storage."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from modoforge_runtime_protocol.server import STARTING


class ServerStateStore:
    """Own a state payload and replace its on-disk representation atomically."""

    def __init__(self, path: Path, initial: Mapping[str, Any]) -> None:
        self.path = Path(path).expanduser().resolve()
        self._payload = dict(initial)
        self._lock = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._payload)

    def write(self, **updates: Any) -> dict[str, Any]:
        with self._lock:
            self._payload.update(updates)
            payload = dict(self._payload)
            _write_json_atomic(self.path, payload)
            return payload

    def touch_request(self) -> dict[str, Any]:
        return self.write(last_request_at=int(time.time()))


def build_state_payload(
    *,
    runtime: str,
    provider: str,
    model: str,
    requested_device: str | None,
    resolved_device: str,
    parent_pid: int,
    endpoint: Mapping[str, Any],
    served_provider_identities: tuple[str, ...] = (),
    protocols: tuple[str, ...] = (),
    concurrency: int = 1,
    service_bundle: str | None = None,
) -> dict[str, Any]:
    now = int(time.time())
    payload: dict[str, Any] = {
        "schema_version": 1,
        "runtime": runtime,
        "provider": provider,
        "model": model,
        "device": requested_device,
        "resolved_device": resolved_device,
        "pid": os.getpid(),
        "parent_pid": parent_pid,
        "endpoint": dict(endpoint),
        "status": STARTING,
        "started_at": now,
        "last_request_at": None,
    }
    if served_provider_identities:
        payload["served_provider_identities"] = list(served_provider_identities)
    if protocols:
        payload["protocols"] = list(protocols)
    if concurrency != 1 or served_provider_identities or protocols:
        payload["concurrency"] = concurrency
    if service_bundle is not None:
        payload["service_bundle"] = service_bundle
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp = Path(raw_temp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


__all__ = ["ServerStateStore", "build_state_payload"]
