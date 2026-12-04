"""Request and command audit helpers for standalone runtimes."""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .environment import modoforge_home


log = logging.getLogger(__name__)
_DISABLED_VALUES = {"0", "false", "no", "off"}


def write_request_audit(
    *,
    runtime_name: str,
    payload: Mapping[str, Any],
    env: Mapping[str, str] | None = None,
    audit_env_var: str = "MODOFORGE_REQUEST_AUDIT",
) -> Path | None:
    """Best-effort persistence under ``$MODOFORGE_HOME/requests``.

    Auditing is enabled unless ``audit_env_var`` contains a recognized false
    value. The caller owns data minimization: pass identifiers, paths, and
    execution options, not media bytes, transcript text, credentials, or full
    provider responses. Filesystem failures are logged and never fail inference.
    """
    source = os.environ if env is None else env
    if str(source.get(audit_env_var, "1")).lower() in _DISABLED_VALUES:
        return None

    now = datetime.now(timezone.utc)
    record = dict(payload)
    record.setdefault("schema_version", 1)
    record.setdefault("saved_at", now.isoformat().replace("+00:00", "Z"))

    root = modoforge_home(source) / "requests" / _safe_segment(runtime_name) / now.strftime("%Y-%m-%d")
    filename = f"{now.strftime('%H%M%S-%f')}-{uuid.uuid4().hex[:12]}.json"
    path = root / filename
    tmp_path = path.with_name(f".{path.name}.tmp")

    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(
            json.dumps(
                serialize_for_json(record),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        tmp_path.replace(path)
    except Exception:  # noqa: BLE001
        log.warning("failed to write runtime request audit", exc_info=True)
        tmp_path.unlink(missing_ok=True)
        return None
    return path


def serialize_for_json(value: Any) -> Any:
    """Convert common runtime values to JSON-safe, non-binary representations."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return {"type": "bytes", "size": len(value)}
    if isinstance(value, Mapping):
        return {str(key): serialize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [serialize_for_json(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return serialize_for_json(model_dump())
    return str(value)


def _safe_segment(value: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "-" for ch in value)
    return safe.strip("-._") or "runtime"


__all__ = ["serialize_for_json", "write_request_audit"]
