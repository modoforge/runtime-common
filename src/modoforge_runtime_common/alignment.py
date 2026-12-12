"""Shared request/response helpers for forced-alignment runtimes."""

from __future__ import annotations

from typing import Any

from .errors import InvalidArgumentError


def parse_alignment_request(input_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate and normalize a forced-alignment request payload into segments."""
    if not isinstance(input_payload, dict):
        raise InvalidArgumentError("alignment input must be an object")
    segments = input_payload.get("segments")
    if not isinstance(segments, list):
        raise InvalidArgumentError("alignment input must contain a segments array")
    output: list[dict[str, Any]] = []
    for index, value in enumerate(segments):
        if not isinstance(value, dict):
            raise InvalidArgumentError(f"alignment segment {index} must be an object")
        try:
            output.append({
                "index": int(value["index"]),
                "start": float(value["start"]),
                "end": float(value["end"]),
                "text": str(value["text"]),
                "speaker_id": str(value.get("speaker_id", "UNKNOWN")),
            })
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidArgumentError(
                f"alignment segment {index} must contain index/start/end/text"
            ) from exc
    return output


def build_alignment_response(
    *,
    granularity: str,
    segments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the canonical forced-alignment response envelope."""
    return {"granularity": granularity, "segments": list(segments)}


__all__ = [
    "build_alignment_response",
    "parse_alignment_request",
]
