"""TTS runtimes: speech over the server's HTTP API, voice cloning and design over the CLI."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, TypedDict

from .commands import Command, Flag
from .server import ServerError


SPEECH_PATH = "/v1/audio/speech"
SPEECH_BATCHES_PATH = "/v1/audio/speech/batches"

# Set for ``server run``: the package the server loads providers, parameters and devices from.
RUNTIME_PACKAGE_ENV = "MODOFORGE_TTS_RUNTIME_PACKAGE"
RUNTIME_NAME_ENV = "MODOFORGE_TTS_RUNTIME_NAME"

COMPLETED = "completed"
COMPLETED_WITH_ERRORS = "completed_with_errors"
FAILED = "failed"


class SpeechOptions(TypedDict, total=False):
    """Modoforge-section options that every runtime offering them names alike.

    A runtime adds its own options next to these. ``output`` is an absolute
    path and is the one option every runtime takes.
    """

    output: str
    reference_audio: str
    reference_text: str
    reference_language: str
    language: str
    sample_rate: int


class SpeechItem(TypedDict, total=False):
    """One utterance. A batch item must carry ``custom_id`` and an ``output`` option."""

    custom_id: str
    input: str
    voice: str
    speed: float
    instructions: str
    extra_body: dict[str, Any]


class SpeechRequest(SpeechItem, total=False):
    """Body of SPEECH_PATH. Without an ``output`` option the response is the audio itself."""

    model: str
    response_format: str


class SpeechBatchRequest(TypedDict, total=False):
    """Body of SPEECH_BATCHES_PATH. ``defaults`` fills what an item leaves unset."""

    model: str
    voice: str
    response_format: str
    defaults: dict[str, Any]
    items: list[SpeechItem]


class SpeechResult(TypedDict, total=False):
    """JSON response of SPEECH_PATH for a request that named an ``output``."""

    output: str
    format: str
    duration_sec: float | None
    model: str
    voice: str | None
    size_bytes: int | None


class SpeechBatchItemResult(TypedDict, total=False):
    """``status`` is COMPLETED with ``output``, or FAILED with ``error``."""

    custom_id: str
    status: str
    output: str
    duration_sec: float | None
    error: ServerError


class SpeechBatchResult(TypedDict, total=False):
    """``status`` is COMPLETED, or COMPLETED_WITH_ERRORS when any item failed."""

    id: str
    object: str
    model: str
    status: str
    items: list[SpeechBatchItemResult]


# A runtime offers the optional flags it supports and adds its own after them.
CLONE = Command(("clone",), (
    Flag("--provider", required=True), Flag("--model"),
    Flag("--reference-audio", required=True), Flag("--artifact-dir", required=True),
    Flag("--device"), Flag("--reference-text"), Flag("--language"), Flag("--reference-language"),
))

DESIGN = Command(("design",), (
    Flag("--provider", required=True), Flag("--model"),
    Flag("--artifact-dir", required=True), Flag("--device"),
))


class VoiceDescriptor(TypedDict, total=False):
    """The JSON object ``clone`` and ``design`` print on stdout.

    ``args`` is what later speech requests pass back to the runtime; file
    paths in it are relative to ``--artifact-dir``. A runtime may add
    top-level fields of its own next to these.
    """

    mode: str
    model: str | None
    args: dict[str, Any]


def voice_descriptor_line(mode: str, args: Mapping[str, Any], **metadata: Any) -> str:
    """Return the stdout line for a voice; ``metadata`` are its other top-level fields."""
    return json.dumps({"mode": mode, **metadata, "args": dict(args)}, ensure_ascii=False) + "\n"


def voice_descriptor_error(descriptor: Mapping[str, Any]) -> str | None:
    """Return what makes ``descriptor`` unusable, or ``None`` when it is well formed."""
    mode = descriptor.get("mode")
    if not isinstance(mode, str) or not mode:
        return "missing string 'mode'"
    if not isinstance(descriptor.get("args"), dict):
        return "missing object 'args'"
    return None


__all__ = [
    "CLONE", "COMPLETED", "COMPLETED_WITH_ERRORS", "DESIGN", "FAILED", "RUNTIME_NAME_ENV",
    "RUNTIME_PACKAGE_ENV", "SPEECH_BATCHES_PATH", "SPEECH_PATH", "SpeechBatchItemResult",
    "SpeechBatchRequest", "SpeechBatchResult", "SpeechItem", "SpeechOptions", "SpeechRequest",
    "SpeechResult", "VoiceDescriptor", "voice_descriptor_error", "voice_descriptor_line",
]
