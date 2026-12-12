"""Minimal structural provider protocols shared across runtimes.

Single-provider runtimes do not need a per-runtime ``providers/base.py`` ABC:
each model exposes its own model-specific inference signature (which CLI and
server layers inspect directly), while these lightweight ``Protocol`` types
capture the small lifecycle surface shared across runtimes.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class HealthCheckProvider(Protocol):
    """Any runtime provider that exposes a name and readiness probe."""

    name: str

    def health_check(self) -> tuple[bool, str]: ...


@runtime_checkable
class TTSProvider(HealthCheckProvider, Protocol):
    """Minimal lifecycle contract shared by TTS runtime providers.

    ``synthesize`` is intentionally left unconstrained here because every TTS
    model family exposes its own typed synthesis parameters, which the shared
    TTS server inspects via ``inspect.signature``.
    """

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: Mapping[str, Any],
    ) -> None: ...

    def download_model(self, *, model: str) -> None: ...


@runtime_checkable
class ASRProvider(HealthCheckProvider, Protocol):
    """Minimal lifecycle contract shared by ASR runtime providers."""

    def download_model(self, *, model: str) -> None: ...


@runtime_checkable
class VADProvider(HealthCheckProvider, Protocol):
    """Minimal lifecycle contract shared by VAD runtime providers."""

    def download_model(self, *, model: str) -> None: ...


@runtime_checkable
class ForcedAlignmentProvider(HealthCheckProvider, Protocol):
    """Minimal contract shared by forced-alignment runtime providers."""

    def align(
        self,
        *,
        audio: Path,
        input_payload: dict[str, Any],
        model: str,
        device: str,
        language: str,
        batch_size: int,
        **kwargs: Any,
    ) -> dict[str, Any]: ...


@runtime_checkable
class SpeechEnhancementProvider(HealthCheckProvider, Protocol):
    """Minimal contract shared by speech-enhancement runtime providers."""

    def enhance(
        self,
        *,
        audio: Path,
        output_audio: Path,
        model: str,
        device: str,
    ) -> None: ...

    def download_model(self, *, model: str, device: str) -> None: ...


__all__ = [
    "ASRProvider",
    "ForcedAlignmentProvider",
    "HealthCheckProvider",
    "SpeechEnhancementProvider",
    "TTSProvider",
    "VADProvider",
]
