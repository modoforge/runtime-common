"""Consistent terminal output for model download commands."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass


_COLOR_CODES = {"bold": "1", "cyan": "36", "green": "32", "yellow": "33"}


def _supports_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _style(text: str, style: str) -> str:
    if not _supports_color():
        return text
    code = _COLOR_CODES.get(style)
    if not code:
        return text
    return f"\033[{code}m{text}\033[0m"


def _emit(line: str = "") -> None:
    print(line, flush=True)


@dataclass(frozen=True)
class DownloadSpan:
    index: int
    total: int
    provider: str
    model: str
    device: str | None
    started_at: float


class ModelDownloadReporter:
    def __init__(
        self,
        *,
        runtime: str,
        action: str,
        providers: list[str],
        total: int,
        device: str | None = None,
    ) -> None:
        self.runtime = runtime
        self.action = action
        self.providers = providers
        self.total = total
        self.device = device

    def header(self) -> None:
        _emit(_style("Model downloads", "bold"))
        _emit(f"  runtime   {self.runtime}")
        _emit(f"  action    {self.action}")
        _emit(f"  providers {', '.join(self.providers) or '-'}")
        _emit(f"  models    {self.total}")
        if self.device:
            _emit(f"  device    {self.device}")
        _emit()

    def start(
        self,
        *,
        index: int,
        provider: str,
        model: str,
        device: str | None = None,
    ) -> DownloadSpan:
        span = DownloadSpan(
            index=index,
            total=max(self.total, index),
            provider=provider,
            model=model,
            device=device or self.device,
            started_at=time.monotonic(),
        )
        device_text = f"  device={span.device}" if span.device else ""
        _emit(_style(f"[{span.index}/{span.total}] {provider}{device_text}", "cyan"))
        _emit(f"  model    {model}")
        _emit(f"  status   {_style('DOWNLOADING', 'cyan')}")
        return span

    def progress(self, span: DownloadSpan, message: str) -> None:
        del span
        _emit(f"  detail   {message}")

    def done(self, span: DownloadSpan, note: str = "ready") -> None:
        elapsed = time.monotonic() - span.started_at
        _emit(f"  status   {_style('OK', 'green')} {note} ({elapsed:.1f}s)")
        _emit()

    def skip(self, provider: str, reason: str) -> None:
        _emit(f"{_style('SKIP', 'yellow')} {provider}  {reason}")


__all__ = ["DownloadSpan", "ModelDownloadReporter"]
