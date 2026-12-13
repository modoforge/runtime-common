"""Isolate runtime environment variables and ModoForge home across every test."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

_TRACKED_PREFIXES = ("MODOFORGE_",)


def _tracked(key: str) -> bool:
    return key.startswith(_TRACKED_PREFIXES)


@pytest.fixture(autouse=True)
def _isolate_runtime_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    for key in list(os.environ):
        if _tracked(key):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / ".modoforge"))
    try:
        yield
    finally:
        for key in list(os.environ):
            if _tracked(key):
                os.environ.pop(key, None)
