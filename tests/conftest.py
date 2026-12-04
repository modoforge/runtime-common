"""Runtime entry points assign environment variables directly; put them back after every test."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

_TRACKED_PREFIXES = ("MODOFORGE_",)
_TRACKED_KEYS = (
    "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME", "MODELSCOPE_CACHE",
    "XDG_CACHE_HOME", "AUDIO_SEPARATOR_MODEL_DIR",
)


def _tracked(key: str) -> bool:
    return key.startswith(_TRACKED_PREFIXES) or key in _TRACKED_KEYS


@pytest.fixture(autouse=True)
def _restore_runtime_env() -> Iterator[None]:
    snapshot = {key: value for key, value in os.environ.items() if _tracked(key)}
    try:
        yield
    finally:
        for key in [key for key in os.environ if _tracked(key) and key not in snapshot]:
            del os.environ[key]
        os.environ.update(snapshot)
