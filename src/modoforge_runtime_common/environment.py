"""Canonical ModoForge home, model, installation, and third-party paths."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path


MODOFORGE_HOME_ENV = "MODOFORGE_HOME"
MODOFORGE_MODELS_DIR_ENV = "MODOFORGE_MODELS_DIR"
DEFAULT_MODOFORGE_HOME_DIRNAME = ".modoforge"
DEFAULT_MODELS_DIRNAME = "models"
DEFAULT_RUNTIMES_DIRNAME = "runtimes"
DEFAULT_RUNTIME_PROFILE = "cpu"


def modoforge_home(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the process-wide ModoForge home without caching environment state."""
    source = os.environ if env is None else env
    raw = source.get(MODOFORGE_HOME_ENV)
    if raw:
        return Path(raw).expanduser().resolve()
    return Path.home() / DEFAULT_MODOFORGE_HOME_DIRNAME


def modoforge_models_root(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the process-wide root shared by all runtime model domains."""
    source = os.environ if env is None else env
    raw = source.get(MODOFORGE_MODELS_DIR_ENV)
    if raw:
        return Path(raw).expanduser().resolve()
    return modoforge_home(source) / DEFAULT_MODELS_DIRNAME


def runtime_install_dir(
    runtime_name: str,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve one runtime installation directory from its derived HOME variable."""
    source = os.environ if env is None else env
    raw = source.get(_runtime_env_name(runtime_name, "HOME"))
    if raw:
        return Path(raw).expanduser().resolve()

    python_path = Path(sys.executable).absolute()
    venv_root = python_path.parent.parent
    if venv_root.name == ".venv":
        return venv_root.parent
    return (
        modoforge_home(source)
        / DEFAULT_RUNTIMES_DIRNAME
        / runtime_name
        / DEFAULT_RUNTIME_PROFILE
    )


def third_party_root(
    runtime_name: str,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve one runtime third-party root from its derived environment variable."""
    source = os.environ if env is None else env
    raw = source.get(_runtime_env_name(runtime_name, "THIRD_PARTY"))
    if raw:
        return Path(raw).expanduser().resolve()
    return runtime_install_dir(runtime_name, source) / "third_party"


def _runtime_env_name(runtime_name: str, suffix: str) -> str:
    token = runtime_name.replace("-", "_").upper()
    return f"MODOFORGE_{token}_{suffix}"


__all__ = [
    "DEFAULT_MODOFORGE_HOME_DIRNAME",
    "DEFAULT_MODELS_DIRNAME",
    "DEFAULT_RUNTIMES_DIRNAME",
    "DEFAULT_RUNTIME_PROFILE",
    "MODOFORGE_HOME_ENV",
    "MODOFORGE_MODELS_DIR_ENV",
    "modoforge_home",
    "modoforge_models_root",
    "runtime_install_dir",
    "third_party_root",
]
