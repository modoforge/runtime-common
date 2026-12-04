"""Discovery helpers for external media executables."""

from __future__ import annotations

import shutil


def find_media_tool(name: str) -> str | None:
    if name not in {"ffmpeg", "ffprobe"}:
        raise ValueError(f"unsupported media tool: {name}")
    return shutil.which(name)


__all__ = ["find_media_tool"]