"""Wire schema for finite video-Foley Generations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class VideoFoleyReferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


class VideoFoleyVideoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


class VideoFoleyGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    video: VideoFoleyVideoRequest
    output_path: str
    prompt: str | None = None
    negative_prompt: str | None = None
    reference_audio: VideoFoleyReferenceRequest | None = None
    duration_sec: float | None = None
    seed: int | None = None
    sample_count: int = 1
    output_format: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "VideoFoleyGenerationRequest",
    "VideoFoleyReferenceRequest",
    "VideoFoleyVideoRequest",
]
