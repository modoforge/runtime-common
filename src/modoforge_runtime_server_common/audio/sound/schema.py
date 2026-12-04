"""Wire schema for finite text/reference-to-sound Generations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SoundReferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


class SoundGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    prompt: str
    output_path: str
    duration_sec: float | None = None
    loop: bool | None = None
    negative_prompt: str | None = None
    reference_audio: SoundReferenceRequest | None = None
    seed: int | None = None
    sample_count: int = 1
    output_format: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


__all__ = ["SoundGenerationRequest", "SoundReferenceRequest"]
