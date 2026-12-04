"""Wire schema for finite music Generations."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class MusicReferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["reference", "vocal", "melody", "instrumental"] = "reference"
    path: str


class MusicGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    prompt: str
    output_path: str
    mode: Literal["prompt_to_song", "lyrics_to_song", "instrumental", "soundtrack"] = "instrumental"
    lyrics: str | None = None
    styles: list[str] = Field(default_factory=list)
    negative_prompt: str | None = None
    references: list[MusicReferenceRequest] = Field(default_factory=list)
    duration_sec: float | None = None
    seed: int | None = None
    sample_count: int = 1
    output_format: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


__all__ = ["MusicGenerationRequest", "MusicReferenceRequest"]
