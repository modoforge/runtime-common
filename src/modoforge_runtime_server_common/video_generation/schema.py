"""Wire schemas for finite video-and-audio Generations."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VideoInputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


class VideoReferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["image", "video", "audio"]
    path: str


class LoraSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    scale: float = 1.0


class VideoGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    prompt: str
    output_path: str
    image: VideoInputRequest | None = None
    last_image: VideoInputRequest | None = None
    references: list[VideoReferenceRequest] = Field(default_factory=list)
    height: int | None = None
    width: int | None = None
    duration: float | None = None
    seed: int | None = None
    loras: list[LoraSelectionRequest] = Field(default_factory=list)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_shape(self):
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty")
        if (self.height is None) != (self.width is None):
            raise ValueError("height and width must be passed together")
        return self


__all__ = [
    "LoraSelectionRequest", "VideoGenerationRequest", "VideoInputRequest", "VideoReferenceRequest",
]
