"""Wire schemas for finite image Generations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImageInputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


class LoraSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    scale: float = 1.0


class ImageGenerationRequest(BaseModel):
    """One text-to-image or image-conditioned generation writing a single file.

    ``images`` are the ordered condition images (empty for text-to-image). The canvas
    comes from ``height``/``width``, or from ``aspect_ratio`` + ``resolution_tier``,
    or from the condition images when all are omitted.
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    prompt: str
    output_path: str
    images: list[ImageInputRequest] = Field(default_factory=list)
    negative_prompt: str | None = None
    height: int | None = None
    width: int | None = None
    aspect_ratio: str | None = None
    resolution_tier: str | None = None
    seed: int | None = None
    loras: list[LoraSelectionRequest] = Field(default_factory=list)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_shape(self):
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty")
        if (self.height is None) != (self.width is None):
            raise ValueError("height and width must be passed together")
        if self.height is not None and self.aspect_ratio is not None:
            raise ValueError("pass either height/width or aspect_ratio, not both")
        return self


__all__ = ["ImageGenerationRequest", "ImageInputRequest", "LoraSelectionRequest"]
