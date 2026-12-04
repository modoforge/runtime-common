"""Wire schemas for finite avatar-video Generations and Sessions."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AvatarMaterialRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["image", "video"]
    path: str


class AvatarSpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_path: str


class AvatarBoundingBoxRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x_min: int
    y_min: int
    x_max: int
    y_max: int


class AvatarGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    avatar_id: str | None = None
    material: AvatarMaterialRequest | None = None
    speech: AvatarSpeechRequest
    additional_speeches: list[AvatarSpeechRequest] = Field(default_factory=list)
    output_path: str
    speaker_count: int = 1
    speaker_audio_slots: list[int] = Field(default_factory=list)
    speaker_bboxes: list[AvatarBoundingBoxRequest | None] = Field(default_factory=list)
    background_speaker_bboxes: list[AvatarBoundingBoxRequest] = Field(default_factory=list)
    speaker_audio_mode: Literal["parallel", "sequential"] | None = None
    prompt: str | None = None
    negative_prompt: str | None = None
    width: int | None = None
    height: int | None = None
    resolution: str | None = None
    fps: int | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_avatar_input(self):
        if self.avatar_id is not None and self.material is not None:
            raise ValueError("avatar_id and material are mutually exclusive")
        if self.speaker_count < 1:
            raise ValueError("speaker_count must be at least 1")
        return self


class AvatarSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    avatar_id: str
    options: dict[str, Any] = Field(default_factory=dict)


class AvatarUtteranceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    utterance_id: str
    speech: AvatarSpeechRequest
    output_path: str
    extra_body: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "AvatarBoundingBoxRequest", "AvatarGenerationRequest", "AvatarMaterialRequest",
    "AvatarSessionRequest", "AvatarSpeechRequest", "AvatarUtteranceRequest",
]
