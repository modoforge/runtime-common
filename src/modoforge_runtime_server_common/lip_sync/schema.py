"""Wire schemas for finite visual-and-audio lip-sync Generations."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LipSyncVisualRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["image", "video"]
    path: str


class LipSyncAudioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


class LipSyncGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    visual: LipSyncVisualRequest
    audio: LipSyncAudioRequest
    output_path: str
    extra_body: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "LipSyncAudioRequest", "LipSyncGenerationRequest", "LipSyncVisualRequest",
]
