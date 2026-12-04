"""Wire schemas for TTS speech and batch requests."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    custom_id: str | None = None
    voice: str | None = None
    input: str
    response_format: str = "wav"
    speed: float | None = None
    instructions: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


class SpeechBatchItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    custom_id: str
    input: str
    voice: str | None = None
    speed: float | None = None
    instructions: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


class SpeechBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    voice: str | None = None
    response_format: str = "wav"
    defaults: dict[str, Any] = Field(default_factory=dict)
    items: list[SpeechBatchItem]


__all__ = ["SpeechBatchItem", "SpeechBatchRequest", "SpeechRequest"]
