"""Wire format for video OCR recognition and text detection requests."""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import Any, Protocol


class _Target(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def pts(self) -> int: ...


class _Region(Protocol):
    @property
    def x(self) -> float: ...

    @property
    def y(self) -> float: ...

    @property
    def width(self) -> float: ...

    @property
    def height(self) -> float: ...


class VideoOCRRequestError(ValueError):
    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def build_video_ocr_request(
    *,
    time_base: str,
    targets: Iterable[_Target],
    regions: Iterable[_Region] = (),
    force_detection: bool = False,
) -> dict[str, Any]:
    """Select the wire fields from the caller's targets and regions."""
    payload = {
        "time_base": time_base,
        "targets": [{"id": target.id, "pts": target.pts} for target in targets],
        "regions": [
            {"x": region.x, "y": region.y, "width": region.width, "height": region.height}
            for region in regions
        ],
    }
    if force_detection:
        payload["force_detection"] = True
    return payload


def normalize_video_ocr_request(payload: object) -> dict[str, Any]:
    """Validate a decoded request and supply defaults for optional fields."""
    if not isinstance(payload, dict):
        raise VideoOCRRequestError(
            "video OCR request must be an object", reason="request_invalid"
        )
    time_base = str(payload.get("time_base") or "")
    try:
        if Fraction(time_base) <= 0:
            raise ValueError
    except (ValueError, ZeroDivisionError) as exc:
        raise VideoOCRRequestError(
            "video OCR time_base must be a positive fraction",
            reason="time_base_invalid",
        ) from exc
    targets = payload.get("targets")
    if not isinstance(targets, list) or not targets:
        raise VideoOCRRequestError(
            "video OCR targets must be a non-empty array", reason="targets_invalid"
        )
    normalized_targets: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for target in targets:
        if not isinstance(target, dict):
            raise VideoOCRRequestError(
                "video OCR target must be an object", reason="targets_invalid"
            )
        target_id = str(target.get("id") or "").strip()
        pts = target.get("pts")
        if not target_id or target_id in seen_ids or not isinstance(pts, int):
            raise VideoOCRRequestError(
                "video OCR targets require unique ids and integer PTS values",
                reason="targets_invalid",
            )
        seen_ids.add(target_id)
        normalized_targets.append({"id": target_id, "pts": pts})
    regions = payload.get("regions") or []
    if not isinstance(regions, list):
        raise VideoOCRRequestError(
            "video OCR regions must be an array", reason="regions_invalid"
        )
    for region in regions:
        if not _valid_region(region):
            raise VideoOCRRequestError(
                "video OCR regions must use normalized in-frame rectangles",
                reason="regions_invalid",
            )
    force_detection = payload.get("force_detection", False)
    if not isinstance(force_detection, bool):
        raise VideoOCRRequestError(
            "video OCR force_detection must be boolean",
            reason="force_detection_invalid",
        )
    return {
        "time_base": time_base,
        "targets": normalized_targets,
        "regions": regions,
        "force_detection": force_detection,
    }


def _valid_region(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    try:
        x = float(value["x"])
        y = float(value["y"])
        width = float(value["width"])
        height = float(value["height"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        0.0 <= x < 1.0
        and 0.0 <= y < 1.0
        and width > 0.0
        and height > 0.0
        and x + width <= 1.0
        and y + height <= 1.0
    )
