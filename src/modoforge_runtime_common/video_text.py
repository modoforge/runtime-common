"""Low-cost text-appearance gating for fixed video regions."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

from .video import region_pixels


Detection = dict[str, Any]


@dataclass
class _RegionState:
    signature: str | None = None
    candidate_signature: str | None = None
    detections: list[Detection] = field(default_factory=list)
    last_detection_time: Fraction | None = None


class VideoTextAppearanceGate:
    def __init__(
        self,
        *,
        maximum_distance_ratio: float = 0.12,
        detection_heartbeat_sec: float = 2.0,
        force_detection: bool = False,
    ) -> None:
        if not 0.0 <= maximum_distance_ratio <= 1.0:
            raise ValueError("appearance distance ratio must be normalized")
        if detection_heartbeat_sec <= 0:
            raise ValueError("detection heartbeat must be positive")
        self.maximum_distance_ratio = maximum_distance_ratio
        self.detection_heartbeat = Fraction(str(detection_heartbeat_sec))
        self.force_detection = force_detection
        self._states: dict[int, _RegionState] = {}

    def analyze(
        self,
        image: Any,
        *,
        regions: list[dict[str, Any]],
        actual_pts: int,
        time_base: str,
        detect_region: Callable[[Any], list[Detection]],
    ) -> dict[str, Any]:
        height, width = image.shape[:2]
        selected_regions = regions or [{"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0}]
        frame_time = actual_pts * Fraction(time_base)
        detections: list[Detection] = []
        appearances: list[dict[str, Any]] = []
        for region_index, region in enumerate(selected_regions):
            left, top, right, bottom = region_pixels(region, width=width, height=height)
            crop = image[top:bottom, left:right]
            state = self._states.setdefault(region_index, _RegionState())
            tracked_polygons = [item["polygon"] for item in state.detections]
            candidate_signature, candidate_foreground_ratio = text_appearance(crop)
            if tracked_polygons:
                signature, foreground_ratio = text_appearance(crop, polygons=tracked_polygons)
            else:
                signature, foreground_ratio = candidate_signature, candidate_foreground_ratio
            change_score = (
                1.0
                if state.signature is None
                else appearance_distance_ratio(state.signature, signature)
            )
            candidate_change_score = (
                1.0
                if state.candidate_signature is None
                else appearance_distance_ratio(state.candidate_signature, candidate_signature)
            )
            heartbeat_due = (
                state.last_detection_time is None
                or frame_time - state.last_detection_time >= self.detection_heartbeat
            )
            detection_performed = (
                self.force_detection
                or state.signature is None
                or not state.detections
                or change_score > self.maximum_distance_ratio
                or candidate_change_score > self.maximum_distance_ratio
                or heartbeat_due
            )
            if detection_performed:
                state.detections = detect_region(crop)
                state.last_detection_time = frame_time
                tracked_polygons = [item["polygon"] for item in state.detections]
                signature, foreground_ratio = text_appearance(crop, polygons=tracked_polygons)
                change_score = (
                    1.0
                    if state.signature is None
                    else appearance_distance_ratio(state.signature, signature)
                )
            state.signature = signature
            state.candidate_signature = candidate_signature
            appearances.append({
                "region_index": region_index,
                "signature": signature,
                "foreground_ratio": foreground_ratio,
                "change_score": change_score,
                "detection_performed": detection_performed,
            })
            for item in state.detections:
                detections.append({
                    **item,
                    "polygon": [
                        [float(point[0]) + left, float(point[1]) + top]
                        for point in item["polygon"]
                    ],
                })
        return {
            "image_width": width,
            "image_height": height,
            "detections": detections,
            "region_appearances": appearances,
        }


def text_appearance(
    image: Any,
    *,
    polygons: list[Any] | None = None,
) -> tuple[str, float]:
    import numpy as np
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

    if image.size == 0:
        return "0" * 32, 0.0
    source = Image.fromarray(image[..., ::-1] if image.ndim == 3 else image)
    gray = source.convert("L")
    mask_image = Image.new("L", gray.size, 255)
    if polygons:
        mask_image.paste(0, (0, 0, *gray.size))
        drawing = ImageDraw.Draw(mask_image)
        for polygon in polygons:
            drawing.polygon([(float(point[0]), float(point[1])) for point in polygon], fill=255)
        mask_image = mask_image.filter(ImageFilter.MaxFilter(5))
        gray = Image.composite(gray, Image.new("L", gray.size), mask_image)
    gray = ImageOps.autocontrast(gray)
    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.uint8)
    local_mean = gray.filter(ImageFilter.GaussianBlur(radius=2.0))
    contrast = np.asarray(ImageChops.difference(gray, local_mean), dtype=np.uint8)
    threshold = max(12, int(np.percentile(contrast, 75)))
    foreground = np.maximum(edges, np.where(contrast >= threshold, 255, 0).astype(np.uint8))
    mask = np.asarray(mask_image, dtype=np.uint8)
    foreground = np.where(mask > 0, foreground, 0).astype(np.uint8)
    reduced = np.asarray(
        Image.fromarray(foreground).resize((17, 8), Image.Resampling.BOX),
        dtype=np.uint8,
    )
    bits = reduced[:, :16] >= 16
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    denominator = max(1, int(np.count_nonzero(mask)))
    ratio = min(1.0, float(np.count_nonzero(foreground)) / denominator)
    return f"{value:032x}", ratio


def appearance_distance_ratio(first: str, second: str) -> float:
    try:
        first_value = int(first, 16)
        second_value = int(second, 16)
    except ValueError:
        return 0.0 if first == second else 1.0
    bit_count = max(len(first), len(second)) * 4
    if bit_count == 0:
        return 0.0
    return (first_value ^ second_value).bit_count() / bit_count


__all__ = ["VideoTextAppearanceGate", "appearance_distance_ratio", "text_appearance"]