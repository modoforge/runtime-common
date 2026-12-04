"""Shared target-frame decoding for standalone video runtimes."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any


class VideoStreamNotFoundError(LookupError):
    def __init__(self, stream_index: int) -> None:
        super().__init__(f"video stream index {stream_index} does not exist")
        self.stream_index = stream_index


def select_target_frames(
    decoded_frames: Any,
    *,
    targets: list[dict[str, Any]],
    request_time_base: Fraction,
) -> Iterator[tuple[dict[str, Any], Any, int, int]]:
    pending = sorted(targets, key=lambda item: int(item["pts"]))
    target_index = 0
    previous = None
    previous_time: Fraction | None = None
    previous_frame_index: int | None = None
    for frame_index, frame in enumerate(decoded_frames):
        if frame.pts is None or frame.time_base is None:
            continue
        current_time = int(frame.pts) * Fraction(frame.time_base)
        while target_index < len(pending):
            target = pending[target_index]
            target_time = int(target["pts"]) * request_time_base
            if current_time < target_time:
                break
            chosen = frame
            chosen_time = current_time
            chosen_frame_index = frame_index
            if previous is not None and previous_time is not None and previous_frame_index is not None:
                if target_time - previous_time <= current_time - target_time:
                    chosen = previous
                    chosen_time = previous_time
                    chosen_frame_index = previous_frame_index
            yield target, chosen, round(chosen_time / request_time_base), chosen_frame_index
            target_index += 1
        previous = frame
        previous_time = current_time
        previous_frame_index = frame_index
        if target_index >= len(pending):
            break
    if (
        target_index < len(pending)
        and previous is not None
        and previous_time is not None
        and previous_frame_index is not None
    ):
        actual_pts = round(previous_time / request_time_base)
        for target in pending[target_index:]:
            yield target, previous, actual_pts, previous_frame_index


def group_video_targets(
    targets: list[dict[str, Any]],
    *,
    request_time_base: Fraction,
    maximum_sequential_gap: Fraction = Fraction(2),
) -> list[list[dict[str, Any]]]:
    pending = sorted(targets, key=lambda item: int(item["pts"]))
    groups: list[list[dict[str, Any]]] = []
    for target in pending:
        if not groups:
            groups.append([target])
            continue
        gap = (int(target["pts"]) - int(groups[-1][-1]["pts"])) * request_time_base
        if gap > maximum_sequential_gap:
            groups.append([target])
        else:
            groups[-1].append(target)
    return groups


def iter_target_frames(
    container: Any,
    stream: Any,
    *,
    targets: list[dict[str, Any]],
    request_time_base: Fraction,
) -> Iterator[tuple[dict[str, Any], Any, int, int | None]]:
    groups = group_video_targets(targets, request_time_base=request_time_base)
    stream_time_base = Fraction(stream.time_base)
    for group_index, group in enumerate(groups):
        first_time = int(group[0]["pts"]) * request_time_base
        sought = group_index > 0 or first_time > Fraction(2)
        if sought:
            container.seek(
                max(0, int(first_time / stream_time_base)),
                stream=stream,
                backward=True,
            )
        for target, frame, actual_pts, frame_index in select_target_frames(
            container.decode(stream),
            targets=group,
            request_time_base=request_time_base,
        ):
            yield target, frame, actual_pts, None if sought else frame_index


def process_video_targets(
    *,
    input_path: Path,
    source_stream_index: int,
    time_base: str,
    targets: list[dict[str, Any]],
    process_frame: Callable[[Any, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    import av

    request_time_base = Fraction(time_base)
    with av.open(str(input_path)) as container:
        stream = next(
            (candidate for candidate in container.streams.video if candidate.index == source_stream_index),
            None,
        )
        if stream is None:
            raise VideoStreamNotFoundError(source_stream_index)
        selected = iter_target_frames(
            container,
            stream,
            targets=targets,
            request_time_base=request_time_base,
        )
        cached_pts: int | None = None
        cached_payload: dict[str, Any] | None = None
        frames: list[dict[str, Any]] = []
        for target, frame, actual_pts, frame_index in selected:
            if actual_pts != cached_pts or cached_payload is None:
                cached_payload = process_frame(frame.to_ndarray(format="bgr24"), actual_pts)
                cached_pts = actual_pts
            frames.append({
                "target_id": str(target["id"]),
                "requested_pts": int(target["pts"]),
                "actual_pts": actual_pts,
                "time_base": time_base,
                "frame_index": frame_index,
                **cached_payload,
            })
    return frames


def region_pixels(
    region: dict[str, Any],
    *,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    left = max(0, min(width - 1, round(float(region["x"]) * width)))
    top = max(0, min(height - 1, round(float(region["y"]) * height)))
    right = max(left + 1, min(width, round((float(region["x"]) + float(region["width"])) * width)))
    bottom = max(top + 1, min(height, round((float(region["y"]) + float(region["height"])) * height)))
    return left, top, right, bottom


__all__ = [
    "VideoStreamNotFoundError",
    "group_video_targets",
    "iter_target_frames",
    "process_video_targets",
    "region_pixels",
    "select_target_frames",
]