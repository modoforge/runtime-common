"""Contract tests for shared video frame selection and text appearance gating."""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import pytest

from modoforge_runtime_common.video import iter_target_frames, select_target_frames

_FULL_FRAME_BOX = [[20.0, 10.0], [100.0, 10.0], [100.0, 50.0], [20.0, 50.0]]


def _frame(pts: int, *, time_base: str = "1/1000") -> SimpleNamespace:
    return SimpleNamespace(pts=pts, time_base=Fraction(time_base))


def test_select_target_frames_chooses_nearest_irregular_timing_frame() -> None:
    decoded = [_frame(0), _frame(417), _frame(834), _frame(1251)]
    targets = [{"id": "t0", "pts": 0}, {"id": "t1", "pts": 500}, {"id": "t2", "pts": 1100}]

    selected = list(
        select_target_frames(decoded, targets=targets, request_time_base=Fraction(1, 1000)),
    )

    assert [(t["id"], actual_pts, idx) for t, _frame, actual_pts, idx in selected] == [
        ("t0", 0, 0),
        ("t1", 417, 1),
        ("t2", 1251, 3),
    ]


def test_iter_target_frames_seeks_between_sparse_target_groups() -> None:
    seeks: list[tuple[int, bool]] = []
    stream = SimpleNamespace(time_base=Fraction(1, 1000))
    frames = [_frame(pts) for pts in (0, 200, 400, 10000, 10200, 10400)]

    class FakeContainer:
        def __init__(self) -> None:
            self._offset = 0

        def seek(self, offset: int, *, stream: object, backward: bool) -> None:
            del stream
            seeks.append((offset, backward))
            self._offset = offset

        def decode(self, stream: object):
            del stream
            return (f for f in frames if f.pts >= self._offset)

    targets = [
        {"id": "a", "pts": 100},
        {"id": "b", "pts": 350},
        {"id": "c", "pts": 10150},
        {"id": "d", "pts": 10350},
    ]

    selected = list(
        iter_target_frames(FakeContainer(), stream, targets=targets, request_time_base=Fraction(1, 1000)),
    )

    assert seeks == [(10150, True)]
    assert [(t["id"], actual_pts, idx) for t, _frame, actual_pts, idx in selected] == [
        ("a", 0, 0),
        ("b", 400, 2),
        ("c", 10200, None),
        ("d", 10400, None),
    ]


def _blank_frame(np, glyph: tuple[slice, slice] | None = None):
    image = np.zeros((64, 160, 3), dtype=np.uint8)
    if glyph is not None:
        image[glyph] = 255
    return image


def _detect_with(polygon: list[list[float]] | None):
    calls: list[tuple[int, int]] = []

    def detect_region(crop):
        calls.append(crop.shape[:2])
        if polygon is None:
            return []
        return [{"polygon": polygon, "confidence": 0.9}]

    return calls, detect_region


def test_video_text_gate_skips_stable_frames_and_runs_heartbeat_detection() -> None:
    np = pytest.importorskip("numpy")
    from modoforge_runtime_common.video_text import VideoTextAppearanceGate

    image = _blank_frame(np, (slice(20, 44), slice(40, 120)))
    calls, detect_region = _detect_with(_FULL_FRAME_BOX)
    gate = VideoTextAppearanceGate(detection_heartbeat_sec=2.0)

    first = gate.analyze(image, regions=[], actual_pts=0, time_base="1/1000", detect_region=detect_region)
    stable = gate.analyze(image, regions=[], actual_pts=200, time_base="1/1000", detect_region=detect_region)
    heartbeat = gate.analyze(image, regions=[], actual_pts=2100, time_base="1/1000", detect_region=detect_region)

    assert calls == [(64, 160), (64, 160)]
    assert first["region_appearances"][0]["detection_performed"] is True
    assert stable["region_appearances"][0]["detection_performed"] is False
    assert stable["detections"] == first["detections"]
    assert heartbeat["region_appearances"][0]["detection_performed"] is True


def test_video_text_gate_rechecks_empty_state_on_next_target() -> None:
    np = pytest.importorskip("numpy")
    from modoforge_runtime_common.video_text import VideoTextAppearanceGate

    image = _blank_frame(np)
    calls, detect_region = _detect_with(None)
    gate = VideoTextAppearanceGate(detection_heartbeat_sec=2.0)

    first = gate.analyze(image, regions=[], actual_pts=0, time_base="1/1000", detect_region=detect_region)
    second = gate.analyze(image, regions=[], actual_pts=200, time_base="1/1000", detect_region=detect_region)

    assert len(calls) == 2
    assert first["region_appearances"][0]["detection_performed"] is True
    assert second["region_appearances"][0]["detection_performed"] is True


def test_video_text_gate_can_force_detection_for_every_target() -> None:
    np = pytest.importorskip("numpy")
    from modoforge_runtime_common.video_text import VideoTextAppearanceGate

    image = _blank_frame(np, (slice(20, 44), slice(40, 120)))
    calls, detect_region = _detect_with(_FULL_FRAME_BOX)
    gate = VideoTextAppearanceGate(force_detection=True)

    gate.analyze(image, regions=[], actual_pts=0, time_base="1/1000", detect_region=detect_region)
    second = gate.analyze(image, regions=[], actual_pts=40, time_base="1/1000", detect_region=detect_region)

    assert len(calls) == 2
    assert second["region_appearances"][0]["detection_performed"] is True


def test_video_text_gate_detects_changed_tracked_glyphs() -> None:
    np = pytest.importorskip("numpy")
    from modoforge_runtime_common.video_text import VideoTextAppearanceGate

    first_image = _blank_frame(np, (slice(20, 44), slice(40, 72)))
    changed_image = _blank_frame(np, (slice(20, 44), slice(88, 120)))
    calls, detect_region = _detect_with([[20.0, 10.0], [140.0, 10.0], [140.0, 54.0], [20.0, 54.0]])
    gate = VideoTextAppearanceGate()

    gate.analyze(first_image, regions=[], actual_pts=0, time_base="1/1000", detect_region=detect_region)
    changed = gate.analyze(changed_image, regions=[], actual_pts=200, time_base="1/1000", detect_region=detect_region)

    assert len(calls) == 2
    assert changed["region_appearances"][0]["detection_performed"] is True
    assert changed["region_appearances"][0]["change_score"] > 0.12


def test_video_text_gate_detects_new_glyphs_outside_tracked_polygon() -> None:
    np = pytest.importorskip("numpy")
    from modoforge_runtime_common.video_text import VideoTextAppearanceGate

    first_image = _blank_frame(np, (slice(20, 44), slice(32, 64)))
    changed_image = first_image.copy()
    changed_image[20:44, 104:136] = 255
    calls, detect_region = _detect_with([[28.0, 16.0], [68.0, 16.0], [68.0, 48.0], [28.0, 48.0]])
    gate = VideoTextAppearanceGate()

    gate.analyze(first_image, regions=[], actual_pts=0, time_base="1/1000", detect_region=detect_region)
    changed = gate.analyze(changed_image, regions=[], actual_pts=200, time_base="1/1000", detect_region=detect_region)

    assert len(calls) == 2
    assert changed["region_appearances"][0]["detection_performed"] is True


def test_video_text_gate_keeps_tracked_appearance_stable_across_background_change() -> None:
    np = pytest.importorskip("numpy")
    from modoforge_runtime_common.video_text import VideoTextAppearanceGate

    first_image = _blank_frame(np, (slice(20, 44), slice(56, 104)))
    changed_image = first_image.copy()
    changed_image[::4, :40] = 255
    changed_image[2::4, 120:] = 255
    _calls, detect_region = _detect_with([[52.0, 16.0], [108.0, 16.0], [108.0, 48.0], [52.0, 48.0]])
    gate = VideoTextAppearanceGate()

    first = gate.analyze(first_image, regions=[], actual_pts=0, time_base="1/1000", detect_region=detect_region)
    changed = gate.analyze(changed_image, regions=[], actual_pts=200, time_base="1/1000", detect_region=detect_region)

    first_appearance = first["region_appearances"][0]
    changed_appearance = changed["region_appearances"][0]
    assert changed_appearance["detection_performed"] is True
    assert changed_appearance["signature"] == first_appearance["signature"]
    assert changed_appearance["change_score"] == 0.0
