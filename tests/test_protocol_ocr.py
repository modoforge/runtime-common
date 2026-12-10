import json
from types import SimpleNamespace

import pytest

from modoforge_runtime_protocol.ocr import (
    VideoOCRRequestError,
    build_video_ocr_request,
    normalize_video_ocr_request,
)


@pytest.mark.parametrize("force", [False, True])
def test_video_request_round_trip(force):
    target = SimpleNamespace(id=" frame ", pts=0)
    region = SimpleNamespace(x=0, y=0.5, width=1, height=0.5, discovery_reasons=("text",))
    request = build_video_ocr_request(
        time_base="1/90000", targets=[target], regions=[region], force_detection=force,
    )
    assert ("force_detection" in request) == force
    assert normalize_video_ocr_request(json.loads(json.dumps(request))) == {
        "time_base": "1/90000",
        "targets": [{"id": "frame", "pts": 0}],
        "regions": [{"x": 0, "y": 0.5, "width": 1, "height": 0.5}],
        "force_detection": force,
    }


def test_video_request_defaults():
    targets = [{"id": "a", "pts": -1}]
    assert normalize_video_ocr_request({"time_base": 1, "targets": targets}) == {
        "time_base": "1", "targets": targets, "regions": [], "force_detection": False,
    }


@pytest.mark.parametrize(("payload", "reason"), [
    ([], "request_invalid"),
    ({"time_base": "1/0"}, "time_base_invalid"),
    ({"time_base": "1", "targets": [{"id": "a", "pts": 0}, {"id": " a ", "pts": 1}]}, "targets_invalid"),
    ({"time_base": "1", "targets": [{"id": "a", "pts": "10"}]}, "targets_invalid"),
    ({"time_base": "1", "targets": [{"id": "a", "pts": 0}],
      "regions": [{"x": 0.9, "y": 0, "width": 0.2, "height": 1}]}, "regions_invalid"),
    ({"time_base": "1", "targets": [{"id": "a", "pts": 0}], "force_detection": 0}, "force_detection_invalid"),
])
def test_video_request_error_reasons(payload, reason):
    with pytest.raises(VideoOCRRequestError) as error:
        normalize_video_ocr_request(payload)
    assert error.value.reason == reason
