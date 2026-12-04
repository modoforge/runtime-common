from __future__ import annotations

import pytest

from modoforge_runtime_protocol.options import negated_option_flag, option_args, option_flag


def test_option_flag_uses_kebab_case() -> None:
    assert option_flag("ctc_chunk_by_anchors") == "--ctc-chunk-by-anchors"
    assert negated_option_flag("ctc_chunk_by_anchors") == "--no-ctc-chunk-by-anchors"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, []),
        (True, ["--beam-size"]),
        (False, []),
        (5, ["--beam-size", "5"]),
        (0, ["--beam-size", "0"]),
        ("", ["--beam-size", ""]),
        (["a", 2], ["--beam-size", "a", "2"]),
        (("a",), ["--beam-size", "a"]),
    ],
)
def test_option_args_encodes_each_value_shape(value: object, expected: list[str]) -> None:
    assert option_args("beam_size", value) == expected


def test_option_args_writes_false_only_through_a_false_flag() -> None:
    assert option_args("use_vad", False, false_flag="--no-use-vad") == ["--no-use-vad"]
    assert option_args("use_vad", True, false_flag="--no-use-vad") == ["--use-vad"]
