from __future__ import annotations

import pytest

from modoforge_runtime_protocol.components import (
    ComponentSelectionError, option_choices, option_keys, resolve_components,
)

MODEL = {
    "id": "demo",
    "components": ("vae",),
    "component_options": {
        "transformer": {
            "parameters": ("model_precision",),
            "choices": (("int8", ("dit-int8",)), ("bf16", ("dit-bf16",))),
        },
        "text_encoder": {
            "parameters": ("text_encoder", "text_encoder_precision"),
            "choices": (
                ("official", "int8", ("te-int8",)), ("official", "bf16", ("te-bf16",)),
                ("ablated", "bf16", ("te-ablated-bf16",)), ("ablated", "nvfp4", ("te-ablated-nvfp4",)),
            ),
        },
        "prompt_upsampler": {
            "parameters": ("prompt_upsampler", "prompt_upsampler_precision"),
            "choices": (("off", None, ()), ("official", "int8", ("pe-t2i", "pe-i2i"))),
        },
    },
}
SMALL = {"id": "small", "component_options": {"transformer": {"parameters": ("model_precision",), "choices": (("fp8", ("dit-fp8",)),)}}}


def test_unset_options_take_the_first_row() -> None:
    values, components = resolve_components(MODEL, {})

    assert values == {
        "model_precision": "int8", "text_encoder": "official", "text_encoder_precision": "int8",
        "prompt_upsampler": "off", "prompt_upsampler_precision": None,
    }
    assert components == ("dit-int8", "te-int8", "vae")


def test_a_leading_option_narrows_what_the_later_ones_default_to() -> None:
    values, components = resolve_components(MODEL, {"text_encoder": "ablated", "prompt_upsampler": "official", "model_precision": None})

    assert (values["text_encoder_precision"], values["prompt_upsampler_precision"]) == ("bf16", "int8")
    assert components == ("dit-int8", "te-ablated-bf16", "pe-t2i", "pe-i2i", "vae")
    assert resolve_components(MODEL, {"text_encoder": "ablated", "text_encoder_precision": "nvfp4"})[1][1] == "te-ablated-nvfp4"


def test_a_later_option_never_changes_an_earlier_one() -> None:
    with pytest.raises(ComponentSelectionError, match=r"no text_encoder_precision='nvfp4' with text_encoder='official'; available: \['int8', 'bf16'\]"):
        resolve_components(MODEL, {"text_encoder_precision": "nvfp4"})
    with pytest.raises(ComponentSelectionError, match=r"with prompt_upsampler='off'; available: \[None\]"):
        resolve_components(MODEL, {"prompt_upsampler_precision": "int8"})
    with pytest.raises(ComponentSelectionError, match=r"model 'demo' has no model_precision='fp8'; available: \['int8', 'bf16'\]"):
        resolve_components(MODEL, {"model_precision": "fp8"})


def test_every_row_resolves_back_to_itself() -> None:
    for slot in MODEL["component_options"].values():
        slot_components = {comp for row in slot["choices"] for comp in row[-1]}
        for row in slot["choices"]:
            requested = dict(zip(slot["parameters"], row))
            values, components = resolve_components(MODEL, requested)
            for key, expected in requested.items():
                assert values[key] == expected
            expected_set = set(row[-1])
            assert expected_set <= set(components)
            assert (slot_components - expected_set).isdisjoint(components)


def test_option_keys_and_choices_span_the_models() -> None:
    assert option_keys((MODEL, SMALL)) == (
        "model_precision", "text_encoder", "text_encoder_precision", "prompt_upsampler", "prompt_upsampler_precision",
    )
    assert option_choices((MODEL, SMALL), "model_precision") == ("int8", "bf16", "fp8")
    assert option_choices((MODEL, SMALL), "prompt_upsampler_precision") == ("int8",)
    assert option_choices((MODEL, SMALL), "unknown") == ()


def test_a_model_without_options_is_its_fixed_components() -> None:
    assert resolve_components({"id": "plain", "components": ("weights",)}, {"model_precision": "bf16"}) == ({}, ("weights",))
