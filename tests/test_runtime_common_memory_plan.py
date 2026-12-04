"""Contract tests for the device residency arithmetic (pure Python)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMON_SRC = ROOT / "src"
sys.path.insert(0, str(COMMON_SRC))
for module_name in list(sys.modules):
    if module_name == "modoforge_runtime_common" or module_name.startswith("modoforge_runtime_common."):
        sys.modules.pop(module_name, None)
importlib.invalidate_caches()

from modoforge_runtime_common import memory_plan  # noqa: E402
from modoforge_runtime_common.errors import InvalidArgumentError  # noqa: E402
from modoforge_runtime_common.memory_plan import Unit, place  # noqa: E402

GIB = 1024**3
BUDGET = 23 * GIB


def _encoder(resident: int | None = None) -> Unit:
    return Unit("text_encoder", memory_plan.DEMAND_YIELD, 2 * GIB, (GIB,) * 16, GIB, resident)


def _denoiser(resident: int | None = None) -> Unit:
    return Unit("transformer", memory_plan.DEMAND_CLAIM, GIB, (GIB,) * 20, 9 * GIB, resident)


def _vae(resident: int | None = None) -> Unit:
    return Unit("vae", memory_plan.DEMAND_WHOLE, 5 * GIB, (), 3 * GIB, resident, plans=("resident", "staged"))


def test_plan_names_and_levels() -> None:
    assert memory_plan.MEMORY_PLANS == ("auto", "resident", "staged", "streamed")
    assert memory_plan.PLAN_LEVELS == ("resident", "staged", "streamed")


def test_resident_blocks_reserve_the_blocks_in_flight_only_for_a_partial_stack() -> None:
    blocks = (3, 3, 3, 3)
    assert memory_plan.resident_blocks(blocks, 12) == 4
    # 11 - 2 * 3 in flight leaves room for one block.
    assert memory_plan.resident_blocks(blocks, 11) == 1
    assert memory_plan.resident_blocks(blocks, 5) == 0
    assert memory_plan.resident_blocks(blocks, -1) == 0
    assert memory_plan.resident_blocks((), -1) == 0


def test_fitting_tile_is_the_largest_that_fits_and_the_smallest_when_none_does() -> None:
    sides = (1024, 512, 256)
    assert memory_plan.fitting_tile(sides, 8, 8 * 1024 * 1024) == 1024
    assert memory_plan.fitting_tile(sides, 8, 8 * 1024 * 1024 - 1) == 512
    assert memory_plan.fitting_tile(sides, 8, 0) == 256


def test_unit_bytes() -> None:
    unit = _encoder()
    assert unit.held_bytes == 0 and unit.total_bytes == 18 * GIB
    unit.resident = 3
    assert unit.held_bytes == 5 * GIB
    unit.resident = 0
    assert unit.held_bytes == 2 * GIB


def test_a_device_that_holds_every_unit_keeps_them_resident() -> None:
    encoder, denoiser, vae = _encoder(), _denoiser(), _vae()
    assert place(encoder, [denoiser, vae], budget=64 * GIB, plan="resident") == "resident"
    assert place(denoiser, [vae, encoder], budget=64 * GIB, plan="resident") == "resident"
    assert place(vae, [encoder, denoiser], budget=64 * GIB, plan="resident") == "resident"
    assert (encoder.resident, denoiser.resident, vae.resident) == (16, 20, 0)


def test_first_use_takes_the_whole_device_and_the_denoiser_claims_it_back() -> None:
    encoder, denoiser = _encoder(), _denoiser()
    # Nothing else is loaded yet: the encoder fits whole.
    assert place(encoder, [denoiser], budget=BUDGET, plan="auto") == "resident"
    assert encoder.resident == 16
    # The denoiser evicts the idle encoder, then keeps 23 - 1 - 9 - 2 in flight = 11 blocks.
    assert place(denoiser, [encoder], budget=BUDGET, plan="auto") == "streamed"
    assert (denoiser.resident, encoder.resident) == (11, None)


def test_a_single_pass_unit_streams_through_the_room_idle_units_leave() -> None:
    encoder, denoiser = _encoder(), _denoiser(resident=11)
    assert place(encoder, [denoiser], budget=BUDGET, plan="auto") == "streamed"
    # 23 - 12 held - 3 needed - 2 in flight = 6 blocks, and the denoiser keeps all of its own.
    assert (encoder.resident, denoiser.resident) == (6, 11)


def test_staged_takes_the_device_whole_even_for_a_single_pass_unit() -> None:
    encoder, denoiser = _encoder(), _denoiser(resident=11)
    assert place(encoder, [denoiser], budget=BUDGET, plan="staged") == "staged"
    # The encoder needs 19 GiB whole: the denoiser gives up eight blocks.
    assert (encoder.resident, denoiser.resident) == (16, 3)
    with pytest.raises(InvalidArgumentError, match="cannot hold text_encoder.*needs plan 'streamed'"):
        place(_encoder(), [_denoiser(resident=11)], budget=18 * GIB, plan="staged")


def test_a_whole_unit_evicts_tail_blocks_of_the_least_recently_run_unit_first() -> None:
    encoder, denoiser, vae = _encoder(resident=6), _denoiser(resident=11), _vae()
    assert place(vae, [encoder, denoiser], budget=BUDGET, plan="auto") == "staged"
    # 3 GiB were free and the VAE needs 8: five encoder blocks go, the denoiser is untouched.
    assert (vae.resident, encoder.resident, denoiser.resident) == (0, 1, 11)
    vae = _vae()
    encoder, denoiser = _encoder(resident=0), _denoiser(resident=20)
    place(vae, [encoder, denoiser], budget=BUDGET, plan="auto")
    # The encoder's trunk goes before the denoiser loses its tail.
    assert (encoder.resident, denoiser.resident) == (None, 14)


def test_a_named_plan_refuses_anything_slower() -> None:
    encoder, denoiser = _encoder(resident=16), _denoiser()
    with pytest.raises(InvalidArgumentError, match="needs plan 'streamed'") as caught:
        place(denoiser, [encoder], budget=BUDGET, plan="resident")
    assert caught.value.reason == "memory_plan_unfit"
    with pytest.raises(InvalidArgumentError, match="memory plan 'staged' cannot hold transformer"):
        place(_denoiser(), [_encoder(resident=16)], budget=BUDGET, plan="staged")
    # Evicting the encoder is all a 36 GiB device needs, which ``staged`` allows and ``resident`` does not.
    assert place(_denoiser(), [_encoder(resident=16)], budget=36 * GIB, plan="staged") == "staged"
    with pytest.raises(InvalidArgumentError, match="needs plan 'staged'"):
        place(_denoiser(), [_encoder(resident=16)], budget=36 * GIB, plan="resident")
    assert place(_denoiser(), [_encoder(resident=16)], budget=BUDGET, plan="streamed") == "streamed"


def test_a_unit_the_device_cannot_hold_is_refused() -> None:
    # Fully streamed, the denoiser still needs its trunk, its activations and two blocks in flight: 12 GiB.
    with pytest.raises(InvalidArgumentError, match="cannot hold transformer: its 12.0 GiB") as caught:
        place(_denoiser(), [], budget=4 * GIB, plan="auto")
    assert caught.value.reason == "memory_plan_unfit" and "needs plan" not in str(caught.value)
    assert place(_denoiser(), [], budget=12 * GIB, plan="auto") == "streamed"
    with pytest.raises(InvalidArgumentError, match="cannot hold vae.*vae runs under resident, staged"):
        place(_vae(), [_denoiser(resident=0)], budget=7 * GIB, plan="auto")
    # A stack whose component does not declare ``streamed`` only runs whole.
    whole_only = Unit("transformer", memory_plan.DEMAND_CLAIM, GIB, (GIB,) * 20, 9 * GIB, plans=("resident", "staged"))
    with pytest.raises(InvalidArgumentError, match="cannot hold transformer: its 30.0 GiB"):
        place(whole_only, [], budget=BUDGET, plan="auto")


def test_shared_memory_admits_a_unit_but_no_weights_are_planned_into_it() -> None:
    encoder, denoiser = _encoder(resident=16), _denoiser()
    assert place(denoiser, [encoder], budget=BUDGET, shared=8 * GIB, plan="auto") == "streamed"
    # Exactly as without it: what is allocated on a full device lands in shared memory and runs far slower.
    assert (denoiser.resident, encoder.resident) == (11, None)
    vae, denoiser = _vae(), _denoiser(resident=0)
    assert place(vae, [denoiser], budget=7 * GIB, shared=2 * GIB, plan="auto") == "staged"
    # 8 GiB in use on a 7 GiB device, with the idle trunk gone first: the caller reports what overflows.
    assert (vae.resident, denoiser.resident, vae.running_bytes) == (0, None, 8 * GIB)
    denoiser = _denoiser()
    assert place(denoiser, [], budget=10 * GIB, shared=2 * GIB, plan="auto") == "streamed"
    assert denoiser.resident == 0 and denoiser.running_bytes == 12 * GIB
    with pytest.raises(InvalidArgumentError, match="4.0 GiB device budget plus 4.0 GiB shared GPU memory"):
        place(_denoiser(), [], budget=4 * GIB, shared=4 * GIB, plan="auto")
    # Idle units still give room first, so it never keeps a placement resident.
    with pytest.raises(InvalidArgumentError, match="needs plan 'staged'"):
        place(_denoiser(), [_encoder(resident=16)], budget=BUDGET, shared=64 * GIB, plan="resident")


def test_plan_requirements_follow_the_declared_units() -> None:
    margin = 768
    assert memory_plan.plan_requirements([_encoder(), _denoiser(), _vae()]) == {
        # Every unit beside the largest activation; the largest unit with its own; trunk, activations and blocks in flight.
        "resident": {"vram_mib": 53 * 1024 + margin, "ram_mib": 4 * 1024},
        "staged": {"vram_mib": 30 * 1024 + margin, "ram_mib": 4 * 1024},
        "streamed": {"vram_mib": 12 * 1024 + margin, "ram_mib": 24 * 1024},
    }
    assert tuple(memory_plan.plan_requirements([_vae()])) == ("resident", "staged")
    # A VAE that tiles on a small device still decodes whole beside resident units: only ``resident`` counts that.
    whole = Unit("vae", memory_plan.DEMAND_WHOLE, 5 * GIB, (), 12 * GIB, plans=("resident", "staged"))
    needs = memory_plan.plan_requirements([_encoder(), _denoiser(), _vae()], [_encoder(), _denoiser(), whole])
    assert needs["resident"]["vram_mib"] == 56 * 1024 + margin
    assert (needs["staged"]["vram_mib"], needs["streamed"]["vram_mib"]) == (30 * 1024 + margin, 12 * 1024 + margin)


def test_declared_units_carry_the_sum_and_the_largest_block() -> None:
    stack = {"memory_plans": memory_plan.PLAN_LEVELS, "memory": {"trunk_mib": 1024, "blocks": 4, "block_mib": 300, "stack_mib": 900}}
    unit = memory_plan.declared_unit("transformer", memory_plan.DEMAND_CLAIM, stack, GIB)
    mib = memory_plan.MIB
    assert (unit.fixed_bytes, unit.block_bytes, unit.activation_bytes) == (GIB, (300 * mib, 200 * mib, 200 * mib, 200 * mib), GIB)
    assert unit.streamable and unit.streaming_bytes == 2 * GIB + 600 * mib
    whole = memory_plan.declared_unit("vae", memory_plan.DEMAND_WHOLE, {"memory_plans": ("resident", "staged"), "memory": {"mib": 512}}, 0)
    assert (whole.total_bytes, whole.block_bytes, whole.plans, whole.streamable) == (512 * mib, (), ("resident", "staged"), False)


def test_declarations_are_checked_on_their_own_and_against_the_files() -> None:
    problems = memory_plan.declaration_problems
    stack = {"trunk_mib": 10, "blocks": 4, "block_mib": 300, "stack_mib": 900}
    assert problems({"memory_plans": memory_plan.PLAN_LEVELS, "memory": stack}) == []
    assert problems({"memory_plans": ("resident", "staged"), "memory": {"mib": 512}}) == []
    assert len(problems({"memory_plans": ("staged",), "memory": {"mib": 512}})) == 1
    assert len(problems({"memory_plans": memory_plan.PLAN_LEVELS, "memory": {"mib": 512}})) == 1
    assert len(problems({"memory_plans": memory_plan.PLAN_LEVELS, "memory": {**stack, "stack_mib": 1300}})) == 1
    assert len(problems({})) == 2
    drift = memory_plan.memory_drift
    assert drift(stack, {"trunk_mib": 10, "blocks": 4, "block_mib": 302, "stack_mib": 905}) == []
    assert len(drift(stack, {"trunk_mib": 12, "blocks": 5, "block_mib": 300, "stack_mib": 920})) == 3
    assert len(drift({}, {"mib": 512})) == 1
