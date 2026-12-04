"""Device residency arithmetic shared by the local generation runtimes.

A model is a set of units (text encoder, denoiser, VAE, prompt model) that run one at a
time as the pipeline moves through its phases. The device has to hold the running unit's
weights plus its activations; idle units keep whatever room is left and give it up, last
blocks first, when the running unit needs it. So the peak is the largest phase, not the sum
of the components, and the same memory serves the prompt model, the encoder, the denoiser
and the VAE in turn.

A unit is a trunk (needed whenever it runs) plus an optional stack of blocks that may
stream through the device one at a time. How it competes for room is its demand:

- ``whole``: runs only fully resident (autoregressive models, VAEs); evicts idle units.
- ``claim``: iterates (a denoiser); evicts idle units to become whole and streams its tail
  when even that is not enough.
- ``yield``: runs once per request (an encoder); streams through the room the idle units
  leave instead of evicting them, since a single pass reads every block once either way.

The three plan levels name what a placement amounts to: ``resident`` (nothing evicted or
streamed), ``staged`` (units take the device whole, phase by phase), ``streamed`` (some unit
runs with part of its blocks streamed). ``auto`` accepts whichever level the device needs;
naming a level forbids anything slower. A unit that cannot run under the plan on the device
budget fails its placement: nothing starts that the ledger says does not fit.

Where the driver lends host RAM as shared GPU memory, whatever is allocated once the device
is full lives there for good and runs an order of magnitude slower, whether or not older
allocations are idle. So nothing is planned into that amount: units give room and stacks
stream against the device budget as ever, and it only admits a unit whose least form the
device budget cannot hold.

Manifests declare each weight-bearing component's ledger entry, so requirements are known
before a file is opened: ``memory_plans`` (the levels it can run at) and ``memory`` in MiB as
loaded, either ``mib`` for a component that only runs whole or ``trunk_mib``, ``blocks``,
``block_mib`` (the largest block) and ``stack_mib`` (all blocks) for a block stack.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.memory_env import DEVICE_MARGIN_BYTES, HOST_MARGIN_BYTES

MIB = 1024**2
MEMORY_PLAN_AUTO = "auto"
MEMORY_PLAN_RESIDENT = "resident"
MEMORY_PLAN_STAGED = "staged"
MEMORY_PLAN_STREAMED = "streamed"
# Levels from fastest to slowest.
PLAN_LEVELS = (MEMORY_PLAN_RESIDENT, MEMORY_PLAN_STAGED, MEMORY_PLAN_STREAMED)
MEMORY_PLANS = (MEMORY_PLAN_AUTO, *PLAN_LEVELS)

DEMAND_WHOLE = "whole"
DEMAND_CLAIM = "claim"
DEMAND_YIELD = "yield"

# A partially resident stack keeps the block in flight plus one block of allocator slack.
INFLIGHT_BLOCKS = 2
STACK_KEYS = ("trunk_mib", "blocks", "block_mib", "stack_mib")


@dataclass
class Unit:
    """One component's claim on the device; ``resident`` counts the blocks it holds, ``None`` when it is off."""

    name: str
    demand: str
    fixed_bytes: int
    block_bytes: tuple[int, ...] = ()
    activation_bytes: int = 0
    resident: int | None = None
    plans: tuple[str, ...] = PLAN_LEVELS

    @property
    def held_bytes(self) -> int:
        return 0 if self.resident is None else self.fixed_bytes + sum(self.block_bytes[: self.resident])

    @property
    def total_bytes(self) -> int:
        return self.fixed_bytes + sum(self.block_bytes)

    @property
    def streamable(self) -> bool:
        return self.demand != DEMAND_WHOLE and MEMORY_PLAN_STREAMED in self.plans and bool(self.block_bytes)

    @property
    def streaming_bytes(self) -> int:
        """Device bytes the unit needs to run with every block streamed."""
        return self.fixed_bytes + self.activation_bytes + INFLIGHT_BLOCKS * max(self.block_bytes, default=0)

    @property
    def running_bytes(self) -> int:
        """Device bytes the unit keeps in use while it runs as placed."""
        streams = self.resident is not None and self.resident < len(self.block_bytes)
        return self.held_bytes + self.activation_bytes + (INFLIGHT_BLOCKS * max(self.block_bytes) if streams else 0)


def resident_blocks(block_bytes: Sequence[int], room: int) -> int:
    """Leading blocks that fit in ``room``; anything short of all of them also leaves room for the blocks in flight."""
    if sum(block_bytes) <= max(room, 0):
        return len(block_bytes)
    room -= INFLIGHT_BLOCKS * max(block_bytes)
    for index, size in enumerate(block_bytes):
        if size > room:
            return index
        room -= size
    return len(block_bytes)


def fitting_tile(sides: Sequence[int], bytes_per_pixel: int, room: int) -> int:
    """Largest square tile side (``sides`` descending) whose activations fit in ``room``; the smallest when none does."""
    return next((side for side in sides if bytes_per_pixel * side * side <= room), sides[-1])


def place(unit: Unit, idle: Sequence[Unit], *, budget: int, plan: str, shared: int = 0) -> str:
    """Give ``unit`` the device for its phase and return the plan level that placement amounts to.

    ``idle`` are the other units, least recently run first; they shed blocks (then their
    trunk) in that order until ``unit`` reaches what its demand asks for. Sets ``resident``
    on ``unit`` and on every idle unit that gave room, so callers that must not act on a
    refused plan pass copies. Fails when ``unit`` cannot run under ``plan`` on ``budget``.
    ``shared`` is memory the driver lends beyond ``budget``; it admits a unit that does not fit
    even with every idle unit gone, and no weights are placed against it.
    """
    need = unit.fixed_bytes + unit.activation_bytes
    whole = need + sum(unit.block_bytes)
    streams = unit.streamable and plan in (MEMORY_PLAN_AUTO, MEMORY_PLAN_STREAMED)
    goal = unit.streaming_bytes if streams and unit.demand == DEMAND_YIELD else whole
    held = sum(other.held_bytes for other in idle)
    room = budget - held
    for other in idle:
        while room < goal and other.resident is not None:
            room += _shed(other)
    least = unit.streaming_bytes if streams else whole
    if room + shared < least:
        slower = unit.streamable and budget + shared >= unit.streaming_bytes
        raise InvalidArgumentError(
            f"memory plan {plan!r} cannot hold {unit.name}: its {_gib(least)} GiB (weights and activations) do not "
            f"fit the {_gib(budget)} GiB device budget"
            + (f" plus {_gib(shared)} GiB shared GPU memory" if shared else "")
            + (f" (this device needs plan {MEMORY_PLAN_STREAMED!r})" if slower else "")
            + f"; {unit.name} runs under {', '.join(unit.plans)}",
            reason="memory_plan_unfit",
        )
    blocks = len(unit.block_bytes)
    unit.resident = resident_blocks(unit.block_bytes, room - need) if streams else blocks
    if unit.resident < blocks:
        level = MEMORY_PLAN_STREAMED
    elif room != budget - held:
        level = MEMORY_PLAN_STAGED
    else:
        level = MEMORY_PLAN_RESIDENT
    if plan != MEMORY_PLAN_AUTO and PLAN_LEVELS.index(level) > PLAN_LEVELS.index(plan):
        raise InvalidArgumentError(
            f"memory plan {plan!r} cannot hold {unit.name}: its {_gib(whole)} GiB (weights and activations) do not "
            f"fit beside the {_gib(held)} GiB idle components hold in the {_gib(budget)} GiB device budget "
            f"(this device needs plan {level!r})",
            reason="memory_plan_unfit",
        )
    return level


def _shed(unit: Unit) -> int:
    """Drop the last resident block, or the trunk once no block is left; returns the bytes freed."""
    if unit.resident:
        unit.resident -= 1
        return unit.block_bytes[unit.resident]
    unit.resident = None
    return unit.fixed_bytes


def stack_memory(trunk_mib: int, blocks: int, block_mib: int, stack_mib: int, **activation: Any) -> dict[str, Any]:
    """A block stack's ``memory`` declaration; ``activation`` are the runtime's own estimate coefficients."""
    return {**dict(zip(STACK_KEYS, (trunk_mib, blocks, block_mib, stack_mib))), **activation}


def declared_unit(name: str, demand: str, declaration: Mapping[str, Any], activation_bytes: int) -> Unit:
    """The ledger entry a manifest declares for a component (its ``memory_plans`` and ``memory``)."""
    memory, plans = declaration["memory"], tuple(declaration["memory_plans"])
    if "mib" in memory:
        return Unit(name, demand, memory["mib"] * MIB, (), activation_bytes, plans=plans)
    count, largest = int(memory["blocks"]), memory["block_mib"] * MIB
    # Only the sum and the largest block enter the arithmetic; the other blocks share the rest evenly.
    rest = (memory["stack_mib"] * MIB - largest) // max(count - 1, 1)
    return Unit(name, demand, memory["trunk_mib"] * MIB, (largest, *(rest,) * (count - 1)), activation_bytes, plans=plans)


def plan_requirements(units: Sequence[Unit], resident_units: Sequence[Unit] | None = None) -> dict[str, dict[str, int]]:
    """Free device and host memory, in MiB, each plan level needs to run ``units`` through one request.

    ``resident`` holds every unit beside the largest activation, ``staged`` the largest unit
    with its own activation. ``streamed`` exists when a unit can stream: block stacks run on
    their trunk and the blocks in flight, and an iterating unit's blocks wait in host RAM.
    ``resident_units`` are the units as they run when nothing gives room, where that differs
    from the least they need: a VAE tiles when the device cannot hold its frame, not to keep
    the other units loaded.
    """
    held = units if resident_units is None else resident_units
    resident = sum(unit.total_bytes for unit in held) + max(unit.activation_bytes for unit in held)
    staged = max(unit.total_bytes + unit.activation_bytes for unit in units)
    levels = {MEMORY_PLAN_RESIDENT: (resident, 0), MEMORY_PLAN_STAGED: (staged, 0)}
    if any(unit.streamable for unit in units):
        device = max(
            unit.streaming_bytes if unit.streamable else unit.total_bytes + unit.activation_bytes for unit in units
        )
        host = sum(sum(unit.block_bytes) for unit in units if unit.streamable and unit.demand == DEMAND_CLAIM)
        levels[MEMORY_PLAN_STREAMED] = (device, host)
    return {
        level: {"vram_mib": mebibytes(device + DEVICE_MARGIN_BYTES), "ram_mib": mebibytes(host + HOST_MARGIN_BYTES)}
        for level, (device, host) in levels.items()
    }


def declaration_problems(declaration: Mapping[str, Any]) -> list[str]:
    """What is wrong with a component's ``memory_plans`` / ``memory`` declaration, read on its own."""
    plans, memory = tuple(declaration.get("memory_plans", ())), declaration.get("memory", {})
    problems = []
    if not plans or plans != PLAN_LEVELS[: len(plans)]:
        problems.append(f"memory_plans {plans!r} is not a leading run of {PLAN_LEVELS!r}")
    whole, stack = "mib" in memory, all(key in memory for key in STACK_KEYS)
    if whole == stack:
        problems.append(f"memory declares either `mib` or {', '.join(STACK_KEYS)}")
    elif whole and MEMORY_PLAN_STREAMED in plans:
        problems.append("a component without a block stack cannot run streamed")
    elif stack and not memory["block_mib"] <= memory["stack_mib"] <= memory["block_mib"] * memory["blocks"]:
        problems.append("stack_mib does not lie between one and `blocks` times block_mib")
    return problems


def memory_drift(declared: Mapping[str, Any], measured: Mapping[str, int]) -> list[str]:
    """Where a declared ``memory`` departs from what the files amount to: sizes within 1%, the block count exact."""
    drift = []
    for key, actual in measured.items():
        stated = declared.get(key)
        slack = 0 if key == "blocks" else max(1, actual // 100)
        if stated is None or abs(stated - actual) > slack:
            drift.append(f"{key} is declared {stated}, the files give {actual}")
    return drift


def mebibytes(size: int) -> int:
    """``size`` bytes in whole MiB, rounded up."""
    return -(-size // MIB)


def _gib(size: int) -> str:
    return f"{size / 1024**3:.1f}"


__all__ = [
    "DEMAND_CLAIM", "DEMAND_WHOLE", "DEMAND_YIELD", "INFLIGHT_BLOCKS", "MEMORY_PLANS", "MEMORY_PLAN_AUTO",
    "MEMORY_PLAN_RESIDENT", "MEMORY_PLAN_STAGED", "MEMORY_PLAN_STREAMED", "MIB", "PLAN_LEVELS", "STACK_KEYS", "Unit",
    "declaration_problems", "declared_unit", "fitting_tile", "mebibytes", "memory_drift", "place",
    "plan_requirements", "resident_blocks", "stack_memory",
]
