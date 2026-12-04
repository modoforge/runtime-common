"""Realize residency plans: a unit comes onto the device when the pipeline reaches it.

``PhaseResidency`` holds the model's units in pipeline order. A forward pre-hook on each
unit's module and on its direct children reports that the pipeline has reached it (pipelines
call a text encoder's inner model or a VAE's encoder and decoder directly, never the VAE's
own ``forward``); the arithmetic in ``memory_plan`` then decides how much of it fits and
which idle units give room, and the units' ``BlockStreamer`` instances carry that out.
Code that runs a unit itself calls ``activate`` first: ``generate`` of a vision-language
model encodes its images before any hooked forward.
Nothing is loaded before its first use, so a single generation holds one phase at a time,
while a server that keeps running simply finds its units still resident on the next request.
Host RAM is the second pool: the blocks a denoiser has to stream are kept there, as far as
the host budget reaches, instead of being read from disk on every step.
Activation estimates can fall short. A request that runs out of device memory is run again
(``run``) with the unit that ran out admitted on more, so the placement gives it that room.
"""

from __future__ import annotations

import gc
import logging
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any, TypeVar

from modoforge_runtime_common.block_stream import BlockStreamer
from modoforge_runtime_common.errors import InvalidArgumentError, ProviderExecutionError
from modoforge_runtime_common.memory_env import GIB, MemoryEnvironment, guard_device_memory, probe_memory
from modoforge_runtime_common.memory_plan import (
    DEMAND_CLAIM,
    INFLIGHT_BLOCKS,
    MEMORY_PLAN_AUTO,
    MEMORY_PLAN_STREAMED,
    MIB,
    PLAN_LEVELS,
    Unit,
    memory_drift,
    place,
)

log = logging.getLogger(__name__)

Result = TypeVar("Result")

# Times a request is run again after it ran out of device memory.
RETRIES = 2
# The least a retry gives the unit beyond the shortfall its failed phase shows; half of what the phase was
# admitted on or held when that is more. The phase stopped at its first refused allocation, short of its peak.
RETRY_MARGIN_BYTES = GIB
REASON_OUT_OF_MEMORY = "out_of_memory"
_REFUSED_ALLOCATION = re.compile(r"Tried to allocate ([0-9.]+) (KiB|MiB|GiB)")
_SIZE_UNITS = {"KiB": 1024, "MiB": MIB, "GiB": GIB}


class PhaseResidency:
    """Device residency of one model's units under a requested memory plan."""

    def __init__(self, *, device: str, plan: str, shared_gpu_memory: int = 0) -> None:
        self.device = device
        self.plan = plan
        self.shared_gpu_memory = shared_gpu_memory
        self.environment = probe_memory(device, shared_gpu_memory)
        guard_device_memory(self.environment)
        # What the placement of the current request costs without failing it.
        self.warnings: list[str] = []
        # Called around every activation: with ``None`` before anything moves, then with the unit once it
        # holds the device for its phase.
        self.observer: Callable[[Unit | None], None] | None = None
        self._units: dict[str, Unit] = {}
        self._streamers: dict[str, BlockStreamer] = {}
        # Unit names, least recently run first.
        self._recency: list[str] = []
        self._active: str | None = None
        # Device bytes allocated when the active unit's phase began; ``None`` while its weights are arriving.
        self._phase_base: int | None = None
        # Bytes each unit's estimates fell short by in requests that ran out of device memory.
        self._shortfall: dict[str, int] = {}

    def add(self, name: str, module: Any, *, demand: str, activation_bytes: int, declaration: Mapping[str, Any]) -> None:
        """Register a streamer-backed ``module`` as the next unit in pipeline order.

        ``declaration`` is the component's manifest entry; weights that do not amount to its ``memory`` are refused.
        """
        streamer = module.block_streamer
        drift = memory_drift(declaration["memory"], streamer.memory())
        if drift:
            raise ProviderExecutionError(
                f"{name} weights do not match the manifest's memory declaration: {'; '.join(drift)}",
                reason="memory_declaration_mismatch",
            )
        self._units[name] = Unit(
            name, demand, streamer.fixed_bytes, streamer.layout.block_bytes, activation_bytes,
            plans=tuple(declaration["memory_plans"]),
        )
        self._streamers[name] = streamer
        self._recency.append(name)
        for entry in (module, *module.children()):
            entry.register_forward_pre_hook(partial(self._enter, name))

    @contextmanager
    def request(self, estimate: Callable[[MemoryEnvironment], Mapping[str, int]] | None = None) -> Iterator[None]:
        """One request: probe the device again, refuse what it cannot hold and hand cached memory back when it ends.

        ``estimate`` turns the fresh budgets into the request's activation estimates per unit; a unit is
        admitted on its estimate plus its ``shortfall``, as far as the device can give it that. A request
        that runs out of device memory all the same fails with reason ``out_of_memory``, whatever the
        caller wrapped the allocator's error in, and leaves the shortfall of the unit that ran out raised.
        """
        self.environment = probe_memory(self.device, self.shared_gpu_memory)
        guard_device_memory(self.environment)
        for name, size in (estimate(self.environment) if estimate else {}).items():
            unit = self._units[name]
            # A shortfall never refuses a request its own estimate admits.
            unit.activation_bytes = size + min(self.shortfall(name), max(0, self._activation_ceiling(unit) - size))
        self.warnings = self.preview()["warnings"]
        self._active = None
        try:
            yield
        except Exception as error:
            refused = _allocator_failure(error)
            if refused is not None:
                # Read while the failed phase's tensors are still alive in the traceback.
                self._note_shortfall(refused)
                raise self._memory_failure() from error
            raise
        finally:
            self._note_overrun()
            _release_cached_memory()

    def run(self, estimate: Callable[[MemoryEnvironment], Mapping[str, int]], attempt: Callable[[], Result]) -> Result:
        """One request through ``attempt``, run again from its start when it runs out of device memory.

        Each retry admits the unit that ran out on its raised ``shortfall``: idle units give more room,
        a block stack keeps fewer blocks, and ``estimate`` may answer it (a VAE that tiles). ``attempt``
        must produce the same result every time it runs. A unit that ran out on all the device can give
        it is not run again. Of what a request completed on, ``RETRY_MARGIN_BYTES`` per unit stay for
        the requests after it (the rest answered this request's size); a request that fails leaves the
        shortfalls as it found them.
        """
        confirmed = dict(self._shortfall)
        ran_out: str | None = None
        retries = 0
        try:
            while True:
                before = dict(self._shortfall)
                try:
                    with self.request(estimate):
                        result = attempt()
                except InvalidArgumentError as unfit:
                    if ran_out is None or unfit.reason != "memory_plan_unfit":
                        raise
                    # The request was admitted and ran out; what it needs now cannot be placed.
                    raise ProviderExecutionError(f"{ran_out}; {unfit}", reason=REASON_OUT_OF_MEMORY) from unfit
                except ProviderExecutionError as error:
                    if error.reason != REASON_OUT_OF_MEMORY or retries == RETRIES or self._shortfall == before:
                        raise
                    ran_out = str(error)
                else:
                    if retries:
                        self._shortfall = {
                            name: min(size, confirmed.get(name, 0) + RETRY_MARGIN_BYTES)
                            for name, size in self._shortfall.items()
                        }
                        kept = ", ".join(
                            f"{name} +{(size - confirmed.get(name, 0)) // MIB} MiB"
                            for name, size in self._shortfall.items() if size > confirmed.get(name, 0)
                        )
                        log.warning("request completed on retry %d; later requests keep raised estimates: %s", retries, kept)
                    return result
                retries += 1
                # The failed attempt's tensors die with its traceback, outside the handler.
                gc.collect()
                _release_cached_memory()
                log.warning("running the request again (retry %d of %d)", retries, RETRIES)
        except BaseException:
            self._shortfall = confirmed
            raise

    def shortfall(self, name: str) -> int:
        """Bytes added to ``name``'s activation estimates since requests ran out of device memory in it."""
        return self._shortfall.get(name, 0)

    def activate(self, name: str) -> None:
        """Bring ``name`` onto the device for its phase, evicting idle units as far as it needs."""
        if name == self._active:
            return
        self._note_overrun()
        if self.observer is not None:
            self.observer(None)
        units, recency = self._snapshot()
        self._place(units, recency, name)
        changed = [other for other in recency[:-1] if units[other].resident != self._units[other].resident]
        self._units, self._recency, self._active = units, recency, name
        self._phase_base = None
        for other in changed:
            self._apply(other)
        _release_cached_memory()
        self._apply(name)
        self._phase_base = _allocated_bytes(self.device)
        if self.observer is not None:
            self.observer(units[name])

    def settle(self) -> None:
        """Re-apply every unit's placement; adapters attached since then follow their unit."""
        for name in self._units:
            self._apply(name)

    def preview(self) -> dict[str, Any]:
        """Placement one request gets from the current state, without moving anything.

        Fails like the request would when a unit cannot run under the plan on this device.
        """
        units, recency = self._snapshot()
        level = PLAN_LEVELS[0]
        report: dict[str, Any] = {}
        warnings: list[str] = []
        for name in self._units:
            level = max(level, self._place(units, recency, name), key=PLAN_LEVELS.index)
            unit = units[name]
            report[name] = {"bytes": unit.total_bytes, "blocks": len(unit.block_bytes), "resident_blocks": unit.resident}
            streamed = sum(unit.block_bytes[unit.resident:])
            cache = self.environment.host_cache_bytes + self._streamers[name].host_bytes
            if unit.demand == DEMAND_CLAIM and streamed > cache:
                warnings.append(
                    f"{name} streams {streamed / GIB:.1f} GiB of blocks per step but host RAM can keep only "
                    f"{cache / GIB:.1f} GiB of them: the rest is read from disk on every step"
                )
            if unit.running_bytes > self.environment.device_bytes:
                warnings.append(
                    f"{name} keeps {unit.running_bytes / GIB:.1f} GiB in use while it runs but the device budget is "
                    f"{self.environment.device_bytes / GIB:.1f} GiB: the rest runs from shared GPU memory, far slower"
                )
        return {
            "memory_plan": level,
            "device_budget_bytes": self.environment.device_bytes,
            "shared_gpu_memory_bytes": self.environment.shared_bytes,
            "host_available_bytes": self.environment.host_bytes,
            "units": report,
            "warnings": warnings,
        }

    def _snapshot(self) -> tuple[dict[str, Unit], list[str]]:
        """Copies to plan on, with each unit's fixed bytes as its streamer measures them now."""
        units = {name: replace(unit, fixed_bytes=self._streamers[name].fixed_bytes) for name, unit in self._units.items()}
        return units, list(self._recency)

    def _place(self, units: dict[str, Unit], recency: list[str], name: str) -> str:
        idle = [units[other] for other in recency if other != name]
        environment = self.environment
        level = place(units[name], idle, budget=environment.device_bytes, shared=environment.shared_bytes, plan=self.plan)
        recency.remove(name)
        recency.append(name)
        return level

    def _note_overrun(self) -> None:
        """Warn when the phase that just ran reserved more than it was admitted on: only shared memory lets it."""
        if self._active is None or not self.environment.shared_bytes:
            return
        import torch

        limit = self.environment.device_bytes + self.environment.shared_bytes
        # Nothing returns to the driver within a phase, so what is reserved now is the phase's peak.
        reserved = torch.cuda.memory_reserved(torch.device(self.device))
        if reserved > limit:
            self.warnings.append(
                f"{self._active} reserved {reserved / GIB:.1f} GiB, past the {limit / GIB:.1f} GiB of device budget "
                "and shared GPU memory this request was admitted on"
            )

    def _activation_ceiling(self, unit: Unit) -> int:
        """Largest activation estimate the device can hold ``unit`` on, in its least form with every idle unit gone."""
        streams = unit.streamable and self.plan in (MEMORY_PLAN_AUTO, MEMORY_PLAN_STREAMED)
        stack = INFLIGHT_BLOCKS * max(unit.block_bytes) if streams else sum(unit.block_bytes)
        weights = self._streamers[unit.name].fixed_bytes + stack
        return self.environment.device_bytes + self.environment.shared_bytes - weights

    def _note_shortfall(self, refused: BaseException) -> None:
        """Raise the running unit's shortfall by what its failed phase lacked.

        The phase held ``grown`` bytes when the allocator refused it ``requested`` more. Room it was
        admitted on and could not use (fragments, memory outside the ledger) is lost to a retry as
        well, so the estimate rises by the request, by what the phase held past its allowance, and by a
        margin. Nothing rises for a unit that already ran on all the device can give it.
        """
        unit = self._units.get(self._active)
        if unit is None:
            return
        allowance = unit.running_bytes - unit.held_bytes
        grown = 0 if self._phase_base is None else max(0, _allocated_bytes(self.device) - self._phase_base)
        requested = _refused_bytes(refused)
        if unit.activation_bytes >= self._activation_ceiling(unit):
            log.warning(
                "%s ran out of device memory on all the device can give it: admitted on %d MiB beyond its weights, "
                "it held %d MiB when %d MiB more were refused",
                unit.name, allowance // MIB, grown // MIB, requested // MIB,
            )
            return
        lacking = max(0, grown - allowance) + requested + max(RETRY_MARGIN_BYTES, max(allowance, grown) // 2)
        self._shortfall[unit.name] = self.shortfall(unit.name) + lacking
        log.warning(
            "%s ran out of device memory: admitted on %d MiB beyond its weights, it held %d MiB when %d MiB more "
            "were refused; its estimate is raised by %d MiB",
            unit.name, allowance // MIB, grown // MIB, requested // MIB, lacking // MIB,
        )

    def _memory_failure(self) -> ProviderExecutionError:
        """The failure of a request whose running unit needed more device memory than it was admitted on."""
        unit = self._units.get(self._active)
        phase = "" if unit is None else (
            f" while {unit.name} ran: it held {unit.held_bytes / GIB:.1f} GiB of weights and was admitted on "
            f"{unit.activation_bytes / GIB:.1f} GiB of activations"
        )
        return ProviderExecutionError(
            f"device memory ran out{phase} (device budget {self.environment.device_bytes / GIB:.1f} GiB); "
            "a smaller canvas, a shorter clip or fewer references need less",
            reason=REASON_OUT_OF_MEMORY,
        )

    def _apply(self, name: str) -> None:
        unit, streamer = self._units[name], self._streamers[name]
        if unit.resident is None:
            streamer.unload()
            return
        # Only a unit that iterates reads its streamed blocks more than once; what it already keeps is its own.
        host_bytes = self.environment.host_cache_bytes + streamer.host_bytes if unit.demand == DEMAND_CLAIM else 0
        streamer.load(unit.resident, host_bytes)

    def _enter(self, name: str, _module: Any, _args: Any) -> None:
        self.activate(name)


def _allocator_failure(error: BaseException | None) -> BaseException | None:
    """The allocator's out-of-memory error that ``error`` is or was raised from, if any."""
    import torch

    while error is not None:
        if isinstance(error, torch.OutOfMemoryError):
            return error
        error = error.__cause__
    return None


def _refused_bytes(refused: BaseException) -> int:
    """Size of the allocation the allocator refused, as its message states it; zero when it states none."""
    match = _REFUSED_ALLOCATION.search(str(refused))
    return int(float(match[1]) * _SIZE_UNITS[match[2]]) if match else 0


def _allocated_bytes(device: str) -> int:
    """Bytes of live tensors on a CUDA ``device``; zero elsewhere, where no allocator reports them."""
    import torch

    target = torch.device(device)
    return torch.cuda.memory_allocated(target) if target.type == "cuda" else 0


def _release_cached_memory() -> None:
    """Hand cached blocks back to the driver: the next phase starts unfragmented, an idle process holds only weights."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = ["PhaseResidency"]
