"""Check a runtime's declared component memory against its weight files and, on request, a real run.

Each runtime's ``scripts/validate_memory_manifest.py`` hands ``audit`` its declarations and
two callbacks: one binds a component to its files (headers only, nothing is loaded), the
other runs the runtime's check requests on the device. Declarations are never typed by hand: ``--print``
emits what the files amount to in the form the manifest declares it.
"""

from __future__ import annotations

import argparse
import gc
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from modoforge_runtime_common.memory_plan import INFLIGHT_BLOCKS, MIB, Unit, declaration_problems, memory_drift


class PhasePeaks:
    """Reserved device memory each unit's phases grow by, beside what the unit was allowed.

    A unit that runs more than once, within a request or over several, is reported by the phase
    that came closest to its allowance or went furthest past it.
    """

    def __init__(self, residency: Any) -> None:
        self.allowed: dict[str, int] = {}
        self.grown: dict[str, int] = {}
        self._phase: str | None = None
        self._base = 0
        self._allowance = 0
        residency.observer = self.enter

    def enter(self, unit: Unit | None) -> None:
        import torch

        # The phase ends before the next unit's weights arrive.
        self.close()
        if unit is None:
            return
        torch.cuda.reset_peak_memory_stats()
        self._phase, self._base = unit.name, torch.cuda.memory_reserved()
        # A partially resident stack also holds the blocks in flight.
        streaming = unit.resident < len(unit.block_bytes)
        self._allowance = unit.activation_bytes + (INFLIGHT_BLOCKS * max(unit.block_bytes) if streaming else 0)

    def close(self) -> None:
        import torch

        if self._phase is not None:
            name, growth = self._phase, torch.cuda.max_memory_reserved() - self._base
            if name not in self.grown or growth - self._allowance > self.grown[name] - self.allowed[name]:
                self.grown[name], self.allowed[name] = growth, self._allowance
            self._phase = None


def audit(
    argv: Sequence[str] | None,
    *,
    declarations: Mapping[str, Mapping[str, Any]],
    models: Mapping[str, Mapping[str, Any]],
    default_model: str,
    bind: Callable[[str], Any | None],
    measure: Callable[[str, str], PhasePeaks],
) -> int:
    """Run the checks the command line asks for; returns the process exit code.

    ``declarations`` maps a label (a component id, or one of its roles) to the mapping holding
    its ``memory_plans`` and ``memory``. ``bind(label)`` returns the streamer-backed module, or
    ``None`` when the component is not downloaded. ``measure(model, device)`` runs a model's
    check requests and returns the phases it observed.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--component", action="append", default=[], help="label to check (default: every declaration)")
    parser.add_argument("--print", action="store_true", dest="emit", help="print the measured memory of each component")
    parser.add_argument("--activations", action="store_true", help="run the model's check requests and compare each phase")
    parser.add_argument("--model", action="append", default=[], help="model for --activations (default: the default model)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    failures = 0
    for label, declaration in declarations.items():
        for problem in declaration_problems(declaration):
            failures += 1
            print(f"{label}: {problem}")
    for model, spec in models.items():
        if tuple(spec["memory_plans"]) != tuple(spec["memory"]):
            failures += 1
            print(f"model {model}: declares plans {tuple(spec['memory_plans'])}, its components give {tuple(spec['memory'])}")
    for label in args.component or declarations:
        try:
            module = bind(label)
        except Exception as exc:
            failures += 1
            print(f"{label}: cannot bind its weights ({exc})")
            continue
        if module is None:
            print(f"{label}: skipped (not downloaded)")
            continue
        measured = module.block_streamer.memory()
        drift = memory_drift(declarations[label].get("memory", {}), measured)
        failures += bool(drift)
        print(f"{label}: {'; '.join(drift) if drift else 'ok'}")
        if args.emit:
            sizes = ", ".join(str(value) for value in measured.values())
            print(f"    {f'stack_memory({sizes})' if len(measured) > 1 else measured}")
    for model in (args.model or [default_model]) if args.activations else ():
        import torch

        peaks = measure(model, args.device)
        # A closed engine is cyclic garbage until collected; the next model needs its memory back.
        gc.collect()
        torch.cuda.empty_cache()
        for name, grown in peaks.grown.items():
            allowed = peaks.allowed[name]
            failures += grown > allowed
            verdict = "ok" if grown <= allowed else "UNDERESTIMATED"
            print(f"{model} {name}: grew {grown // MIB} MiB, estimate {allowed // MIB} MiB - {verdict}")
    return 1 if failures else 0


__all__ = ["PhasePeaks", "audit"]
