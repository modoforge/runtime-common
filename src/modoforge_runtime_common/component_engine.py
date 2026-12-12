"""Shared lifecycle base and validation helpers for component-store engines.

Used by image-generation and video-generation runtimes whose engines manage a
``ComponentCatalog`` selection, composable LoRA validation, preload/warm/close
state transitions, and standard inference dependency health checks.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from .errors import InvalidArgumentError, MissingDependencyError


def check_component_runtime_health(
    inference_modules: Sequence[str],
    *,
    catalog: Any,
    model_ids: Iterable[str],
    environment_only: bool = False,
) -> tuple[bool, str]:
    """Check required Python inference modules and whether at least one model is downloaded."""
    missing = [
        name for name in inference_modules
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        return False, f"missing: {', '.join(missing)}"
    if environment_only:
        for name in inference_modules:
            try:
                importlib.import_module(name)
            except (ImportError, OSError) as exc:
                return False, f"cannot import {name}: {exc}"
        return True, "inference dependencies available"
    ready = [model_id for model_id in model_ids if catalog.model_ready(model_id)]
    if not ready:
        return False, "no model has its weights; run `models pull --model <model>`"
    return True, f"models ready: {', '.join(ready)}"


def check_composable_loras(
    catalog: Any,
    selections: Sequence[Any],
    *,
    check_compatibility: Callable[[Any, Mapping[str, Any]], None],
) -> None:
    """Validate that every selected LoRA is composable, downloaded, and compatible."""
    for selection in selections:
        record, _status = catalog.record(selection.id)
        if record.role != "composable":
            raise InvalidArgumentError(
                f"LoRA {selection.id!r} has role {record.role!r}; only composable LoRAs "
                "can be selected with --lora",
                reason="lora_role_invalid",
            )
        if not catalog.downloaded(record):
            raise MissingDependencyError(
                f"LoRA {selection.id!r} is not downloaded; run `loras pull --id {selection.id}`",
                reason="lora_not_downloaded",
            )
        marker = catalog.marker(record.id) or {}
        check_compatibility(record, marker.get("analysis") or {})


def check_preloaded_loras(
    selections: Sequence[Any],
    preloaded: Sequence[Any],
) -> None:
    """Ensure every LoRA requested at generation time was preloaded on the engine."""
    unknown = sorted(
        {selection.id for selection in selections} - {selection.id for selection in preloaded}
    )
    if unknown:
        raise InvalidArgumentError(
            f"LoRAs {unknown} were not preloaded; restart with --lora to add them",
            reason="lora_not_preloaded",
        )


def validate_seed(seed: int | None) -> None:
    """Reject negative seeds with the canonical ``seed_invalid`` reason."""
    if seed is not None and seed < 0:
        raise InvalidArgumentError("seed must be non-negative", reason="seed_invalid")


class ComponentEngineBase:
    """Shared preload/warm/close/LoRA lifecycle for component-store engines."""

    def __init__(
        self,
        *,
        provider: Any,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        memory_plan: str,
        loras: tuple[Any, ...],
        store: Any,
        shared_gpu_memory: int = 0,
    ) -> None:
        self.component_options, self.components = self._component_catalog().select(
            model, component_options,
        )
        self.provider = provider
        self.model = model
        self.device = device
        self.memory_plan = memory_plan
        self.shared_gpu_memory = shared_gpu_memory
        self.loras = loras
        self.store = store
        self.placement: dict[str, Any] = {}
        self.preloaded = False
        self.closed = False

    def _component_catalog(self) -> Any:
        raise NotImplementedError

    def _load_components_kwargs(self) -> dict[str, Any]:
        return {}

    def _check_lora_compatibility(
        self,
        *,
        record: Any,
        analysis: Mapping[str, Any],
    ) -> None:
        raise NotImplementedError

    @property
    def dtype_name(self) -> str:
        return "bfloat16"

    def preload(self) -> None:
        self._component_catalog().require(self.model, self.components.values())
        self._check_loras(self.loras)
        self.store.load_components(
            model=self.model,
            components=self.components,
            device=self.device,
            memory_plan=self.memory_plan,
            shared_gpu_memory=self.shared_gpu_memory,
            **self._load_components_kwargs(),
        )
        self.store.attach_loras(self.loras)
        self.placement = self.store.plan_placement()
        self.preloaded = True

    def warm(self) -> None:
        """Load the primary component ahead of the first request; a single generation loads each component on first use."""
        self.store.warm()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.store.close()

    def _require_preloaded(self) -> None:
        if not self.preloaded:
            raise InvalidArgumentError("engine is not preloaded", reason="engine_not_ready")

    def _resolve_request_loras(
        self,
        loras: tuple[Any, ...] | None,
        parse_lora_selections: Callable[[tuple[Any, ...] | None], tuple[Any, ...]],
    ) -> tuple[Any, ...]:
        selections = parse_lora_selections(loras) if loras is not None else self.loras
        check_preloaded_loras(selections, self.loras)
        return selections

    def _check_loras(self, selections: tuple[Any, ...]) -> None:
        check_composable_loras(
            self.store.catalog,
            selections,
            check_compatibility=lambda record, analysis: self._check_lora_compatibility(
                record=record,
                analysis=analysis,
            ),
        )


__all__ = [
    "ComponentEngineBase",
    "check_component_runtime_health",
    "check_composable_loras",
    "check_preloaded_loras",
    "validate_seed",
]
