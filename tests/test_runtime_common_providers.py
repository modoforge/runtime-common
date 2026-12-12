"""Tests for shared provider protocols, alignment helpers, and component engine base."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import pytest

from modoforge_runtime_common.alignment import (
    build_alignment_response,
    parse_alignment_request,
)
from modoforge_runtime_common.component_engine import (
    ComponentEngineBase,
    check_component_runtime_health,
    check_composable_loras,
    check_preloaded_loras,
    validate_seed,
)
from modoforge_runtime_common.errors import InvalidArgumentError, MissingDependencyError
from modoforge_runtime_common.providers import (
    HealthCheckProvider,
    TTSProvider,
)


def test_parse_alignment_request_normalizes_segments() -> None:
    parsed = parse_alignment_request({
        "segments": [
            {"index": "0", "start": "0.5", "end": 1.25, "text": "hello"},
            {"index": 1, "start": 1.25, "end": 2.0, "text": "world", "speaker_id": "S1"},
        ],
    })
    assert parsed == [
        {"index": 0, "start": 0.5, "end": 1.25, "text": "hello", "speaker_id": "UNKNOWN"},
        {"index": 1, "start": 1.25, "end": 2.0, "text": "world", "speaker_id": "S1"},
    ]
    assert build_alignment_response(granularity="word", segments=parsed) == {
        "granularity": "word",
        "segments": parsed,
    }


@pytest.mark.parametrize("payload", ["bad", {}, {"segments": "bad"}, {"segments": ["bad"]}, {"segments": [{"index": 0}]}])
def test_parse_alignment_request_rejects_malformed_payload(payload: Any) -> None:
    with pytest.raises(InvalidArgumentError):
        parse_alignment_request(payload)


def test_protocols_are_structural() -> None:
    class PlainTTS:
        name = "plain"

        def preload(self, *, model: str, device: str, load_options: Mapping[str, Any]) -> None:
            return None

        def health_check(self) -> tuple[bool, str]:
            return True, "ok"

        def download_model(self, *, model: str) -> None:
            return None

    provider = PlainTTS()
    assert isinstance(provider, HealthCheckProvider)
    assert isinstance(provider, TTSProvider)


def test_check_component_runtime_health() -> None:
    class FakeCatalog:
        def __init__(self, ready: set[str]) -> None:
            self._ready = ready

        def model_ready(self, model_id: str) -> bool:
            return model_id in self._ready

    ok, msg = check_component_runtime_health(
        ("definitely_missing_modoforge_pkg_xyz",),
        catalog=FakeCatalog({"m1"}),
        model_ids=("m1",),
    )
    assert not ok and "missing:" in msg

    ok, msg = check_component_runtime_health(
        ("json",),
        catalog=FakeCatalog(set()),
        model_ids=("m1",),
    )
    assert not ok and "no model has its weights" in msg

    ok, msg = check_component_runtime_health(
        ("json",),
        catalog=FakeCatalog({"m1"}),
        model_ids=("m1", "m2"),
    )
    assert ok and msg == "models ready: m1"


@dataclass(frozen=True)
class _Sel:
    id: str
    scale: float = 1.0


@dataclass(frozen=True)
class _Rec:
    id: str
    role: str


class _FakeLoraCatalog:
    def __init__(self, records: dict[str, _Rec], downloaded: set[str]) -> None:
        self._records = records
        self._downloaded = downloaded

    def record(self, lora_id: str) -> tuple[_Rec, str]:
        return self._records[lora_id], "builtin"

    def downloaded(self, record: _Rec) -> bool:
        return record.id in self._downloaded

    def marker(self, lora_id: str) -> dict[str, Any]:
        return {"analysis": {"id": lora_id}}


def test_check_composable_loras_and_preloaded_and_seed() -> None:
    catalog = _FakeLoraCatalog(
        records={"a": _Rec("a", "composable"), "b": _Rec("b", "sampler"), "c": _Rec("c", "composable")},
        downloaded={"a", "b"},
    )
    seen: list[str] = []
    check_composable_loras(catalog, (_Sel("a"),), check_compatibility=lambda rec, analysis: seen.append(rec.id))
    assert seen == ["a"]

    with pytest.raises(InvalidArgumentError) as role_err:
        check_composable_loras(catalog, (_Sel("b"),), check_compatibility=lambda *_: None)
    assert role_err.value.reason == "lora_role_invalid"

    with pytest.raises(MissingDependencyError) as dl_err:
        check_composable_loras(catalog, (_Sel("c"),), check_compatibility=lambda *_: None)
    assert dl_err.value.reason == "lora_not_downloaded"

    with pytest.raises(InvalidArgumentError) as pre_err:
        check_preloaded_loras((_Sel("a"), _Sel("c")), (_Sel("a"),))
    assert pre_err.value.reason == "lora_not_preloaded"

    validate_seed(None)
    validate_seed(0)
    with pytest.raises(InvalidArgumentError) as seed_err:
        validate_seed(-1)
    assert seed_err.value.reason == "seed_invalid"


def test_component_engine_base_lifecycle() -> None:
    events: list[tuple[str, Any]] = []

    class FakeComponentCatalog:
        def select(self, model: str, options: Mapping[str, Any]):
            return dict(options), {"transformer": f"{model}-tx"}

        def require(self, model: str, components: Any) -> None:
            events.append(("require", (model, list(components))))

    class FakeStore:
        def __init__(self) -> None:
            self.catalog = _FakeLoraCatalog({"a": _Rec("a", "composable")}, {"a"})

        def load_components(self, **kwargs: Any) -> None:
            events.append(("load", kwargs))

        def attach_loras(self, loras: Any) -> None:
            events.append(("attach", loras))

        def plan_placement(self) -> dict[str, Any]:
            return {"plan": "ok"}

        def warm(self) -> None:
            events.append(("warm", None))

        def close(self) -> None:
            events.append(("close", None))

    class SampleEngine(ComponentEngineBase):
        def _component_catalog(self) -> Any:
            return FakeComponentCatalog()

        def _load_components_kwargs(self) -> dict[str, Any]:
            return {"attention_backend": "sdpa"}

        def _check_lora_compatibility(self, *, record: Any, analysis: Mapping[str, Any]) -> None:
            events.append(("compat", record.id))

    engine = SampleEngine(
        provider=object(),
        model="m1",
        component_options={"precision": "bf16"},
        device="cpu",
        memory_plan="balanced",
        loras=(_Sel("a"),),
        store=FakeStore(),
    )
    assert engine.dtype_name == "bfloat16"
    with pytest.raises(InvalidArgumentError):
        engine._require_preloaded()

    engine.preload()
    assert engine.preloaded is True
    assert engine.placement == {"plan": "ok"}
    engine._require_preloaded()
    engine.warm()
    engine.close()
    engine.close()  # idempotent

    assert [name for name, _ in events] == ["require", "compat", "load", "attach", "warm", "close"]
    assert events[2][1]["attention_backend"] == "sdpa"


def test_environment_health_checks_imports_without_reading_models(monkeypatch):
    kwargs = dict(catalog=None, model_ids=("m1",), environment_only=True)
    assert check_component_runtime_health(("json",), **kwargs)[0]
    assert not check_component_runtime_health(("missing_modoforge_test_module",), **kwargs)[0]

    def broken_import(name):
        raise OSError("shared library missing")

    monkeypatch.setattr("importlib.import_module", broken_import)
    ok, message = check_component_runtime_health(("json",), **kwargs)
    assert not ok and "shared library missing" in message
