"""Preloaded TTS engine session and request execution services."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anyio
from modoforge_runtime_protocol.server import ERROR_KEY
from modoforge_runtime_protocol.tts import (
    COMPLETED, COMPLETED_WITH_ERRORS, FAILED, RUNTIME_NAME_ENV, RUNTIME_PACKAGE_ENV,
)
from pydantic import BaseModel

from modoforge_runtime_common.audit import write_request_audit
from modoforge_runtime_common.device import DEFAULT_SUPPORTED_DEVICES, resolve_device
from modoforge_runtime_common.params import ParamSpec, resolve_request_value
from modoforge_runtime_common.request import (
    assemble_provider_kwargs,
    build_request_bags,
    missing_required_kwargs,
    split_modoforge_section,
)
from modoforge_runtime_server_common.core.errors import (
    InvalidRequestError,
    ModelMismatchError,
    error_payload,
)

from .device import resolve_dtype
from .schema import SpeechBatchItem, SpeechBatchRequest, SpeechRequest


_log = logging.getLogger(__name__)
_TOP_RESERVED_KEYS = frozenset({"voice", "speed", "instructions", "response_format"})


class EngineSession:
    def __init__(
        self,
        *,
        provider_name: str,
        model: str,
        device: str | None,
        load_options: Mapping[str, Any],
        batch_size: int = 1,
    ) -> None:
        runtime_package = os.environ.get(RUNTIME_PACKAGE_ENV)
        if not runtime_package:
            raise InvalidRequestError(f"{RUNTIME_PACKAGE_ENV} is not set")
        providers_mod = __import__(f"{runtime_package}.providers", fromlist=["get_tts_provider"])
        self.provider = providers_mod.get_tts_provider(provider_name)
        params_mod = __import__(f"{runtime_package}.param", fromlist=["PARAMS"])
        self.params: Mapping[str, ParamSpec] = params_mod.PARAMS
        self.provider_signature = inspect.signature(self.provider.synthesize).parameters
        self.runtime_name = runtime_package
        self.audit_runtime_name = os.environ.get(
            RUNTIME_NAME_ENV
        ) or _runtime_package_to_runtime_name(runtime_package)
        self.provider_name = provider_name
        self.model = model
        self.requested_device = device
        device_mod = __import__(f"{runtime_package}.device", fromlist=["SUPPORTED_DEVICES"])
        supported_devices = getattr(
            device_mod, "SUPPORTED_DEVICES", DEFAULT_SUPPORTED_DEVICES
        )
        self.device = resolve_device(device, supported_devices)
        self.load_options = dict(load_options)
        if "dtype" in self.load_options:
            self.load_options["dtype"] = resolve_dtype(
                self.load_options.get("dtype"), self.device
            )
        self.batch_size = max(1, int(batch_size or 1))
        self.lock = asyncio.Lock()
        self.provider.preload(
            model=self.model,
            device=self.device,
            load_options=self.load_options,
        )

    async def synthesize_one(self, req: SpeechRequest) -> dict | bytes:
        self._validate_model(req.model)
        request_payload = req.model_dump()
        top = _top_fields(req, exclude={"extra_body"}, exclude_none=True)
        bags = self._request_bags(top, extra_body=req.extra_body)
        output_value = self._resolve_output(bags)
        if output_value is not None:
            output = _require_absolute_path(output_value, "output")
            return_bytes = False
        else:
            suffix = f".{req.response_format or 'wav'}"
            tmp = tempfile.NamedTemporaryFile(prefix="modoforge-tts-", suffix=suffix, delete=False)
            tmp.close()
            output = Path(tmp.name)
            return_bytes = True
        async with self.lock:
            await anyio.to_thread.run_sync(
                self._synthesize_blocking,
                request_payload,
                top,
                output,
                bags,
                return_bytes,
            )
        stat = output.stat() if output.exists() else None
        if not return_bytes:
            return {
                "output": str(output),
                "format": req.response_format,
                "duration_sec": None,
                "model": self.model,
                "voice": req.voice,
                "size_bytes": stat.st_size if stat else None,
            }
        data = output.read_bytes()
        output.unlink(missing_ok=True)
        return data

    async def synthesize_batch(self, req: SpeechBatchRequest) -> dict:
        self._validate_model(req.model)
        request_payload = req.model_dump()
        defaults_extra_body = dict(req.defaults.get("extra_body") or {})
        items = []
        status = COMPLETED
        batch_id = f"tts_batch_{uuid.uuid4().hex}"
        pending: list[dict[str, Any]] = []
        chunk_index = 0

        async def flush_pending() -> None:
            nonlocal status, chunk_index
            if not pending:
                return
            chunk_index += 1
            chunk = list(pending)
            pending.clear()
            chunk_results = await self._run_prepared_batch(
                chunk,
                batch_id=batch_id,
                chunk_index=chunk_index,
                request_payload=request_payload,
            )
            items.extend(chunk_results)
            if any(result.get("status") != COMPLETED for result in chunk_results):
                status = COMPLETED_WITH_ERRORS

        for item in req.items:
            merged_extra_body = _deep_merge(
                dict(defaults_extra_body), dict(item.extra_body or {})
            )
            output: Path | None = None
            try:
                prepared = self._prepare_batch_item(req, item, merged_extra_body)
                output = prepared["output"]
                pending.append(prepared)
                if len(pending) >= self.batch_size:
                    await flush_pending()
            except Exception as exc:  # noqa: BLE001
                await flush_pending()
                if output is not None:
                    output.unlink(missing_ok=True)
                status = COMPLETED_WITH_ERRORS
                self._write_request_audit({
                    "kind": "speech_batch_prepare_error",
                    "batch_id": batch_id,
                    "request": request_payload,
                    "items": [{
                        "custom_id": item.custom_id,
                        "raw_item": item.model_dump(),
                        "merged_extra_body": merged_extra_body,
                        "error": error_payload(exc)[ERROR_KEY],
                    }],
                })
                items.append({
                    "custom_id": item.custom_id,
                    "status": FAILED,
                    "error": error_payload(exc)[ERROR_KEY],
                })
        await flush_pending()
        return {
            "id": batch_id,
            "object": "audio.speech.batch",
            "model": self.model,
            "status": status,
            "items": items,
        }

    def model_info(self) -> dict:
        return {
            "runtime": self.runtime_name,
            "provider": self.provider_name,
            "model": self.model,
            "device": self.device,
            "capabilities": {
                "batch_synthesis": True,
                "native_batch_synthesis": callable(getattr(self.provider, "synthesize_batch", None)),
                "batch_size": self.batch_size,
                "concurrency": 1,
            },
            "load_options": self.load_options,
        }

    def _validate_model(self, model: str) -> None:
        if model != self.model:
            raise ModelMismatchError(
                f"request model {model!r} does not match server model {self.model!r}",
                details={"request_model": model, "server_model": self.model},
            )

    def _request_bags(
        self,
        top: Mapping[str, Any],
        *,
        extra_body: Mapping[str, Any],
    ) -> dict[str, dict[str, Any]]:
        try:
            modoforge, extra_inference_args = split_modoforge_section(extra_body)
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc
        for key in _TOP_RESERVED_KEYS:
            if key in modoforge and top.get(key) is not None:
                _log.warning("modoforge.%s ignored: top-level %s wins", key, key)
                modoforge.pop(key)
        return build_request_bags(
            top=top,
            modoforge=modoforge,
            extra_inference_args=extra_inference_args,
            load_options={},
        )

    def _resolve_output(
        self,
        bags: Mapping[str, Mapping[str, Any]],
    ) -> str | None:
        spec = self.params.get("output")
        if spec is None:
            return (bags.get("modoforge") or {}).get("output")
        return resolve_request_value(spec, bags)

    def _synthesize_blocking(
        self,
        request_payload: Mapping[str, Any],
        top: Mapping[str, Any],
        output: Path,
        bags: Mapping[str, Mapping[str, Any]],
        return_bytes: bool,
    ) -> None:
        kwargs = self._provider_kwargs(top, output, bags)
        self._write_request_audit({
            "kind": "speech",
            "request": request_payload,
            "return_bytes": return_bytes,
            "items": [{
                "custom_id": top.get("custom_id"),
                "input": top.get("input"),
                "output": output,
                "top": top,
                "bags": bags,
                "provider_kwargs": kwargs,
            }],
        })
        self.provider.synthesize(**kwargs)

    def _provider_kwargs(
        self,
        top: Mapping[str, Any],
        output: Path,
        bags: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        text = str(top.get("input") or "")
        if not text or not text.strip():
            raise InvalidRequestError("input must not be empty")
        output.parent.mkdir(parents=True, exist_ok=True)
        kwargs = assemble_provider_kwargs(
            self.params,
            bags,
            fixed={"text": text, "output": output},
            provider_signature=self.provider_signature,
            path_validators=_PATH_VALIDATORS,
        )
        missing = missing_required_kwargs(self.provider_signature, kwargs)
        if missing:
            raise InvalidRequestError(
                f"missing required arg(s) for provider {self.provider_name}: {missing}",
                details={"missing": missing},
            )
        return kwargs

    def _prepare_batch_item(
        self,
        req: SpeechBatchRequest,
        item: SpeechBatchItem,
        merged_extra_body: Mapping[str, Any],
    ) -> dict[str, Any]:
        top = self._batch_top_fields(req, item)
        bags = self._request_bags(top, extra_body=merged_extra_body)
        output_value = self._resolve_output(bags)
        if not output_value:
            raise InvalidRequestError(
                "batch item requires extra_body.modoforge.output (absolute path)"
            )
        output = _require_absolute_path(output_value, "output")
        return {
            "custom_id": item.custom_id,
            "output": output,
            "raw_item": item.model_dump(),
            "merged_extra_body": dict(merged_extra_body),
            "top": top,
            "bags": bags,
            "kwargs": self._provider_kwargs(top, output, bags),
        }

    async def _run_prepared_batch(
        self,
        prepared: list[dict[str, Any]],
        *,
        batch_id: str,
        chunk_index: int,
        request_payload: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        async with self.lock:
            return await anyio.to_thread.run_sync(
                self._synthesize_prepared_batch_blocking,
                prepared,
                batch_id,
                chunk_index,
                request_payload,
            )

    def _synthesize_prepared_batch_blocking(
        self,
        prepared: list[dict[str, Any]],
        batch_id: str,
        chunk_index: int,
        request_payload: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        self._write_request_audit({
            "kind": "speech_batch",
            "batch_id": batch_id,
            "chunk_index": chunk_index,
            "request": request_payload,
            "items": [self._audit_prepared_item(item) for item in prepared],
        })
        batch_fn = getattr(self.provider, "synthesize_batch", None)
        if self.batch_size > 1 and callable(batch_fn):
            try:
                batch_fn(items=[dict(item["kwargs"]) for item in prepared])
            except Exception as exc:  # noqa: BLE001
                return [self._failed_batch_item(item, exc) for item in prepared]
            return [self._completed_batch_item(item) for item in prepared]
        results = []
        for item in prepared:
            try:
                self.provider.synthesize(**item["kwargs"])
                results.append(self._completed_batch_item(item))
            except Exception as exc:  # noqa: BLE001
                results.append(self._failed_batch_item(item, exc))
        return results

    @staticmethod
    def _completed_batch_item(item: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "custom_id": item["custom_id"],
            "status": COMPLETED,
            "output": str(item["output"]),
            "duration_sec": None,
        }

    @staticmethod
    def _failed_batch_item(item: Mapping[str, Any], exc: Exception) -> dict[str, Any]:
        output = item.get("output")
        if isinstance(output, Path):
            output.unlink(missing_ok=True)
        return {
            "custom_id": item["custom_id"],
            "status": FAILED,
            "error": error_payload(exc)[ERROR_KEY],
        }

    def _batch_top_fields(
        self,
        req: SpeechBatchRequest,
        item: SpeechBatchItem,
    ) -> dict[str, Any]:
        top = _top_fields(req, exclude={"defaults", "items"}, exclude_none=True)
        for key, value in (req.defaults or {}).items():
            if key == "extra_body" or value is None:
                continue
            top[key] = value
        top.update(_top_fields(item, exclude={"extra_body"}, exclude_none=True))
        return top

    def _write_request_audit(self, payload: Mapping[str, Any]) -> None:
        write_request_audit(
            runtime_name=self.audit_runtime_name,
            payload={
                "runtime": self.audit_runtime_name,
                "runtime_package": self.runtime_name,
                "provider": self.provider_name,
                "model": self.model,
                "device": self.device,
                "load_options": self.load_options,
                "batch_size": self.batch_size,
                **dict(payload),
            },
        )

    @staticmethod
    def _audit_prepared_item(item: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "custom_id": item.get("custom_id"),
            "output": item.get("output"),
            "raw_item": item.get("raw_item"),
            "merged_extra_body": item.get("merged_extra_body"),
            "top": item.get("top"),
            "bags": item.get("bags"),
            "provider_kwargs": item.get("kwargs"),
        }


def _top_fields(
    model: BaseModel,
    *,
    exclude: set[str],
    exclude_none: bool = False,
) -> dict[str, Any]:
    dumped = model.model_dump(exclude_none=exclude_none)
    return {key: value for key, value in dumped.items() if key not in exclude}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_merge(dict(base[key]), value)
        else:
            base[key] = value
    return base


def _require_absolute_path(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise InvalidRequestError(f"{label} must be an absolute path: {value}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _runtime_package_to_runtime_name(package: str) -> str:
    if package.startswith("modoforge_") and package.endswith("_runtime"):
        inner = package[len("modoforge_"):-len("_runtime")]
        return inner.replace("_", "-")
    return package.replace("_", "-")


def _optional_file(value: Any, label: str) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        raise InvalidRequestError(f"{label} must be an absolute path: {value}")
    if not path.is_file():
        raise InvalidRequestError(f"{label} does not exist: {path}")
    return path


def _optional_dir(value: Any, label: str) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        raise InvalidRequestError(f"{label} must be an absolute path: {value}")
    if not path.is_dir():
        raise InvalidRequestError(f"{label} is not a directory: {path}")
    return path


_PATH_VALIDATORS = {"file": _optional_file, "dir": _optional_dir}


__all__ = ["EngineSession"]
