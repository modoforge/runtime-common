"""Managed LoRA assets: catalogue records, local registry, download, inspection.

A LoRA is addressed by a stable ``id`` everywhere above the runtime. Records come
from three sources that share one schema: the runtime's builtin catalogue, the
user-maintained ``loras/registry.json`` and the ``lora.json`` marker written
next to each downloaded or imported file. Model-specific analysis (which modules
a file targets, how its keys map) is supplied by the runtime through ``analyze``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .errors import InvalidArgumentError, MissingDependencyError, ProviderExecutionError

LoraRole = Literal["sampler", "composable"]
LORA_ROLES: tuple[str, ...] = ("sampler", "composable")
LoraStatus = Literal["builtin", "registered", "custom"]

MARKER_NAME = "lora.json"
REGISTRY_NAME = "registry.json"


@dataclass(frozen=True)
class LoraSource:
    """Reproducible remote origin of one LoRA file."""

    repo: str
    revision: str
    filename: str
    sha256: str | None = None
    size: int | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "repo": self.repo, "revision": self.revision, "filename": self.filename,
        }
        if self.sha256 is not None:
            payload["sha256"] = self.sha256
        if self.size is not None:
            payload["size"] = self.size
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> LoraSource:
        return cls(
            repo=str(payload["repo"]),
            revision=str(payload["revision"]),
            filename=str(payload["filename"]),
            sha256=payload.get("sha256"),
            size=payload.get("size"),
        )


@dataclass(frozen=True)
class LoraRecord:
    """Declarative facts about one LoRA, independent of whether it is on disk."""

    id: str
    display_name: str
    role: str
    category: str
    workflows: tuple[str, ...]
    source: LoraSource | None = None
    filename: str | None = None
    trigger_words: tuple[str, ...] = ()
    default_scale: float = 1.0
    scale_range: tuple[float, float] | None = None
    steps: int | None = None
    license: str | None = None
    tags: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.id or "/" in self.id or self.id in {".", ".."}:
            raise ValueError(f"invalid LoRA id: {self.id!r}")
        if self.role not in LORA_ROLES:
            raise ValueError(f"LoRA {self.id!r}: role must be one of {LORA_ROLES}")
        if not self.workflows:
            raise ValueError(f"LoRA {self.id!r}: declare at least one workflow")
        if self.source is None and self.filename is None:
            raise ValueError(f"LoRA {self.id!r}: a source or a filename is required")
        object.__setattr__(self, "workflows", tuple(self.workflows))
        object.__setattr__(self, "trigger_words", tuple(self.trigger_words))
        object.__setattr__(self, "tags", tuple(self.tags))
        if self.scale_range is not None:
            object.__setattr__(self, "scale_range", tuple(self.scale_range))

    @property
    def file_name(self) -> str:
        if self.filename is not None:
            return self.filename
        assert self.source is not None
        return Path(self.source.filename).name

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "display_name": self.display_name,
            "role": self.role,
            "category": self.category,
            "workflows": list(self.workflows),
            "trigger_words": list(self.trigger_words),
            "default_scale": self.default_scale,
            "tags": list(self.tags),
            "notes": self.notes,
        }
        if self.source is not None:
            payload["source"] = self.source.to_json()
        if self.filename is not None:
            payload["filename"] = self.filename
        if self.scale_range is not None:
            payload["scale_range"] = list(self.scale_range)
        if self.steps is not None:
            payload["steps"] = self.steps
        if self.license is not None:
            payload["license"] = self.license
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> LoraRecord:
        source = payload.get("source")
        scale_range = payload.get("scale_range")
        return cls(
            id=str(payload["id"]),
            display_name=str(payload.get("display_name") or payload["id"]),
            role=str(payload["role"]),
            category=str(payload["category"]),
            workflows=tuple(str(item) for item in payload["workflows"]),
            source=LoraSource.from_json(source) if source else None,
            filename=payload.get("filename"),
            trigger_words=tuple(str(item) for item in payload.get("trigger_words", ())),
            default_scale=float(payload.get("default_scale", 1.0)),
            scale_range=(
                (float(scale_range[0]), float(scale_range[1])) if scale_range else None
            ),
            steps=payload.get("steps"),
            license=payload.get("license"),
            tags=tuple(str(item) for item in payload.get("tags", ())),
            notes=str(payload.get("notes", "")),
        )


@dataclass(frozen=True)
class LoraAnalysis:
    """Facts read from a LoRA file's safetensors header."""

    format: str
    rank: int | None
    key_count: int
    targets: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "rank": self.rank,
            "key_count": self.key_count,
            "targets": list(self.targets),
            **dict(self.details),
        }


Analyzer = Callable[[Mapping[str, Mapping[str, Any]]], LoraAnalysis]
Downloader = Callable[[LoraRecord, Path], None]


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Return ``(tensors, metadata)`` from a safetensors file without loading data."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"not a safetensors file: {path}")
        (length,) = struct.unpack("<Q", prefix)
        if length <= 0 or length > 100 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header length in {path}")
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header in {path}")
    metadata = header.pop("__metadata__", None) or {}
    return header, {str(key): str(value) for key, value in metadata.items()}


_LORA_DOWN_SUFFIXES = (".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight")
_LORA_UP_SUFFIXES = (".lora_B.weight", ".lora_up.weight", ".lora_B.default.weight")


def sniff_lora_format(keys: Sequence[str]) -> str:
    """Classify a LoRA by its key layout family."""
    if not keys:
        return "unknown"
    if all(key.startswith(("lora_unet_", "lora_te", "lora_transformer_")) for key in keys):
        return "kohya"
    if all(key.startswith("diffusion_model.") for key in keys):
        return "comfy"
    if any(key.endswith(_LORA_DOWN_SUFFIXES + _LORA_UP_SUFFIXES) for key in keys):
        return "peft"
    return "unknown"


def lora_rank(header: Mapping[str, Mapping[str, Any]]) -> int | None:
    """Return the rank read from the first down-projection tensor."""
    for key, info in header.items():
        if key.endswith(_LORA_DOWN_SUFFIXES):
            shape = info.get("shape") or ()
            if shape:
                return int(shape[0])
    return None


def lora_module_names(keys: Sequence[str]) -> tuple[str, ...]:
    """Return the distinct target module names a LoRA touches."""
    names: list[str] = []
    for key in keys:
        for suffix in _LORA_DOWN_SUFFIXES + _LORA_UP_SUFFIXES + (".alpha",):
            if key.endswith(suffix):
                name = key[: -len(suffix)]
                if name not in names:
                    names.append(name)
                break
    return tuple(names)


def default_analyze(header: Mapping[str, Mapping[str, Any]]) -> LoraAnalysis:
    keys = tuple(header)
    return LoraAnalysis(format=sniff_lora_format(keys), rank=lora_rank(header), key_count=len(keys))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_from_hub(record: LoraRecord, target: Path) -> None:
    """Fetch ``record.source`` into ``target`` with huggingface_hub."""
    if record.source is None:
        raise InvalidArgumentError(
            f"LoRA {record.id!r} has no remote source; import its file instead",
            reason="lora_source_missing",
        )
    try:
        from huggingface_hub import hf_hub_download
    except (ImportError, OSError) as exc:
        raise MissingDependencyError(
            "huggingface-hub is required to download LoRA files",
            reason="huggingface_hub_missing",
        ) from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.download"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = Path(
            hf_hub_download(
                repo_id=record.source.repo,
                filename=record.source.filename,
                revision=record.source.revision,
                local_dir=staging,
            )
        )
        downloaded.replace(target)
    except Exception as exc:
        raise ProviderExecutionError(
            f"failed to download LoRA {record.id!r}: {exc}",
            reason="lora_download_failed",
        ) from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)


class LoraCatalog:
    """Merged view and lifecycle of a runtime's LoRA assets under ``root``."""

    def __init__(
        self,
        *,
        root: Path,
        builtin: Sequence[LoraRecord],
        categories: Sequence[str],
        workflows: Sequence[str],
        analyze: Analyzer = default_analyze,
        download: Downloader = download_from_hub,
    ) -> None:
        self.root = Path(root)
        self.categories = tuple(categories)
        self.workflows = tuple(workflows)
        self.analyze = analyze
        self.download = download
        self._builtin: dict[str, LoraRecord] = {}
        for record in builtin:
            if record.id in self._builtin:
                raise ValueError(f"duplicate builtin LoRA id: {record.id!r}")
            self.validate_record(record)
            self._builtin[record.id] = record

    @property
    def registry_path(self) -> Path:
        return self.root / REGISTRY_NAME

    def validate_record(self, record: LoraRecord) -> None:
        if record.category not in self.categories:
            raise InvalidArgumentError(
                f"LoRA {record.id!r}: category {record.category!r} is not one of "
                f"{list(self.categories)}",
                reason="lora_category_invalid",
            )
        unknown = sorted(set(record.workflows) - set(self.workflows))
        if unknown:
            raise InvalidArgumentError(
                f"LoRA {record.id!r}: unknown workflows {unknown}; supported "
                f"{list(self.workflows)}",
                reason="lora_workflow_invalid",
            )

    def directory(self, lora_id: str) -> Path:
        return self.root / lora_id

    def file_path(self, record: LoraRecord) -> Path:
        return self.directory(record.id) / record.file_name

    def marker_path(self, lora_id: str) -> Path:
        return self.directory(lora_id) / MARKER_NAME

    def registered(self) -> dict[str, LoraRecord]:
        if not self.registry_path.is_file():
            return {}
        payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        rows = payload.get("loras", []) if isinstance(payload, dict) else payload
        records: dict[str, LoraRecord] = {}
        for row in rows:
            record = LoraRecord.from_json(row)
            records[record.id] = record
        return records

    def records(self) -> tuple[tuple[LoraRecord, LoraStatus], ...]:
        """Return every known record with its provenance, builtin first."""
        rows: list[tuple[LoraRecord, LoraStatus]] = [
            (record, "builtin") for record in self._builtin.values()
        ]
        seen = set(self._builtin)
        for record in self.registered().values():
            if record.id in seen:
                continue
            rows.append((record, "registered"))
            seen.add(record.id)
        for record in self._marker_records():
            if record.id in seen:
                continue
            rows.append((record, "custom"))
            seen.add(record.id)
        return tuple(rows)

    def record(self, lora_id: str) -> tuple[LoraRecord, LoraStatus]:
        for record, status in self.records():
            if record.id == lora_id:
                return record, status
        raise InvalidArgumentError(
            f"unknown LoRA id {lora_id!r}; list ids with `loras list`",
            reason="unknown_lora",
        )

    def _marker_records(self) -> Iterator[LoraRecord]:
        if not self.root.is_dir():
            return
        for child in sorted(self.root.iterdir()):
            marker = child / MARKER_NAME
            if not child.is_dir() or not marker.is_file():
                continue
            try:
                payload = json.loads(marker.read_text(encoding="utf-8"))
                record = LoraRecord.from_json(payload["record"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            yield record

    def marker(self, lora_id: str) -> dict[str, Any] | None:
        path = self.marker_path(lora_id)
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None

    def downloaded(self, record: LoraRecord) -> bool:
        path = self.file_path(record)
        if not path.is_file() or path.stat().st_size == 0:
            return False
        marker = self.marker(record.id)
        if marker is None:
            return False
        expected = record.source.size if record.source is not None else marker.get("size")
        return expected is None or path.stat().st_size == expected

    def entry(self, record: LoraRecord, status: LoraStatus) -> dict[str, Any]:
        payload = record.to_json()
        payload["status"] = status
        payload["downloaded"] = self.downloaded(record)
        marker = self.marker(record.id)
        if marker is not None:
            payload["path"] = str(self.file_path(record))
            payload["analysis"] = marker.get("analysis")
            payload["sha256"] = marker.get("sha256")
        return payload

    def register(self, record: LoraRecord) -> None:
        self.validate_record(record)
        if record.id in self._builtin:
            raise InvalidArgumentError(
                f"LoRA id {record.id!r} is a builtin catalogue entry",
                reason="lora_id_conflict",
            )
        records = self.registered()
        if record.id in records:
            raise InvalidArgumentError(
                f"LoRA id {record.id!r} is already registered",
                reason="lora_id_conflict",
            )
        records[record.id] = record
        self._write_registry(records)

    def unregister(self, lora_id: str) -> bool:
        records = self.registered()
        if lora_id not in records:
            return False
        del records[lora_id]
        self._write_registry(records)
        return True

    def pull(self, lora_id: str) -> Path:
        """Download a record's file unless a verifiable copy is already in place, then mark it."""
        record, _status = self.record(lora_id)
        target = self.file_path(record)
        if not self.downloaded(record):
            if not (target.is_file() and target.stat().st_size > 0):
                self.download(record, target)
            self._verify_source(record, target)
        self._write_marker(record, target)
        return target

    def import_file(self, record: LoraRecord, source_path: Path) -> Path:
        self.validate_record(record)
        if not source_path.is_file():
            raise InvalidArgumentError(
                f"LoRA file does not exist: {source_path}",
                reason="lora_file_missing",
            )
        if record.id in self._builtin or record.id in self.registered():
            raise InvalidArgumentError(
                f"LoRA id {record.id!r} already exists",
                reason="lora_id_conflict",
            )
        target = self.file_path(record)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)
        self._write_marker(record, target)
        self.register(record)
        return target

    def inspect(self, lora_id: str) -> dict[str, Any]:
        record, status = self.record(lora_id)
        path = self.file_path(record)
        if not path.is_file():
            raise InvalidArgumentError(
                f"LoRA {lora_id!r} is not downloaded",
                reason="lora_not_downloaded",
            )
        header, metadata = read_safetensors_header(path)
        analysis = self.analyze(header)
        return {
            **self.entry(record, status),
            "path": str(path),
            "size": path.stat().st_size,
            "analysis": analysis.to_json(),
            "metadata": metadata,
        }

    def verify(self, lora_id: str) -> tuple[bool, str]:
        record, _status = self.record(lora_id)
        path = self.file_path(record)
        if not path.is_file():
            return False, "missing file"
        marker = self.marker(record.id)
        expected = record.source.sha256 if record.source is not None else None
        if expected is None and marker is not None:
            expected = marker.get("sha256")
        if expected is None:
            return True, "no checksum declared"
        actual = sha256_of(path)
        if actual != expected:
            return False, f"sha256 mismatch: expected {expected}, got {actual}"
        return True, "sha256 ok"

    def remove(self, lora_id: str, *, keep_files: bool = False, unregister: bool = False) -> None:
        record, status = self.record(lora_id)
        if not keep_files:
            shutil.rmtree(self.directory(record.id), ignore_errors=True)
        if unregister:
            if status == "builtin":
                raise InvalidArgumentError(
                    f"LoRA {lora_id!r} is builtin and cannot be unregistered",
                    reason="lora_builtin",
                )
            self.unregister(lora_id)

    def _verify_source(self, record: LoraRecord, target: Path) -> None:
        source = record.source
        if source is None:
            return
        size = target.stat().st_size
        if source.size is not None and size != source.size:
            target.unlink(missing_ok=True)
            raise ProviderExecutionError(
                f"LoRA {record.id!r} size mismatch: expected {source.size}, got {size}",
                reason="lora_size_mismatch",
            )
        if source.sha256 is not None:
            actual = sha256_of(target)
            if actual != source.sha256:
                target.unlink(missing_ok=True)
                raise ProviderExecutionError(
                    f"LoRA {record.id!r} sha256 mismatch: expected {source.sha256}, got {actual}",
                    reason="lora_sha256_mismatch",
                )

    def _write_marker(self, record: LoraRecord, target: Path) -> None:
        header, _metadata = read_safetensors_header(target)
        analysis = self.analyze(header)
        payload = {
            "record": record.to_json(),
            "size": target.stat().st_size,
            "sha256": sha256_of(target),
            "analysis": analysis.to_json(),
        }
        marker = self.marker_path(record.id)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _write_registry(self, records: Mapping[str, LoraRecord]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {"loras": [record.to_json() for record in records.values()]}
        self.registry_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


__all__ = [
    "Analyzer",
    "Downloader",
    "LORA_ROLES",
    "LoraAnalysis",
    "LoraCatalog",
    "LoraRecord",
    "LoraRole",
    "LoraSource",
    "LoraStatus",
    "MARKER_NAME",
    "REGISTRY_NAME",
    "default_analyze",
    "download_from_hub",
    "lora_module_names",
    "lora_rank",
    "read_safetensors_header",
    "sha256_of",
    "sniff_lora_format",
]
