"""Local model discovery shared by standalone runtimes."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


CacheKind = str


@dataclass(frozen=True)
class ModelScanRule:
    """Describe local locations used to discover one provider's models.

    ``domain_root`` is retained as the provider-owned asset boundary even
    though current generic rendering uses ``cache_root`` and explicit/custom
    roots directly. ``local_path_for`` receives model ids, or component ids
    for a provider that declares ``supported_components``.

    TODO(runtime-common): define whether custom roots recurse, how duplicate
    ids from multiple cache kinds are ranked, and whether normalized substring
    matching is sufficiently strict for Torch checkpoints.
    """

    domain_root: Path
    cache_root: Path
    local_path_for: Callable[[str], Path | None]
    cache_kinds: tuple[CacheKind, ...] = ()
    custom_id_for_torch_file: Callable[[Path], str] = field(default=lambda path: path.name)
    custom_path_roots: tuple[Path, ...] = ()
    custom_id_for_local_path: Callable[[Path], str] = field(default=lambda path: path.name)

    @property
    def hf_hub_cache(self) -> Path:
        return self.cache_root / "huggingface" / "hub"

    @property
    def modelscope_cache(self) -> Path:
        return self.cache_root / "modelscope"

    @property
    def torch_cache(self) -> Path:
        return self.cache_root / "torch"


@dataclass
class ModelScanResult:
    validated_paths: dict[str, Path]
    custom: dict[str, Path]
    custom_sources: dict[str, str] = field(default_factory=dict)


def path_ready(path: Path) -> bool:
    if path.is_file():
        return path.stat().st_size > 0
    if path.is_dir():
        return any(path.iterdir())
    return False


def scan_huggingface_cache(hub_dir: Path) -> dict[str, Path]:
    try:
        from huggingface_hub import scan_cache_dir  # type: ignore  # noqa: PLC0415
    except Exception:
        return _scan_huggingface_via_disk(hub_dir)
    try:
        info = scan_cache_dir(hub_dir)
    except Exception:
        return _scan_huggingface_via_disk(hub_dir)
    out: dict[str, Path] = {}
    for repo in info.repos:
        if getattr(repo, "repo_type", None) == "model":
            out[repo.repo_id] = Path(repo.repo_path)
    return out


def _scan_huggingface_via_disk(hub_dir: Path) -> dict[str, Path]:
    if not hub_dir.is_dir():
        return {}
    out: dict[str, Path] = {}
    for entry in hub_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith("models--"):
            continue
        parts = entry.name[len("models--"):].split("--")
        if len(parts) >= 2:
            out[f"{parts[0]}/{'--'.join(parts[1:])}"] = entry
    return out


def probe_modelscope_model(model_id: str, modelscope_cache: Path) -> Path | None:
    try:
        from modelscope.hub.snapshot_download import snapshot_download  # type: ignore  # noqa: PLC0415
    except Exception:
        return _probe_modelscope_via_disk(model_id, modelscope_cache)
    try:
        local_path = snapshot_download(
            model_id,
            cache_dir=str(modelscope_cache),
            local_files_only=True,
        )
    except Exception:
        return None
    path = Path(local_path)
    return path if path_ready(path) else None


def _probe_modelscope_via_disk(model_id: str, modelscope_cache: Path) -> Path | None:
    if "/" not in model_id:
        return None
    namespace, name = model_id.split("/", 1)
    legacy_path = modelscope_cache / "hub" / namespace / name
    if path_ready(legacy_path):
        return legacy_path
    return _modelscope_snapshot_path(
        modelscope_cache / "models" / f"{namespace}--{name}"
    )


def scan_modelscope_cache_custom(modelscope_cache: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    hub = modelscope_cache / "hub"
    if hub.is_dir():
        for namespace in hub.iterdir():
            if not namespace.is_dir():
                continue
            for model in namespace.iterdir():
                if path_ready(model):
                    out[f"{namespace.name}/{model.name}"] = model
    models = modelscope_cache / "models"
    if models.is_dir():
        for model_root in models.iterdir():
            namespace, separator, name = model_root.name.partition("--")
            if not separator or not namespace or not name:
                continue
            snapshot = _modelscope_snapshot_path(model_root)
            if snapshot is not None:
                out[f"{namespace}/{name}"] = snapshot
    return out


def _modelscope_snapshot_path(model_root: Path) -> Path | None:
    snapshots = model_root / "snapshots"
    if not snapshots.is_dir():
        return None
    for snapshot in sorted(snapshots.iterdir(), key=lambda path: path.name):
        if path_ready(snapshot):
            return snapshot
    return None


_TORCH_CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin")


def scan_torch_cache(torch_home: Path) -> dict[str, Path]:
    if not torch_home.is_dir():
        return {}
    out: dict[str, Path] = {}
    for path in torch_home.rglob("*"):
        if path.is_file() and path.suffix.lower() in _TORCH_CHECKPOINT_SUFFIXES and path_ready(path):
            out[path.name] = path
    return out


def scan_runtime_models(rule: ModelScanRule, validated_ids: tuple[str, ...]) -> ModelScanResult:
    """Discover validated and custom models without downloading new assets."""
    validated_set = set(validated_ids)
    validated_paths: dict[str, Path] = {}
    hf_cache = scan_huggingface_cache(rule.hf_hub_cache) if "huggingface" in rule.cache_kinds else {}
    torch_cache = scan_torch_cache(rule.torch_cache) if "torch" in rule.cache_kinds else {}
    for model_id in validated_ids:
        explicit = rule.local_path_for(model_id)
        if explicit is not None and path_ready(explicit):
            validated_paths[model_id] = explicit
            continue
        cached = hf_cache.get(model_id)
        if cached is not None and path_ready(cached):
            validated_paths[model_id] = cached
            continue
        if "modelscope" in rule.cache_kinds:
            ms_path = probe_modelscope_model(model_id, rule.modelscope_cache)
            if ms_path is not None:
                validated_paths[model_id] = ms_path
                continue
        torch_path = _match_torch_path(model_id, torch_cache)
        if torch_path is not None:
            validated_paths[model_id] = torch_path
    custom: dict[str, Path] = {}
    custom_sources: dict[str, str] = {}
    for repo_id, path in hf_cache.items():
        if repo_id not in validated_set:
            custom[repo_id] = path
            custom_sources[repo_id] = f"https://huggingface.co/{repo_id}"
    if "modelscope" in rule.cache_kinds:
        for ms_id, path in scan_modelscope_cache_custom(rule.modelscope_cache).items():
            if ms_id not in validated_set and ms_id not in custom:
                custom[ms_id] = path
                custom_sources[ms_id] = f"https://www.modelscope.cn/models/{ms_id}"
    for path in torch_cache.values():
        custom_id = rule.custom_id_for_torch_file(path)
        if custom_id not in validated_set and custom_id not in custom:
            custom[custom_id] = path
    for path in _scan_local_custom_paths(rule.custom_path_roots):
        custom_id = rule.custom_id_for_local_path(path)
        if custom_id not in validated_set and custom_id not in custom:
            custom[custom_id] = path
    return ModelScanResult(
        validated_paths=validated_paths,
        custom=custom,
        custom_sources=custom_sources,
    )


def _scan_local_custom_paths(roots: tuple[Path, ...]) -> list[Path]:
    paths: list[Path] = []
    for root in roots:
        if root.is_dir():
            paths.extend(child for child in root.iterdir() if path_ready(child))
    return paths


def _match_torch_path(model_id: str, torch_cache: Mapping[str, Path]) -> Path | None:
    normalized = _normalize_id(model_id)
    for label, path in torch_cache.items():
        if normalized in _normalize_id(label):
            return path
    return None


def _normalize_id(value: str) -> str:
    return "".join(ch.lower() for ch in value if ch.isalnum())


def render_validated_entry(
    spec: Mapping[str, Any],
    *,
    local_path: Path | None,
    models_root: Path | None,
) -> dict[str, Any]:
    entry = _mutable_json_value(spec)
    entry["status"] = "validated"
    entry["downloaded"] = local_path is not None
    if local_path is not None:
        entry["path"] = _format_path(local_path, models_root)
    return entry


def model_downloaded(spec: Mapping[str, Any], ready: Collection[str]) -> bool:
    """Whether ``ready`` components hold a model's fixed ones and one row of each of its slots."""
    return set(spec.get("components", ())) <= set(ready) and all(
        any(set(row[-1]) <= set(ready) for row in slot["choices"])
        for slot in spec.get("component_options", {}).values()
    )


def render_assembled_entry(spec: Mapping[str, Any], *, ready: Collection[str]) -> dict[str, Any]:
    """A model assembled from components: its files, and so its paths, are theirs."""
    entry = _mutable_json_value(spec)
    entry["status"] = "validated"
    entry["downloaded"] = model_downloaded(spec, ready)
    return entry


def _mutable_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _mutable_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mutable_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_mutable_json_value(item) for item in value]
    return value


def render_custom_entry(
    custom_id: str,
    path: Path,
    *,
    models_root: Path | None,
    source: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": custom_id,
        "downloaded": True,
        "path": _format_path(path, models_root),
    }
    if source is not None:
        entry["source"] = source
    return entry


def build_models_manifest(
    *,
    runtime_name: str,
    providers: Sequence[Mapping[str, Any]],
    rules: Mapping[tuple[str, str], ModelScanRule],
    kind: str,
    provider: str,
    include_validated: bool = True,
    include_custom: bool = True,
    models_root: Path | None = None,
) -> dict[str, Any]:
    """Render the ``models list`` payload for one provider."""
    identity = (kind, provider)
    matches = [
        metadata for metadata in providers
        if metadata.get("kind") == kind and metadata.get("provider") == provider
    ]
    if not matches:
        raise KeyError(f"unknown provider identity: {identity!r}")
    if len(matches) > 1:
        raise ValueError(f"duplicate provider identity: {identity!r}")
    meta = matches[0]
    supported = [
        dict(item) if isinstance(item, Mapping) else {"id": str(item)}
        for item in meta.get("supported_models", [])
    ]
    components = [dict(item) for item in meta.get("supported_components", [])]
    # A provider that declares components keeps its files per component and assembles its models from them.
    result = scan_runtime_models(rules[identity], tuple(str(item["id"]) for item in components or supported))
    models: list[dict[str, Any]] = []
    if include_validated:
        for item in supported:
            if components:
                models.append(render_assembled_entry(item, ready=result.validated_paths))
                continue
            models.append(
                render_validated_entry(
                    item,
                    local_path=result.validated_paths.get(str(item["id"])),
                    models_root=models_root,
                )
            )
    if include_custom:
        for custom_id in sorted(result.custom):
            models.append(
                render_custom_entry(
                    custom_id,
                    result.custom[custom_id],
                    models_root=models_root,
                    source=result.custom_sources.get(custom_id),
                )
            )
    payload = {
        "runtime": runtime_name,
        "kind": kind,
        "provider": provider,
        "models": models,
    }
    if components and include_validated:
        payload["components"] = [
            render_validated_entry(
                item, local_path=result.validated_paths.get(str(item["id"])), models_root=models_root,
            )
            for item in components
        ]
    return payload


def _format_path(path: Path, models_root: Path | None) -> str:
    if models_root is None:
        return str(path)
    try:
        return str(path.relative_to(models_root))
    except ValueError:
        return str(path)


__all__ = [
    "ModelScanRule",
    "ModelScanResult",
    "path_ready",
    "scan_huggingface_cache",
    "probe_modelscope_model",
    "scan_modelscope_cache_custom",
    "scan_torch_cache",
    "scan_runtime_models",
    "model_downloaded",
    "render_validated_entry",
    "render_assembled_entry",
    "render_custom_entry",
    "build_models_manifest",
]
