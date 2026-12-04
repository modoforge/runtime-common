"""The weight components a runtime's models are assembled from, as files under its models root.

A component declares its ``kind`` and the ``sources`` its files come from: the ``repo``,
``revision`` and ``subfolder`` of a Hugging Face repository and the ``files`` taken from it. A
source may pin files by ``sha256`` (file name to digest); a download that differs is refused. A
model names its components as ``modoforge_runtime_protocol.components`` describes.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from modoforge_runtime_protocol.components import ComponentSelectionError, resolve_components

from .errors import InvalidArgumentError, MissingDependencyError, ProviderExecutionError
from .lora import sha256_of
from .model_scan import ModelScanRule, model_downloaded

COMPONENTS_DIRNAME = "components"

Log = Callable[[str], None]


def _silent(_message: str) -> None:
    return None


def component_roles(components: Mapping[str, Mapping[str, Any]], component_ids: Iterable[str]) -> dict[str, str]:
    """Components by the role they play in a pipeline: their kind, and their task too when they declare one."""
    roles = {}
    for name in component_ids:
        spec = components[name]
        roles[f"{spec['kind']}_{spec['task']}" if "task" in spec else spec["kind"]] = name
    return roles


class ComponentCatalog:
    """A runtime's declared components and models, and the component files under one models root.

    ``linked_roots`` names, per component id, another runtime's models root that declares the same
    component under the same id and pins; a pull links the files it holds instead of downloading them.
    A component that declares ``gated`` downloads from a repository whose license must be accepted first.
    """

    def __init__(
        self,
        *,
        root: Path,
        components: Mapping[str, Mapping[str, Any]],
        models: Mapping[str, Mapping[str, Any]],
        linked_roots: Mapping[str, Path] | None = None,
    ) -> None:
        self.root = Path(root)
        self.components = components
        self.models = models
        self.linked_roots = dict(linked_roots or {})

    def directory(self, component_id: str) -> Path:
        if component_id not in self.components:
            raise ValueError(f"unknown component: {component_id!r}")
        return self.root / COMPONENTS_DIRNAME / component_id

    def files(self, component_id: str) -> tuple[str, ...]:
        """Declared files of a component across all its sources."""
        return tuple(name for item in self.components[component_id]["sources"] for name in item["files"])

    def weight_files(self, component_id: str) -> tuple[Path, ...]:
        """Safetensors files of a component in declared order: one single-file checkpoint or its shards."""
        directory = self.directory(component_id)
        return tuple(directory / name for name in self.files(component_id) if name.endswith(".safetensors"))

    def ready(self, component_id: str) -> bool:
        """A component is complete when every declared file is present and non-empty."""
        directory = self.directory(component_id)
        return all(_nonempty_file(directory / name) for name in self.files(component_id))

    def missing(self, component_ids: Iterable[str]) -> tuple[str, ...]:
        return tuple(name for name in component_ids if not self.ready(name))

    def model_ready(self, model_id: str) -> bool:
        """Whether the downloaded components assemble the model, with its default component options or others."""
        return model_downloaded(self.models[model_id], [name for name in self.components if self.ready(name)])

    def select(self, model_id: str, component_options: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """The completed component options of a model and the components they select, by role.

        A model or an option value the catalogue does not offer is an argument error.
        """
        if model_id not in self.models:
            raise InvalidArgumentError(f"unknown model {model_id!r}", reason="unsupported_model")
        try:
            values, component_ids = resolve_components(self.models[model_id], component_options)
        except ComponentSelectionError as exc:
            raise InvalidArgumentError(str(exc), reason="unsupported_component_option") from exc
        return values, component_roles(self.components, component_ids)

    def require(self, model_id: str, component_ids: Iterable[str]) -> None:
        """Refuse a model whose selected components are not all downloaded."""
        missing = self.missing(component_ids)
        if missing:
            raise MissingDependencyError(
                f"model {model_id!r} is missing components {list(missing)}; "
                f"run `models pull {' '.join(f'--component {name}' for name in missing)}`",
                reason="model_not_downloaded",
            )

    def pull(self, component_ids: Iterable[str], *, log: Log = _silent) -> tuple[str, ...]:
        """Complete every component that is not complete yet; returns the ids fetched.

        Files a linked root holds are linked, the rest is downloaded from the component's pinned sources.
        """
        fetched: list[str] = []
        for component_id in component_ids:
            if self.ready(component_id):
                continue
            self._link(component_id, log)
            if not self.ready(component_id):
                self._download(component_id, log)
            fetched.append(component_id)
        return tuple(fetched)

    def scan_rule(self) -> ModelScanRule:
        """How ``models list`` finds the components: a component has a path once it is complete."""
        return ModelScanRule(
            domain_root=self.root,
            cache_root=self.root / "_cache",
            local_path_for=lambda component_id: self.directory(component_id) if self.ready(component_id) else None,
        )

    def _link(self, component_id: str, log: Log) -> None:
        """Link the files a linked root holds: a hard link on one filesystem, a symbolic link otherwise."""
        linked_root = self.linked_roots.get(component_id)
        if linked_root is None:
            return
        held = linked_root / COMPONENTS_DIRNAME / component_id
        target = self.directory(component_id)
        target.mkdir(parents=True, exist_ok=True)
        for name in self.files(component_id):
            source, destination = held / name, target / name
            if _nonempty_file(destination) or not _nonempty_file(source):
                continue
            # A dangling link or an empty file left by an interrupted pull.
            if destination.is_symlink() or destination.exists():
                destination.unlink()
            resolved = source.resolve()
            try:
                os.link(resolved, destination)
            except OSError:
                os.symlink(resolved, destination)
            log(f"{component_id}: linked {name} from {linked_root.name}")

    def _download(self, component_id: str, log: Log) -> None:
        try:
            from huggingface_hub import hf_hub_download
        except (ImportError, OSError) as exc:
            raise MissingDependencyError(
                "huggingface-hub is required to download model components", reason="huggingface_hub_missing",
            ) from exc
        target = self.directory(component_id)
        target.mkdir(parents=True, exist_ok=True)
        staging = target.parent / f".{target.name}.download"
        staging.mkdir(parents=True, exist_ok=True)
        try:
            for item in self.components[component_id]["sources"]:
                subfolder = str(item["subfolder"])
                for name in item["files"]:
                    destination = target / name
                    if _nonempty_file(destination):
                        continue
                    remote = str(PurePosixPath(subfolder, name)) if subfolder else name
                    log(f"{component_id}: {item['repo']}/{remote}")
                    downloaded = Path(
                        hf_hub_download(
                            repo_id=str(item["repo"]), filename=remote, revision=str(item["revision"]),
                            local_dir=staging,
                        )
                    )
                    pinned = item.get("sha256", {}).get(name)
                    if pinned is not None and sha256_of(downloaded) != pinned:
                        raise ValueError(f"{remote} does not match its pinned sha256 {pinned}")
                    os.replace(downloaded, destination)
        except Exception as exc:
            gated = (
                "; its repository is gated: accept the license on huggingface.co with the account behind "
                "HF_TOKEN (hf auth login) and retry"
                if self.components[component_id].get("gated") else ""
            )
            raise ProviderExecutionError(
                f"failed to download {component_id}: {exc}{gated}", reason="model_download_failed",
            ) from exc
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def check_components(catalog: ComponentCatalog) -> int:
    """``doctor`` check: which models can be assembled and which components are downloaded."""
    for model_id in catalog.models:
        if catalog.model_ready(model_id):
            print(f"model {model_id}: READY")
        else:
            _options, components = catalog.select(model_id, {})
            print(f"model {model_id}: MISSING {', '.join(catalog.missing(components.values()))}")
    for component_id in catalog.components:
        print(f"component {component_id}: {'READY' if catalog.ready(component_id) else 'MISSING'}")
    return 0


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


__all__ = ["COMPONENTS_DIRNAME", "ComponentCatalog", "check_components", "component_roles"]
