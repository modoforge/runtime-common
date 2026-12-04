"""Generic ``loras`` command group over a runtime's :class:`LoraCatalog`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from .errors import InvalidArgumentError
from .lora import LORA_ROLES, LoraCatalog, LoraRecord, LoraSource
from .manifest_command import emit_json
from .runtime import Runtime

AddArguments = Callable[[argparse.ArgumentParser], None]
RunCommand = Callable[[argparse.Namespace], int]
CatalogFactory = Callable[[], LoraCatalog]


def make_lora_commands(
    runtime: Runtime,
    catalog_factory: CatalogFactory,
) -> dict[str, tuple[str, AddArguments, RunCommand]]:
    """Return ``{name: (help, add_arguments, run)}`` for every ``loras`` subcommand."""

    def add_list(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--role", choices=LORA_ROLES, default=None)
        parser.add_argument("--category", default=None)
        parser.add_argument("--workflow", default=None)
        parser.add_argument("--downloaded", action="store_true", help="only downloaded entries")

    def run_list(args: argparse.Namespace) -> int:
        catalog = catalog_factory()
        rows = []
        for record, status in catalog.records():
            if args.role and record.role != args.role:
                continue
            if args.category and record.category != args.category:
                continue
            if args.workflow and args.workflow not in record.workflows:
                continue
            entry = catalog.entry(record, status)
            if args.downloaded and not entry["downloaded"]:
                continue
            rows.append(entry)
        return emit_json({
            "runtime": runtime.name,
            "categories": list(catalog.categories),
            "workflows": list(catalog.workflows),
            "loras": rows,
        })

    def add_pull(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--id", action="append", default=[], help="LoRA id (repeatable)")
        parser.add_argument("--all", action="store_true", help="pull every record with a source")
        parser.add_argument("--role", choices=LORA_ROLES, default=None, help="restrict --all")

    def run_pull(args: argparse.Namespace) -> int:
        catalog = catalog_factory()
        ids = list(args.id)
        if args.all:
            ids.extend(
                record.id for record, _status in catalog.records()
                if record.source is not None and (args.role is None or record.role == args.role)
                and record.id not in ids
            )
        if not ids:
            raise InvalidArgumentError("pass --id or --all", reason="lora_id_required")
        for lora_id in ids:
            path = catalog.pull(lora_id)
            sys.stdout.write(f"{lora_id}\t{path}\n")
        return 0

    def add_add(parser: argparse.ArgumentParser) -> None:
        _add_record_arguments(parser, catalog_factory)
        parser.add_argument("--repo", required=True, help="Hugging Face repository id")
        parser.add_argument("--revision", required=True, help="immutable repository revision")
        parser.add_argument("--filename", required=True, help="file path inside the repository")
        parser.add_argument("--sha256", default=None)
        parser.add_argument("--size", type=int, default=None)
        parser.add_argument("--pull", action="store_true", help="download after registering")

    def run_add(args: argparse.Namespace) -> int:
        catalog = catalog_factory()
        record = _record_from_args(
            args,
            source=LoraSource(
                repo=args.repo, revision=args.revision, filename=args.filename,
                sha256=args.sha256, size=args.size,
            ),
            filename=None,
        )
        catalog.register(record)
        if args.pull:
            catalog.pull(record.id)
        return emit_json(catalog.entry(*catalog.record(record.id)))

    def add_import(parser: argparse.ArgumentParser) -> None:
        _add_record_arguments(parser, catalog_factory)
        parser.add_argument("--file", required=True, help="local safetensors file to import")

    def run_import(args: argparse.Namespace) -> int:
        catalog = catalog_factory()
        source_path = Path(args.file).expanduser().resolve()
        record = _record_from_args(args, source=None, filename=source_path.name)
        catalog.import_file(record, source_path)
        return emit_json(catalog.entry(*catalog.record(record.id)))

    def add_id(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--id", required=True, help="LoRA id")

    def run_inspect(args: argparse.Namespace) -> int:
        return emit_json(catalog_factory().inspect(args.id))

    def add_verify(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--id", action="append", default=[], help="LoRA id (default: all downloaded)")

    def run_verify(args: argparse.Namespace) -> int:
        catalog = catalog_factory()
        ids = list(args.id) or [
            record.id for record, _status in catalog.records() if catalog.downloaded(record)
        ]
        failures = 0
        for lora_id in ids:
            ok, message = catalog.verify(lora_id)
            sys.stdout.write(f"{lora_id}\t{'OK' if ok else 'FAIL'}\t{message}\n")
            failures += 0 if ok else 1
        return 1 if failures else 0

    def add_remove(parser: argparse.ArgumentParser) -> None:
        add_id(parser)
        parser.add_argument("--keep-files", action="store_true", help="keep the files on disk")
        parser.add_argument("--unregister", action="store_true", help="also drop the registry entry")

    def run_remove(args: argparse.Namespace) -> int:
        catalog_factory().remove(
            args.id, keep_files=args.keep_files, unregister=args.unregister,
        )
        return 0

    return {
        "list": ("list known LoRA assets and local state", add_list, run_list),
        "pull": ("download LoRA files by id", add_pull, run_pull),
        "add": ("register a remote LoRA in the local registry", add_add, run_add),
        "import": ("import a local LoRA file under a new id", add_import, run_import),
        "inspect": ("read a downloaded LoRA's header and analysis", add_id, run_inspect),
        "verify": ("recompute checksums of downloaded LoRA files", add_verify, run_verify),
        "remove": ("delete LoRA files and optionally its registry entry", add_remove, run_remove),
    }


def _add_record_arguments(parser: argparse.ArgumentParser, catalog_factory: CatalogFactory) -> None:
    catalog = catalog_factory()
    parser.add_argument("--id", required=True, help="stable LoRA id")
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--role", choices=LORA_ROLES, default="composable")
    parser.add_argument("--category", required=True, choices=catalog.categories)
    parser.add_argument(
        "--workflow", action="append", default=[], choices=catalog.workflows,
        help="applicable workflow (repeatable)",
    )
    parser.add_argument("--trigger-word", action="append", default=[])
    parser.add_argument("--default-scale", type=float, default=1.0)
    parser.add_argument("--scale-min", type=float, default=None)
    parser.add_argument("--scale-max", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None, help="fixed sampling steps (sampler LoRAs)")
    parser.add_argument("--license", default=None)
    parser.add_argument("--tag", action="append", default=[])
    parser.add_argument("--notes", default="")


def _record_from_args(
    args: argparse.Namespace,
    *,
    source: LoraSource | None,
    filename: str | None,
) -> LoraRecord:
    if not args.workflow:
        raise InvalidArgumentError("pass at least one --workflow", reason="lora_workflow_required")
    if (args.scale_min is None) != (args.scale_max is None):
        raise InvalidArgumentError(
            "--scale-min and --scale-max must be passed together",
            reason="lora_scale_range_invalid",
        )
    try:
        return LoraRecord(
            id=args.id,
            display_name=args.display_name or args.id,
            role=args.role,
            category=args.category,
            workflows=tuple(args.workflow),
            source=source,
            filename=filename,
            trigger_words=tuple(args.trigger_word),
            default_scale=args.default_scale,
            scale_range=(
                (args.scale_min, args.scale_max) if args.scale_min is not None else None
            ),
            steps=args.steps,
            license=args.license,
            tags=tuple(args.tag),
            notes=args.notes,
        )
    except ValueError as exc:
        raise InvalidArgumentError(str(exc), reason="lora_record_invalid") from exc


__all__ = ["CatalogFactory", "make_lora_commands"]
