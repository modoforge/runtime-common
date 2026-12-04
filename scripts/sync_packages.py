#!/usr/bin/env python3
"""Sync the shared packages into the runtimes of a runtime repository.

A runtime vendors exactly the shared packages its ``pyproject.toml`` lists in
the wheel ``packages``, so its wheel always ships what its source tree holds.
"""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path

COMMON_ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = {
    "modoforge_runtime_protocol": (),
    "modoforge_runtime_common": ("modoforge_runtime_protocol",),
    "modoforge_runtime_server_common": ("modoforge_runtime_protocol", "modoforge_runtime_common"),
}
INSTALLER_SOURCE = COMMON_ROOT / "scripts" / "install.sh"
INSTALLER_TARGET = Path("scripts") / "install-common.sh"
IGNORED_NAMES = frozenset({"__pycache__", ".DS_Store"})
IGNORED_SUFFIXES = (".pyc",)


def _ignored(name: str) -> bool:
    return name in IGNORED_NAMES or name.endswith(IGNORED_SUFFIXES)


def declared_packages(runtime: Path) -> tuple[list[str], list[str]]:
    """Return the shared packages a runtime ships and what is wrong with that declaration."""
    project = tomllib.loads((runtime / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = project.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {}).get("wheel", {})
    listed = {Path(entry).name for entry in wheel.get("packages", ())}
    declared = [name for name in REQUIREMENTS if name in listed]
    problems = [
        f"pyproject.toml ships {name} without src/{required}"
        for name in declared
        for required in REQUIREMENTS[name]
        if required not in declared
    ]
    problems.extend(
        f"src/{name} is vendored but pyproject.toml does not ship it"
        for name in REQUIREMENTS
        if name not in declared and (runtime / "src" / name).exists()
    )
    return declared, problems


def _replace_tree(source: Path, target: Path) -> None:
    """Replace a vendored package without exposing a partially copied tree."""
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    staged, previous = staging / target.name, staging / "previous"
    try:
        shutil.copytree(source, staged, ignore=lambda _directory, names: {n for n in names if _ignored(n)})
        if target.exists():
            os.replace(target, previous)
        try:
            os.replace(staged, target)
        except Exception:
            if previous.exists() and not target.exists():
                os.replace(previous, target)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _tree_differences(source: Path, target: Path, relative: Path = Path()) -> list[str]:
    if not target.is_dir():
        return [f"missing: {relative or target.name}"]
    left = {child.name: child for child in source.iterdir() if not _ignored(child.name)}
    right = {child.name: child for child in target.iterdir() if not _ignored(child.name)}
    problems = [f"missing: {relative / name}" for name in sorted(left.keys() - right.keys())]
    problems.extend(f"extra: {relative / name}" for name in sorted(right.keys() - left.keys()))
    for name in sorted(left.keys() & right.keys()):
        if left[name].is_dir() != right[name].is_dir():
            problems.append(f"file type differs: {relative / name}")
        elif left[name].is_dir():
            problems.extend(_tree_differences(left[name], right[name], relative / name))
        elif not filecmp.cmp(left[name], right[name], shallow=False):
            problems.append(f"different: {relative / name}")
    return problems


def sync(runtime: Path) -> list[str]:
    declared, problems = declared_packages(runtime)
    if problems:
        return problems
    for name in declared:
        _replace_tree(COMMON_ROOT / "src" / name, runtime / "src" / name)
    if (runtime / INSTALLER_TARGET).is_file():
        shutil.copyfile(INSTALLER_SOURCE, runtime / INSTALLER_TARGET)
    return []


def check(runtime: Path) -> list[str]:
    declared, problems = declared_packages(runtime)
    for name in declared:
        differences = _tree_differences(COMMON_ROOT / "src" / name, runtime / "src" / name, Path(name))
        problems.extend(f"src/{difference}" for difference in differences)
    installer = runtime / INSTALLER_TARGET
    if installer.is_file() and not filecmp.cmp(INSTALLER_SOURCE, installer, shallow=False):
        problems.append(f"different: {INSTALLER_TARGET}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="runtime repository holding runtimes/<name>")
    parser.add_argument("--check", action="store_true", help="only verify the vendored copies")
    parser.add_argument("--runtime", action="append", help="limit to a runtime; may be repeated")
    args = parser.parse_args(argv)

    runtimes_root = args.repository.resolve() / "runtimes"
    runtimes = sorted(
        path for path in runtimes_root.glob("*")
        if (path / "pyproject.toml").is_file() and (not args.runtime or path.name in args.runtime)
    )
    missing = sorted(set(args.runtime or ()) - {path.name for path in runtimes})
    if not runtimes or missing:
        print(f"no runtime found under {runtimes_root}: {', '.join(missing) or '*'}", file=sys.stderr)
        return 2

    failed = False
    for runtime in runtimes:
        problems = check(runtime) if args.check else sync(runtime)
        if problems:
            failed = True
            print(f"{runtime.name}: {'out of sync' if args.check else 'not synced'}", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
        else:
            print(f"{runtime.name}: {'ok' if args.check else 'synced'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
