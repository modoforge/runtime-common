#!/usr/bin/env python3
"""Extract normalized third-party dependencies, constraints, and apt metadata from pyproject.toml.

Compatible with Python 3.10+ without external third-party packages.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        from pip._vendor import tomli as tomllib


REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
EXCLUDED_PACKAGES = {"modoforge-runtime-common"}


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(requirement: str) -> str:
    match = REQ_NAME.match(requirement)
    if not match:
        raise ValueError(f"cannot parse package name from requirement: {requirement!r}")
    return normalize_name(match.group(1))


def extract_metadata(
    pyproject_path: Path,
    *,
    profile: str | None = None,
    cuda_tag: str = "",
    extras_override: list[str] | None = None,
) -> dict[str, list[str]]:
    with pyproject_path.open("rb") as stream:
        data = tomllib.load(stream)

    project = data["project"]
    runtime_cfg = data.get("tool", {}).get("modoforge", {}).get("runtime", {})
    optional_deps = project.get("optional-dependencies", {})

    if extras_override is not None:
        selected_extras = list(dict.fromkeys(extra for extra in extras_override if extra))
    else:
        extras_map = runtime_cfg.get("extras", {})
        selected_extras = list(
            dict.fromkeys(
                [
                    *(extras_map.get(profile, []) if profile else []),
                    *(extras_map.get(cuda_tag, []) if cuda_tag else []),
                ]
            )
        )

    raw_requirements: list[str] = list(project.get("dependencies", []))
    for extra in selected_extras:
        if extra not in optional_deps:
            raise ValueError(f"unknown optional-dependencies extra: {extra}")
        raw_requirements.extend(optional_deps[extra])

    requirements: list[str] = []
    seen: set[str] = set()
    for item in raw_requirements:
        cleaned = item.strip()
        if not cleaned:
            continue
        if requirement_name(cleaned) in EXCLUDED_PACKAGES:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            requirements.append(cleaned)

    constraints = sorted({item.strip() for item in runtime_cfg.get("constraints", []) if item.strip()})
    apt = runtime_cfg.get("apt", {})
    apt_runtime = sorted({item.strip() for item in apt.get("runtime", []) if item.strip()})
    apt_build = sorted({item.strip() for item in apt.get("build", []) if item.strip()})

    return {
        "requirements": sorted(requirements),
        "constraints": constraints,
        "apt_runtime": apt_runtime,
        "apt_build": apt_build,
    }


def write_deterministic(path: Path, lines: list[str]) -> None:
    content = ("\n".join(lines) + "\n") if lines else ""
    encoded = content.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != encoded:
        path.write_bytes(encoded)
    path.chmod(0o644)
    os.utime(path, (0, 0))


def write_deps_dir(output_dir: Path, metadata: dict[str, list[str]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.chmod(0o755)
    write_deterministic(output_dir / "requirements.txt", metadata["requirements"])
    write_deterministic(output_dir / "constraints.txt", metadata["constraints"])
    write_deterministic(output_dir / "apt-runtime.txt", metadata["apt_runtime"])
    write_deterministic(output_dir / "apt-build.txt", metadata["apt_build"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pyproject", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--cuda-tag", default="")
    parser.add_argument(
        "--extras",
        default=None,
        help="Comma-separated extras override (pass empty string to select no extras).",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--print",
        dest="print_kind",
        choices=("requirements", "constraints", "apt-runtime", "apt-build"),
    )
    args = parser.parse_args()

    extras_override = None
    if args.extras is not None:
        extras_override = [part.strip() for part in args.extras.split(",") if part.strip()]

    try:
        metadata = extract_metadata(
            args.pyproject,
            profile=args.profile,
            cuda_tag=args.cuda_tag,
            extras_override=extras_override,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        write_deps_dir(args.output_dir, metadata)
    if args.print_kind is not None:
        key = args.print_kind.replace("-", "_")
        for line in metadata[key]:
            print(line)
    elif args.output_dir is None:
        for line in metadata["requirements"]:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
