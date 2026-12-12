#!/usr/bin/env python3
"""Generate runtime launchers and manifest.json for both local and image installs.

Must be invoked using the target runtime's Python interpreter so distribution
metadata and CLI subparsers are introspected directly from the installed package.
"""

from __future__ import annotations

import argparse
import datetime
import difflib
import importlib
import importlib.metadata
import json
import os
import platform
import re
import shlex
import sys
from pathlib import Path


ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
LAUNCHER_NAME = re.compile(r"^[A-Za-z0-9_-]+$")
SUBCOMMAND = re.compile(r"^[A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+)*$")
BASE_PROTECTED = {"torch", "torchaudio", "torchcodec", "torchvision", "triton"}


def verify_protected_snapshot(before_path: Path) -> None:
    protect_vllm = bool(os.environ.get("MODOFORGE_BASE_VLLM_VERSION"))
    before = before_path.read_text(encoding="utf-8").splitlines()
    after_entries: list[str] = []
    for dist in importlib.metadata.distributions():
        raw_name = dist.metadata.get("Name", "")
        if not raw_name:
            continue
        name = re.sub(r"[-_.]+", "-", raw_name).lower()
        if (
            name in BASE_PROTECTED
            or name.startswith("nvidia-")
            or (protect_vllm and (name == "vllm" or name.startswith("flashinfer-")))
        ):
            after_entries.append(f"{name}=={dist.version}")
    after = sorted(set(after_entries))
    if before != after:
        diff = "\n".join(
            difflib.unified_diff(before, after, fromfile=str(before_path), tofile="current", lineterm="")
        )
        raise ValueError("protected base distributions changed during install:\n" + diff)


def validate_env_name(name: str) -> str:
    if not ENV_NAME.fullmatch(name):
        raise ValueError(f"invalid launcher environment variable name: {name!r}")
    return name


def parse_pair(raw: str, *, label: str) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"{label} must be NAME=VALUE, got {raw!r}")
    name, value = raw.split("=", 1)
    return name, value


def discover_cli_commands(module: str) -> dict[str, tuple[str, ...]]:
    cli_module = importlib.import_module(f"{module}.cli")
    if hasattr(cli_module, "build_cli"):
        parser = cli_module.build_cli().parser
    elif hasattr(cli_module, "build_parser"):
        parser = cli_module.build_parser()
    else:
        raise ValueError(f"runtime CLI has no parser factory: {module}.cli")

    commands: dict[str, tuple[str, ...]] = {}
    for action in parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        for command, command_parser in action.choices.items():
            commands[command] = (command,)
            for child_action in command_parser._actions:
                if not isinstance(child_action, argparse._SubParsersAction):
                    continue
                for child in child_action.choices:
                    commands[f"{command}-{child}"] = (command, child)
    return commands


def render_export(name: str, value: str) -> str:
    validate_env_name(name)
    return f"export {name}={shlex.quote(value)}\n"


def render_default_export(name: str, value: str) -> str:
    validate_env_name(name)
    return f'if [[ -z "${{{name}:-}}" ]]; then export {name}={shlex.quote(value)}; else export {name}; fi\n'


def render_prepend_path(name: str, value: str) -> str:
    validate_env_name(name)
    return f'export {name}={shlex.quote(value)}"${{{name}:+:${{{name}}}}}"\n'


def write_contract(args: argparse.Namespace) -> None:
    install_dir = args.install_dir
    bin_dir = args.bin_dir or (install_dir / "bin")
    bin_dir.mkdir(parents=True, exist_ok=True)

    runtime_name = args.runtime_name
    package = f"modoforge-{runtime_name}-runtime"
    distribution = importlib.metadata.distribution(package)
    entrypoint = next(
        (
            item
            for item in distribution.entry_points
            if item.group == "console_scripts" and item.name == package
        ),
        None,
    )
    if entrypoint is None:
        raise ValueError(f"runtime distribution must declare the {package!r} console script")
    module = entrypoint.value.split(":", 1)[0].rsplit(".", 1)[0]

    normalized_name = runtime_name.replace("-", "_")
    runtime_home_env = f"MODOFORGE_{normalized_name.upper()}_HOME"
    runtime_third_party_env = f"MODOFORGE_{normalized_name.upper()}_THIRD_PARTY"

    python_exe = args.python_executable or sys.executable
    is_image = args.mode == "image"

    lines = ["#!/usr/bin/env bash\n", "set -euo pipefail\n"]
    if is_image:
        lines.append(render_default_export("MODOFORGE_HOME", args.modoforge_home))
        lines.append(render_default_export("MODOFORGE_MODELS_DIR", args.models_dir))
        lines.append(render_default_export(runtime_home_env, str(install_dir)))
        lines.append(render_default_export(runtime_third_party_env, str(install_dir / "third_party")))
        lines.append(render_export("MODOFORGE_RUNTIME_PROFILE", args.profile))
    else:
        lines.append(render_export("MODOFORGE_HOME", args.modoforge_home))
        lines.append(render_export("MODOFORGE_MODELS_DIR", args.models_dir))
        lines.append(render_export(runtime_home_env, str(install_dir)))
        lines.append(render_default_export(runtime_third_party_env, str(install_dir / "third_party")))
        lines.append(render_export("MODOFORGE_RUNTIME_PROFILE", args.profile))

    for raw in args.env:
        name, value = parse_pair(raw, label="--env")
        lines.append(render_export(name, value))
    for raw in args.default_env:
        name, value = parse_pair(raw, label="--default-env")
        lines.append(render_default_export(name, value))
    for raw in args.prepend_path:
        name, value = parse_pair(raw, label="--prepend-path")
        lines.append(render_prepend_path(name, value))

    lines.append(f'exec {shlex.quote(python_exe)} -m {shlex.quote(module)} "$@"\n')
    main_launcher = bin_dir / package
    main_launcher.write_text("".join(lines), encoding="utf-8")
    main_launcher.chmod(0o755)

    if is_image:
        image_entrypoint = bin_dir / "runtime-entrypoint"
        image_entrypoint.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f'exec "$(dirname "$0")/{package}" "$@"\n',
            encoding="utf-8",
        )
        image_entrypoint.chmod(0o755)

    commands = discover_cli_commands(module)
    for raw in args.extra_launcher:
        name, subcommand = parse_pair(raw, label="--extra-launcher")
        if not LAUNCHER_NAME.fullmatch(name):
            raise ValueError(f"invalid launcher name: {name!r}")
        if not SUBCOMMAND.fullmatch(subcommand):
            raise ValueError(f"invalid launcher subcommand: {subcommand!r}")
        commands[name] = tuple(subcommand.split())

    for name, arguments in sorted(commands.items()):
        if not LAUNCHER_NAME.fullmatch(name):
            raise ValueError(f"invalid launcher name: {name!r}")
        rendered = " ".join(shlex.quote(arg) for arg in arguments)
        launcher = bin_dir / name
        launcher.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f'exec "$(dirname "$0")/{package}" {rendered} "$@"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o755)

    manifest: dict[str, object] = {
        "package": package,
        "profile": args.profile,
        "mode": args.mode,
        "bin": str(bin_dir),
        "modoforgeHome": args.modoforge_home,
        "installDir": str(install_dir),
        "python": {
            "executable": python_exe,
            "version": platform.python_version(),
        },
        "installed_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime": {
            "name": runtime_name,
            "package": package,
            "version": distribution.version,
        },
    }
    if not is_image and args.venv_dir:
        manifest["venv"] = str(args.venv_dir)
    if args.cuda_tag and args.cuda_tag != "cpu":
        manifest["cudaTag"] = args.cuda_tag
    if is_image:
        manifest["dependencies"] = sorted(
            f"{item.metadata['Name']}=={item.version}"
            for item in importlib.metadata.distributions()
            if item.metadata.get("Name")
        )

    if args.manifest_extra_json:
        extra = json.loads(args.manifest_extra_json)
        if not isinstance(extra, dict):
            raise ValueError("manifest extra JSON must be a JSON object")
        overlap = sorted(set(manifest) & set(extra))
        if overlap:
            raise ValueError("runtime manifest extras overwrite base keys: " + ", ".join(overlap))
        manifest.update(extra)

    manifest_path = args.manifest or (install_dir / "manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "image"), required=True)
    parser.add_argument("--runtime-name", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--cuda-tag", default="")
    parser.add_argument("--install-dir", type=Path, required=True)
    parser.add_argument("--bin-dir", type=Path)
    parser.add_argument("--venv-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--modoforge-home", required=True)
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--python-executable", default="")
    parser.add_argument("--extra-launcher", action="append", default=[])
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--default-env", action="append", default=[])
    parser.add_argument("--prepend-path", action="append", default=[])
    parser.add_argument("--manifest-extra-json", default="")
    parser.add_argument("--verify-protected", type=Path, default=None)
    args = parser.parse_args()
    try:
        if args.verify_protected is not None:
            verify_protected_snapshot(args.verify_protected)
        write_contract(args)
    except (OSError, ValueError, KeyError, importlib.metadata.PackageNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
