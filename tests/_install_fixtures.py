"""Shared offline scaffolding helpers for runtime-common installer and image tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

COMMON_ROOT = Path(__file__).resolve().parents[1]

_UV_BUILD_STUB = """\
import base64
import hashlib
import pathlib
import tomllib
import zipfile


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    data = tomllib.loads(pathlib.Path("pyproject.toml").read_text("utf-8"))
    name = data["project"]["name"]
    version = data["project"]["version"]
    dist = name.replace("-", "_")
    whl = pathlib.Path(wheel_directory) / f"{dist}-{version}-py3-none-any.whl"
    dist_info = f"{dist}-{version}.dist-info"
    records = []
    with zipfile.ZipFile(whl, "w") as zf:
        def add_bytes(arcname, content):
            zf.writestr(arcname, content)
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
            records.append(f"{arcname},sha256={digest},{len(content)}")

        src_root = pathlib.Path("src")
        for file in sorted(src_root.rglob("*.py")):
            add_bytes(file.relative_to(src_root).as_posix(), file.read_bytes())
        add_bytes(f"{dist_info}/METADATA", f"Metadata-Version: 2.1\\nName: {name}\\nVersion: {version}\\n".encode())
        add_bytes(
            f"{dist_info}/WHEEL",
            b"Wheel-Version: 1.0\\nGenerator: stub\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
        )
        scripts = data["project"].get("scripts", {})
        if scripts:
            ep = "[console_scripts]\\n" + "".join(f"{k} = {v}\\n" for k, v in scripts.items())
            add_bytes(f"{dist_info}/entry_points.txt", ep.encode())
        records.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", ("\\n".join(records) + "\\n").encode())
    return whl.name
"""


def create_venv(venv_dir: Path) -> tuple[Path, Path]:
    """Create a virtualenv and return ``(python_executable, purelib_path)``."""
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    py = venv_dir / "bin" / "python"
    site_packages = Path(
        subprocess.check_output(
            [str(py), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    return py, site_packages


def install_offline_uv_build(site_packages: Path) -> None:
    """Install a pure-stdlib PEP 517 ``uv_build`` backend for offline wheel builds."""
    (site_packages / "uv_build.py").write_text(_UV_BUILD_STUB, encoding="utf-8")


def write_demo_runtime_package(
    runtime_dir: Path,
    *,
    init_code: str = "APP_VER = 1\n",
    finalize_marker: bool = False,
    include_runtime_section: bool = False,
) -> Path:
    """Create a minimal ``modoforge-demo-runtime`` package tree and return its package dir."""
    pkg_dir = runtime_dir / "src" / "modoforge_demo_runtime"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    major, minor = sys.version_info[:2]
    requires = f">={major}.{minor},<{major}.{minor + 1}" if include_runtime_section else ">=3.10"
    runtime_section = (
        f'\n[tool.modoforge.runtime]\nschema-version = 1\ndefault-python = "{major}.{minor}"\nprofiles = ["cpu"]\n'
        if include_runtime_section
        else ""
    )
    (runtime_dir / "pyproject.toml").write_text(
        f"""\
[build-system]
requires = ["uv_build>=0.10,<0.12"]
build-backend = "uv_build"

[project]
name = "modoforge-demo-runtime"
version = "0.1.0"
requires-python = "{requires}"
dependencies = ["modoforge-runtime-common==0.1.0"]

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"
{runtime_section}""",
        encoding="utf-8",
    )
    (pkg_dir / "__init__.py").write_text(init_code, encoding="utf-8")
    (pkg_dir / "__main__.py").write_text(
        "from modoforge_demo_runtime.cli import main\nraise SystemExit(main())\n",
        encoding="utf-8",
    )
    finalize_line = '        data["finalized"] = True\n' if finalize_marker else ""
    (pkg_dir / "cli.py").write_text(
        f"""\
import argparse
import json
import pathlib


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("doctor")
    manifest = sub.add_parser("manifest")
    manifest_sub = manifest.add_subparsers(dest="mcmd")
    install = manifest_sub.add_parser("install")
    install.add_argument("--input", required=True)
    install.add_argument("--output", required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "manifest" and args.mcmd == "install":
        data = json.loads(pathlib.Path(args.input).read_text("utf-8"))
{finalize_line}        pathlib.Path(args.output).write_text(json.dumps(data, indent=2) + "\\n", encoding="utf-8")
    return 0
""",
        encoding="utf-8",
    )
    return pkg_dir


def write_base_image_matrices(
    directory: Path,
    *,
    tag: str = "torch2.8.0-py3.10-cu128",
) -> Path:
    """Write the four runtime-base-images matrix JSON files into ``directory``."""
    cuda_tag = "cu128"
    cuda_version = "12.8"
    toolkit_tag = "12.8.1-ubuntu22.04"
    toolkit_source = "/usr/local/cuda-12.8"
    directory.mkdir(parents=True, exist_ok=True)
    row = {
        "tag": tag,
        "python": "3.10",
        "numpy": "2.2.6",
        "torch": "2.8.0",
        "torchvision": "0.23.0",
        "torchaudio": "2.8.0",
        "torchcodec": "0.7.0",
        "triton": "3.4.0",
        "cuda_tag": cuda_tag,
        "cuda_version": cuda_version,
    }
    data = {
        "pytorch": {
            "include": [row],
            "platforms": {
                "default": ["linux/amd64"],
                "base-overrides": {tag: ["linux/amd64", "linux/arm64"]},
            },
        },
        "ffmpeg-pytorch": {
            "include": [{"tag": f"{tag}-ffmpeg6.1.6", "base_tag": tag}],
        },
        "vllm": {
            "include": [{
                **row,
                "tag": "wrapped",
                "vllm": "0.30.0",
                "python": "3.12",
                "upstream_image": "example.org/vllm@sha256:" + "a" * 64,
            }],
            "platforms": {"default": ["linux/amd64"]},
        },
        "cuda-toolkit": {
            "include": [{
                "tag": toolkit_tag,
                "cuda_version": cuda_version,
                "toolkit_source": toolkit_source,
            }],
        },
    }
    for family, matrix in data.items():
        (directory / f"{family}-matrix.json").write_text(json.dumps(matrix), encoding="utf-8")
    return directory
