"""Contract tests for runtime-base-images matrix cross-validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from _install_fixtures import COMMON_ROOT, write_base_image_matrices

SCRIPT = COMMON_ROOT / "scripts/runtime_config.py"
TAG = "torch2.8.0-py3.10-cu128"


def _render_config(
    *,
    requires_python: str = ">=3.10,<3.13",
    torch_dep: str = "torch==2.8.0",
    vllm_dep: str = "vllm==0.30.0; sys_platform == 'linux'",
    default_python: str = "3.12",
    default_cuda_tag: str = "cu128",
    pytorch_section: str | None = None,
    images_section: str | None = None,
) -> str:
    if pytorch_section is None:
        pytorch_section = (
            "[tool.modoforge.runtime.pytorch]\n"
            'default = ["torch"]\n'
            'cu128 = ["torch", "torchcodec==0.7.0"]\n'
        )
    if images_section is None:
        images_section = (
            "[[tool.modoforge.runtime.images]]\n"
            'profile = "cuda"\n'
            'platforms = ["linux/amd64", "linux/arm64"]\n'
            f'base = "ghcr.io/modoforge/runtime-base:{TAG}-ffmpeg6.1.6"\n'
            "extras = []\n"
            'toolkit = { image = "ghcr.io/modoforge/cuda-toolkit:12.8.1-ubuntu22.04", source = "/usr/local/cuda-12.8" }\n'
        )
    return f"""\
[project]
name = "modoforge-demo-runtime"
requires-python = "{requires_python}"
dependencies = ["{torch_dep}"]

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"

[project.optional-dependencies]
inference = ["{vllm_dep}"]

[tool.modoforge.runtime]
schema-version = 1
default-python = "{default_python}"
profiles = ["cuda", "cpu"]

[tool.modoforge.runtime.cuda]
profiles = ["cuda"]
tags = ["cu124", "cu128"]
default-tag = "{default_cuda_tag}"

{pytorch_section}
[tool.modoforge.runtime.extras]
cuda = ["inference"]

{images_section}"""


@pytest.fixture
def matrices(tmp_path: Path) -> Path:
    return write_base_image_matrices(tmp_path, tag=TAG)


def check(root: Path, config: str | None = None, *, local: bool = False) -> subprocess.CompletedProcess[str]:
    project = root / "runtimes/demo/pyproject.toml"
    project.parent.mkdir(parents=True, exist_ok=True)
    project.write_text(_render_config() if config is None else config, encoding="utf-8")
    args = [] if local else ["--base-images-dir", str(root)]
    return subprocess.run([sys.executable, str(SCRIPT), "check", str(root), *args], capture_output=True, text=True)


def test_local_check_does_not_require_matrices(tmp_path: Path) -> None:
    assert check(tmp_path, local=True).returncode == 0
    failed = check(tmp_path)
    assert failed.returncode == 1
    assert "pytorch-matrix.json" in failed.stderr
    assert "Traceback" not in failed.stderr


def test_ffmpeg_inherits_platforms_and_empty_extras_override(matrices: Path) -> None:
    result = check(matrices)
    assert result.returncode == 0, result.stderr
    path = matrices / "pytorch-matrix.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["platforms"]["base-overrides"].clear()
    path.write_text(json.dumps(data), encoding="utf-8")
    failed = check(matrices)
    assert failed.returncode == 1
    assert "cu128 linux/arm64" in failed.stderr


@pytest.mark.parametrize(("overrides", "error"), [
    (
        {"images_section": f'[[tool.modoforge.runtime.images]]\nprofile = "cuda"\nplatforms = ["linux/amd64"]\nbase = "ghcr.io/modoforge/runtime-base:{TAG}-ffmpeg6.1.7"\nextras = []\n'},
        "unknown base image",
    ),
    (
        {"images_section": f'[[tool.modoforge.runtime.images]]\nprofile = "cuda"\nplatforms = ["linux/amd64"]\nbase = "ghcr.io/modoforge/runtime-baze:{TAG}-ffmpeg6.1.6"\nextras = []\n'},
        "unknown base image",
    ),
    ({"requires_python": ">=3.11,<3.13"}, "base Python 3.10"),
    ({"default_cuda_tag": "cu124"}, "expected cu124"),
    (
        {"pytorch_section": '[tool.modoforge.runtime.pytorch]\ndefault = ["torch"]\ncu128 = ["torch", "torchcodec==0.7.1"]\n'},
        "expected torchcodec==0.7.1",
    ),
    ({"torch_dep": "torch==2.7.0"}, "expected torch==2.7.0"),
    (
        {
            "images_section": (
                "[[tool.modoforge.runtime.images]]\n"
                'profile = "cuda"\nplatforms = ["linux/amd64"]\n'
                f'base = "ghcr.io/modoforge/runtime-base:{TAG}-ffmpeg6.1.6"\nextras = []\n'
                'toolkit = { image = "ghcr.io/modoforge/cuda-toolkit:12.8.2-ubuntu22.04", source = "/usr/local/cuda-12.8" }\n'
            )
        },
        "unknown toolkit",
    ),
    (
        {
            "images_section": (
                "[[tool.modoforge.runtime.images]]\n"
                'profile = "cuda"\nplatforms = ["linux/amd64"]\n'
                f'base = "ghcr.io/modoforge/runtime-base:{TAG}-ffmpeg6.1.6"\nextras = []\n'
                'toolkit = { image = "ghcr.io/modoforge/cuda-toolkit:12.8.1-ubuntu22.04", source = "/usr/local/cuda-12.4" }\n'
            )
        },
        "expects source /usr/local/cuda-12.8",
    ),
    (
        {
            "images_section": (
                "[[tool.modoforge.runtime.images]]\n"
                'profile = "cuda"\nplatforms = ["linux/amd64"]\n'
                f'base = "ghcr.io/modoforge/runtime-base:{TAG}-ffmpeg6.1.6"\n'
            )
        },
        "base does not provide vllm",
    ),
])
def test_incompatible_declarations(matrices: Path, overrides: dict[str, str], error: str) -> None:
    result = check(matrices, _render_config(**overrides))
    assert result.returncode == 1
    assert error in result.stderr
    assert "demo/pyproject.toml" in result.stderr


def test_vllm_uses_own_metadata_and_selected_extra(matrices: Path) -> None:
    vllm_image = (
        "[[tool.modoforge.runtime.images]]\n"
        'profile = "cuda"\n'
        'platforms = ["linux/amd64"]\n'
        'base = "ghcr.io/modoforge/runtime-base:wrapped"\n'
        'toolkit = { image = "ghcr.io/modoforge/cuda-toolkit:12.8.1-ubuntu22.04", source = "/usr/local/cuda-12.8" }\n'
    )
    assert check(matrices, _render_config(images_section=vllm_image)).returncode == 0
    failed = check(matrices, _render_config(images_section=vllm_image, vllm_dep="vllm==0.29.0; sys_platform == 'linux'"))
    assert failed.returncode == 1
    assert "vllm==0.29.0" in failed.stderr
    failed = check(matrices, _render_config(images_section=vllm_image, requires_python=">=3.10,<3.12", default_python="3.11"))
    assert failed.returncode == 1
    assert "base Python 3.12" in failed.stderr


@pytest.mark.parametrize(("content", "error"), [
    ("{", "ffmpeg-pytorch-matrix.json"),
    ('{"include":[]}', "nonempty"),
    ('{"include":[{"tag":"derived","base_tag":"absent"}]}', "unknown PyTorch base_tag"),
    ('{"include":[{"tag":"x"},{"tag":"x"}]}', "duplicate tag"),
])
def test_invalid_matrices(matrices: Path, content: str, error: str) -> None:
    (matrices / "ffmpeg-pytorch-matrix.json").write_text(content, encoding="utf-8")
    result = check(matrices)
    assert result.returncode == 1
    assert error in result.stderr
    assert "Traceback" not in result.stderr


def test_external_python_cpu_and_range(matrices: Path) -> None:
    external_image = (
        "[[tool.modoforge.runtime.images]]\n"
        'profile = "cpu"\n'
        'platforms = ["linux/amd64"]\n'
        'base = "docker.io/library/python:3.12-slim-bookworm"\n'
    )
    result = check(matrices, _render_config(pytorch_section="", images_section=external_image))
    assert result.returncode == 0
    assert "outside matrix" in result.stderr
    failed = check(
        matrices,
        _render_config(pytorch_section="", images_section=external_image, requires_python=">=3.10,<3.12", default_python="3.11"),
    )
    assert failed.returncode == 1
    assert "base Python 3.12" in failed.stderr


def test_toolkit_exists_but_wrong_cuda(matrices: Path) -> None:
    (matrices / "cuda-toolkit-matrix.json").write_text(
        json.dumps({"include": [{"tag": "12.4.1-ubuntu22.04", "cuda_version": "12.4", "toolkit_source": "/usr/local/cuda-12.4"}]}),
        encoding="utf-8",
    )
    wrong_toolkit_image = (
        "[[tool.modoforge.runtime.images]]\n"
        'profile = "cuda"\n'
        'platforms = ["linux/amd64", "linux/arm64"]\n'
        f'base = "ghcr.io/modoforge/runtime-base:{TAG}-ffmpeg6.1.6"\n'
        "extras = []\n"
        'toolkit = { image = "ghcr.io/modoforge/cuda-toolkit:12.4.1-ubuntu22.04", source = "/usr/local/cuda-12.4" }\n'
    )
    result = check(matrices, _render_config(images_section=wrong_toolkit_image))
    assert result.returncode == 1
    assert "incompatible with cu128" in result.stderr


def test_cpu_base_with_no_cuda_and_no_codec(matrices: Path) -> None:
    path = matrices / "pytorch-matrix.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    cpu_tag = TAG.replace("cu128", "cpu")
    data["include"].append({**data["include"][0], "tag": cpu_tag, "cuda_tag": "cpu", "cuda_version": "none", "torchcodec": "none"})
    path.write_text(json.dumps(data), encoding="utf-8")
    cpu_image = (
        "[[tool.modoforge.runtime.images]]\n"
        'profile = "cpu"\n'
        'platforms = ["linux/amd64"]\n'
        f'base = "ghcr.io/modoforge/runtime-base:{cpu_tag}"\n'
    )
    assert check(matrices, _render_config(images_section=cpu_image)).returncode == 0
    failed = check(
        matrices,
        _render_config(
            images_section=cpu_image,
            pytorch_section='[tool.modoforge.runtime.pytorch]\ndefault = ["torch", "torchcodec==0.7.0"]\ncu128 = ["torch", "torchcodec==0.7.0"]\n',
        ),
    )
    assert failed.returncode == 1
    assert "base provides none" in failed.stderr
