import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/runtime_config.py"
TAG = "torch2.8.0-py3.10-cu128"
CONFIG = """
[project]
name = "modoforge-demo-runtime"
requires-python = ">=3.10,<3.13"
dependencies = ["torch==2.8.0"]

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"

[project.optional-dependencies]
inference = ["vllm==0.30.0; sys_platform == 'linux'"]

[tool.modoforge.runtime]
schema-version = 1
default-python = "3.12"
profiles = ["cuda", "cpu"]

[tool.modoforge.runtime.cuda]
profiles = ["cuda"]
tags = ["cu124", "cu128"]
default-tag = "cu128"

[tool.modoforge.runtime.pytorch]
default = ["torch"]
cu128 = ["torch", "torchcodec==0.7.0"]

[tool.modoforge.runtime.extras]
cuda = ["inference"]

[[tool.modoforge.runtime.images]]
profile = "cuda"
platforms = ["linux/amd64", "linux/arm64"]
base = "ghcr.io/modoforge/runtime-base:torch2.8.0-py3.10-cu128-ffmpeg6.1.6"
extras = []
toolkit = { image = "ghcr.io/modoforge/cuda-toolkit:12.8.1-ubuntu22.04", source = "/usr/local/cuda-12.8" }
"""


@pytest.fixture
def matrices(tmp_path):
    row = dict(tag=TAG, python="3.10", torch="2.8.0", torchvision="0.23.0", torchaudio="2.8.0",
               torchcodec="0.7.0", triton="3.4.0", cuda_tag="cu128", cuda_version="12.8")
    data = {
        "pytorch": {"include": [row], "platforms": {
            "default": ["linux/amd64"], "base-overrides": {TAG: ["linux/amd64", "linux/arm64"]}}},
        "ffmpeg-pytorch": {"include": [{"tag": TAG + "-ffmpeg6.1.6", "base_tag": TAG}]},
        "vllm": {"include": [dict(row, tag="wrapped", vllm="0.30.0", python="3.12",
                                  upstream_image="example.org/vllm@sha256:" + "a" * 64)],
                 "platforms": {"default": ["linux/amd64"]}},
        "cuda-toolkit": {"include": [{"tag": "12.8.1-ubuntu22.04", "cuda_version": "12.8",
                                      "toolkit_source": "/usr/local/cuda-12.8"}]},
    }
    for family, matrix in data.items():
        (tmp_path / f"{family}-matrix.json").write_text(json.dumps(matrix))
    return tmp_path


def check(root, config=CONFIG, *, local=False):
    project = root / "runtimes/demo/pyproject.toml"
    project.parent.mkdir(parents=True, exist_ok=True)
    project.write_text(config)
    args = [] if local else ["--base-images-dir", str(root)]
    return subprocess.run([sys.executable, str(SCRIPT), "check", str(root), *args], capture_output=True, text=True)


def test_local_check_does_not_require_matrices(tmp_path):
    assert check(tmp_path, local=True).returncode == 0
    failed = check(tmp_path)
    assert failed.returncode == 1 and "pytorch-matrix.json" in failed.stderr
    assert "Traceback" not in failed.stderr


def test_ffmpeg_inherits_platforms_and_empty_extras_override(matrices):
    result = check(matrices)
    assert result.returncode == 0, result.stderr
    path = matrices / "pytorch-matrix.json"
    data = json.loads(path.read_text())
    data["platforms"]["base-overrides"].clear()
    path.write_text(json.dumps(data))
    failed = check(matrices)
    assert failed.returncode == 1 and "cu128 linux/arm64" in failed.stderr


@pytest.mark.parametrize(("old", "new", "error"), [
    ("ffmpeg6.1.6", "ffmpeg6.1.7", "unknown base image"),
    ("ghcr.io/modoforge/runtime-base", "ghcr.io/modoforge/runtime-baze", "unknown base image"),
    (">=3.10", ">=3.11", "base Python 3.10"),
    ('default-tag = "cu128"', 'default-tag = "cu124"', "expected cu124"),
    ("torchcodec==0.7.0", "torchcodec==0.7.1", "expected torchcodec==0.7.1"),
    ("torch==2.8.0", "torch==2.7.0", "expected torch==2.7.0"),
    ("12.8.1-ubuntu", "12.8.2-ubuntu", "unknown toolkit"),
    ("local/cuda-12.8", "local/cuda-12.4", "expects source /usr/local/cuda-12.8"),
    ("extras = []", "", "base does not provide vllm"),
])
def test_incompatible_declarations(matrices, old, new, error):
    result = check(matrices, CONFIG.replace(old, new))
    assert result.returncode == 1 and error in result.stderr
    assert "demo/pyproject.toml" in result.stderr


def test_vllm_uses_own_metadata_and_selected_extra(matrices):
    config = CONFIG.replace(TAG + "-ffmpeg6.1.6", "wrapped").replace(', "linux/arm64"', '').replace("extras = []", "")
    assert check(matrices, config).returncode == 0
    failed = check(matrices, config.replace("0.30.0", "0.29.0"))
    assert failed.returncode == 1 and "vllm==0.29.0" in failed.stderr
    failed = check(matrices, config.replace("3.13", "3.12").replace('default-python = "3.12"', 'default-python = "3.11"'))
    assert failed.returncode == 1 and "outside" in failed.stderr


@pytest.mark.parametrize(("content", "error"), [
    ("{", "ffmpeg-pytorch-matrix.json"),
    ('{"include":[]}', "nonempty"),
    ('{"include":[{"tag":"derived","base_tag":"absent"}]}', "unknown PyTorch base_tag"),
    ('{"include":[{"tag":"x"},{"tag":"x"}]}', "duplicate tag"),
])
def test_invalid_matrices(matrices, content, error):
    (matrices / "ffmpeg-pytorch-matrix.json").write_text(content)
    result = check(matrices)
    assert result.returncode == 1 and error in result.stderr
    assert "Traceback" not in result.stderr


def test_external_python_cpu_and_range(matrices):
    config = CONFIG.split("[tool.modoforge.runtime.pytorch]")[0] + """
[[tool.modoforge.runtime.images]]
profile = "cpu"
platforms = ["linux/amd64"]
base = "docker.io/library/python:3.12-slim-bookworm"
"""
    result = check(matrices, config)
    assert result.returncode == 0 and "outside matrix" in result.stderr
    failed = check(matrices, config.replace("3.13", "3.12").replace('default-python = "3.12"', 'default-python = "3.11"'))
    assert failed.returncode == 1 and "base Python 3.12" in failed.stderr


def test_toolkit_exists_but_wrong_cuda(matrices):
    path = matrices / "cuda-toolkit-matrix.json"
    path.write_text(path.read_text().replace("12.8", "12.4"))
    result = check(matrices, CONFIG.replace("12.8", "12.4"))
    assert result.returncode == 1 and "incompatible with cu128" in result.stderr


def test_cpu_base_with_no_cuda_and_no_codec(matrices):
    path = matrices / "pytorch-matrix.json"
    data = json.loads(path.read_text())
    tag = TAG.replace("cu128", "cpu")
    data["include"].append(dict(data["include"][0], tag=tag, cuda_tag="cpu", cuda_version="none", torchcodec="none"))
    path.write_text(json.dumps(data))
    config = CONFIG.split("[[tool.modoforge.runtime.images]]")[0] + f"""
[[tool.modoforge.runtime.images]]
profile = "cpu"
platforms = ["linux/amd64"]
base = "ghcr.io/modoforge/runtime-base:{tag}"
"""
    assert check(matrices, config).returncode == 0
    failed = check(matrices, config.replace('default = ["torch"]', 'default = ["torch", "torchcodec==0.7.0"]'))
    assert failed.returncode == 1 and "base provides none" in failed.stderr
