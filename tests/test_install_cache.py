"""Check the Dockerfile settings applied to the dependency installer."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(params=["runtime.dockerfile", "runtime-cuda-toolkit.dockerfile"])
def deps_stage(request):
    path = Path(__file__).resolve().parents[1] / "docker" / request.param
    lines = path.read_text().replace("\\\n", " ").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("FROM ") and line.endswith(" AS deps"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("FROM "))
    return lines[start:end]


@pytest.fixture
def deps_run(deps_stage):
    return next(line for line in deps_stage if line.startswith("RUN ") and "image_deps.sh" in line)


def test_pip_cache_enabled_only_for_installer(deps_run):
    tokens = shlex.split(deps_run)
    assert "--mount=type=cache,id=pip-${TARGETARCH},target=/root/.cache/pip,sharing=locked" in tokens
    command = tokens[tokens.index("env"):tokens.index("bash")]
    subprocess.run(
        [*command, "bash", "-ec", 'test -z "${PIP_NO_CACHE_DIR+x}" && test "$PIP_CACHE_DIR" = /root/.cache/pip'],
        env={**os.environ, "PIP_NO_CACHE_DIR": "1"}, check=True,
    )


def test_deps_caches_locked_per_architecture(deps_stage, deps_run):
    run_index = deps_stage.index(deps_run)
    assert "ARG TARGETARCH" in deps_stage[:run_index]
    tokens = shlex.split(deps_run)
    assert "--mount=type=cache,id=apt-${TARGETARCH},target=/var/cache/apt,sharing=locked" in tokens
    assert "--mount=type=cache,id=pip-${TARGETARCH},target=/root/.cache/pip,sharing=locked" in tokens


@pytest.mark.parametrize("mirrors,fail_update", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("layout", ["legacy", "deb822", "both", "absent"])
def test_apt_cleanup_restores_original_files(tmp_path, mirrors, fail_update, layout):
    # Run the real shell helpers with all absolute APT paths redirected to a sandbox.
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts/install/deps/common.sh").read_text()
    sandbox = tmp_path / "common.sh"
    sandbox.write_text(script.replace("/etc/apt", "./apt").replace("/var/lib/apt", "./var"))
    files = {}
    if layout in ("legacy", "both"):
        files["sources.list"] = "deb http://security.debian.org/debian-security stable main\n"
    if layout in ("deb822", "both"):
        files["sources.list.d/debian.sources"] = "URIs: http://deb.debian.org/debian\n"
        files["apt.conf.d/docker-clean"] = "original cleanup rule\n"
    for name, contents in files.items():
        path = tmp_path / "apt" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    result = subprocess.run(
        ["bash", "-euc", """
        source ./common.sh
        INSTALL_MODE=image
        MODOFORGE_USE_CHINA_MIRRORS="$1"
        fail_update="$2"
        apt-get() {
            [[ ! -e apt/apt.conf.d/docker-clean ]] || return 11
            for file in apt/sources.list apt/sources.list.d/debian.sources; do
                [[ -e "$file" ]] || continue
                if [[ "$MODOFORGE_USE_CHINA_MIRRORS" == 1 ]]; then
                    grep -q mirrors.tuna.tsinghua.edu.cn "$file" || return 12
                else
                    grep -q debian.org "$file" || return 13
                fi
            done
            if [[ "$fail_update" == 1 ]]; then return 42; fi
        }
        trap installer_apt_cleanup EXIT
        installer_apt_runtime libgomp1
        installer_apt_runtime libgl1
        """, "test", str(int(mirrors)), str(int(fail_update))],
        cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "TMPDIR": str(tmp_path)},
    )
    assert result.returncode == (42 if fail_update else 0), result.stderr
    apt = tmp_path / "apt"
    assert {str(p.relative_to(apt)): p.read_text() for p in apt.rglob("*") if p.is_file()} == files
    assert not list(tmp_path.glob("tmp.*"))


def test_runtime_common_dockerignore_excludes_bytecode_and_keeps_mounts():
    root = Path(__file__).resolve().parents[1]
    dockerignore = root / ".dockerignore"
    assert dockerignore.is_file()
    rules = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in ("**/__pycache__/", "**/*.py[cod]", "**/.pytest_cache/", "**/.ruff_cache/", ".git/", "**/.DS_Store", "**/*.swp"):
        assert required in rules
    for kept in ("pyproject.toml", "src", "src/", "scripts", "scripts/", "scripts/install/deps/", "scripts/install/app/", "*"):
        assert kept not in rules


def test_ci_actions_disable_bytecode_before_build():
    root = Path(__file__).resolve().parents[1]
    check_action = (root / ".github/actions/check-runtime-images/action.yml").read_text(encoding="utf-8")
    build_action = (root / ".github/actions/build-runtime-image/action.yml").read_text(encoding="utf-8")
    assert "python -B runtime-common/scripts/runtime_config.py" in check_action
    assert "python -B runtime-common/scripts/build_runtime_image.py" in build_action
    assert '"containerd-snapshotter":true' in build_action
    assert "driver: docker" in build_action
    assert "/usr/share/dotnet" in build_action


def test_build_and_config_scripts_do_not_write_bytecode(tmp_path):
    import json
    import shutil
    import sys

    root = Path(__file__).resolve().parents[1]
    common = tmp_path / "runtime-common"
    shutil.copytree(
        root / "scripts",
        common / "scripts",
        ignore=shutil.ignore_patterns("__pycache__", "*.py[cod]"),
    )
    (common / "docker").mkdir()
    (common / "docker/runtime.dockerfile").write_text("# stub\n", encoding="utf-8")

    repo = tmp_path / "repo"
    rt = repo / "runtimes/demo"
    rt.mkdir(parents=True)
    (rt / "pyproject.toml").write_text(
        """
[project]
name = "modoforge-demo-runtime"
requires-python = ">=3.10,<3.14"

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"

[tool.modoforge.runtime]
schema-version = 1
default-python = "3.12"
profiles = ["cpu"]

[[tool.modoforge.runtime.images]]
profile = "cpu"
platforms = ["linux/amd64"]
base = "docker.io/library/python:3.12-slim-bookworm"
""",
        encoding="utf-8",
    )

    matrices = tmp_path / "matrices"
    matrices.mkdir()
    (matrices / "pytorch-matrix.json").write_text(
        json.dumps({
            "include": [{
                "tag": "torch2.8.0-py3.10-cpu", "python": "3.10", "numpy": "2.2.6",
                "torch": "2.8.0", "torchaudio": "2.8.0", "torchvision": "0.23.0",
                "torchcodec": "0.7.0", "triton": "none", "cuda_version": "none", "cuda_tag": "cpu",
            }],
            "platforms": {"default": ["linux/amd64"], "base-overrides": {}},
        }),
        encoding="utf-8",
    )
    (matrices / "ffmpeg-pytorch-matrix.json").write_text(
        json.dumps({"include": [{"tag": "torch2.8.0-py3.10-cpu-ffmpeg6.1.6", "base_tag": "torch2.8.0-py3.10-cpu"}]}),
        encoding="utf-8",
    )
    (matrices / "vllm-matrix.json").write_text(
        json.dumps({
            "include": [{
                "tag": "vllm-test", "upstream_image": "example.org/vllm:1@sha256:" + "0" * 64,
                "python": "3.12", "numpy": "2.2.6", "torch": "2.8.0", "torchaudio": "2.8.0",
                "torchvision": "0.23.0", "torchcodec": "none", "triton": "none",
                "cuda_version": "12.8", "cuda_tag": "cu128", "vllm": "0.1.0",
            }],
            "platforms": {"default": ["linux/amd64"], "base-overrides": {}},
        }),
        encoding="utf-8",
    )
    (matrices / "cuda-toolkit-matrix.json").write_text(
        json.dumps({"include": [{"tag": "12.4.1-ubuntu22.04", "cuda_version": "12.4", "toolkit_source": "/usr/local/cuda-12.4"}]}),
        encoding="utf-8",
    )

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    subprocess.run(
        [sys.executable, str(common / "scripts/runtime_config.py"), "check", str(repo), "--base-images-dir", str(matrices)],
        check=True,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [sys.executable, str(common / "scripts/build_runtime_image.py"), "--repo", str(repo), "--runtime", "demo", "--profile", "cpu", "--dry-run"],
        check=True,
        env=clean_env,
        capture_output=True,
        text=True,
    )

    assert list((common / "scripts").rglob("__pycache__")) == []
    assert list((common / "scripts").rglob("*.pyc")) == []


def test_sync_directory_deterministic_skips_junk_and_normalizes_dir_modes(tmp_path):
    import runpy
    import stat

    root = Path(__file__).resolve().parents[1]
    scripts_dir = str(root / "scripts")
    import sys
    sys.path.insert(0, scripts_dir)
    try:
        mod = runpy.run_path(str(root / "scripts/build_runtime_image.py"))
    finally:
        sys.path.remove(scripts_dir)

    src = tmp_path / "src"
    (src / "__pycache__").mkdir(parents=True)
    (src / "sub").mkdir()
    (src / "deps.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (src / "deps.sh").chmod(0o775)
    (src / "helper.py").write_text("x = 1\n", encoding="utf-8")
    (src / "helper.py").chmod(0o664)
    (src / "sub/nested.py").write_text("y = 2\n", encoding="utf-8")
    (src / "sub/nested.py").chmod(0o664)
    (src / "__pycache__/helper.cpython-312.pyc").write_bytes(b"pyc")
    (src / ".DS_Store").write_bytes(b"ds")
    (src / "deps.sh.swp").write_bytes(b"swp")
    (src / "deps.sh~").write_bytes(b"bak")

    dst = tmp_path / "dst"
    mod["sync_directory_deterministic"](src, dst)

    rel_paths = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*"))
    assert rel_paths == ["deps.sh", "helper.py", "sub", "sub/nested.py"]
    assert stat.S_IMODE(dst.stat().st_mode) == 0o755
    assert stat.S_IMODE((dst / "sub").stat().st_mode) == 0o755
    assert stat.S_IMODE((dst / "deps.sh").stat().st_mode) == 0o755
    assert stat.S_IMODE((dst / "helper.py").stat().st_mode) == 0o644
    assert stat.S_IMODE((dst / "sub/nested.py").stat().st_mode) == 0o644
