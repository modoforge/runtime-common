"""Check Dockerfile cache settings, APT cleanup restoration, and bytecode hygiene."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from _install_fixtures import COMMON_ROOT, write_base_image_matrices


@pytest.fixture(params=["runtime.dockerfile", "runtime-cuda-toolkit.dockerfile"])
def deps_stage(request) -> list[str]:
    path = COMMON_ROOT / "docker" / request.param
    lines = path.read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("FROM ") and line.endswith(" AS deps"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("FROM "))
    return lines[start:end]


@pytest.fixture
def deps_run(deps_stage: list[str]) -> str:
    return next(line for line in deps_stage if line.startswith("RUN ") and "image_deps.sh" in line)


def test_pip_cache_enabled_only_for_installer(deps_run: str) -> None:
    tokens = shlex.split(deps_run)
    command = tokens[tokens.index("env"):tokens.index("bash")]
    subprocess.run(
        [*command, "bash", "-ec", 'test -z "${PIP_NO_CACHE_DIR+x}" && test "$PIP_CACHE_DIR" = /root/.cache/pip'],
        env={**os.environ, "PIP_NO_CACHE_DIR": "1"},
        check=True,
    )


def test_deps_caches_locked_per_architecture(deps_stage: list[str], deps_run: str) -> None:
    run_index = deps_stage.index(deps_run)
    assert "ARG TARGETARCH" in deps_stage[:run_index]
    tokens = shlex.split(deps_run)
    assert "--mount=type=cache,id=apt-${TARGETARCH},target=/var/cache/apt,sharing=locked" in tokens
    assert "--mount=type=cache,id=pip-${TARGETARCH},target=/root/.cache/pip,sharing=locked" in tokens


@pytest.mark.parametrize("dockerfile", ["runtime.dockerfile", "runtime-cuda-toolkit.dockerfile"])
def test_runtime_stage_mounts_only_base_guard_from_deps(dockerfile: str) -> None:
    lines = (COMMON_ROOT / "docker" / dockerfile).read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
    app_run = next(line for line in lines if line.startswith("RUN ") and "image_app.sh" in line)
    tokens = shlex.split(app_run)
    assert "--mount=type=bind,from=runtime_common,source=scripts/install/app,target=/tmp/common/app,ro" in tokens
    assert "--mount=type=bind,from=runtime_common,source=scripts/install/deps/base_guard.py,target=/tmp/common/deps/base_guard.py,ro" in tokens
    assert not any("source=scripts/install/deps," in token for token in tokens)


@pytest.mark.parametrize(("mirrors", "fail_update"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("layout", ["legacy", "deb822", "both", "absent"])
def test_apt_cleanup_restores_original_files(tmp_path: Path, mirrors: bool, fail_update: bool, layout: str) -> None:
    apt_dir = tmp_path / "apt"
    lists_dir = tmp_path / "lists"
    lists_dir.mkdir(parents=True)
    (lists_dir / "stale-index").write_text("cached", encoding="utf-8")

    files: dict[str, str] = {}
    if layout in ("legacy", "both"):
        files["sources.list"] = "deb http://security.debian.org/debian-security stable main\n"
    if layout in ("deb822", "both"):
        files["sources.list.d/debian.sources"] = "URIs: http://deb.debian.org/debian\n"
        files["apt.conf.d/docker-clean"] = "original cleanup rule\n"
    for name, contents in files.items():
        path = apt_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")

    result = subprocess.run(
        [
            "bash", "-euc",
            """
            source "$1"
            INSTALL_MODE=image
            MODOFORGE_USE_CHINA_MIRRORS="$2"
            fail_update="$3"
            apt-get() {
                [[ ! -e "${INSTALLER_APT_ETC_DIR}/apt.conf.d/docker-clean" ]] || return 11
                for file in "${INSTALLER_APT_ETC_DIR}/sources.list" "${INSTALLER_APT_ETC_DIR}/sources.list.d/debian.sources"; do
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
            """,
            "test",
            str(COMMON_ROOT / "scripts/install/deps/common.sh"),
            str(int(mirrors)),
            str(int(fail_update)),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "TMPDIR": str(tmp_path),
            "INSTALLER_APT_ETC_DIR": str(apt_dir),
            "INSTALLER_APT_LISTS_DIR": str(lists_dir),
        },
    )
    assert result.returncode == (42 if fail_update else 0), result.stderr
    assert {str(p.relative_to(apt_dir)): p.read_text(encoding="utf-8") for p in apt_dir.rglob("*") if p.is_file()} == files
    assert not list(tmp_path.glob("tmp.*"))
    if not fail_update:
        assert list(lists_dir.iterdir()) == []


def test_runtime_common_dockerignore_excludes_bytecode_and_keeps_mounts() -> None:
    dockerignore = COMMON_ROOT / ".dockerignore"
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


def test_ci_actions_disable_bytecode_before_build() -> None:
    check_action = yaml.safe_load((COMMON_ROOT / ".github/actions/check-runtime-images/action.yml").read_text(encoding="utf-8"))
    build_action = yaml.safe_load((COMMON_ROOT / ".github/actions/build-runtime-image/action.yml").read_text(encoding="utf-8"))
    check_runs = "\n".join(step.get("run", "") for step in check_action["runs"]["steps"])
    build_runs = "\n".join(step.get("run", "") for step in build_action["runs"]["steps"])
    assert "python -B runtime-common/scripts/runtime_config.py" in check_runs
    assert "python -B runtime-common/scripts/build_runtime_image.py" in build_runs


def test_build_and_config_scripts_do_not_write_bytecode(tmp_path: Path) -> None:
    common = tmp_path / "runtime-common"
    shutil.copytree(
        COMMON_ROOT / "scripts",
        common / "scripts",
        ignore=shutil.ignore_patterns("__pycache__", "*.py[cod]"),
    )
    (common / "docker").mkdir()
    (common / "docker/runtime.dockerfile").write_text("# stub\n", encoding="utf-8")

    repo = tmp_path / "repo"
    rt = repo / "runtimes/demo"
    rt.mkdir(parents=True)
    (rt / "pyproject.toml").write_text(
        """\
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
    matrices = write_base_image_matrices(tmp_path / "matrices")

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
