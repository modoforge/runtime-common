"""Check the Dockerfile settings applied to the dependency installer."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(params=["runtime.dockerfile", "runtime-cuda-toolkit.dockerfile"])
def deps_run(request):
    path = Path(__file__).resolve().parents[1] / "docker" / request.param
    text = path.read_text().replace("\\\n", " ")
    return next(line for line in text.splitlines() if line.startswith("RUN ") and "image_deps.sh" in line)


def test_pip_cache_enabled_only_for_installer(deps_run):
    tokens = shlex.split(deps_run)
    assert "--mount=type=cache,target=/root/.cache/pip" in tokens
    command = tokens[tokens.index("env"):tokens.index("bash")]
    subprocess.run(
        [*command, "bash", "-ec", 'test -z "${PIP_NO_CACHE_DIR+x}" && test "$PIP_CACHE_DIR" = /root/.cache/pip'],
        env={**os.environ, "PIP_NO_CACHE_DIR": "1"}, check=True,
    )


def test_apt_cache_locked_per_architecture(deps_run):
    assert "--mount=type=cache,id=apt-${TARGETARCH},target=/var/cache/apt,sharing=locked" in deps_run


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
