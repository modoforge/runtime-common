"""Contract tests for installer modules (extract_deps, base_guard, write_contract, local/image scripts)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import runpy
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

from _install_fixtures import (
    COMMON_ROOT,
    create_venv,
    install_offline_uv_build,
    write_demo_runtime_package,
)

EXTRACT_DEPS = COMMON_ROOT / "scripts/install/deps/extract_deps.py"
BASE_GUARD = COMMON_ROOT / "scripts/install/deps/base_guard.py"
WRITE_CONTRACT = COMMON_ROOT / "scripts/install/app/write_contract.py"
LOCAL_ENGINE = COMMON_ROOT / "scripts/install/local/engine.sh"
COMMON_SH = COMMON_ROOT / "scripts/install/deps/common.sh"

SAMPLE_PYPROJECT = """\
[project]
name = "modoforge-demo-runtime"
version = "0.2.0"
requires-python = ">=3.10,<3.13"
dependencies = [
    "modoforge-runtime-common==0.1.0",
    "pydantic>=2.8",
    "anyio>=4.4",
    "fish-speech @ git+https://github.com/fishaudio/fish-speech.git@deadbeef",
]

[project.optional-dependencies]
cu128 = ["onnxruntime-gpu @ https://example.org/ort.whl#sha256=abc ; sys_platform == 'linux'"]
extra_a = ["numpy>=2.0"]

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"

[tool.modoforge.runtime]
schema-version = 1
default-python = "3.12"
profiles = ["cpu", "cuda"]
constraints = ["tensorboard<2.21", "numpy>=2.0,<2.3"]

[tool.modoforge.runtime.apt]
runtime = ["libportaudio2", "libgomp1"]
build = ["build-essential", "portaudio19-dev"]

[tool.modoforge.runtime.cuda]
profiles = ["cuda"]
tags = ["cu128"]
default-tag = "cu128"

[tool.modoforge.runtime.extras]
cuda = ["extra_a"]
cu128 = ["cu128"]
"""


def test_extract_deps_filters_common_and_writes_deterministic_files(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(SAMPLE_PYPROJECT, encoding="utf-8")
    out = tmp_path / "deps-input"

    result = subprocess.run(
        [sys.executable, str(EXTRACT_DEPS), str(pyproject), "--profile", "cuda", "--cuda-tag", "cu128", "--output-dir", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    reqs = (out / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "modoforge-runtime-common==0.1.0" not in reqs
    assert reqs == sorted(reqs)
    assert "anyio>=4.4" in reqs
    assert "numpy>=2.0" in reqs
    assert any(item.startswith("onnxruntime-gpu @ https://example.org/ort.whl") for item in reqs)
    assert (out / "constraints.txt").read_text(encoding="utf-8").splitlines() == [
        "numpy>=2.0,<2.3",
        "tensorboard<2.21",
    ]
    assert (out / "apt-runtime.txt").read_text(encoding="utf-8").splitlines() == ["libgomp1", "libportaudio2"]
    assert (out / "apt-build.txt").read_text(encoding="utf-8").splitlines() == ["build-essential", "portaudio19-dev"]
    assert int((out / "requirements.txt").stat().st_mtime) == 0


def test_extract_deps_extras_override_empty(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(SAMPLE_PYPROJECT, encoding="utf-8")
    out = tmp_path / "deps-empty-extras"
    subprocess.run(
        [sys.executable, str(EXTRACT_DEPS), str(pyproject), "--profile", "cuda", "--cuda-tag", "cu128", "--extras", "", "--output-dir", str(out)],
        check=True,
    )
    reqs = (out / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "numpy>=2.0" not in reqs
    assert not any(item.startswith("onnxruntime-gpu") for item in reqs)
    assert "pydantic>=2.8" in reqs


def test_base_guard_check_python_and_report(tmp_path: Path) -> None:
    major, minor = sys.version_info[:2]
    ok = subprocess.run(
        [sys.executable, str(BASE_GUARD), "check-python", "--min", f"{major}.{minor}", "--max-exclusive", f"{major}.{minor + 1}"],
        check=False, capture_output=True, text=True,
    )
    assert ok.returncode == 0

    bad = subprocess.run(
        [sys.executable, str(BASE_GUARD), "check-python", "--min", f"{major}.{minor + 1}"],
        check=False, capture_output=True, text=True,
    )
    assert bad.returncode == 64

    report = tmp_path / "report.json"
    report.write_text(json.dumps({"install": [{"metadata": {"name": "pydantic"}}]}), encoding="utf-8")
    assert subprocess.run([sys.executable, str(BASE_GUARD), "check-report", str(report)], check=False).returncode == 0

    report.write_text(json.dumps({"install": [{"metadata": {"name": "nvidia_cublas_cu12"}}]}), encoding="utf-8")
    bad_rep = subprocess.run([sys.executable, str(BASE_GUARD), "check-report", str(report)], check=False, capture_output=True, text=True)
    assert bad_rep.returncode == 1
    assert "nvidia-cublas-cu12" in bad_rep.stderr

    report.write_text(json.dumps({"install": [{"metadata": {"name": "vllm"}}]}), encoding="utf-8")
    assert subprocess.run([sys.executable, str(BASE_GUARD), "check-report", str(report)], check=False).returncode == 0
    bad_vllm = subprocess.run(
        [sys.executable, str(BASE_GUARD), "check-report", str(report)],
        check=False,
        env={**os.environ, "MODOFORGE_BASE_VLLM_VERSION": "0.30.0"},
        capture_output=True,
        text=True,
    )
    assert bad_vllm.returncode == 1
    assert "vllm" in bad_vllm.stderr


def test_base_guard_require_base_prefix_environment_contract(tmp_path: Path) -> None:
    venv_dir = tmp_path / "base-venv"
    other_venv = tmp_path / "other-venv"
    venv_py_path, _ = create_venv(venv_dir)
    venv_py = str(venv_py_path)
    other_venv.mkdir()
    venv_link = tmp_path / "venv-link"
    venv_link.symlink_to(venv_dir)
    major, minor = sys.version_info[:2]

    def run_guard(python_exe: str, extra_env: dict[str, str], *, require_base: bool = True) -> subprocess.CompletedProcess[str]:
        cmd = [
            python_exe, "-E", str(BASE_GUARD), "check-python",
            "--min", f"{major}.{minor}", "--max-exclusive", f"{major}.{minor + 1}",
        ]
        if require_base:
            cmd.append("--require-base-prefix")
        return subprocess.run(cmd, check=False, env={"PATH": os.environ["PATH"], **extra_env}, capture_output=True, text=True)

    assert run_guard(venv_py, {"VIRTUAL_ENV": str(other_venv), "PYTHONPATH": "/tmp/extra"}, require_base=False).returncode == 0

    no_decl = run_guard(venv_py, {})
    assert no_decl.returncode == 64
    assert "base image Python environment" in no_decl.stderr

    assert run_guard(venv_py, {"MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir)}).returncode == 0
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX", "UV_PROJECT_ENVIRONMENT"):
        ok = run_guard(venv_py, {"MODOFORGE_BASE_PYTHON_PREFIX": f"{venv_link}/", var: str(venv_dir)})
        assert ok.returncode == 0, (var, ok.stderr)
        bad_mismatch = run_guard(venv_py, {"MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir), var: str(other_venv)})
        assert bad_mismatch.returncode == 64 and var in bad_mismatch.stderr
        bad_rel = run_guard(venv_py, {"MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir), var: "relative-venv"})
        assert bad_rel.returncode == 64 and var in bad_rel.stderr

    bad_decl = run_guard(venv_py, {"MODOFORGE_BASE_PYTHON_PREFIX": "relative/prefix"})
    assert bad_decl.returncode == 64 and "MODOFORGE_BASE_PYTHON_PREFIX" in bad_decl.stderr

    for var, bad_val in (("PYTHONPATH", "/tmp/poison"), ("PYTHONHOME", "/nonexistent/broken-pythonhome")):
        bad_override = run_guard(venv_py, {"MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir), var: bad_val})
        assert bad_override.returncode == 64 and var in bad_override.stderr

    base_py = Path(sys.base_prefix) / "bin" / f"python{major}.{minor}"
    if not base_py.is_file():
        base_py = Path(sys.base_prefix) / "bin" / "python3"
    assert base_py.is_file(), f"base Python binary not found under {sys.base_prefix}"
    assert run_guard(str(base_py), {}).returncode == 0
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX", "UV_PROJECT_ENVIRONMENT"):
        bad_sys = run_guard(str(base_py), {var: str(venv_dir)})
        assert bad_sys.returncode == 64 and var in bad_sys.stderr


@pytest.mark.parametrize("mode", ["image", "local"])
def test_write_contract_local_and_image_with_spaces_in_paths(tmp_path: Path, monkeypatch, mode: str) -> None:
    mod = runpy.run_path(str(WRITE_CONTRACT))

    class FakeEP:
        group = "console_scripts"
        name = "modoforge-demo-runtime"
        value = "modoforge_demo_runtime.cli:main"

    class FakeDist:
        version = "0.2.0"
        entry_points = [FakeEP()]
        metadata = {"Name": "modoforge-demo-runtime"}

    def fake_build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd")
        sub.add_parser("doctor")
        models = sub.add_parser("models")
        models_sub = models.add_subparsers(dest="models_cmd")
        models_sub.add_parser("list")
        models_sub.add_parser("pull")
        return parser

    pkg = types.ModuleType("modoforge_demo_runtime")
    cli_mod = types.ModuleType("modoforge_demo_runtime.cli")
    cli_mod.build_parser = fake_build_parser
    monkeypatch.setitem(sys.modules, "modoforge_demo_runtime", pkg)
    monkeypatch.setitem(sys.modules, "modoforge_demo_runtime.cli", cli_mod)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: FakeDist() if name == "modoforge-demo-runtime" else None)
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [FakeDist()])

    probe_py = tmp_path / "probe-python"
    probe_py.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "print(json.dumps({\n"
        "    'argv': sys.argv[1:],\n"
        "    'FIXED_VAR': os.environ.get('FIXED_VAR'),\n"
        "    'DEFAULT_VAR': os.environ.get('DEFAULT_VAR'),\n"
        "    'PYTHONPATH': os.environ.get('PYTHONPATH'),\n"
        "}))\n",
        encoding="utf-8",
    )
    probe_py.chmod(0o755)

    install_dir = tmp_path / "dir with spaces"
    ns = argparse.Namespace(
        mode=mode,
        runtime_name="demo",
        profile="cuda",
        cuda_tag="cu128",
        install_dir=install_dir,
        bin_dir=None,
        venv_dir=install_dir / ".venv" if mode == "local" else None,
        manifest=None,
        modoforge_home="/opt/modoforge home",
        models_dir="/models dir",
        python_executable=str(probe_py),
        extra_launcher=["alias-cmd=models list"],
        env=["FIXED_VAR=a b"],
        default_env=["DEFAULT_VAR=c d"],
        prepend_path=["PYTHONPATH=/opt/extra"],
        manifest_extra_json='{"upstream":"https://example.org/repo"}',
    )
    mod["write_contract"](ns)

    bin_dir = install_dir / "bin"
    assert (bin_dir / "doctor").is_file()
    assert (bin_dir / "models-list").is_file()
    assert (bin_dir / "alias-cmd").is_file()
    assert ((bin_dir / "runtime-entrypoint").is_file()) == (mode == "image")

    main_launcher = bin_dir / "modoforge-demo-runtime"
    assert subprocess.run(["bash", "-n", str(main_launcher)], check=False).returncode == 0
    executed = subprocess.run(
        [str(main_launcher), "doctor"],
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"], "PYTHONPATH": "/existing"},
    )
    payload = json.loads(executed.stdout)
    assert payload["argv"] == ["-m", "modoforge_demo_runtime", "doctor"]
    assert payload["FIXED_VAR"] == "a b"
    assert payload["DEFAULT_VAR"] == "c d"
    assert payload["PYTHONPATH"] == "/opt/extra:/existing"

    overridden = subprocess.run(
        [str(main_launcher), "doctor"],
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"], "DEFAULT_VAR": "caller-value"},
    )
    assert json.loads(overridden.stdout)["DEFAULT_VAR"] == "caller-value"

    manifest = json.loads((install_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == mode
    assert manifest["cudaTag"] == "cu128"
    assert manifest["upstream"] == "https://example.org/repo"
    if mode == "image":
        assert manifest["dependencies"] == ["modoforge-demo-runtime==0.2.0"]
        assert "venv" not in manifest
    else:
        assert manifest["venv"] == str(install_dir / ".venv")
        assert "dependencies" not in manifest


def test_image_two_stage_scripts_end_to_end_offline(tmp_path: Path) -> None:
    """Run image_deps.sh -> image_install_pkg.sh -> image_app.sh against an isolated venv."""
    venv_dir = tmp_path / "base-py"
    py, site_packages = create_venv(venv_dir)
    install_offline_uv_build(site_packages)

    rt_src = tmp_path / "rt-src"
    write_demo_runtime_package(rt_src, init_code="", finalize_marker=True)

    deps_input = tmp_path / "deps-input"
    (deps_input / "hooks").mkdir(parents=True)
    (deps_input / "requirements.txt").write_text("pip\n", encoding="utf-8")
    (deps_input / "constraints.txt").write_text("pip>=21\n", encoding="utf-8")
    for name in ("apt-runtime.txt", "apt-build.txt"):
        (deps_input / name).write_text("", encoding="utf-8")
    (deps_input / "hooks" / "deps.sh").write_text(
        'runtime_after_deps() { mkdir -p "${THIRD_PARTY_DIR}"; echo ok > "${THIRD_PARTY_DIR}/marker"; }\n',
        encoding="utf-8",
    )

    app_input = tmp_path / "app-input"
    (app_input / "hooks").mkdir(parents=True)
    (app_input / "hooks" / "app.sh").write_text(
        'RUNTIME_EXTRA_LAUNCHERS=(health doctor)\nruntime_manifest_extra_json() { printf \'{"custom":"yes"}\'; }\n',
        encoding="utf-8",
    )

    runtime_dir = tmp_path / "opt-runtime"
    runtime_dir.mkdir()
    venv_link = tmp_path / "base-py-link"
    venv_link.symlink_to(venv_dir)
    major, minor = sys.version_info[:2]
    env = {
        "PATH": os.environ["PATH"],
        "RUNTIME_DIR": str(runtime_dir),
        "MODOFORGE_BUILD_STATE_DIR": str(tmp_path / "build-state"),
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "MODOFORGE_RUNTIME_NAME": "demo",
        "MODOFORGE_RUNTIME_PROFILE": "cpu",
        "RUNTIME_CUDA_TAG": "cpu",
        "RUNTIME_PYTHON_MIN": f"{major}.{minor}",
        "RUNTIME_PYTHON_MAX_EXCLUSIVE": f"{major}.{minor + 1}",
        "RUNTIME_PYTORCH_PINS": "",
        "MODOFORGE_BASE_CUDA_TAG": "cpu",
        "MODOFORGE_IMAGE_PYTHON": str(py),
        "MODOFORGE_BASE_PYTHON_PREFIX": str(venv_link),
        "VIRTUAL_ENV": str(venv_dir),
    }

    bad_venv = subprocess.run(
        ["bash", str(COMMON_ROOT / "scripts/install/deps/image_deps.sh"), str(deps_input)],
        check=False, env={**env, "VIRTUAL_ENV": str(tmp_path / "wrong-venv")}, capture_output=True, text=True,
    )
    assert bad_venv.returncode == 64 and "VIRTUAL_ENV" in bad_venv.stderr

    bad_home = subprocess.run(
        ["bash", str(COMMON_ROOT / "scripts/install/deps/image_deps.sh"), str(deps_input)],
        check=False, env={**env, "PYTHONHOME": "/nonexistent/pythonhome"}, capture_output=True, text=True,
    )
    assert bad_home.returncode == 64 and "PYTHONHOME" in bad_home.stderr

    subprocess.run(["bash", str(COMMON_ROOT / "scripts/install/deps/image_deps.sh"), str(deps_input)], check=True, env=env)
    assert (runtime_dir / "third_party" / "marker").read_text(encoding="utf-8").strip() == "ok"

    subprocess.run(["bash", str(COMMON_ROOT / "scripts/install/app/image_install_pkg.sh"), str(COMMON_ROOT)], check=True, env=env)

    # Verify image_app.sh catches protected base distribution drift via base_guard.py.
    tampered_dist = site_packages / "torch-9.9.9.dist-info"
    tampered_dist.mkdir()
    (tampered_dist / "METADATA").write_text("Metadata-Version: 2.1\nName: torch\nVersion: 9.9.9\n", encoding="utf-8")
    tampered = subprocess.run(
        ["bash", str(COMMON_ROOT / "scripts/install/app/image_app.sh"), str(rt_src), str(app_input)],
        check=False, env=env, capture_output=True, text=True,
    )
    assert tampered.returncode != 0
    assert "protected base distributions changed" in tampered.stderr
    shutil.rmtree(tampered_dist)

    subprocess.run(["bash", str(COMMON_ROOT / "scripts/install/app/image_app.sh"), str(rt_src), str(app_input)], check=True, env=env)

    assert (runtime_dir / "bin" / "runtime-entrypoint").is_file()
    assert (runtime_dir / "bin" / "doctor").is_file()
    assert (runtime_dir / "bin" / "health").is_file()
    manifest = json.loads((runtime_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "image"
    assert manifest["custom"] == "yes"
    assert manifest["finalized"] is True


@pytest.mark.parametrize("custom_venv", ["", "other env"])
def test_local_paths_are_anchored_to_install_cwd(tmp_path: Path, custom_venv: str) -> None:
    result = subprocess.run(
        [
            "bash", "-euc",
            """
            source "$1"
            RUNTIME_NAME=demo
            PROFILE=cpu
            INSTALL_DIR="./relative runtime"
            MODOFORGE_HOME="relative home"
            MODOFORGE_MODELS_DIR="./my models"
            VENV_DIR="$2"
            installer_initialize_paths
            printf '%s\\n' "$INSTALL_DIR" "$VENV_PY" "$BIN_DIR" "$MANIFEST" "$MODOFORGE_HOME" \
              "$MODELS_ROOT" "$DOMAIN_MODELS_DIR" "$THIRD_PARTY_DIR"
            """,
            "test", str(LOCAL_ENGINE), custom_venv,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
    )
    install = tmp_path / "relative runtime"
    venv = tmp_path / custom_venv if custom_venv else install / ".venv"
    assert [Path(line) for line in result.stdout.splitlines()] == [
        install, venv / "bin/python", install / "bin", install / "manifest.json",
        tmp_path / "relative home", tmp_path / "my models",
        tmp_path / "my models/demo", install / "third_party",
    ]


@pytest.mark.parametrize("installer", ["pip", "uv"])
def test_local_app_phase_force_reinstalls_edited_source_without_touching_deps(tmp_path: Path, installer: str) -> None:
    uv_bin = shutil.which("uv")
    if installer == "uv" and not uv_bin:
        pytest.skip("uv is not installed")

    common_dir = tmp_path / "runtime-common"
    (common_dir / "src" / "modoforge_runtime_common").mkdir(parents=True)
    (common_dir / "scripts").symlink_to(COMMON_ROOT / "scripts")
    (common_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["uv_build>=0.10,<0.12"]\nbuild-backend = "uv_build"\n'
        '[project]\nname = "modoforge-runtime-common"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (common_dir / "src" / "modoforge_runtime_common" / "__init__.py").write_text("COMMON_VER = 1\n", encoding="utf-8")

    rt_dir = tmp_path / "runtimes" / "demo"
    pkg_dir = write_demo_runtime_package(rt_dir, init_code="APP_VER = 1\n", include_runtime_section=True)

    install_dir = tmp_path / "installed"
    venv_py, site_packages = create_venv(install_dir / ".venv")
    install_offline_uv_build(site_packages)

    dep_whl = tmp_path / "thirdparty-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(dep_whl, "w") as zf:
        zf.writestr("thirdparty/__init__.py", "MARKER = 42\n")
        zf.writestr("thirdparty-1.0.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: thirdparty\nVersion: 1.0.0\n")
        zf.writestr("thirdparty-1.0.0.dist-info/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        zf.writestr("thirdparty-1.0.0.dist-info/RECORD", "")
    subprocess.run([str(venv_py), "-m", "pip", "install", "--no-deps", str(dep_whl)], check=True, capture_output=True)

    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "PYTHON_BIN": sys.executable,
        "UV_BIN": uv_bin if installer == "uv" else "",
        "MODOFORGE_HOME": str(tmp_path / "mf-home"),
        "PIP_NO_INDEX": "1",
        "UV_OFFLINE": "1",
        "RUNTIME_DIR": str(rt_dir),
        "RUNTIME_COMMON_DIR": str(common_dir),
    }

    if installer == "pip":
        script = (
            'source "${RUNTIME_COMMON_DIR}/scripts/install/local/engine.sh"\n'
            'installer_find_uv() { UV_BIN=""; }\n'
            'installer_main cpu "$1" --phase app\n'
            '[[ -z "${UV_BIN}" ]] || { echo "expected pip fallback, got UV_BIN=${UV_BIN}" >&2; exit 1; }\n'
        )
    else:
        script = (
            'source "${RUNTIME_COMMON_DIR}/scripts/install/local/engine.sh"\n'
            'installer_main cpu "$1" --phase app\n'
            '[[ -n "${UV_BIN}" ]] || { echo "expected uv installer" >&2; exit 1; }\n'
        )

    def run_app_phase() -> None:
        subprocess.run(
            ["bash", "-euc", script, "test", str(install_dir)],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )

    run_app_phase()
    probe = "import modoforge_runtime_common as c, modoforge_demo_runtime as d, thirdparty as t; print(c.COMMON_VER, d.APP_VER, t.MARKER)"
    assert subprocess.check_output([str(venv_py), "-E", "-c", probe], text=True).strip() == "1 1 42"

    (common_dir / "src" / "modoforge_runtime_common" / "__init__.py").write_text("COMMON_VER = 2\n", encoding="utf-8")
    (pkg_dir / "__init__.py").write_text("APP_VER = 2\n", encoding="utf-8")
    run_app_phase()
    assert subprocess.check_output([str(venv_py), "-E", "-c", probe], text=True).strip() == "2 2 42"


def test_installer_ensure_build_backend_installs_only_when_missing(tmp_path: Path) -> None:
    venv_py, site_packages = create_venv(tmp_path / "venv")
    log_path = tmp_path / "pip.log"
    script = """
    source "$1"
    INSTALLER_PYTHON="$2"
    LOG_PATH="$3"
    installer_pip() { printf '%s\\n' "$*" >> "${LOG_PATH}"; }
    installer_ensure_build_backend
    """
    subprocess.run(["bash", "-euc", script, "test", str(COMMON_SH), str(venv_py), str(log_path)], check=True)
    assert log_path.read_text(encoding="utf-8").splitlines() == ["install uv_build>=0.10,<0.12"]

    (site_packages / "uv_build.py").write_text("", encoding="utf-8")
    subprocess.run(["bash", "-euc", script, "test", str(COMMON_SH), str(venv_py), str(log_path)], check=True)
    assert log_path.read_text(encoding="utf-8").splitlines() == ["install uv_build>=0.10,<0.12"]


def test_local_uv_pytorch_mirror_fallback_and_index_isolation(tmp_path: Path) -> None:
    mock_uv = tmp_path / "mock-uv"
    mock_uv.write_text(
        """\
#!/usr/bin/env bash
set -euo pipefail
printf 'PIPI=%s|DEF=%s|IDX=%s|EXTRA=%s|UVI=%s|PIPE=%s|ARGS=%s\\n' \\
  "${PIP_INDEX_URL-<unset>}" \\
  "${UV_DEFAULT_INDEX-<unset>}" \\
  "${UV_INDEX_URL-<unset>}" \\
  "${UV_EXTRA_INDEX_URL-<unset>}" \\
  "${UV_INDEX-<unset>}" \\
  "${PIP_EXTRA_INDEX_URL-<unset>}" \\
  "$*" >> "${MOCK_UV_LOG}"
case "${MOCK_FAIL_MODE:-none}" in
  aliyun_and_nju)
    if [[ "$*" == *"--no-index"* ]] || [[ "$*" == *"mirrors.nju.edu.cn"* ]]; then exit 1; fi
    ;;
  deps)
    if [[ "$*" != *"--no-index"* && "$*" != *"--index-url"* ]]; then exit 1; fi
    ;;
esac
exit 0
""",
        encoding="utf-8",
    )
    mock_uv.chmod(0o755)

    def run_case(name: str, body: str, *, fail_mode: str = "none", china: str = "1") -> list[str]:
        log_path = tmp_path / f"{name}.log"
        script = f'source "$1"\nUV_BIN="$2"\nVENV_PY="/fake/venv/bin/python"\ninstaller_apply_network_mirrors\n{body}'
        subprocess.run(
            ["bash", "-euc", script, "test", str(LOCAL_ENGINE), str(mock_uv)],
            check=True,
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(tmp_path),
                "MOCK_UV_LOG": str(log_path),
                "MOCK_FAIL_MODE": fail_mode,
                "MODOFORGE_USE_CHINA_MIRRORS": china,
                "UV_INDEX": "https://outer-extra.example/simple",
            },
            capture_output=True,
            text=True,
        )
        return log_path.read_text(encoding="utf-8").splitlines()

    isolated = "PIPI=<unset>|DEF=<unset>|IDX=<unset>|EXTRA=<unset>|UVI=<unset>|PIPE=<unset>|"

    lines_a = run_case("aliyun_ok", "installer_install_pytorch_from_repository cu124 torch==2.5.1")
    assert len(lines_a) == 2
    assert isolated in lines_a[0]
    assert "--no-index --no-deps --find-links https://mirrors.aliyun.com/pytorch-wheels/cu124/" in lines_a[0]
    assert "DEF=https://pypi.tuna.tsinghua.edu.cn/simple|" in lines_a[1]
    assert "EXTRA=https://mirrors.aliyun.com/pypi/simple https://mirrors.cloud.tencent.com/pypi/simple|" in lines_a[1]

    lines_b = run_case(
        "aliyun_and_nju_fail",
        'installer_install_pytorch_from_repository cu124 torch==2.5.1\n'
        'UV_DEFAULT_INDEX="https://outer.example/simple" installer_pip install --index-url "https://custom.example/simple" demo-pkg',
        fail_mode="aliyun_and_nju",
    )
    assert len(lines_b) == 4
    assert isolated in lines_b[0] and "--no-index" in lines_b[0]
    assert isolated in lines_b[1] and "--index-url https://mirrors.nju.edu.cn/pytorch/whl/cu124" in lines_b[1] and "--no-deps" not in lines_b[1]
    assert isolated in lines_b[2] and "--index-url https://download.pytorch.org/whl/cu124" in lines_b[2] and "--no-deps" not in lines_b[2]
    assert "--index-url https://custom.example/simple" in lines_b[3]
    assert "DEF=<unset>|IDX=<unset>|" in lines_b[3]
    assert "EXTRA=https://mirrors.aliyun.com/pypi/simple https://mirrors.cloud.tencent.com/pypi/simple|" in lines_b[3]

    lines_c = run_case("deps_fail", "installer_install_pytorch_from_repository cu124 torch==2.5.1", fail_mode="deps")
    assert len(lines_c) == 3
    assert isolated in lines_c[0] and "--no-index" in lines_c[0]
    assert "DEF=https://pypi.tuna.tsinghua.edu.cn/simple|" in lines_c[1]
    assert isolated in lines_c[2] and "--index-url https://mirrors.nju.edu.cn/pytorch/whl/cu124" in lines_c[2]

    lines_d = run_case("default_direct", "installer_install_pytorch_from_repository cu124 torch==2.5.1", china="0")
    assert len(lines_d) == 1
    assert isolated in lines_d[0]
    assert "--index-url https://download.pytorch.org/whl/cu124" in lines_d[0]
    assert "--no-deps" not in lines_d[0]


def test_installer_boolean_flag_and_prepare_sources_phase_validation() -> None:
    bad_flag = subprocess.run(
        ["bash", "-euc", 'source "$1"\ninstaller_apply_network_mirrors', "test", str(LOCAL_ENGINE)],
        check=False,
        env={"PATH": os.environ["PATH"], "MODOFORGE_USE_CHINA_MIRRORS": "maybe"},
        capture_output=True,
        text=True,
    )
    assert bad_flag.returncode == 64

    ok_phase = subprocess.run(
        [
            "bash", "-euc",
            'source "$1"\ninstaller_validate_prepare_sources_phase before-dependencies\ninstaller_validate_prepare_sources_phase after-dependencies',
            "test", str(COMMON_SH),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert ok_phase.returncode == 0

    bad_phase = subprocess.run(
        ["bash", "-euc", 'source "$1"\ninstaller_validate_prepare_sources_phase after-deps', "test", str(COMMON_SH)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_phase.returncode == 70
    assert "invalid RUNTIME_PREPARE_SOURCES_PHASE: after-deps" in bad_phase.stderr


def test_real_uv_offline_respects_explicit_index_url(tmp_path: Path) -> None:
    uv_bin = shutil.which("uv")
    if not uv_bin:
        pytest.skip("uv is not installed")

    venv_dir = tmp_path / "real-uv-venv"
    subprocess.run([uv_bin, "venv", str(venv_dir)], check=True, capture_output=True)
    res = subprocess.run(
        [
            "bash", "-euc",
            """
            source "$1"
            UV_BIN="$2"
            VENV_PY="$3"
            MODOFORGE_USE_CHINA_MIRRORS=1
            installer_apply_network_mirrors
            installer_run_venv_pip install 1 --dry-run --offline -v \
              --index-url "https://mirrors.nju.edu.cn/pytorch/whl/cu124" nonexistent-pkg-xyz
            """,
            "test", str(LOCAL_ENGINE), uv_bin, str(venv_dir / "bin" / "python"),
        ],
        check=False,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "UV_DEFAULT_INDEX": "https://outer.example/simple",
            "UV_INDEX": "https://outer-extra.example/simple",
        },
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "https://mirrors.nju.edu.cn/pytorch/whl/cu124/nonexistent-pkg-xyz/" in res.stderr
    assert "tsinghua.edu.cn" not in res.stderr
    assert "outer.example" not in res.stderr
    assert "outer-extra.example" not in res.stderr
