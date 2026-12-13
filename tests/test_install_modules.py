import argparse
import importlib.metadata
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


COMMON_ROOT = Path(__file__).resolve().parents[1]
EXTRACT_DEPS = COMMON_ROOT / "scripts/install/deps/extract_deps.py"
BASE_GUARD = COMMON_ROOT / "scripts/install/deps/base_guard.py"
WRITE_CONTRACT = COMMON_ROOT / "scripts/install/app/write_contract.py"


SAMPLE_PYPROJECT = """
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


def test_extract_deps_filters_common_and_writes_deterministic_files(tmp_path):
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
    assert (out / "apt-runtime.txt").read_text(encoding="utf-8").splitlines() == [
        "libgomp1",
        "libportaudio2",
    ]
    assert (out / "apt-build.txt").read_text(encoding="utf-8").splitlines() == [
        "build-essential",
        "portaudio19-dev",
    ]
    assert int((out / "requirements.txt").stat().st_mtime) == 0


def test_extract_deps_extras_override_empty(tmp_path):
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


def test_base_guard_check_python_and_report(tmp_path):
    major, minor = sys.version_info[:2]
    ok = subprocess.run(
        [sys.executable, str(BASE_GUARD), "check-python", "--min", f"{major}.{minor}", "--max-exclusive", f"{major}.{minor + 1}"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0

    bad = subprocess.run(
        [sys.executable, str(BASE_GUARD), "check-python", "--min", f"{major}.{minor + 1}"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 64

    report = tmp_path / "report.json"
    report.write_text(json.dumps({"install": [{"metadata": {"name": "pydantic"}}]}), encoding="utf-8")
    assert subprocess.run([sys.executable, str(BASE_GUARD), "check-report", str(report)], check=False).returncode == 0

    report.write_text(json.dumps({"install": [{"metadata": {"name": "nvidia_cublas_cu12"}}]}), encoding="utf-8")
    bad_rep = subprocess.run(
        [sys.executable, str(BASE_GUARD), "check-report", str(report)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_rep.returncode == 1
    assert "nvidia-cublas-cu12" in bad_rep.stderr

    report.write_text(json.dumps({"install": [{"metadata": {"name": "vllm"}}]}), encoding="utf-8")
    assert subprocess.run([sys.executable, str(BASE_GUARD), "check-report", str(report)], check=False).returncode == 0
    vllm_env = {**os.environ, "MODOFORGE_BASE_VLLM_VERSION": "0.30.0"}
    bad_vllm = subprocess.run(
        [sys.executable, str(BASE_GUARD), "check-report", str(report)],
        check=False,
        env=vllm_env,
        capture_output=True,
        text=True,
    )
    assert bad_vllm.returncode == 1
    assert "vllm" in bad_vllm.stderr


def test_base_guard_require_base_prefix_environment_contract(tmp_path):
    venv_dir = tmp_path / "base-venv"
    other_venv = tmp_path / "other-venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    other_venv.mkdir()
    venv_link = tmp_path / "venv-link"
    venv_link.symlink_to(venv_dir)

    venv_py = str(venv_dir / "bin" / "python")
    major, minor = sys.version_info[:2]

    def run_guard(python_exe, extra_env, *, require_base=True):
        cmd = [
            python_exe, "-E", str(BASE_GUARD), "check-python",
            "--min", f"{major}.{minor}", "--max-exclusive", f"{major}.{minor + 1}",
        ]
        if require_base:
            cmd.append("--require-base-prefix")
        env = {"PATH": os.environ["PATH"], **extra_env}
        return subprocess.run(cmd, check=False, env=env, capture_output=True, text=True)

    # Without --require-base-prefix (local installer mode), host env vars are ignored.
    assert run_guard(
        venv_py,
        {"VIRTUAL_ENV": str(other_venv), "PYTHONPATH": "/tmp/extra"},
        require_base=False,
    ).returncode == 0

    # Venv without declared MODOFORGE_BASE_PYTHON_PREFIX must be rejected.
    no_decl = run_guard(venv_py, {})
    assert no_decl.returncode == 64
    assert "base image Python environment" in no_decl.stderr

    # Declared base prefix works with PATH-only venv and with matching pointer vars (including symlink + trailing slash).
    assert run_guard(venv_py, {"MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir)}).returncode == 0
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX", "UV_PROJECT_ENVIRONMENT"):
        ok = run_guard(
            venv_py,
            {
                "MODOFORGE_BASE_PYTHON_PREFIX": str(venv_link) + "/",
                var: str(venv_dir),
            },
        )
        assert ok.returncode == 0, (var, ok.stderr)

    # Mismatched or relative pointer vars must fail with exit 64.
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX", "UV_PROJECT_ENVIRONMENT"):
        bad_mismatch = run_guard(
            venv_py,
            {"MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir), var: str(other_venv)},
        )
        assert bad_mismatch.returncode == 64
        assert var in bad_mismatch.stderr

        bad_rel = run_guard(
            venv_py,
            {"MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir), var: "relative-venv"},
        )
        assert bad_rel.returncode == 64
        assert var in bad_rel.stderr

    # Relative MODOFORGE_BASE_PYTHON_PREFIX must fail cleanly.
    bad_decl = run_guard(venv_py, {"MODOFORGE_BASE_PYTHON_PREFIX": "relative/prefix"})
    assert bad_decl.returncode == 64
    assert "MODOFORGE_BASE_PYTHON_PREFIX" in bad_decl.stderr

    # Always-forbidden overrides must fail cleanly with exit 64 (even broken PYTHONHOME, thanks to -E).
    for var, bad_val in (
        ("PYTHONPATH", "/tmp/poison"),
        ("PYTHONHOME", "/nonexistent/broken-pythonhome"),
    ):
        bad_override = run_guard(
            venv_py,
            {"MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir), var: bad_val},
        )
        assert bad_override.returncode == 64
        assert var in bad_override.stderr

    # System Python (sys.prefix == sys.base_prefix): clean passes; pointer vars without declaration fail.
    base_py = getattr(sys, "_base_executable", sys.executable)
    if os.path.realpath(
        subprocess.check_output([base_py, "-E", "-c", "import os, sys; print(os.path.realpath(sys.prefix))"], text=True).strip()
    ) == os.path.realpath(
        subprocess.check_output([base_py, "-E", "-c", "import os, sys; print(os.path.realpath(sys.base_prefix))"], text=True).strip()
    ):
        assert run_guard(base_py, {}).returncode == 0
        for var in ("VIRTUAL_ENV", "CONDA_PREFIX", "UV_PROJECT_ENVIRONMENT"):
            bad_sys = run_guard(base_py, {var: str(venv_dir)})
            assert bad_sys.returncode == 64
            assert var in bad_sys.stderr


def test_write_contract_local_and_image_with_spaces_in_paths(tmp_path, monkeypatch):
    mod = runpy.run_path(str(WRITE_CONTRACT))

    class FakeEP:
        group = "console_scripts"
        name = "modoforge-demo-runtime"
        value = "modoforge_demo_runtime.cli:main"

    class FakeDist:
        version = "0.2.0"
        entry_points = [FakeEP()]
        metadata = {"Name": "modoforge-demo-runtime"}

    def fake_distribution(name):
        assert name == "modoforge-demo-runtime"
        return FakeDist()

    def fake_build_parser():
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd")
        sub.add_parser("doctor")
        models = sub.add_parser("models")
        models_sub = models.add_subparsers(dest="models_cmd")
        models_sub.add_parser("list")
        models_sub.add_parser("pull")
        return parser

    class FakeCLI:
        build_parser = staticmethod(fake_build_parser)

    monkeypatch.setattr(importlib.metadata, "distribution", fake_distribution)
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [FakeDist()])
    monkeypatch.setattr(
        mod["importlib"],
        "import_module",
        lambda name: FakeCLI if name == "modoforge_demo_runtime.cli" else None,
    )

    install_dir = tmp_path / "dir with spaces"
    ns = argparse.Namespace(
        mode="image",
        runtime_name="demo",
        profile="cuda",
        cuda_tag="cu128",
        install_dir=install_dir,
        bin_dir=None,
        venv_dir=None,
        manifest=None,
        modoforge_home="/opt/modoforge home",
        models_dir="/models dir",
        python_executable="/usr/local/bin/python",
        extra_launcher=["alias-cmd=models list"],
        env=["FIXED_VAR=a b"],
        default_env=["DEFAULT_VAR=c d"],
        prepend_path=["PYTHONPATH=/opt/extra"],
        manifest_extra_json='{"upstream":"https://example.org/repo"}',
    )
    mod["write_contract"](ns)

    bin_dir = install_dir / "bin"
    assert (bin_dir / "runtime-entrypoint").is_file()
    assert (bin_dir / "doctor").is_file()
    assert (bin_dir / "models-list").is_file()
    assert (bin_dir / "alias-cmd").is_file()
    main_text = (bin_dir / "modoforge-demo-runtime").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(bin_dir / "modoforge-demo-runtime")], check=False).returncode == 0
    assert "if [[ -z \"${DEFAULT_VAR:-}\" ]]; then export DEFAULT_VAR='c d'; else export DEFAULT_VAR; fi" in main_text
    assert "export FIXED_VAR='a b'" in main_text
    assert 'export PYTHONPATH=/opt/extra"${PYTHONPATH:+:${PYTHONPATH}}"' in main_text

    manifest = json.loads((install_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "image"
    assert manifest["cudaTag"] == "cu128"
    assert manifest["upstream"] == "https://example.org/repo"
    assert manifest["dependencies"] == ["modoforge-demo-runtime==0.2.0"]


def test_image_two_stage_scripts_end_to_end_offline(tmp_path):
    """Run image_deps.sh -> image_install_pkg.sh -> image_app.sh against an isolated venv."""
    venv_dir = tmp_path / "base-py"
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    py = venv_dir / "bin" / "python"
    site_packages = Path(
        subprocess.check_output(
            [str(py), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    # Stub uv_build as an in-tree pure-stdlib PEP 517 wheel builder so the test is 100% offline.
    (site_packages / "uv_build.py").write_text(
        """
import base64, hashlib, io, pathlib, tomllib, zipfile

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
        add_bytes(f"{dist_info}/WHEEL", b"Wheel-Version: 1.0\\nGenerator: stub\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n")
        scripts = data["project"].get("scripts", {})
        if scripts:
            ep = "[console_scripts]\\n" + "".join(f"{k} = {v}\\n" for k, v in scripts.items())
            add_bytes(f"{dist_info}/entry_points.txt", ep.encode())
        records.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", ("\\n".join(records) + "\\n").encode())
    return whl.name
""",
        encoding="utf-8",
    )

    # Create a tiny runtime package and deps/app staging inputs.
    rt_src = tmp_path / "rt-src"
    pkg_dir = rt_src / "src" / "modoforge_demo_runtime"
    pkg_dir.mkdir(parents=True)
    (rt_src / "pyproject.toml").write_text(
        """
[build-system]
requires = ["uv_build>=0.10,<0.12"]
build-backend = "uv_build"

[project]
name = "modoforge-demo-runtime"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["modoforge-runtime-common==0.1.0"]

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"
""",
        encoding="utf-8",
    )
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "__main__.py").write_text(
        "from modoforge_demo_runtime.cli import main\nraise SystemExit(main())\n",
        encoding="utf-8",
    )
    (pkg_dir / "cli.py").write_text(
        """
import argparse, json, pathlib, sys

def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("doctor")
    m = sub.add_parser("manifest")
    ms = m.add_subparsers(dest="mcmd")
    mi = ms.add_parser("install")
    mi.add_argument("--input", required=True)
    mi.add_argument("--output", required=True)
    return p

def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "manifest" and args.mcmd == "install":
        data = json.loads(pathlib.Path(args.input).read_text("utf-8"))
        data["finalized"] = True
        pathlib.Path(args.output).write_text(json.dumps(data, indent=2) + "\\n", encoding="utf-8")
    return 0
""",
        encoding="utf-8",
    )

    deps_input = tmp_path / "deps-input"
    (deps_input / "hooks").mkdir(parents=True)
    # Resolve an already installed dependency through the real image pip path offline.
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
        """
RUNTIME_EXTRA_LAUNCHERS=(health doctor)
runtime_manifest_extra_json() { printf '{"custom":"yes"}'; }
""",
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

    # Conflicting VIRTUAL_ENV or broken PYTHONHOME must be rejected cleanly with exit 64.
    bad_venv = subprocess.run(
        ["bash", str(COMMON_ROOT / "scripts/install/deps/image_deps.sh"), str(deps_input)],
        check=False,
        env={**env, "VIRTUAL_ENV": str(tmp_path / "wrong-venv")},
        capture_output=True,
        text=True,
    )
    assert bad_venv.returncode == 64
    assert "VIRTUAL_ENV" in bad_venv.stderr

    bad_home = subprocess.run(
        ["bash", str(COMMON_ROOT / "scripts/install/deps/image_deps.sh"), str(deps_input)],
        check=False,
        env={**env, "PYTHONHOME": "/nonexistent/pythonhome"},
        capture_output=True,
        text=True,
    )
    assert bad_home.returncode == 64
    assert "PYTHONHOME" in bad_home.stderr

    subprocess.run(
        ["bash", str(COMMON_ROOT / "scripts/install/deps/image_deps.sh"), str(deps_input)],
        check=True,
        env=env,
    )
    assert (runtime_dir / "third_party" / "marker").read_text(encoding="utf-8").strip() == "ok"

    # Stage 2a: install runtime-common
    subprocess.run(
        ["bash", str(COMMON_ROOT / "scripts/install/app/image_install_pkg.sh"), str(COMMON_ROOT)],
        check=True,
        env=env,
    )
    # Stage 2b: install runtime app & contract
    subprocess.run(
        ["bash", str(COMMON_ROOT / "scripts/install/app/image_app.sh"), str(rt_src), str(app_input)],
        check=True,
        env=env,
    )

    assert (runtime_dir / "bin" / "runtime-entrypoint").is_file()
    assert (runtime_dir / "bin" / "doctor").is_file()
    assert (runtime_dir / "bin" / "health").is_file()
    manifest = json.loads((runtime_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "image"
    assert manifest["custom"] == "yes"
    assert manifest["finalized"] is True



@pytest.mark.parametrize("custom_venv", ["", "other env"])
def test_local_paths_are_anchored_to_install_cwd(tmp_path, custom_venv):
    engine = COMMON_ROOT / "scripts/install/local/engine.sh"
    result = subprocess.run(
        ["bash", "-euc", """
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
        """, "test", str(engine), custom_venv],
        cwd=tmp_path, check=True, capture_output=True, text=True,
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
def test_local_app_phase_force_reinstalls_edited_source_without_touching_deps(tmp_path, installer):
    import shutil
    import zipfile

    uv_bin = shutil.which("uv")
    if installer == "uv" and not uv_bin:
        pytest.skip("uv is not installed")

    backend_code = """
import pathlib, zipfile

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    import tomllib
    data = tomllib.loads(pathlib.Path("pyproject.toml").read_text("utf-8"))
    name = data["project"]["name"]
    version = data["project"]["version"]
    dist = name.replace("-", "_")
    whl = pathlib.Path(wheel_directory) / f"{dist}-{version}-py3-none-any.whl"
    dist_info = f"{dist}-{version}.dist-info"
    with zipfile.ZipFile(whl, "w") as zf:
        records = []
        src_root = pathlib.Path("src")
        for file in sorted(src_root.rglob("*.py")):
            arcname = file.relative_to(src_root).as_posix()
            zf.write(file, arcname)
            records.append(f"{arcname},,")
        zf.writestr(f"{dist_info}/METADATA", f"Metadata-Version: 2.1\\nName: {name}\\nVersion: {version}\\n")
        zf.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n")
        records.extend([f"{dist_info}/METADATA,,", f"{dist_info}/WHEEL,,", f"{dist_info}/RECORD,,"])
        scripts = data["project"].get("scripts", {})
        if scripts:
            ep = "[console_scripts]\\n" + "".join(f"{k} = {v}\\n" for k, v in scripts.items())
            zf.writestr(f"{dist_info}/entry_points.txt", ep)
            records.append(f"{dist_info}/entry_points.txt,,")
        zf.writestr(f"{dist_info}/RECORD", "\\n".join(records) + "\\n")
    return whl.name
"""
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
    pkg_dir = rt_dir / "src" / "modoforge_demo_runtime"
    pkg_dir.mkdir(parents=True)
    major, minor = sys.version_info[:2]
    (rt_dir / "pyproject.toml").write_text(
        f"""
[build-system]
requires = ["uv_build>=0.10,<0.12"]
build-backend = "uv_build"

[project]
name = "modoforge-demo-runtime"
version = "0.1.0"
requires-python = ">={major}.{minor},<{major}.{minor + 1}"
dependencies = ["modoforge-runtime-common==0.1.0"]

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"

[tool.modoforge.runtime]
schema-version = 1
default-python = "{major}.{minor}"
profiles = ["cpu"]
""",
        encoding="utf-8",
    )
    (pkg_dir / "__init__.py").write_text("APP_VER = 1\n", encoding="utf-8")
    (pkg_dir / "__main__.py").write_text("from modoforge_demo_runtime.cli import main\nraise SystemExit(main())\n", encoding="utf-8")
    (pkg_dir / "cli.py").write_text(
        """
import argparse, json, pathlib

def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("doctor")
    m = sub.add_parser("manifest")
    ms = m.add_subparsers(dest="mcmd")
    mi = ms.add_parser("install")
    mi.add_argument("--input", required=True)
    mi.add_argument("--output", required=True)
    return p

def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "manifest" and args.mcmd == "install":
        data = json.loads(pathlib.Path(args.input).read_text("utf-8"))
        pathlib.Path(args.output).write_text(json.dumps(data, indent=2) + "\\n", encoding="utf-8")
    return 0
""",
        encoding="utf-8",
    )

    install_dir = tmp_path / "installed"
    venv_dir = install_dir / ".venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    venv_py = venv_dir / "bin" / "python"
    site_packages = Path(
        subprocess.check_output(
            [str(venv_py), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    # Pre-install offline uv_build stub (simulating --phase deps via installer_ensure_build_backend).
    (site_packages / "uv_build.py").write_text(backend_code, encoding="utf-8")

    dep_whl = tmp_path / "thirdparty-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(dep_whl, "w") as zf:
        zf.writestr("thirdparty/__init__.py", "MARKER = 42\n")
        zf.writestr("thirdparty-1.0.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: thirdparty\nVersion: 1.0.0\n")
        zf.writestr("thirdparty-1.0.0.dist-info/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        zf.writestr("thirdparty-1.0.0.dist-info/RECORD", "")
    subprocess.run([str(venv_py), "-m", "pip", "install", "--no-deps", str(dep_whl)], check=True, capture_output=True)

    # Isolate PATH when testing pip so engine.sh does not auto-discover uv.
    if installer == "pip":
        clean_bin = tmp_path / "clean-bin"
        clean_bin.mkdir()
        for tool in ("bash", "dirname", "env", "mkdir", "mktemp", "rm", "tr"):
            found = shutil.which(tool)
            if found:
                (clean_bin / tool).symlink_to(found)
        path_env = str(clean_bin)
        uv_env = ""
    else:
        path_env = os.environ["PATH"]
        uv_env = uv_bin

    env = {
        "PATH": path_env,
        "HOME": str(tmp_path),
        "PYTHON_BIN": sys.executable,
        "UV_BIN": uv_env,
        "MODOFORGE_HOME": str(tmp_path / "mf-home"),
        "PIP_NO_INDEX": "1",
        "UV_OFFLINE": "1",
        "RUNTIME_DIR": str(rt_dir),
        "RUNTIME_COMMON_DIR": str(common_dir),
    }

    def run_app_phase():
        subprocess.run(
            [
                "bash",
                "-euc",
                'source "${RUNTIME_COMMON_DIR}/scripts/install/local/engine.sh"\ninstaller_main cpu "$1" --phase app',
                "test",
                str(install_dir),
            ],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )

    run_app_phase()
    out1 = subprocess.check_output(
        [str(venv_py), "-c", "import modoforge_runtime_common as c, modoforge_demo_runtime as d, thirdparty as t; print(c.COMMON_VER, d.APP_VER, t.MARKER)"],
        text=True,
    ).strip()
    assert out1 == "1 1 42"

    # Edit both packages without bumping their 0.1.0 version and re-run --phase app.
    (common_dir / "src" / "modoforge_runtime_common" / "__init__.py").write_text("COMMON_VER = 2\n", encoding="utf-8")
    (pkg_dir / "__init__.py").write_text("APP_VER = 2\n", encoding="utf-8")
    run_app_phase()
    out2 = subprocess.check_output(
        [str(venv_py), "-c", "import modoforge_runtime_common as c, modoforge_demo_runtime as d, thirdparty as t; print(c.COMMON_VER, d.APP_VER, t.MARKER)"],
        text=True,
    ).strip()
    assert out2 == "2 2 42"


def test_installer_ensure_build_backend_installs_only_when_missing(tmp_path):
    venv_dir = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    venv_py = venv_dir / "bin" / "python"
    site_packages = Path(
        subprocess.check_output(
            [str(venv_py), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    log_path = tmp_path / "pip.log"
    common_sh = COMMON_ROOT / "scripts/install/deps/common.sh"

    script = """
    source "$1"
    INSTALLER_PYTHON="$2"
    LOG_PATH="$3"
    installer_pip() { printf '%s\\n' "$*" >> "${LOG_PATH}"; }
    installer_ensure_build_backend
    """
    subprocess.run(["bash", "-euc", script, "test", str(common_sh), str(venv_py), str(log_path)], check=True)
    assert log_path.read_text(encoding="utf-8").splitlines() == ["install uv_build>=0.10,<0.12"]

    (site_packages / "uv_build.py").write_text("", encoding="utf-8")
    subprocess.run(["bash", "-euc", script, "test", str(common_sh), str(venv_py), str(log_path)], check=True)
    assert log_path.read_text(encoding="utf-8").splitlines() == ["install uv_build>=0.10,<0.12"]


def test_local_uv_index_isolation_and_pytorch_fallback(tmp_path):
    import shutil

    engine = COMMON_ROOT / "scripts/install/local/engine.sh"
    mock_uv = tmp_path / "mock-uv"
    mock_uv.write_text(
        """#!/usr/bin/env bash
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

    def run_case(name, script, *, fail_mode="none", china="1"):
        log_path = tmp_path / f"{name}.log"
        subprocess.run(
            ["bash", "-euc", script, "test", str(engine), str(mock_uv)],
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

    # Case A: Aliyun flat wheel succeeds -> PyPI completes deps on China mirrors -> stops.
    lines_a = run_case(
        "aliyun_ok",
        """
        source "$1"
        UV_BIN="$2"
        VENV_PY="/fake/venv/bin/python"
        installer_apply_network_mirrors
        installer_install_pytorch_from_repository cu124 torch==2.5.1
        """,
    )
    assert len(lines_a) == 2, lines_a
    assert isolated in lines_a[0] and "--no-index --no-deps --find-links https://mirrors.aliyun.com/pytorch-wheels/cu124/" in lines_a[0]
    assert "DEF=https://pypi.tuna.tsinghua.edu.cn/simple|" in lines_a[1]
    assert "EXTRA=https://mirrors.aliyun.com/pypi/simple https://mirrors.cloud.tencent.com/pypi/simple|" in lines_a[1]

    # Case B: Aliyun fails & NJU fails -> falls back to official PyTorch index (without --no-deps).
    lines_b = run_case(
        "aliyun_and_nju_fail",
        """
        source "$1"
        UV_BIN="$2"
        VENV_PY="/fake/venv/bin/python"
        installer_apply_network_mirrors
        installer_install_pytorch_from_repository cu124 torch==2.5.1
        # Non-PyTorch explicit --index-url unsets UV_DEFAULT_INDEX while keeping extra mirrors.
        UV_DEFAULT_INDEX="https://outer.example/simple" \
          installer_pip install --index-url "https://custom.example/simple" demo-pkg
        """,
        fail_mode="aliyun_and_nju",
    )
    assert len(lines_b) == 4, lines_b
    assert isolated in lines_b[0] and "--no-index" in lines_b[0]
    assert isolated in lines_b[1] and "--index-url https://mirrors.nju.edu.cn/pytorch/whl/cu124" in lines_b[1] and "--no-deps" not in lines_b[1]
    assert isolated in lines_b[2] and "--index-url https://download.pytorch.org/whl/cu124" in lines_b[2] and "--no-deps" not in lines_b[2]
    assert "--index-url https://custom.example/simple" in lines_b[3]
    assert "DEF=<unset>|IDX=<unset>|" in lines_b[3]
    assert "EXTRA=https://mirrors.aliyun.com/pypi/simple https://mirrors.cloud.tencent.com/pypi/simple|" in lines_b[3]

    # Case C: Aliyun succeeds, China PyPI dep completion fails -> falls back to NJU full index.
    lines_c = run_case(
        "deps_fail",
        """
        source "$1"
        UV_BIN="$2"
        VENV_PY="/fake/venv/bin/python"
        installer_apply_network_mirrors
        installer_install_pytorch_from_repository cu124 torch==2.5.1
        """,
        fail_mode="deps",
    )
    assert len(lines_c) == 3, lines_c
    assert isolated in lines_c[0] and "--no-index" in lines_c[0]
    assert "DEF=https://pypi.tuna.tsinghua.edu.cn/simple|" in lines_c[1]
    assert isolated in lines_c[2] and "--index-url https://mirrors.nju.edu.cn/pytorch/whl/cu124" in lines_c[2]

    # Case D: China mirrors disabled -> single direct official PyTorch install.
    lines_d = run_case(
        "default_direct",
        """
        source "$1"
        UV_BIN="$2"
        VENV_PY="/fake/venv/bin/python"
        installer_apply_network_mirrors
        installer_install_pytorch_from_repository cu124 torch==2.5.1
        """,
        china="0",
    )
    assert len(lines_d) == 1, lines_d
    assert isolated in lines_d[0] and "--index-url https://download.pytorch.org/whl/cu124" in lines_d[0] and "--no-deps" not in lines_d[0]

    # Case E: Invalid boolean value fails cleanly with usage error (64).
    bad_flag = subprocess.run(
        ["bash", "-euc", 'source "$1"\ninstaller_apply_network_mirrors', "test", str(engine)],
        check=False,
        env={"PATH": os.environ["PATH"], "MODOFORGE_USE_CHINA_MIRRORS": "maybe"},
        capture_output=True,
        text=True,
    )
    assert bad_flag.returncode == 64

    # Case F: Invalid RUNTIME_PREPARE_SOURCES_PHASE fails cleanly with software error (70).
    ok_phase = subprocess.run(
        [
            "bash",
            "-euc",
            'source "$1"\ninstaller_validate_prepare_sources_phase before-dependencies\ninstaller_validate_prepare_sources_phase after-dependencies',
            "test",
            str(COMMON_ROOT / "scripts/install/deps/common.sh"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert ok_phase.returncode == 0
    bad_phase = subprocess.run(
        [
            "bash",
            "-euc",
            'source "$1"\ninstaller_validate_prepare_sources_phase after-deps',
            "test",
            str(COMMON_ROOT / "scripts/install/deps/common.sh"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_phase.returncode == 70
    assert "invalid RUNTIME_PREPARE_SOURCES_PHASE: after-deps" in bad_phase.stderr

    # Real uv offline check: queries only the requested --index-url.
    uv_bin = shutil.which("uv")
    if uv_bin:
        venv_dir = tmp_path / "real-uv-venv"
        subprocess.run([uv_bin, "venv", str(venv_dir)], check=True, capture_output=True)
        res = subprocess.run(
            [
                "bash",
                "-euc",
                """
                source "$1"
                UV_BIN="$2"
                VENV_PY="$3"
                MODOFORGE_USE_CHINA_MIRRORS=1
                installer_apply_network_mirrors
                installer_run_venv_pip install 1 --dry-run --offline -v \
                  --index-url "https://mirrors.nju.edu.cn/pytorch/whl/cu124" nonexistent-pkg-xyz
                """,
                "test",
                str(engine),
                uv_bin,
                str(venv_dir / "bin" / "python"),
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
        assert "https://mirrors.nju.edu.cn/pytorch/whl/cu124/nonexistent-pkg-xyz/" in res.stderr
        assert "tsinghua.edu.cn" not in res.stderr
        assert "outer.example" not in res.stderr
        assert "outer-extra.example" not in res.stderr
