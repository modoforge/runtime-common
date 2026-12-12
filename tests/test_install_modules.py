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
        "MODOFORGE_BASE_PYTHON_PREFIX": str(venv_dir.resolve()),
    }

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
