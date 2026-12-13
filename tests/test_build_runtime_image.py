"""Contract tests for ``scripts/build_runtime_image.py`` and image verification."""

from __future__ import annotations

import json
import os
import runpy
import shlex
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from _install_fixtures import COMMON_ROOT

BUILDER = COMMON_ROOT / "scripts/build_runtime_image.py"


def _write_pyproject(
    runtime_dir: Path,
    *,
    cpu_platforms: tuple[str, ...] = ("linux/arm64",),
    profile_extras: str = "",
    cuda_images: list[dict[str, object]] | None = None,
) -> Path:
    if cuda_images is None:
        cuda_images = [{
            "profile": "cuda",
            "cuda-tag": "cu124",
            "platforms": ["linux/amd64"],
            "base": "example.org/torch:cu124",
            "extras": ["inference"],
            "toolkit": {"image": "example.org/toolkit:12.4", "source": "/usr/local/cuda-12.4"},
        }]
    blocks = [
        "[[tool.modoforge.runtime.images]]\n"
        'profile = "cpu"\n'
        f"platforms = {json.dumps(list(cpu_platforms))}\n"
        'base = "example.org/python:3.12"\n',
    ]
    for image in cuda_images:
        lines = ["[[tool.modoforge.runtime.images]]"]
        for key, value in image.items():
            if key == "toolkit":
                assert isinstance(value, dict)
                lines.append(f'toolkit = {{ image = "{value["image"]}", source = "{value["source"]}" }}')
            else:
                lines.append(f"{key} = {json.dumps(value)}")
        blocks.append("\n".join(lines) + "\n")

    path = runtime_dir / "pyproject.toml"
    path.write_text(
        f"""\
[project]
name = "modoforge-demo-runtime"
requires-python = ">=3.10,<3.13"

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"

[project.optional-dependencies]
inference = ["numpy"]

[tool.modoforge.runtime]
schema-version = 1
default-python = "3.12"
profiles = ["cpu", "cuda"]

[tool.modoforge.runtime.cuda]
profiles = ["cuda"]
tags = ["cu124", "cu128"]
default-tag = "cu124"

{profile_extras}[tool.modoforge.runtime.pytorch]
cuda = ["torch==2.6.0"]

""" + "\n".join(blocks),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "runtime repo"
    runtime = root / "runtimes/demo"
    runtime.mkdir(parents=True)
    _write_pyproject(runtime)
    return root


@pytest.fixture
def multi_cpu(repo: Path) -> Path:
    _write_pyproject(repo / "runtimes/demo", cpu_platforms=("linux/arm64", "linux/amd64"))
    return repo


def dry_run(repo: Path, profile: str, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(BUILDER), "--repo", str(repo), "--runtime", "demo", "--profile", profile, "--dry-run", *args],
        check=check,
        capture_output=True,
        text=True,
    )


def output_tags(command: list[str]) -> list[str]:
    return [command[i + 1] for i, token in enumerate(command) if token == "--tag"]


def target_platform(command: list[str]) -> str:
    assert command.count("--platform") == 1
    return command[command.index("--platform") + 1]


def deps_input_dir(command: list[str]) -> Path:
    return Path(
        next(
            command[i + 1].split("=", 1)[1]
            for i, value in enumerate(command)
            if value == "--build-context" and command[i + 1].startswith("deps_input=")
        )
    )


def test_cpu_uses_named_context_and_loads_by_default(repo: Path) -> None:
    command = shlex.split(dry_run(repo, "cpu").stdout)
    assert target_platform(command) == "linux/arm64"
    contexts = [command[i + 1] for i, value in enumerate(command) if value == "--build-context"]
    assert f"runtime_common={COMMON_ROOT}" in contexts
    assert any(item.startswith("deps_input=") for item in contexts)
    assert any(item.startswith("app_input=") for item in contexts)
    assert command[-1] == str(repo / "runtimes/demo")
    assert "--load" in command
    assert "RUNTIME_CUDA_TAG=cpu" in command


def test_cuda_uses_toolkit_and_rejects_local_only_cuda_tag(repo: Path) -> None:
    command = shlex.split(dry_run(repo, "cuda", "--no-load", "--target", "deps").stdout)
    assert command[command.index("--file") + 1].endswith("runtime-cuda-toolkit.dockerfile")
    assert command[command.index("--target") + 1] == "deps"
    assert "CUDA_TOOLKIT_IMAGE=example.org/toolkit:12.4" in command
    assert "CUDA_TOOLKIT_SOURCE=/usr/local/cuda-12.4" in command
    assert "RUNTIME_PYTORCH_PINS=torch==2.6.0" in command
    assert "--output=type=cacheonly" in command
    assert (deps_input_dir(command) / "requirements.txt").read_text(encoding="utf-8").splitlines() == ["numpy"]

    invalid = dry_run(repo, "cuda", "--cuda-tag", "cu128", check=False)
    assert invalid.returncode != 0
    assert "no unique image variant" in invalid.stderr


def test_build_can_push_two_tags(repo: Path) -> None:
    tags = ["example.org/demo:cpu", "example.org/demo:3.12"]
    command = shlex.split(dry_run(repo, "cpu", "--push", "--tag", tags[0], "--tag", tags[1]).stdout)
    assert output_tags(command) == tags
    assert "--push" in command
    assert "--load" not in command


def test_image_empty_extras_overrides_profile_extras(repo: Path) -> None:
    _write_pyproject(
        repo / "runtimes/demo",
        profile_extras='[tool.modoforge.runtime.extras]\ncuda = ["inference"]\n\n',
        cuda_images=[{
            "profile": "cuda",
            "cuda-tag": "cu124",
            "platforms": ["linux/amd64"],
            "base": "example.org/torch:cu124",
            "extras": [],
            "toolkit": {"image": "example.org/toolkit:12.4", "source": "/usr/local/cuda-12.4"},
        }],
    )
    command = shlex.split(dry_run(repo, "cuda", "--no-load").stdout)
    assert (deps_input_dir(command) / "requirements.txt").read_text(encoding="utf-8") == ""


def test_default_cuda_and_cpu_tags(repo: Path) -> None:
    command = shlex.split(dry_run(repo, "cuda", "--push").stdout)
    assert output_tags(command) == ["ghcr.io/modoforge/demo-runtime:cuda", "ghcr.io/modoforge/demo-runtime:cu124"]
    assert "RUNTIME_PROFILE=cuda" in command
    assert "RUNTIME_CUDA_TAG=cu124" in command
    assert output_tags(shlex.split(dry_run(repo, "cpu").stdout)) == ["ghcr.io/modoforge/demo-runtime:cpu"]
    explicit = dry_run(repo, "cuda", "--tag", "local/smoke")
    assert output_tags(shlex.split(explicit.stdout)) == ["local/smoke"]


def test_omitted_image_cuda_tag_only_publishes_profile(repo: Path) -> None:
    _write_pyproject(
        repo / "runtimes/demo",
        cuda_images=[{
            "profile": "cuda",
            "platforms": ["linux/amd64"],
            "base": "example.org/torch:cu124",
            "extras": ["inference"],
            "toolkit": {"image": "example.org/toolkit:12.4", "source": "/usr/local/cuda-12.4"},
        }],
    )
    command = shlex.split(dry_run(repo, "cuda", "--include-base-tag").stdout)
    assert output_tags(command) == ["ghcr.io/modoforge/demo-runtime:cuda"]
    assert "RUNTIME_CUDA_TAG=cu124" in command


def test_cuda_alias_is_platform_specific_and_not_overwritten(repo: Path) -> None:
    _write_pyproject(
        repo / "runtimes/demo",
        cuda_images=[
            {
                "profile": "cuda",
                "cuda-tag": "cu124",
                "platforms": ["linux/amd64"],
                "base": "example.org/torch:cu124",
                "extras": ["inference"],
                "toolkit": {"image": "example.org/toolkit:12.4", "source": "/usr/local/cuda-12.4"},
            },
            {
                "profile": "cuda",
                "cuda-tag": "cu128",
                "platforms": ["linux/amd64", "linux/arm64"],
                "base": "example.org/torch:torch2.7-cu128",
            },
        ],
    )
    prefix = "registry.example.org:5000/team/demo-runtime"

    def tags(platform: str, *extra: str) -> list[str]:
        result = dry_run(repo, "cuda", "--platform", platform, "--repository", "registry.example.org:5000/team", *extra)
        return output_tags(shlex.split(result.stdout))

    assert tags("linux/amd64") == [f"{prefix}:cuda", f"{prefix}:cu124"]
    assert tags("linux/amd64", "--cuda-tag", "cu128") == [f"{prefix}:cu128"]
    assert tags("linux/arm64", "--include-base-tag") == [
        f"{prefix}:cuda", f"{prefix}:cu128", f"{prefix}:torch2.7-cu128",
    ]


def test_shared_builder_forwards_mirror_settings(repo: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODOFORGE_USE_CHINA_MIRRORS", "1")
    monkeypatch.setenv("MODOFORGE_GITHUB_MIRROR", "https://proxy.example/")
    command = shlex.split(dry_run(repo, "cuda").stdout)
    arguments = [command[i + 1] for i, token in enumerate(command) if token == "--build-arg"]
    assert "MODOFORGE_USE_CHINA_MIRRORS=1" in arguments
    assert "MODOFORGE_GITHUB_MIRROR=https://proxy.example/" in arguments


def test_deps_defaults_to_untagged_cache(repo: Path) -> None:
    for extra in ([], ["--no-load"]):
        command = shlex.split(dry_run(repo, "cuda", "--target", "deps", *extra).stdout)
        assert "--output=type=cacheonly" in command
        assert "--load" not in command
        assert "--push" not in command
        assert not output_tags(command)
    assert dry_run(repo, "cpu", "--target", "deps", "--tag", "local/deps", check=False).returncode != 0


@pytest.mark.parametrize("output", ["--load", "--push"])
def test_deps_exports_have_separate_auto_tags(repo: Path, output: str) -> None:
    args = ["--target", "deps", "--repository", "local", "--include-base-tag", output]
    for profile, aliases in (("cpu", ["cpu", "3.12"]), ("cuda", ["cuda", "cu124"])):
        command = shlex.split(dry_run(repo, profile, *args).stdout)
        assert output in command
        assert output_tags(command) == [f"local/demo-runtime:deps-{alias}" for alias in aliases]
    custom = dry_run(repo, "cpu", *args, "--tag", "local/demo:custom")
    assert output_tags(shlex.split(custom.stdout)) == ["local/demo:custom"]


def test_release_load_selects_all_platforms_without_pushing(multi_cpu: Path) -> None:
    info = multi_cpu / "image-info.json"
    options = ["--load-for-publish", "--repository", "local", "--include-base-tag", "--image-info", str(info)]
    partial = dry_run(multi_cpu, "cpu", *options, "--platform", "linux/amd64", check=False)
    assert partial.returncode != 0
    assert "refusing partial push" in partial.stderr
    assert not info.exists()

    command = shlex.split(dry_run(multi_cpu, "cpu", *options).stdout)
    assert "--load" in command
    assert "--push" not in command
    assert target_platform(command) == "linux/amd64,linux/arm64"
    assert json.loads(info.read_text(encoding="utf-8")) == {
        "runtime": "demo",
        "platforms": ["linux/amd64", "linux/arm64"],
        "tags": ["local/demo-runtime:cpu", "local/demo-runtime:3.12"],
    }


def test_image_verification_requires_all_providers_on_each_platform(multi_cpu: Path, monkeypatch) -> None:
    info = multi_cpu / "image-info.json"
    dry_run(multi_cpu, "cpu", "--load-for-publish", "--image-info", str(info))
    manifests = multi_cpu / "runtimes/demo/manifests"
    manifests.mkdir()
    for name in ("first", "second"):
        (manifests / f"kind-{name}.json").write_text(json.dumps({"provider": name}), encoding="utf-8")
    fake_bin = multi_cpu / "fake-bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text(
        """\
#!/bin/sh
case "$*" in
    *--version) echo 1.0 ;;
    *"doctor --environment-only")
        echo '  first: OK'
        case "$*" in
            *linux/arm64*) echo "$ARM_REPORT" ;;
            *) echo 'provider second: OK' ;;
        esac ;;
    *) exit 1 ;;
esac
""",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    verifier = COMMON_ROOT / ".github/actions/verify-runtime-image/verify.py"
    for report, expected_err in (
        ("", "missing successful checks"),
        ("  second: MISSING", "doctor reported missing dependencies"),
        ("  second: OK", None),
    ):
        monkeypatch.setenv("ARM_REPORT", report)
        result = subprocess.run([sys.executable, str(verifier), str(info)], cwd=multi_cpu, capture_output=True, text=True)
        assert (result.returncode == 0) == (expected_err is None), result.stderr
        if expected_err is not None:
            assert expected_err in result.stderr
        assert "linux/amd64" in result.stdout
        assert "linux/arm64" in result.stdout


def test_multiplatform_push_uses_one_build_and_preserves_local_modes(multi_cpu: Path) -> None:
    for options, output in (
        ([], "--load"),
        (["--load"], "--load"),
        (["--no-load"], "--output=type=cacheonly"),
        (["--target", "deps"], "--output=type=cacheonly"),
    ):
        command = shlex.split(dry_run(multi_cpu, "cpu", *options).stdout)
        assert target_platform(command) in {"linux/amd64", "linux/arm64"}
        assert output in command
    local = dry_run(multi_cpu, "cpu", "--platform", "linux/amd64")
    assert target_platform(shlex.split(local.stdout)) == "linux/amd64"

    for stage, prefix in (("runtime", ""), ("deps", "deps-")):
        result = dry_run(multi_cpu, "cpu", "--push", "--target", stage, "--include-base-tag")
        command = shlex.split(result.stdout)
        assert target_platform(command) == "linux/amd64,linux/arm64"
        assert "--push" in command
        assert "--load" not in command
        assert output_tags(command) == [f"ghcr.io/modoforge/demo-runtime:{prefix}{tag}" for tag in ("cpu", "3.12")]


@pytest.mark.parametrize("options", [
    [],
    ["--target", "deps"],
    ["--tag", "registry.example.org:5000/team/demo-runtime:cpu"],
    ["--tag", "local/demo:test", "--tag", "local/demo:3.12"],
    ["--tag", "local/demo:deps-cpu"],
])
def test_refuse_partial_shared_tag_before_staging(multi_cpu: Path, options: list[str]) -> None:
    result = dry_run(multi_cpu, "cpu", "--push", "--platform", "linux/amd64", *options, check=False)
    assert result.returncode != 0
    assert "refusing partial push" in result.stderr
    assert not (multi_cpu / ".build-staging").exists()


def test_single_platform_push_allowed_for_test_tag_or_single_platform_variant(multi_cpu: Path) -> None:
    tag = "registry.example.org:5000/team/demo-runtime:test-arm64"
    result = dry_run(multi_cpu, "cpu", "--push", "--platform", "linux/arm64", "--tag", tag)
    command = shlex.split(result.stdout)
    assert target_platform(command) == "linux/arm64"
    assert output_tags(command) == [tag]
    command = shlex.split(dry_run(multi_cpu, "cuda", "--push", "--platform", "linux/amd64").stdout)
    assert target_platform(command) == "linux/amd64"
    assert output_tags(command) == ["ghcr.io/modoforge/demo-runtime:cuda", "ghcr.io/modoforge/demo-runtime:cu124"]


@pytest.mark.parametrize(("change", "override"), [
    ("base", "example.org/torch:other"),
    ("extras", []),
    ("toolkit", {"image": "example.org/toolkit:other", "source": "/usr/local/cuda"}),
    ("cuda-tag", "cu128"),
])
def test_push_checks_compatibility_across_separate_platform_entries(repo: Path, change: str, override: object) -> None:
    amd64 = {
        "profile": "cuda",
        "cuda-tag": "cu124",
        "platforms": ["linux/amd64"],
        "base": "example.org/torch:cu124",
        "extras": ["inference"],
        "toolkit": {"image": "example.org/toolkit:12.4", "source": "/usr/local/cuda-12.4"},
    }
    arm64 = {**amd64, "platforms": ["linux/arm64"]}
    _write_pyproject(repo / "runtimes/demo", cuda_images=[amd64, arm64])
    command = shlex.split(dry_run(repo, "cuda", "--push").stdout)
    assert target_platform(command) == "linux/amd64,linux/arm64"

    _write_pyproject(repo / "runtimes/demo", cuda_images=[amd64, {**arm64, change: override}])
    bad = dry_run(repo, "cuda", "--push", check=False)
    assert bad.returncode != 0
    assert "different image configurations" in bad.stderr
    assert dry_run(repo, "cuda", "--platform", "linux/arm64").returncode == 0
    if change == "cuda-tag":
        partial = dry_run(repo, "cuda", "--cuda-tag", "cu124", "--push", check=False)
        assert partial.returncode != 0
        assert "refusing partial push" in partial.stderr


def test_sync_directory_deterministic_skips_junk_and_normalizes_dir_modes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(COMMON_ROOT / "scripts"))
    before_modules = set(sys.modules)
    try:
        mod = runpy.run_path(str(BUILDER))
    finally:
        for name in list(sys.modules):
            if name not in before_modules:
                sys.modules.pop(name, None)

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
    (dst / "stale_dir").mkdir(parents=True)
    (dst / "stale_dir/old.txt").write_text("stale\n", encoding="utf-8")
    (dst / "stale.txt").write_text("stale\n", encoding="utf-8")
    mod["sync_directory_deterministic"](src, dst)

    rel_paths = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*"))
    assert rel_paths == ["deps.sh", "helper.py", "sub", "sub/nested.py"]
    assert stat.S_IMODE(dst.stat().st_mode) == 0o755
    assert stat.S_IMODE((dst / "sub").stat().st_mode) == 0o755
    assert stat.S_IMODE((dst / "deps.sh").stat().st_mode) == 0o755
    assert stat.S_IMODE((dst / "helper.py").stat().st_mode) == 0o644
    assert stat.S_IMODE((dst / "sub/nested.py").stat().st_mode) == 0o644
    for file_rel in ("deps.sh", "helper.py", "sub/nested.py"):
        assert int((dst / file_rel).stat().st_mtime) == 0
