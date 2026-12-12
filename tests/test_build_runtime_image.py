import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


BUILDER = Path(__file__).resolve().parents[1] / "scripts/build_runtime_image.py"


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "runtime repo"
    runtime = root / "runtimes/demo"
    runtime.mkdir(parents=True)
    (runtime / "pyproject.toml").write_text(
        """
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

[tool.modoforge.runtime.pytorch]
cuda = ["torch==2.6.0"]

[[tool.modoforge.runtime.images]]
profile = "cpu"
platforms = ["linux/arm64"]
base = "example.org/python:3.12"

[[tool.modoforge.runtime.images]]
profile = "cuda"
cuda-tag = "cu124"
platforms = ["linux/amd64"]
base = "example.org/torch:cu124"
extras = ["inference"]
toolkit = { image = "example.org/toolkit:12.4", source = "/usr/local/cuda-12.4" }
""",
        encoding="utf-8",
    )
    return root


def dry_run(repo, profile, *args, check=True):
    return subprocess.run(
        [sys.executable, str(BUILDER), "--repo", str(repo), "--runtime", "demo",
         "--profile", profile, "--dry-run", *args],
        check=check, capture_output=True, text=True,
    )


def test_cpu_uses_named_context_and_loads_by_default(repo):
    command = shlex.split(dry_run(repo, "cpu").stdout)
    assert command[command.index("--platform") + 1] == "linux/arm64"
    contexts = [command[i + 1] for i, value in enumerate(command) if value == "--build-context"]
    assert f"runtime_common={BUILDER.parents[1]}" in contexts
    assert any(item.startswith("deps_input=") for item in contexts)
    assert any(item.startswith("app_input=") for item in contexts)
    assert command[-1] == str(repo / "runtimes/demo")
    assert "--load" in command
    assert "RUNTIME_CUDA_TAG=cpu" in command


def test_cuda_uses_toolkit_and_rejects_local_only_cuda_tag(repo):
    command = shlex.split(dry_run(repo, "cuda", "--no-load", "--target", "deps").stdout)
    assert command[command.index("--file") + 1].endswith("runtime-cuda-toolkit.dockerfile")
    assert command[command.index("--target") + 1] == "deps"
    assert "CUDA_TOOLKIT_IMAGE=example.org/toolkit:12.4" in command
    assert "CUDA_TOOLKIT_SOURCE=/usr/local/cuda-12.4" in command
    assert "RUNTIME_PYTORCH_PINS=torch==2.6.0" in command
    assert "--output=type=cacheonly" in command
    deps_dir = Path(
        next(
            command[i + 1].split("=", 1)[1]
            for i, value in enumerate(command)
            if value == "--build-context" and command[i + 1].startswith("deps_input=")
        )
    )
    assert (deps_dir / "requirements.txt").read_text(encoding="utf-8").splitlines() == ["numpy"]
    invalid = dry_run(repo, "cuda", "--cuda-tag", "cu128", check=False)
    assert invalid.returncode != 0
    assert "no unique image variant" in invalid.stderr


def test_build_can_push_two_tags(repo):
    tags = ["example.org/demo:cpu", "example.org/demo:3.12"]
    command = shlex.split(dry_run(repo, "cpu", "--push", "--tag", tags[0], "--tag", tags[1]).stdout)
    assert [command[i + 1] for i, value in enumerate(command) if value == "--tag"] == tags
    assert "--push" in command
    assert "--load" not in command


def test_image_empty_extras_overrides_profile_extras(repo):
    pyproject = repo / "runtimes/demo/pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8")
        .replace('[tool.modoforge.runtime.pytorch]', '[tool.modoforge.runtime.extras]\ncuda = ["inference"]\n\n[tool.modoforge.runtime.pytorch]')
        .replace('extras = ["inference"]', 'extras = []'),
        encoding="utf-8",
    )
    command = shlex.split(dry_run(repo, "cuda", "--no-load").stdout)
    deps_dir = Path(
        next(
            command[i + 1].split("=", 1)[1]
            for i, value in enumerate(command)
            if value == "--build-context" and command[i + 1].startswith("deps_input=")
        )
    )
    assert (deps_dir / "requirements.txt").read_text(encoding="utf-8") == ""


def output_tags(command):
    return [command[i + 1] for i, token in enumerate(command) if token == "--tag"]


def test_default_cuda_and_cpu_tags(repo):
    command = shlex.split(dry_run(repo, "cuda", "--push").stdout)
    assert output_tags(command) == ["ghcr.io/modoforge/demo-runtime:cuda", "ghcr.io/modoforge/demo-runtime:cu124"]
    assert "RUNTIME_PROFILE=cuda" in command
    assert "RUNTIME_CUDA_TAG=cu124" in command
    assert output_tags(shlex.split(dry_run(repo, "cpu").stdout)) == ["ghcr.io/modoforge/demo-runtime:cpu"]
    explicit = dry_run(repo, "cuda", "--tag", "local/smoke")
    assert output_tags(shlex.split(explicit.stdout)) == ["local/smoke"]


def test_omitted_image_cuda_tag_only_publishes_profile(repo):
    path = repo / "runtimes/demo/pyproject.toml"
    path.write_text(path.read_text().replace('cuda-tag = "cu124"', ''))
    command = shlex.split(dry_run(repo, "cuda", "--include-base-tag").stdout)
    assert output_tags(command) == ["ghcr.io/modoforge/demo-runtime:cuda"]
    assert "RUNTIME_CUDA_TAG=cu124" in command


def test_cuda_alias_is_platform_specific_and_not_overwritten(repo):
    path = repo / "runtimes/demo/pyproject.toml"
    with path.open("a", encoding="utf-8") as stream:
        stream.write("""
[[tool.modoforge.runtime.images]]
profile = "cuda"
cuda-tag = "cu128"
platforms = ["linux/amd64", "linux/arm64"]
base = "example.org/torch:torch2.7-cu128"
""")
    prefix = "registry.example.org:5000/team/demo-runtime"

    def tags(platform, *extra):
        result = dry_run(repo, "cuda", "--platform", platform, "--repository", "registry.example.org:5000/team", *extra)
        return output_tags(shlex.split(result.stdout))

    assert tags("linux/amd64") == [f"{prefix}:cuda", f"{prefix}:cu124"]
    assert tags("linux/amd64", "--cuda-tag", "cu128") == [f"{prefix}:cu128"]
    assert tags("linux/arm64", "--include-base-tag") == [
        f"{prefix}:cuda", f"{prefix}:cu128", f"{prefix}:torch2.7-cu128",
    ]


def test_shared_builder_forwards_mirror_settings(repo, monkeypatch):
    monkeypatch.setenv("MODOFORGE_USE_CHINA_MIRRORS", "1")
    monkeypatch.setenv("MODOFORGE_GITHUB_MIRROR", "https://proxy.example/")
    command = shlex.split(dry_run(repo, "cuda").stdout)
    arguments = [command[i + 1] for i, token in enumerate(command) if token == "--build-arg"]
    assert "MODOFORGE_USE_CHINA_MIRRORS=1" in arguments
    assert "MODOFORGE_GITHUB_MIRROR=https://proxy.example/" in arguments


def test_deps_defaults_to_untagged_cache(repo):
    for extra in ([], ["--no-load"]):
        command = shlex.split(dry_run(repo, "cuda", "--target", "deps", *extra).stdout)
        assert "--output=type=cacheonly" in command
        assert "--load" not in command and "--push" not in command
        assert not output_tags(command)
    assert dry_run(repo, "cpu", "--target", "deps", "--tag", "local/deps", check=False).returncode


@pytest.mark.parametrize("output", ["--load", "--push"])
def test_deps_exports_have_separate_auto_tags(repo, output):
    args = ["--target", "deps", "--repository", "local", "--include-base-tag", output]
    for profile, aliases in (("cpu", ["cpu", "3.12"]), ("cuda", ["cuda", "cu124"])):
        command = shlex.split(dry_run(repo, profile, *args).stdout)
        assert output in command
        assert output_tags(command) == [f"local/demo-runtime:deps-{alias}" for alias in aliases]
    custom = dry_run(repo, "cpu", *args, "--tag", "local/demo:custom")
    assert output_tags(shlex.split(custom.stdout)) == ["local/demo:custom"]


@pytest.fixture
def multi_cpu(repo):
    path = repo / "runtimes/demo/pyproject.toml"
    path.write_text(path.read_text().replace(
        'platforms = ["linux/arm64"]', 'platforms = ["linux/arm64", "linux/amd64"]',
    ))
    return repo


def target_platform(command):
    assert command.count("--platform") == 1
    return command[command.index("--platform") + 1]


def test_release_load_selects_all_platforms_without_pushing(multi_cpu):
    info = multi_cpu / "image-info.json"
    options = ["--load-for-publish", "--repository", "local", "--include-base-tag", "--image-info", str(info)]
    partial = dry_run(multi_cpu, "cpu", *options, "--platform", "linux/amd64", check=False)
    assert partial.returncode != 0 and "refusing partial push" in partial.stderr
    assert not info.exists()

    command = shlex.split(dry_run(multi_cpu, "cpu", *options).stdout)
    assert "--load" in command and "--push" not in command
    assert target_platform(command) == "linux/amd64,linux/arm64"
    assert json.loads(info.read_text()) == {
        "runtime": "demo",
        "platforms": ["linux/amd64", "linux/arm64"],
        "tags": ["local/demo-runtime:cpu", "local/demo-runtime:3.12"],
    }


def test_image_verification_requires_all_providers_on_each_platform(multi_cpu, monkeypatch):
    info = multi_cpu / "image-info.json"
    dry_run(multi_cpu, "cpu", "--load-for-publish", "--image-info", str(info))
    manifests = multi_cpu / "runtimes/demo/manifests"
    manifests.mkdir()
    for name in ("first", "second"):
        (manifests / f"kind-{name}.json").write_text(json.dumps({"provider": name}))
    docker = multi_cpu / "docker"
    docker.write_text("""#!/bin/sh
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
""")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(multi_cpu))
    verifier = BUILDER.parents[1] / ".github/actions/verify-runtime-image/verify.py"
    for report, success in (("", False), ("  second: MISSING", False), ("  second: OK", True)):
        monkeypatch.setenv("ARM_REPORT", report)
        result = subprocess.run([sys.executable, verifier, info], cwd=multi_cpu, capture_output=True, text=True)
        assert (result.returncode == 0) == success, result.stderr
        assert "linux/amd64" in result.stdout and "linux/arm64" in result.stdout


def test_multiplatform_push_uses_one_build_and_preserves_local_modes(multi_cpu):
    for options, output in (
        ([], "--load"), (["--load"], "--load"),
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
        assert "--push" in command and "--load" not in command
        assert output_tags(command) == [f"ghcr.io/modoforge/demo-runtime:{prefix}{tag}" for tag in ("cpu", "3.12")]


@pytest.mark.parametrize("options", [
    [], ["--target", "deps"], ["--tag", "registry.example.org:5000/team/demo-runtime:cpu"],
    ["--tag", "local/demo:test", "--tag", "local/demo:3.12"], ["--tag", "local/demo:deps-cpu"],
])
def test_refuse_partial_shared_tag_before_staging(multi_cpu, options):
    result = dry_run(multi_cpu, "cpu", "--push", "--platform", "linux/amd64", *options, check=False)
    assert result.returncode != 0 and "refusing partial push" in result.stderr
    assert not (multi_cpu / ".build-staging").exists()


def test_single_platform_push_allowed_for_test_tag_or_single_platform_variant(multi_cpu):
    tag = "registry.example.org:5000/team/demo-runtime:test-arm64"
    result = dry_run(multi_cpu, "cpu", "--push", "--platform", "linux/arm64", "--tag", tag)
    command = shlex.split(result.stdout)
    assert target_platform(command) == "linux/arm64"
    assert output_tags(command) == [tag]
    command = shlex.split(dry_run(multi_cpu, "cuda", "--push", "--platform", "linux/amd64").stdout)
    assert target_platform(command) == "linux/amd64"
    assert output_tags(command) == ["ghcr.io/modoforge/demo-runtime:cuda", "ghcr.io/modoforge/demo-runtime:cu124"]


@pytest.mark.parametrize("change", ["base", "extras", "toolkit", "cuda-tag"])
def test_push_checks_compatibility_across_separate_platform_entries(repo, change):
    path = repo / "runtimes/demo/pyproject.toml"
    text = path.read_text()
    arm = text[text.rindex("[[tool.modoforge.runtime.images]]"):].replace("linux/amd64", "linux/arm64")
    path.write_text(text + arm)
    command = shlex.split(dry_run(repo, "cuda", "--push").stdout)
    assert target_platform(command) == "linux/amd64,linux/arm64"
    replacement = {
        "base": 'base = "example.org/torch:other"',
        "extras": "extras = []",
        "toolkit": 'toolkit = {image = "example.org/toolkit:other", source = "/usr/local/cuda"}',
        "cuda-tag": 'cuda-tag = "cu128"',
    }[change]
    path.write_text(text + "\n".join(replacement if line.startswith(change + " =") else line
                                     for line in arm.splitlines()))
    bad = dry_run(repo, "cuda", "--push", check=False)
    assert bad.returncode != 0 and "different image configurations" in bad.stderr
    assert dry_run(repo, "cuda", "--platform", "linux/arm64").returncode == 0
    if change == "cuda-tag":
        partial = dry_run(repo, "cuda", "--cuda-tag", "cu124", "--push", check=False)
        assert partial.returncode != 0 and "refusing partial push" in partial.stderr
