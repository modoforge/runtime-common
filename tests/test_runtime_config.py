"""Contract tests for ``scripts/runtime_config.py`` schema and profile resolution."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

from _install_fixtures import COMMON_ROOT

CONFIG_SCRIPT = COMMON_ROOT / "scripts/runtime_config.py"


def _render_config(
    *,
    optional_deps: dict[str, list[str]] | None = None,
    default_python: str = "3.12",
    profiles: list[str] | None = None,
    default_cuda_tag: str = "cu128",
    pytorch_default: list[str] | None = None,
    extras_table: dict[str, list[str]] | None = None,
    image_extras: list[str] | None = None,
    extra_runtime_lines: list[str] | None = None,
    extra_sections: str = "",
) -> str:
    opt_deps = {"inference": ["numpy"]} if optional_deps is None else optional_deps
    opt_lines = "\n".join(f"{k} = {json.dumps(v)}" for k, v in opt_deps.items())
    extras = {"cuda": ["inference"]} if extras_table is None else extras_table
    extras_lines = "\n".join(f"{k} = {json.dumps(v)}" for k, v in extras.items())
    runtime_extra = "\n".join(extra_runtime_lines or ())
    if runtime_extra:
        runtime_extra = "\n" + runtime_extra
    return f"""\
[project]
name = "modoforge-demo-runtime"
requires-python = ">=3.10,<3.13"
dependencies = ["torch==2.8.0"]

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"

[project.optional-dependencies]
{opt_lines}

[tool.modoforge.runtime]
schema-version = 1
default-python = "{default_python}"
profiles = {json.dumps(["cpu", "cuda"] if profiles is None else profiles)}{runtime_extra}

[tool.modoforge.runtime.platforms]
cuda = ["linux/amd64"]

[tool.modoforge.runtime.cuda]
profiles = ["cuda"]
tags = ["cu126", "cu128"]
default-tag = "{default_cuda_tag}"

[tool.modoforge.runtime.pytorch]
default = {json.dumps(["torch"] if pytorch_default is None else pytorch_default)}
cu128 = ["torch", "torchaudio==2.8.0"]

[tool.modoforge.runtime.extras]
{extras_lines}

[[tool.modoforge.runtime.images]]
profile = "cuda"
cuda-tag = "cu128"
platforms = ["linux/amd64"]
base = "example.org/runtime-base:torch2.8.0-cu128"
extras = {json.dumps(["inference"] if image_extras is None else image_extras)}
{extra_sections}"""


@pytest.fixture(scope="module")
def config_reader() -> dict[str, object]:
    return runpy.run_path(str(CONFIG_SCRIPT))


def test_profile_uses_shared_range_and_selects_cuda_specific_pins(tmp_path: Path, config_reader) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(_render_config(), encoding="utf-8")
    config = config_reader["read_config"](path)
    config_reader["select_profile"](config, "cuda", "", "linux/amd64")
    assert config["requires-python"] == ">=3.10,<3.13"
    assert config["cuda-tag"] == "cu128"
    assert config["pytorch-pins"] == ["torch==2.8.0", "torchaudio==2.8.0"]
    assert config["extras-suffix"] == "[inference]"
    with pytest.raises(ValueError, match="requires linux/amd64"):
        config_reader["select_profile"](config, "cuda", "", "darwin/arm64")


def test_profile_combines_cuda_tag_extras(tmp_path: Path, config_reader) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(
        _render_config(
            optional_deps={"inference": ["numpy"], "accelerator": ["packaging"]},
            extras_table={"cuda": ["inference"], "cu128": ["inference", "accelerator"]},
        ),
        encoding="utf-8",
    )
    config = config_reader["read_config"](path)
    config_reader["select_profile"](config, "cuda", "cu128", "linux/amd64")
    assert config["selected-extras"] == ["inference", "accelerator"]
    config_reader["select_profile"](config, "cuda", "cu126", "linux/amd64")
    assert config["selected-extras"] == ["inference"]


def test_image_variant_allows_empty_extras_override(tmp_path: Path, config_reader) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(_render_config(image_extras=[]), encoding="utf-8")
    config = config_reader["read_config"](path)
    assert config["images"][0]["extras"] == []


def test_constraints_and_apt_schema_validation(tmp_path: Path, config_reader) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(
        _render_config(
            extra_runtime_lines=['constraints = ["tensorboard<2.21"]'],
            extra_sections='\n[tool.modoforge.runtime.apt]\nruntime = ["libgomp1"]\nbuild = ["build-essential"]\n',
        ),
        encoding="utf-8",
    )
    config = config_reader["read_config"](path)
    assert config["constraints"] == ["tensorboard<2.21"]
    assert config["apt"] == {"runtime": ["libgomp1"], "build": ["build-essential"]}

    path.write_text(
        _render_config(
            extra_runtime_lines=['constraints = ["tensorboard<2.21"]'],
            extra_sections='\n[tool.modoforge.runtime.apt]\nruntime = ["BAD_PKG!"]\nbuild = ["build-essential"]\n',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid entry in apt.runtime"):
        config_reader["read_config"](path)


def test_config_rejects_legacy_install_files(tmp_path: Path, config_reader) -> None:
    runtime_dir = tmp_path / "runtimes" / "demo"
    runtime_dir.mkdir(parents=True)
    pyproject = runtime_dir / "pyproject.toml"
    pyproject.write_text(_render_config(), encoding="utf-8")

    (runtime_dir / "constraints.txt").write_text("numpy<2.3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="standalone constraints.txt is forbidden"):
        config_reader["read_config"](pyproject)
    (runtime_dir / "constraints.txt").unlink()

    (runtime_dir / "scripts").mkdir()
    (runtime_dir / "scripts" / "image-install-hook.sh").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="image-install-hook.sh is forbidden"):
        config_reader["read_config"](pyproject)
    (runtime_dir / "scripts" / "image-install-hook.sh").unlink()

    (runtime_dir / "scripts" / "install.sh").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="legacy scripts/install.sh is forbidden"):
        config_reader["read_config"](pyproject)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"profiles": ["cpu", "cuda", "cu128"]}, "cuda.tags"),
        ({"default_python": "3.13"}, "falls outside"),
        ({"default_cuda_tag": "cu130"}, "must belong"),
        ({"image_extras": ["missing"]}, "unknown image extra"),
        ({"pytorch_default": ["torch==2.9.0"]}, "reference its name"),
    ],
)
def test_config_rejects_conflicting_declarations(tmp_path: Path, config_reader, overrides: dict, error: str) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(_render_config(**overrides), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        config_reader["read_config"](path)


@pytest.mark.parametrize(("field", "pattern"), [
    ('image-repository = "example/demo"', "unknown runtime keys: image-repository"),
    ('home-env = "PATH"', "invalid home-env"),
    ('core-dependencies = ["torch==2"]', "invalid entry in core-dependencies"),
    ('models.download-dirs = ["../escape"]', "models.download-dirs must stay inside the model directory"),
    ("models.unknown = true", "unknown models keys: unknown"),
])
def test_invalid_runtime_metadata(tmp_path: Path, config_reader, field: str, pattern: str) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(_render_config(extra_runtime_lines=[field]), encoding="utf-8")
    with pytest.raises(ValueError, match=pattern):
        config_reader["read_config"](path)
