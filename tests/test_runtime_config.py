import runpy
from pathlib import Path

import pytest


CONFIG_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/runtime_config.py"
CONFIG = """
[project]
name = "modoforge-demo-runtime"
requires-python = ">=3.10,<3.13"
dependencies = ["torch==2.8.0"]

[project.scripts]
modoforge-demo-runtime = "modoforge_demo_runtime.cli:main"

[project.optional-dependencies]
inference = ["numpy"]

[tool.modoforge.runtime]
schema-version = 1
default-python = "3.12"
profiles = ["cpu", "cuda"]

[tool.modoforge.runtime.platforms]
cuda = ["linux/amd64"]

[tool.modoforge.runtime.cuda]
profiles = ["cuda"]
tags = ["cu126", "cu128"]
default-tag = "cu128"

[tool.modoforge.runtime.pytorch]
default = ["torch"]
cu128 = ["torch", "torchaudio==2.8.0"]

[tool.modoforge.runtime.extras]
cuda = ["inference"]

[[tool.modoforge.runtime.images]]
profile = "cuda"
cuda-tag = "cu128"
platforms = ["linux/amd64"]
base = "example.org/runtime-base:torch2.8.0-cu128"
extras = ["inference"]
"""


@pytest.fixture(scope="module")
def config_reader():
    return runpy.run_path(str(CONFIG_SCRIPT))


def test_profile_uses_shared_range_and_selects_cuda_specific_pins(tmp_path, config_reader):
    path = tmp_path / "pyproject.toml"
    path.write_text(CONFIG, encoding="utf-8")
    config = config_reader["read_config"](path)
    config_reader["select_profile"](config, "cuda", "", "linux/amd64")
    assert config["requires-python"] == ">=3.10,<3.13"
    assert config["cuda-tag"] == "cu128"
    assert config["pytorch-pins"] == ["torch==2.8.0", "torchaudio==2.8.0"]
    assert config["extras-suffix"] == "[inference]"
    with pytest.raises(ValueError, match="requires linux/amd64"):
        config_reader["select_profile"](config, "cuda", "", "darwin/arm64")


def test_profile_combines_cuda_tag_extras(tmp_path, config_reader):
    path = tmp_path / "pyproject.toml"
    path.write_text(
        CONFIG.replace('inference = ["numpy"]', 'inference = ["numpy"]\naccelerator = ["packaging"]')
        .replace('cuda = ["inference"]', 'cuda = ["inference"]\ncu128 = ["inference", "accelerator"]'),
        encoding="utf-8",
    )
    config = config_reader["read_config"](path)
    config_reader["select_profile"](config, "cuda", "cu128", "linux/amd64")
    assert config["selected-extras"] == ["inference", "accelerator"]
    config_reader["select_profile"](config, "cuda", "cu126", "linux/amd64")
    assert config["selected-extras"] == ["inference"]


def test_image_variant_allows_empty_extras_override(tmp_path, config_reader):
    path = tmp_path / "pyproject.toml"
    path.write_text(CONFIG.replace('extras = ["inference"]', "extras = []"), encoding="utf-8")
    config = config_reader["read_config"](path)
    assert config["images"][0]["extras"] == []


def test_constraints_and_apt_schema_validation(tmp_path, config_reader):
    path = tmp_path / "pyproject.toml"
    extended = CONFIG + '\n[tool.modoforge.runtime.apt]\nruntime = ["libgomp1"]\nbuild = ["build-essential"]\n'
    extended = extended.replace('profiles = ["cpu", "cuda"]', 'profiles = ["cpu", "cuda"]\nconstraints = ["tensorboard<2.21"]')
    path.write_text(extended, encoding="utf-8")
    config = config_reader["read_config"](path)
    assert config["constraints"] == ["tensorboard<2.21"]
    assert config["apt"] == {"runtime": ["libgomp1"], "build": ["build-essential"]}

    bad_apt = extended.replace('"libgomp1"', '"BAD_PKG!"')
    path.write_text(bad_apt, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid entry in apt.runtime"):
        config_reader["read_config"](path)


def test_config_rejects_legacy_install_files(tmp_path, config_reader):
    runtime_dir = tmp_path / "runtimes" / "demo"
    runtime_dir.mkdir(parents=True)
    pyproject = runtime_dir / "pyproject.toml"
    pyproject.write_text(CONFIG, encoding="utf-8")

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
    ("before", "after", "error"),
    [
        ('profiles = ["cpu", "cuda"]', 'profiles = ["cpu", "cuda", "cu128"]', "cuda.tags"),
        ('default-python = "3.12"', 'default-python = "3.13"', "falls outside"),
        ('default-tag = "cu128"', 'default-tag = "cu130"', "must belong"),
        ('extras = ["inference"]', 'extras = ["missing"]', "unknown image extra"),
        ('default = ["torch"]', 'default = ["torch==2.9.0"]', "reference its name"),
    ],
)
def test_config_rejects_conflicting_declarations(tmp_path, config_reader, before, after, error):
    path = tmp_path / "pyproject.toml"
    path.write_text(CONFIG.replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        config_reader["read_config"](path)


@pytest.mark.parametrize("field", [
    'image-repository = "example/demo"',
    'home-env = "PATH"', 'core-dependencies = ["torch==2"]',
    'models.download-dirs = ["../escape"]', 'models.unknown = true',
])
def test_invalid_runtime_metadata(tmp_path, config_reader, field):
    path = tmp_path / "pyproject.toml"
    path.write_text(CONFIG.replace("schema-version = 1", "schema-version = 1\n" + field), encoding="utf-8")
    with pytest.raises(ValueError):
        config_reader["read_config"](path)
