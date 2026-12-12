"""Exercise the image source installer against offline Git repositories."""

import subprocess
from pathlib import Path

import pytest

COMMON = Path(__file__).resolve().parents[1] / "scripts/install/deps/common.sh"


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    for name in ("child", "parent"):
        repo = tmp_path / name
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "config", "user.name", "Installer test")
        git(repo, "config", "user.email", "test@example.com")
        (repo / "version").write_text("pinned")
        if name == "parent":
            git(repo, "submodule", "add", (tmp_path / "child").as_uri(), "nested")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "pinned")
    revision = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-a", "v1", "-m", "pinned release")
    (repo / "version").write_text("newer")
    git(repo, "commit", "-qam", "new head")
    return repo.as_uri(), revision


@pytest.mark.parametrize("mode", ["sha", "tag", "reject", "full", "missing"])
def test_image_checkout(tmp_path, upstream, mode):
    url, revision = upstream
    ref = {"tag": "v1", "missing": "unknown-tag"}.get(mode, revision)
    shallow = "false" if mode == "full" else "true"
    result = subprocess.run(
        ["bash", "-euc", """
        source "$1"
        INSTALL_MODE=image
        mode="$5"
        git() {
            if [[ "$*" == *"fetch --depth 1"* && "$mode" == reject ]]; then
                return 42
            fi
            if [[ "$*" == *"checkout --detach"* ]]; then
                command git -C checkout rev-parse --is-shallow-repository > shallow
            fi
            command git "$@"
        }
        installer_checkout_source "$2" checkout "$3" true "$4"
        """, "test", str(COMMON), url, ref, shallow, mode],
        cwd=tmp_path, capture_output=True, text=True,
    )
    if mode == "missing":
        assert result.returncode != 0
        return
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "shallow").read_text().strip() == ("true" if mode in ("sha", "tag") else "false")
    assert ("retrying with git clone" in result.stderr) == (mode == "reject")
    checkout = tmp_path / "checkout"
    assert (checkout / "version").read_text() == "pinned"
    assert (checkout / "nested/version").read_text() == "pinned"
    assert not list(checkout.rglob(".git"))
