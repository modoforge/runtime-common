"""Exercise the source installer in image and local modes against offline Git repositories."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from _install_fixtures import COMMON_ROOT

COMMON = COMMON_ROOT / "scripts/install/deps/common.sh"


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _run_bash(cwd: Path, script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-euc", script, "test", str(COMMON), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def upstream(tmp_path: Path, monkeypatch) -> tuple[str, str]:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    for name in ("child", "parent"):
        repo = tmp_path / name
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "config", "user.name", "Installer test")
        git(repo, "config", "user.email", "test@example.com")
        (repo / "version").write_text("pinned", encoding="utf-8")
        if name == "parent":
            git(repo, "submodule", "add", (tmp_path / "child").as_uri(), "nested")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "pinned")
    revision = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-a", "v1", "-m", "pinned release")
    (repo / "version").write_text("branch-v1", encoding="utf-8")
    git(repo, "commit", "-qam", "branch commit")
    git(repo, "branch", "feature")
    (repo / "version").write_text("newer", encoding="utf-8")
    git(repo, "commit", "-qam", "new head")
    return repo.as_uri(), revision


@pytest.mark.parametrize("mode", ["sha", "tag", "reject", "full", "missing"])
def test_image_checkout(tmp_path: Path, upstream: tuple[str, str], mode: str) -> None:
    url, revision = upstream
    ref = {"tag": "v1", "missing": "unknown-tag"}.get(mode, revision)
    shallow = "false" if mode == "full" else "true"
    result = _run_bash(
        tmp_path,
        """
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
        """,
        url, ref, shallow, mode,
    )
    if mode == "missing":
        assert result.returncode != 0
        assert not (tmp_path / "checkout").exists()
        return
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "shallow").read_text(encoding="utf-8").strip() == ("true" if mode in ("sha", "tag") else "false")
    assert ("retrying with git clone" in result.stderr) == (mode == "reject")
    checkout = tmp_path / "checkout"
    assert (checkout / "version").read_text(encoding="utf-8") == "pinned"
    assert (checkout / "nested/version").read_text(encoding="utf-8") == "pinned"
    assert not list(checkout.rglob(".git"))


@pytest.mark.parametrize("mode", ["sha", "tag", "branch", "reject", "reject-branch", "full", "missing"])
def test_local_checkout_fresh(tmp_path: Path, upstream: tuple[str, str], mode: str) -> None:
    url, revision = upstream
    ref = {
        "tag": "v1",
        "branch": "feature",
        "reject-branch": "feature",
        "missing": "unknown-tag",
    }.get(mode, revision)
    shallow = "false" if mode == "full" else "true"
    result = _run_bash(
        tmp_path,
        """
        source "$1"
        INSTALL_MODE=local
        mode="$5"
        git() {
            if [[ "$*" == *"fetch --depth 1"* && ( "$mode" == reject || "$mode" == reject-branch ) ]]; then
                return 42
            fi
            command git "$@"
        }
        installer_checkout_source "$2" checkout "$3" true "$4"
        """,
        url, ref, shallow, mode,
    )
    checkout = tmp_path / "checkout"
    if mode == "missing":
        assert result.returncode != 0
        assert not checkout.exists()
        return
    assert result.returncode == 0, result.stderr
    assert (checkout / ".git").is_dir()
    expected_shallow = "true" if mode in ("sha", "tag", "branch") else "false"
    assert git(checkout, "rev-parse", "--is-shallow-repository") == expected_shallow
    assert ("retrying with git clone" in result.stderr) == mode.startswith("reject")
    expected_version = "branch-v1" if "branch" in mode else "pinned"
    assert (checkout / "version").read_text(encoding="utf-8") == expected_version
    assert (checkout / "nested/version").read_text(encoding="utf-8") == "pinned"


def test_local_checkout_rerun_offline_sha_and_preserves_full_history(tmp_path: Path, upstream: tuple[str, str]) -> None:
    url, revision = upstream
    parent = tmp_path / "parent"
    head_sha = git(parent, "rev-parse", "HEAD")

    result = _run_bash(
        tmp_path,
        """
        source "$1"
        INSTALL_MODE=local
        installer_checkout_source "$2" checkout "$3" true true
        git -C checkout remote set-url origin "file:///nonexistent/repo.git"
        git -C checkout/nested remote set-url origin "file:///nonexistent/child.git"
        installer_checkout_source "$2" checkout "$3" true true
        """,
        url, revision,
    )
    assert result.returncode == 0, result.stderr
    assert "source already present:" in result.stdout
    assert (tmp_path / "checkout/version").read_text(encoding="utf-8") == "pinned"
    assert (tmp_path / "checkout/nested/version").read_text(encoding="utf-8") == "pinned"

    full = tmp_path / "full-checkout"
    result_full = _run_bash(
        tmp_path,
        """
        source "$1"
        INSTALL_MODE=local
        installer_checkout_source "$2" "$3" "$4" false false
        installer_checkout_source "$2" "$3" "$5" false true
        """,
        url, str(full), revision, head_sha,
    )
    assert result_full.returncode == 0, result_full.stderr
    assert git(full, "rev-parse", "--is-shallow-repository") == "false"
    assert (full / "version").read_text(encoding="utf-8") == "newer"


def test_local_checkout_existing_shallow_unshallow_fallback_and_branch_update(tmp_path: Path, upstream: tuple[str, str]) -> None:
    url, pinned_sha = upstream
    parent = tmp_path / "parent"
    head_sha = git(parent, "rev-parse", "HEAD")

    result = _run_bash(
        tmp_path,
        """
        source "$1"
        INSTALL_MODE=local
        reject_sha="$4"
        installer_checkout_source "$2" checkout "$3" false true
        git() {
            if [[ "$*" == *"fetch --depth 1 origin ${reject_sha}"* ]]; then
                return 42
            fi
            command git "$@"
        }
        installer_checkout_source "$2" checkout "$4" false true
        """,
        url, head_sha, pinned_sha,
    )
    assert result.returncode == 0, result.stderr
    assert "retrying with git fetch origin" in result.stderr
    assert (tmp_path / "checkout/version").read_text(encoding="utf-8") == "pinned"
    assert git(tmp_path / "checkout", "rev-parse", "--is-shallow-repository") == "false"

    branch_dir = tmp_path / "branch-checkout"
    res1 = _run_bash(
        tmp_path,
        'source "$1"; INSTALL_MODE=local; installer_checkout_source "$2" "$3" feature false true',
        url, str(branch_dir),
    )
    assert res1.returncode == 0, res1.stderr
    assert (branch_dir / "version").read_text(encoding="utf-8") == "branch-v1"

    git(parent, "checkout", "feature")
    (parent / "version").write_text("branch-v2", encoding="utf-8")
    git(parent, "commit", "-qam", "advance feature")

    res2 = _run_bash(
        tmp_path,
        'source "$1"; INSTALL_MODE=local; installer_checkout_source "$2" "$3" feature false true',
        url, str(branch_dir),
    )
    assert res2.returncode == 0, res2.stderr
    assert (branch_dir / "version").read_text(encoding="utf-8") == "branch-v2"


def test_local_checkout_rejects_non_git_target(tmp_path: Path, upstream: tuple[str, str]) -> None:
    url, revision = upstream
    target = tmp_path / "existing"
    target.mkdir()
    (target / "keep.txt").write_text("user-data", encoding="utf-8")
    result = _run_bash(
        tmp_path,
        'source "$1"; INSTALL_MODE=local; installer_checkout_source "$2" "$3" "$4" false true',
        url, str(target), revision,
    )
    assert result.returncode == 64
    assert "not a git checkout" in result.stderr
    assert (target / "keep.txt").read_text(encoding="utf-8") == "user-data"
