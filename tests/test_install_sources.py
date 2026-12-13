"""Exercise the source installer in image and local modes against offline Git repositories."""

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
    (repo / "version").write_text("branch-v1")
    git(repo, "commit", "-qam", "branch commit")
    git(repo, "branch", "feature")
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
        assert not (tmp_path / "checkout").exists()
        return
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "shallow").read_text().strip() == ("true" if mode in ("sha", "tag") else "false")
    assert ("retrying with git clone" in result.stderr) == (mode == "reject")
    checkout = tmp_path / "checkout"
    assert (checkout / "version").read_text() == "pinned"
    assert (checkout / "nested/version").read_text() == "pinned"
    assert not list(checkout.rglob(".git"))


@pytest.mark.parametrize("mode", ["sha", "tag", "branch", "reject", "reject-branch", "full", "missing"])
def test_local_checkout_fresh(tmp_path, upstream, mode):
    url, revision = upstream
    ref = {
        "tag": "v1",
        "branch": "feature",
        "reject-branch": "feature",
        "missing": "unknown-tag",
    }.get(mode, revision)
    shallow = "false" if mode == "full" else "true"
    result = subprocess.run(
        ["bash", "-euc", """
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
        """, "test", str(COMMON), url, ref, shallow, mode],
        cwd=tmp_path, capture_output=True, text=True,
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
    assert (checkout / "version").read_text() == expected_version
    assert (checkout / "nested/version").read_text() == "pinned"


def test_local_checkout_rerun_offline_sha_and_preserves_full_history(tmp_path, upstream):
    url, revision = upstream
    parent = tmp_path / "parent"
    head_sha = git(parent, "rev-parse", "HEAD")

    # 1. Fresh shallow checkout of pinned SHA, then go offline and re-run: succeeds without network.
    result = subprocess.run(
        ["bash", "-euc", """
        source "$1"
        INSTALL_MODE=local
        installer_checkout_source "$2" checkout "$3" true true
        git -C checkout remote set-url origin "file:///nonexistent/repo.git"
        git -C checkout/nested remote set-url origin "file:///nonexistent/child.git"
        installer_checkout_source "$2" checkout "$3" true true
        """, "test", str(COMMON), url, revision],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "source already present:" in result.stdout
    assert (tmp_path / "checkout/version").read_text() == "pinned"
    assert (tmp_path / "checkout/nested/version").read_text() == "pinned"

    # 2. Existing full repository upgraded with shallow=true keeps its full history.
    full = tmp_path / "full-checkout"
    result_full = subprocess.run(
        ["bash", "-euc", """
        source "$1"
        INSTALL_MODE=local
        installer_checkout_source "$2" "$3" "$4" false false
        installer_checkout_source "$2" "$3" "$5" false true
        """, "test", str(COMMON), url, str(full), revision, head_sha],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result_full.returncode == 0, result_full.stderr
    assert git(full, "rev-parse", "--is-shallow-repository") == "false"
    assert (full / "version").read_text() == "newer"


def test_local_checkout_existing_shallow_unshallow_fallback_and_branch_update(tmp_path, upstream):
    url, pinned_sha = upstream
    parent = tmp_path / "parent"
    head_sha = git(parent, "rev-parse", "HEAD")

    # Existing depth-1 shallow repo at HEAD switches back to older pinned_sha when mirror rejects direct SHA fetch.
    result = subprocess.run(
        ["bash", "-euc", """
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
        """, "test", str(COMMON), url, head_sha, pinned_sha],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "retrying with git fetch origin" in result.stderr
    assert (tmp_path / "checkout/version").read_text() == "pinned"
    assert git(tmp_path / "checkout", "rev-parse", "--is-shallow-repository") == "false"

    # Branch ref advances upstream -> re-running checks out the updated branch tip rather than stale local refs.
    branch_dir = tmp_path / "branch-checkout"
    res1 = subprocess.run(
        ["bash", "-euc", 'source "$1"; INSTALL_MODE=local; installer_checkout_source "$2" "$3" feature false true',
         "test", str(COMMON), url, str(branch_dir)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert res1.returncode == 0, res1.stderr
    assert (branch_dir / "version").read_text() == "branch-v1"

    git(parent, "checkout", "feature")
    (parent / "version").write_text("branch-v2")
    git(parent, "commit", "-qam", "advance feature")

    res2 = subprocess.run(
        ["bash", "-euc", 'source "$1"; INSTALL_MODE=local; installer_checkout_source "$2" "$3" feature false true',
         "test", str(COMMON), url, str(branch_dir)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert res2.returncode == 0, res2.stderr
    assert (branch_dir / "version").read_text() == "branch-v2"


def test_local_checkout_rejects_non_git_target(tmp_path, upstream):
    url, revision = upstream
    target = tmp_path / "existing"
    target.mkdir()
    (target / "keep.txt").write_text("user-data")
    result = subprocess.run(
        ["bash", "-euc", 'source "$1"; INSTALL_MODE=local; installer_checkout_source "$2" "$3" "$4" false true',
         "test", str(COMMON), url, str(target), revision],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 64
    assert "not a git checkout" in result.stderr
    assert (target / "keep.txt").read_text() == "user-data"
