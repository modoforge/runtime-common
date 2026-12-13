#!/usr/bin/env python3
"""Build a runtime image using the variant declared in its pyproject.toml."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from runtime_config import NAME, host_platform, read_config, select_profile  # noqa: E402

_DEPS_DIR = str(Path(__file__).resolve().parent / "install/deps")
if _DEPS_DIR not in sys.path:
    sys.path.insert(0, _DEPS_DIR)
from extract_deps import extract_metadata, write_deps_dir  # noqa: E402


def sync_directory_deterministic(source: Path, destination: Path) -> None:
    """Mirror a directory deterministically (sorted, no __pycache__, normalized mtime)."""
    destination.mkdir(parents=True, exist_ok=True)
    destination.chmod(0o755)
    expected: set[Path] = set()
    if source.is_dir():
        for src_file in sorted(source.rglob("*")):
            if (
                "__pycache__" in src_file.parts
                or src_file.name == ".DS_Store"
                or src_file.name.endswith("~")
                or src_file.suffix in (".pyc", ".pyo", ".swp", ".swo")
            ):
                continue
            rel = src_file.relative_to(source)
            dst = destination / rel
            if src_file.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
                dst.chmod(0o755)
                expected.add(dst)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = src_file.read_bytes()
            if not dst.exists() or dst.read_bytes() != data:
                dst.write_bytes(data)
            mode = 0o755 if (src_file.stat().st_mode & stat.S_IXUSR) else 0o644
            dst.chmod(mode)
            os.utime(dst, (0, 0))
            expected.add(dst)

    for existing in sorted(destination.rglob("*"), reverse=True):
        if existing not in expected:
            if existing.is_dir():
                shutil.rmtree(existing)
            else:
                existing.unlink()


def prepare_staging(
    repo: Path,
    runtime_dir: Path,
    config: dict,
    *,
    profile: str,
    cuda_tag: str,
    image_extras: list[str],
    staging_root: Path | None,
) -> tuple[Path, Path]:
    base = staging_root if staging_root is not None else (repo / ".build-staging")
    variant_key = f"{profile}-{cuda_tag or 'cpu'}"
    variant_dir = base / config["runtime"] / variant_key
    deps_input = variant_dir / "deps-input"
    app_input = variant_dir / "app-input"

    metadata = extract_metadata(
        runtime_dir / "pyproject.toml",
        profile=profile,
        cuda_tag=cuda_tag,
        extras_override=image_extras,
    )
    write_deps_dir(deps_input, metadata)
    sync_directory_deterministic(runtime_dir / "scripts/install/deps", deps_input / "hooks")
    sync_directory_deterministic(runtime_dir / "scripts/install/app", app_input / "hooks")
    sync_directory_deterministic(runtime_dir / "manifests", app_input / "manifests")
    return deps_input, app_input


def select_image(config, args):
    """Select one local platform or all platforms for a release build."""
    cuda = config["cuda"]
    default = cuda["default-tag"] if args.profile in cuda.get("profiles", []) else None
    by_platform = {}
    for image in config["images"]:
        if image["profile"] == args.profile:
            for platform in image["platforms"]:
                by_platform.setdefault(platform, {})[image.get("cuda-tag", default)] = image

    platforms = sorted(
        platform for platform, variants in by_platform.items()
        if not args.cuda_tag or args.cuda_tag in variants
    )
    if args.platform is not None:
        platforms = [args.platform] if args.platform in platforms else []
    elif not (args.push or args.load_for_publish) and len(platforms) > 1:
        native = "linux/" + host_platform().split("/", 1)[1]
        if native not in platforms:
            raise ValueError("select a platform with --platform")
        platforms = [native]

    if not platforms:
        target = args.platform or "requested platform"
        raise ValueError(f"no unique image variant for {args.runtime}/{args.profile} on {target}")

    selected = []
    is_default = True
    for platform in platforms:
        variants = by_platform[platform]
        # A sole variant owns the profile tag even if the local CUDA default differs.
        key = next(iter(variants)) if len(variants) == 1 else default
        image = variants.get(args.cuda_tag or key)
        if image is None:
            raise ValueError(f"no unique image variant for {args.runtime}/{args.profile} on {platform}")
        selected.append(image)
        is_default = is_default and image is variants.get(key)

    # read_config validates every declared platform. All other inputs to one
    # Buildx command must match, including the base, CUDA tag, extras and toolkit.
    def inputs(image):
        return {key: value for key, value in image.items() if key != "platforms"}

    if any(inputs(image) != inputs(selected[0]) for image in selected[1:]):
        raise ValueError("different image configurations across platforms cannot be pushed in one build; "
                         "use --platform with a separate test --tag")
    return platforms, selected[0], is_default


def base_alias(image):
    base = image["base"].split("@", 1)[0].rsplit("/", 1)[-1]
    tag = base.partition(":")[2]
    return tag if tag and not re.fullmatch(r"cu[0-9]+", tag) else None


def validate_push_tags(config, platforms, tags):
    """Protect shared aliases even when passed explicitly or alongside a test tag."""
    required = {}
    for image in config["images"]:
        for alias in (image["profile"], image.get("cuda-tag"), base_alias(image)):
            if alias:
                required.setdefault(alias, set()).update(image["platforms"])
    for tag in tags:
        alias = tag.rsplit("/", 1)[-1].partition(":")[2]
        expected = required.get(alias.removeprefix("deps-"), set())
        if len(expected) > 1 and set(platforms) != expected:
            raise ValueError(f"refusing partial push of {tag}: requires {','.join(sorted(expected))}; "
                             "omit --platform or use a separate test --tag")


def build_command(args):
    if not NAME.fullmatch(args.runtime):
        raise ValueError("invalid runtime name")
    repo = args.repo.resolve()
    common = Path(__file__).resolve().parents[1]
    runtime_dir = repo / "runtimes" / args.runtime
    config = read_config(runtime_dir / "pyproject.toml")
    platforms, image, is_default = select_image(config, args)
    select_profile(config, args.profile, image.get("cuda-tag", ""), platforms[0])
    cuda_tag = config["cuda-tag"]
    image_extras = image["extras"] if "extras" in image else config["selected-extras"]
    deps_only = args.target == "deps"
    if args.load_for_publish and (deps_only or args.tag):
        raise ValueError("--load-for-publish requires a runtime image with automatic tags")
    cache_only = args.no_load or (deps_only and not (args.push or args.load))
    tags = args.tag
    if deps_only and cache_only:
        if tags:
            raise ValueError("use --load or --push with --tag for --target deps")
        tags = []
    elif not tags:
        repository = f"{args.repository.rstrip('/')}/{args.runtime}-runtime"
        aliases = [args.profile] if is_default else []
        if image.get("cuda-tag"):
            aliases.append(image["cuda-tag"])
        if args.include_base_tag and (base_tag := base_alias(image)):
            aliases.append(base_tag)
        prefix = "deps-" if deps_only else ""
        tags = [f"{repository}:{prefix}{alias}" for alias in dict.fromkeys(aliases)]
    if args.push or args.load_for_publish:
        validate_push_tags(config, platforms, tags)

    deps_input, app_input = prepare_staging(
        repo,
        runtime_dir,
        config,
        profile=args.profile,
        cuda_tag=cuda_tag,
        image_extras=image_extras,
        staging_root=args.staging_dir.resolve() if args.staging_dir else None,
    )

    toolkit = image.get("toolkit")
    dockerfile = "runtime-cuda-toolkit.dockerfile" if toolkit else "runtime.dockerfile"
    build_args = {
        "BASE_IMAGE": image["base"],
        "RUNTIME_NAME": config["runtime"],
        "RUNTIME_PROFILE": args.profile,
        "RUNTIME_CUDA_TAG": cuda_tag or "cpu",
        "RUNTIME_PYTORCH_PINS": " ".join(config["pytorch-pins"]),
        "RUNTIME_PYTHON_MIN": config["python-min"],
        "RUNTIME_PYTHON_MAX_EXCLUSIVE": config["python-max-exclusive"] or "",
    }
    if toolkit:
        build_args.update(CUDA_TOOLKIT_IMAGE=toolkit["image"], CUDA_TOOLKIT_SOURCE=toolkit["source"])
    for name in (
        "MODOFORGE_USE_CHINA_MIRRORS", "MODOFORGE_GITHUB_MIRROR",
        "MODOFORGE_PYPI_INDEX_URL", "MODOFORGE_PYPI_EXTRA_INDEX_URL",
        "PIP_DEFAULT_TIMEOUT",
    ):
        if name in os.environ:
            build_args[name] = os.environ[name]
    command = [
        "docker", "buildx", "build", "--platform", ",".join(platforms),
        "--file", str(common / "docker" / dockerfile),
        "--build-context", f"runtime_common={common}",
        "--build-context", f"deps_input={deps_input}",
        "--build-context", f"app_input={app_input}",
    ]
    if args.target:
        command += ["--target", args.target]
    for tag in tags:
        command += ["--tag", tag]
    for name, value in build_args.items():
        command += ["--build-arg", f"{name}={value}"]
    command += ["--push"] if args.push else ["--output=type=cacheonly"] if cache_only else ["--load"]
    return [*command, str(runtime_dir)], platforms, tags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--cuda-tag")
    parser.add_argument("--platform", help="select one Linux platform (shared push tags require all platforms)")
    parser.add_argument(
        "--repository", default="ghcr.io/modoforge",
        help="registry and namespace for automatic tags (default: %(default)s)",
    )
    parser.add_argument("--include-base-tag", action="store_true", help="also tag with the base image version")
    parser.add_argument("--tag", action="append", help="override automatic tags, repeat for multiple tags")
    parser.add_argument("--target", choices=("deps", "runtime"), help="Build only a specific Dockerfile stage")
    parser.add_argument("--staging-dir", type=Path, help="Override directory for generated build staging contexts")
    parser.add_argument("--image-info", type=Path, help="write selected platforms and tags as JSON after success")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--load", action="store_true", help="load into Docker (default for runtime)")
    output.add_argument("--load-for-publish", action="store_true",
                        help="load all release platforms into the containerd image store for verification")
    output.add_argument("--no-load", action="store_true", help="leave the image in the build cache")
    output.add_argument("--push", action="store_true", help="push all declared platforms for the selected variant")
    parser.add_argument("--dry-run", action="store_true", help="print the Buildx command")
    args = parser.parse_args()
    try:
        command, platforms, tags = build_command(args)
        if args.dry_run:
            print(shlex.join(command))
        else:
            result = subprocess.run(command, check=False)
            if result.returncode:
                return result.returncode
        if args.image_info:
            info = {"runtime": args.runtime, "platforms": platforms, "tags": tags}
            args.image_info.write_text(json.dumps(info) + "\n", encoding="utf-8")
        return 0
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
