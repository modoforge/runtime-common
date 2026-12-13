#!/usr/bin/env python3
"""Validate and read a runtime's installation and image configuration."""

from __future__ import annotations

import argparse
import json
import platform
import re
import shlex
import sys
try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        from pip._vendor import tomli as tomllib
from pathlib import Path


PYTHON_RANGE = re.compile(r">=(3\.\d+)(?:\s*,\s*<(3\.\d+))?")
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
CUDA_TAG = re.compile(r"cu\d{3}")
PLATFORM = re.compile(r"(?:linux|darwin|windows)(?:/(?:amd64|arm64))?")
PYTORCH_PIN = re.compile(r"(torch|torchaudio|torchvision|torchcodec)(?:==([0-9]+(?:\.[0-9]+){1,2}))?")
IMAGE = re.compile(r"[^\s@]+(?::[^\s/:@]+|@sha256:[0-9a-f]{64})")
APT_PACKAGE = re.compile(r"[a-z0-9][a-z0-9+.-]*")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(value, field, allowed=None):
    require(isinstance(value, dict), f"{field} must be a table")
    if allowed is not None:
        require(not (set(value) - allowed), f"unknown {field} keys: {', '.join(sorted(set(value) - allowed))}")
    return value


def strings(value, field, pattern=None):
    require(isinstance(value, list) and value, f"{field} must be a nonempty array")
    require(all(isinstance(item, str) and item for item in value), f"{field} must contain nonempty strings")
    require(len(value) == len(set(value)), f"{field} contains duplicate entries")
    if pattern is not None:
        require(all(pattern.fullmatch(item) for item in value), f"invalid entry in {field}: {value}")
    return value


def minor(version):
    return tuple(map(int, version.split(".")))


def read_config(path):
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    project = data["project"]
    name = project["name"]
    require(re.fullmatch(r"modoforge-" + NAME.pattern + r"-runtime", name), "invalid runtime project.name")
    runtime = name.removeprefix("modoforge-").removesuffix("-runtime")
    if path.parent.parent.name == "runtimes":
        require(path.parent.name == runtime, f"project.name must match runtime directory {path.parent.name}")
        require(
            not (path.parent / "constraints.txt").exists(),
            "standalone constraints.txt is forbidden; declare tool.modoforge.runtime.constraints in pyproject.toml",
        )
        require(
            not (path.parent / "scripts/image-install-hook.sh").exists(),
            "image-install-hook.sh is forbidden; use scripts/install/deps/deps.sh or scripts/install/app/app.sh",
        )
        require(
            not (path.parent / "scripts/install.sh").exists(),
            "legacy scripts/install.sh is forbidden; use scripts/install/install.sh",
        )
    entry = project["scripts"][name]
    module = "modoforge_" + runtime.replace("-", "_") + "_runtime"
    require(entry == f"{module}.cli:main", f"invalid runtime entry point: {entry}")

    requires_python = project["requires-python"]
    bounds = PYTHON_RANGE.fullmatch(requires_python)
    require(bounds, "requires-python must use >=3.MIN or >=3.MIN,<3.MAX")
    minimum, maximum = bounds.groups()

    config = table(data["tool"]["modoforge"]["runtime"], "runtime", {
        "schema-version", "default-python", "profiles", "platforms", "cuda",
        "pytorch", "images", "extras", "constraints", "apt",
        "display-name", "home-env", "core-dependencies", "models",
    })
    require(type(config["schema-version"]) is int and config["schema-version"] == 1,
            "schema-version must be 1")
    for field in ("display-name", "home-env"):
        if field in config:
            require(isinstance(config[field], str) and config[field].strip(), f"invalid {field}")
    if "home-env" in config:
        require(re.fullmatch(r"MODOFORGE_[A-Z0-9_]+_HOME", config["home-env"]), "invalid home-env")
    if "core-dependencies" in config:
        strings(config["core-dependencies"], "core-dependencies", re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*"))
    models = table(config.get("models", {}), "models", {"download-dirs", "requires-keys"})
    if "download-dirs" in models:
        for directory in strings(models["download-dirs"], "models.download-dirs"):
            require(not directory.startswith(("/", "~")) and "\\" not in directory and ".." not in Path(directory).parts,
                    "models.download-dirs must stay inside the model directory")
    if "requires-keys" in models:
        strings(models["requires-keys"], "models.requires-keys")
    default = config["default-python"]
    require(isinstance(default, str) and re.fullmatch(r"3\.\d+", default), "invalid default-python")
    require(minor(default) >= minor(minimum) and (maximum is None or minor(default) < minor(maximum)),
            "default-python falls outside project.requires-python")
    profiles = strings(config["profiles"], "profiles", NAME)
    require(not any(CUDA_TAG.fullmatch(profile) for profile in profiles),
            "CUDA versions belong in cuda.tags, not profiles")
    platforms = table(config.get("platforms", {}), "platforms", set(profiles))
    for profile, values in platforms.items():
        strings(values, f"platforms.{profile}", PLATFORM)

    cuda = table(config.get("cuda", {}), "cuda", {"profiles", "tags", "default-tag"})
    tags = []
    if cuda:
        require(set(strings(cuda["profiles"], "cuda.profiles")) <= set(profiles), "unknown CUDA profile")
        tags = strings(cuda["tags"], "cuda.tags", CUDA_TAG)
        require(cuda["default-tag"] in tags, "cuda.default-tag must belong to cuda.tags")
    require("cuda" not in profiles or "cuda" in cuda.get("profiles", []), "cuda profile requires CUDA tags")

    available_extras = set(project.get("optional-dependencies", {}))
    extras = table(config.get("extras", {}), "extras", {*profiles, *tags})
    for selector, values in extras.items():
        require(set(strings(values, f"extras.{selector}")) <= available_extras, f"unknown extra in extras.{selector}")

    project_pins = {match[1]: dep for dep in project.get("dependencies", [])
                    if (match := PYTORCH_PIN.fullmatch(dep)) and match[2]}
    pytorch = {}
    for selector, values in table(config.get("pytorch", {}), "pytorch", {"default", *profiles, *tags}).items():
        pins = []
        packages = set()
        for value in strings(values, f"pytorch.{selector}", PYTORCH_PIN):
            package, version = PYTORCH_PIN.fullmatch(value).groups()
            require(package not in packages, f"duplicate package {package} in pytorch.{selector}")
            packages.add(package)
            if package in project_pins:
                require(version is None, f"{package} is pinned in project.dependencies, reference its name")
                value = project_pins[package]
            else:
                require(version is not None, f"{package} needs an exact pin in pytorch.{selector}")
            pins.append(value)
        pytorch[selector] = pins

    images = config.get("images", [])
    require(isinstance(images, list), "images must be an array of tables")
    variants = set()
    version_aliases = set()
    for image in images:
        table(image, "image variant", {"profile", "cuda-tag", "base", "platforms", "extras", "toolkit"})
        profile = image["profile"]
        tag = image.get("cuda-tag")
        require(profile in profiles, f"unknown image profile: {profile}")
        if profile in cuda.get("profiles", []):
            require(tag is None or tag in tags, f"invalid CUDA tag for image profile {profile}")
        else:
            require(tag is None and "toolkit" not in image, f"{profile} image cannot declare CUDA")
        require(isinstance(image["base"], str) and IMAGE.fullmatch(image["base"]),
                "image.base must include an explicit tag or digest")
        for target in strings(image["platforms"], "image.platforms", re.compile(r"linux/(?:amd64|arm64)")):
            require(supports_platform(target, platforms.get(profile, [])), f"{profile} does not support {target}")
            # An omitted image tag uses the configured CUDA version for dependencies.
            effective_tag = tag or (cuda["default-tag"] if profile in cuda.get("profiles", []) else None)
            variant = (profile, effective_tag, target)
            require(variant not in variants, f"duplicate image variant: {variant}")
            variants.add(variant)
            if tag:
                require((target, tag) not in version_aliases, f"overlapping image tag: {tag} on {target}")
                version_aliases.add((target, tag))
        if "extras" in image:
            image_extras = image["extras"]
            require(isinstance(image_extras, list), "image.extras must be an array")
            if image_extras:
                require(set(strings(image_extras, "image.extras")) <= available_extras, "unknown image extra")
        if "toolkit" in image:
            toolkit = table(image["toolkit"], "image.toolkit", {"image", "source"})
            require(isinstance(toolkit["image"], str) and IMAGE.fullmatch(toolkit["image"]),
                    "toolkit.image must include an explicit tag or digest")
            require(isinstance(toolkit["source"], str) and toolkit["source"].startswith("/")
                    and toolkit["source"] != "/" and ".." not in toolkit["source"].split("/"),
                    "toolkit.source must be an absolute directory inside the image")

    constraints = []
    if "constraints" in config:
        constraints = strings(config["constraints"], "constraints")

    apt_raw = table(config.get("apt", {}), "apt", {"runtime", "build"})
    apt = {
        "runtime": strings(apt_raw["runtime"], "apt.runtime", APT_PACKAGE) if "runtime" in apt_raw else [],
        "build": strings(apt_raw["build"], "apt.build", APT_PACKAGE) if "build" in apt_raw else [],
    }

    return {
        **{key: config[key] for key in ("display-name", "home-env", "core-dependencies", "models")
           if key in config},
        "runtime": runtime, "package": name, "module": module,
        "requires-python": requires_python, "python-min": minimum, "python-max-exclusive": maximum,
        "default-python": default, "profiles": profiles, "platforms": platforms, "cuda": cuda,
        "pytorch": pytorch, "extras": extras, "constraints": constraints, "apt": apt, "images": images,
    }


def supports_platform(target, allowed):
    return not allowed or target in allowed or target.split("/")[0] in allowed


def select_profile(config, profile, requested_tag, target):
    require(profile in config["profiles"], f"unknown profile: {profile}")
    allowed = config["platforms"].get(profile, [])
    require(supports_platform(target, allowed), f"{profile} requires {', '.join(allowed)} (host: {target})")
    cuda = config["cuda"]
    tag = requested_tag
    if profile in cuda.get("profiles", []):
        tag = tag or cuda["default-tag"]
        require(tag in cuda["tags"], f"unsupported CUDA tag for {config['runtime']}: {tag}")
    else:
        require(not tag, f"{profile} does not accept a CUDA tag")
    config["cuda-tag"] = tag
    config["pytorch-pins"] = next(
        (config["pytorch"][key] for key in (tag, profile, "default") if key in config["pytorch"]), []
    )
    extras = list(dict.fromkeys([*config["extras"].get(profile, []), *config["extras"].get(tag, [])]))
    config["selected-extras"] = extras
    config["extras-suffix"] = f"[{','.join(extras)}]" if extras else ""


def host_platform():
    system = {"Linux": "linux", "Darwin": "darwin", "Windows": "windows"}.get(platform.system(), platform.system().lower())
    machine = platform.machine().lower()
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(machine, machine)
    return f"{system}/{arch}"


def shell_config(config, selected):
    cuda = config["cuda"]
    if selected:
        fields = {
            "CUDA_TAG": config["cuda-tag"], "RUNTIME_PYTORCH": config["pytorch-pins"],
            "RUNTIME_EXTRAS_SUFFIX": config["extras-suffix"], "RUNTIME_EXTRAS": config["selected-extras"],
        }
    else:
        fields = {
            "RUNTIME_NAME": config["runtime"], "RUNTIME_PACKAGE": config["package"],
            "RUNTIME_MODULE": config["module"], "RUNTIME_PROFILES": config["profiles"],
            "RUNTIME_REQUIRES_PYTHON": config["requires-python"], "RUNTIME_PYTHON_MIN": config["python-min"],
            "RUNTIME_PYTHON_MAX_EXCLUSIVE": config["python-max-exclusive"],
            "RUNTIME_DEFAULT_PYTHON": config["default-python"], "RUNTIME_CUDA_PROFILES": cuda.get("profiles", []),
            "RUNTIME_CUDA_TAGS": cuda.get("tags", []), "RUNTIME_DEFAULT_CUDA_TAG": cuda.get("default-tag"),
            "RUNTIME_CONSTRAINTS": config["constraints"],
            "RUNTIME_APT_RUNTIME": config["apt"]["runtime"],
            "RUNTIME_APT_BUILD": config["apt"]["build"],
        }
    for key, value in fields.items():
        if isinstance(value, list):
            print(f"{key}=({' '.join(map(shlex.quote, value))})")
        else:
            print(f"{key}={shlex.quote(value or '')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "json", "bash"))
    parser.add_argument("path", type=Path, nargs="+", help="runtime pyproject.toml or a repository containing runtimes/")
    parser.add_argument("--profile")
    parser.add_argument("--cuda-tag", default="")
    parser.add_argument("--base-images-dir", type=Path, help="check all declared images against local base matrices")
    args = parser.parse_args()
    if args.base_images_dir and args.mode != "check":
        parser.error("--base-images-dir requires check mode")
    if (args.mode != "check" or args.profile) and len(args.path) != 1:
        parser.error("choose one pyproject.toml when reading configuration")
    if args.cuda_tag and not args.profile:
        parser.error("--cuda-tag requires --profile")

    if args.base_images_dir:
        try:
            from base_image_matrix import check_images, load_matrices
            matrices = load_matrices(args.base_images_dir)
        except (ImportError, OSError, ValueError) as error:
            print(f"{args.base_images_dir}: {error}", file=sys.stderr)
            return 1

    ok = True
    for target in args.path:
        paths = [target]
        if target.is_dir():
            runtimes = sorted(
                path for path in target.glob("runtimes/*")
                if (path / "pyproject.toml").exists() or (path / "scripts/install/install.sh").exists()
            )
            paths = [path / "pyproject.toml" for path in runtimes]
        if not paths or (target.is_dir() and args.mode != "check"):
            print(f"{target}: expected a {'repository with runtimes/ or a ' if args.mode == 'check' else ''}pyproject.toml", file=sys.stderr)
            ok = False
            continue
        for path in paths:
            try:
                config = read_config(path)
                if args.profile:
                    select_profile(config, args.profile, args.cuda_tag, host_platform())
                if args.base_images_dir:
                    check_images(path, config, matrices)
                if args.mode == "json":
                    print(json.dumps(config, indent=2))
                elif args.mode == "bash":
                    shell_config(config, bool(args.profile))
                else:
                    print(f"{path}: OK")
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"{path}: {error}", file=sys.stderr)
                ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
