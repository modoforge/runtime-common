"""Offline compatibility checks for the four runtime-base-images matrices."""

import json
import re
import sys

try:
    from packaging.requirements import Requirement
except ImportError:
    from pip._vendor.packaging.requirements import Requirement

from install.deps.extract_deps import extract_metadata, requirement_name
from runtime_config import minor, require, select_profile, strings, table


BASE = "ghcr.io/modoforge/runtime-base:"
TOOLKIT = "ghcr.io/modoforge/cuda-toolkit:"
EXTERNAL_PYTHON = {"docker.io/library/python:3.12-slim-bookworm": "3.12"}
PACKAGES = ("torch", "torchaudio", "torchvision", "torchcodec", "triton")
LINUX = re.compile(r"linux/(amd64|arm64)")


def fields(row, *names):
    for key in names:
        require(isinstance(row.get(key), str) and row[key].strip(), f"missing or invalid {key}")


def read_matrix(directory, family):
    path = directory / f"{family}-matrix.json"
    try:
        data = table(json.loads(path.read_text(encoding="utf-8")), family)
        rows = data.get("include")
        require(isinstance(rows, list) and rows, "expected nonempty include array")
        entries = {}
        for row in rows:
            table(row, "matrix row")
            fields(row, "tag")
            tag = row["tag"]
            require(tag not in entries, f"duplicate tag {tag}")
            entries[tag] = row
        if family in ("pytorch", "vllm"):
            policy = table(data.get("platforms"), "platforms")
            default = strings(policy.get("default"), "platforms.default", LINUX)
            overrides = table(policy.get("base-overrides", {}), "base-overrides")
            for tag, targets in overrides.items():
                require(tag in entries, f"unknown platform override {tag}")
                strings(targets, tag, LINUX)
            for tag, row in entries.items():
                row["platforms"] = overrides.get(tag, default)
        return entries
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def load_matrices(directory):
    pytorch = read_matrix(directory, "pytorch")
    bases = {}
    for family, rows in (("pytorch", pytorch), ("vllm", read_matrix(directory, "vllm"))):
        for tag, row in rows.items():
            try:
                fields(row, "python", "cuda_tag", "cuda_version", *PACKAGES)
                require(re.fullmatch(r"3\.\d+", row["python"]), "invalid python")
                cuda = row["cuda_version"]
                require(cuda == "none" or re.fullmatch(r"\d+\.\d+", cuda), "invalid cuda_version")
                expected = "cpu" if cuda == "none" else "cu" + cuda.replace(".", "")
                require(row["cuda_tag"] == expected, f"cuda_tag must be {expected}")
                if family == "pytorch":
                    expected = f"torch{row['torch']}-py{row['python']}-{row['cuda_tag']}"
                    require(tag == expected, f"inconsistent tag, expected {expected}")
                else:
                    fields(row, "vllm", "upstream_image")
                    require(re.search(r"@sha256:[a-f0-9]{64}$", row["upstream_image"]), "missing upstream digest")
                require(BASE + tag not in bases, "duplicate base tag")
                bases[BASE + tag] = row
            except ValueError as error:
                raise ValueError(f"{family}-matrix.json [{tag}]: {error}") from error

    for tag, row in read_matrix(directory, "ffmpeg-pytorch").items():
        parent = row.get("base_tag")
        require(isinstance(parent, str) and parent in pytorch, f"{tag}: unknown PyTorch base_tag {parent}")
        require(BASE + tag not in bases, f"duplicate base tag {tag}")
        require(re.fullmatch(re.escape(parent) + r"-ffmpeg\d+(?:\.\d+)+", tag), f"{tag}: inconsistent base_tag {parent}")
        bases[BASE + tag] = pytorch[parent]

    toolkits = {}
    for tag, row in read_matrix(directory, "cuda-toolkit").items():
        fields(row, "cuda_version", "toolkit_source")
        require(tag.startswith(row["cuda_version"] + "."), f"{tag}: inconsistent toolkit cuda_version")
        toolkits[TOOLKIT + tag] = row
    return bases, toolkits


def check_requirements(path, selected, image, platform, base):
    metadata = extract_metadata(
        path, profile=image["profile"], cuda_tag=selected["cuda-tag"],
        extras_override=image.get("extras", selected["selected-extras"]),
    )
    env = {
        "sys_platform": "linux", "platform_system": "Linux", "os_name": "posix",
        "platform_machine": "aarch64" if platform == "linux/arm64" else "x86_64",
        "python_version": base["python"],
    }
    for group in ("requirements", "constraints"):
        for spec in metadata[group]:
            name = requirement_name(spec)
            if name not in (*PACKAGES, "vllm"):
                continue
            req = Requirement(spec)
            if req.marker:
                # Do not silently evaluate unknown target properties on the CI host.
                markers = re.findall(r'\b[a-z_]+\b', re.sub(r'"[^"]*"', "", str(req.marker)))
                if set(markers) - env.keys() - {"and", "or", "in", "not"}:
                    print(f"{path}: unverified marker in {spec}", file=sys.stderr)
                    continue
                if not req.marker.evaluate(env):
                    continue
            version = base.get(name, "none")
            if name == "triton" and platform == "linux/arm64":
                version = "none"
            if version == "none":
                require(group == "constraints", f"base does not provide {spec}")
            elif req.url:
                print(f"{path}: unverified URL for {name}", file=sys.stderr)
            else:
                require(req.specifier.contains(version), f"{spec} conflicts with base {name}=={version}")


def check_variant(path, selected, image, platform, matrices):
    bases, toolkits = matrices
    ref = image["base"].partition("@")[0]
    cuda = selected["cuda-tag"] or "cpu"
    require(ref in bases or ref in EXTERNAL_PYTHON, "unknown base image")
    python = EXTERNAL_PYTHON[ref] if ref in EXTERNAL_PYTHON else bases[ref]["python"]
    version = minor(python)
    maximum = selected["python-max-exclusive"]
    require(version >= minor(selected["python-min"]) and (not maximum or version < minor(maximum)),
            f"base Python {python} outside {selected['requires-python']}")
    if ref in EXTERNAL_PYTHON:
        require(cuda == "cpu" and not selected["pytorch-pins"], "external Python base cannot supply CUDA or PyTorch pins")
        print(f"{path}: {platform} external base {ref} (outside matrix)", file=sys.stderr)
        return
    base = bases[ref]
    require(platform in base["platforms"], f"base supports only {', '.join(base['platforms'])}")
    require(cuda == base["cuda_tag"], f"expected {cuda}, base provides {base['cuda_tag']}")
    for pin in selected["pytorch-pins"]:
        name, expected = pin.split("==")
        require(base[name].split("+", 1)[0] == expected, f"expected {pin}, base provides {base[name]}")
    if "toolkit" in image:
        toolkit = image["toolkit"]
        ref = toolkit["image"].partition("@")[0]
        require(ref in toolkits, f"unknown toolkit {ref}")
        row = toolkits[ref]
        require(row["cuda_version"] == base["cuda_version"], f"{ref} incompatible with {cuda}")
        require(row["toolkit_source"] == toolkit["source"], f"{ref} expects source {row['toolkit_source']}")
    check_requirements(path, selected, image, platform, base)


def check_images(path, config, matrices):
    errors = []
    for image in config["images"]:
        for platform in image["platforms"]:
            selected = config.copy()
            profile = image["profile"]
            select_profile(selected, profile, image.get("cuda-tag", ""), platform)
            try:
                check_variant(path, selected, image, platform, matrices)
            except ValueError as error:
                errors.append(f"{profile}/{selected['cuda-tag'] or 'cpu'} {platform} {image['base']}: {error}")
    if errors:
        raise ValueError("\n  ".join(errors))
