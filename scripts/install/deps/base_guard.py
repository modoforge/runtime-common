#!/usr/bin/env python3
"""Guard and audit base image Python, PyTorch, vLLM, and protected distributions.

Compatible with Python 3.10+ using only the standard library.
"""

from __future__ import annotations

import argparse
import difflib
import importlib.metadata
from importlib.util import find_spec
import json
import os
import re
import sys
from pathlib import Path


BASE_PROTECTED = {"torch", "torchaudio", "torchcodec", "torchvision", "triton"}
ENV_PREFIX_VARS = ("VIRTUAL_ENV", "CONDA_PREFIX", "UV_PROJECT_ENVIRONMENT")
FORBIDDEN_PYTHON_VARS = ("PYTHONHOME", "PYTHONPATH")


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def is_protected(name: str, *, protect_vllm: bool) -> bool:
    normalized = normalize_name(name)
    if normalized in BASE_PROTECTED or normalized.startswith("nvidia-"):
        return True
    if protect_vllm and (normalized == "vllm" or normalized.startswith("flashinfer-")):
        return True
    return False


def collect_protected(*, protect_vllm: bool) -> list[str]:
    entries: list[str] = []
    for distribution in importlib.metadata.distributions():
        raw_name = distribution.metadata.get("Name", "")
        if not raw_name:
            continue
        name = normalize_name(raw_name)
        if is_protected(name, protect_vllm=protect_vllm):
            entries.append(f"{name}=={distribution.version}")
    return sorted(set(entries))


def check_base_python_environment() -> str | None:
    for var in FORBIDDEN_PYTHON_VARS:
        value = os.environ.get(var)
        if value:
            return f"image install must not set {var} (got {value!r})"

    declared_prefix = os.environ.get("MODOFORGE_BASE_PYTHON_PREFIX", "")
    if declared_prefix:
        if not os.path.isabs(declared_prefix):
            return f"MODOFORGE_BASE_PYTHON_PREFIX must be an absolute path, got {declared_prefix!r}"
        expected_prefix = os.path.realpath(declared_prefix)
    else:
        expected_prefix = os.path.realpath(sys.base_prefix)

    actual_prefix = os.path.realpath(sys.prefix)
    if actual_prefix != expected_prefix:
        return (
            f"image install must use the base image Python environment "
            f"({expected_prefix}), not {actual_prefix}"
        )

    for var in ENV_PREFIX_VARS:
        value = os.environ.get(var)
        if not value:
            continue
        if not declared_prefix:
            return (
                f"image install must use the base image system Python ({expected_prefix}), "
                f"not {var}={value!r}"
            )
        if not os.path.isabs(value) or os.path.realpath(value) != expected_prefix:
            return (
                f"{var}={value!r} does not match declared base Python environment "
                f"({expected_prefix})"
            )

    return None


def cmd_check_python(args: argparse.Namespace) -> int:
    minimum = tuple(map(int, args.min_version.split(".")))
    maximum = tuple(map(int, args.max_exclusive.split("."))) if args.max_exclusive else None
    version = sys.version_info[:2]
    if version < minimum or (maximum is not None and version >= maximum):
        print(
            f"base image Python {sys.version.split()[0]} is outside the runtime's Python range",
            file=sys.stderr,
        )
        return 64
    if args.require_base_prefix:
        error = check_base_python_environment()
        if error:
            print(error, file=sys.stderr)
            return 64
    return 0


def cmd_check_base(args: argparse.Namespace) -> int:
    pins = [item for item in (args.pytorch_pins or "").split() if item]
    for requirement in pins:
        name, expected = requirement.split("==", 1)
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            print(f"base image is missing required {requirement}", file=sys.stderr)
            return 64
        if installed.split("+", 1)[0] != expected:
            print(f"base image has {name}=={installed}, expected {requirement}", file=sys.stderr)
            return 64

    cuda_tag = os.environ.get("MODOFORGE_BASE_CUDA_TAG", "cpu")
    if pins or cuda_tag != "cpu":
        import numpy
        import torch

        actual = "cu" + torch.version.cuda.replace(".", "") if torch.version.cuda else "cpu"
        if actual != cuda_tag:
            print(f"base Torch uses {actual}, expected {cuda_tag}", file=sys.stderr)
            return 64
        assert torch.from_numpy(numpy.zeros(1, dtype=numpy.float32)).numpy()[0] == 0

    expected_vllm = os.environ.get("MODOFORGE_BASE_VLLM_VERSION")
    if expected_vllm:
        try:
            installed_vllm = importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError:
            print(f"base image is missing required vllm=={expected_vllm}", file=sys.stderr)
            return 64
        if installed_vllm != expected_vllm:
            print(
                f"base image has vllm=={installed_vllm}, expected vllm=={expected_vllm}",
                file=sys.stderr,
            )
            return 64
    return 0


def cmd_protected_constraints(_args: argparse.Namespace) -> int:
    protect_vllm = bool(os.environ.get("MODOFORGE_BASE_VLLM_VERSION"))
    for line in collect_protected(protect_vllm=protect_vllm):
        print(line)
    return 0


def cmd_check_report(args: argparse.Namespace) -> int:
    protect_vllm = bool(os.environ.get("MODOFORGE_BASE_VLLM_VERSION"))
    report = json.loads(args.report.read_text(encoding="utf-8"))
    installed = {
        normalize_name(item["metadata"]["name"])
        for item in report.get("install", [])
        if item.get("metadata", {}).get("name")
    }
    forbidden = sorted(name for name in installed if is_protected(name, protect_vllm=protect_vllm))
    if forbidden:
        print(
            "runtime layer attempted to install protected base distributions: "
            + ", ".join(forbidden),
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_diff_protected(args: argparse.Namespace) -> int:
    protect_vllm = bool(os.environ.get("MODOFORGE_BASE_VLLM_VERSION"))
    before = args.before.read_text(encoding="utf-8").splitlines()
    after = collect_protected(protect_vllm=protect_vllm)
    if before != after:
        diff = "\n".join(
            difflib.unified_diff(before, after, fromfile=str(args.before), tofile="current", lineterm="")
        )
        print("protected base distributions changed during install:\n" + diff, file=sys.stderr)
        return 1
    return 0


def cmd_check_interop(_args: argparse.Namespace) -> int:
    if find_spec("torch") is not None:
        import numpy
        import torch

        array = numpy.zeros(1, dtype=numpy.float32)
        assert torch.from_numpy(array).numpy()[0] == 0
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_py = sub.add_parser("check-python")
    p_py.add_argument("--min", dest="min_version", required=True)
    p_py.add_argument("--max-exclusive", default="")
    p_py.add_argument("--require-base-prefix", action="store_true")
    p_py.set_defaults(func=cmd_check_python)

    p_base = sub.add_parser("check-base")
    p_base.add_argument("--pytorch-pins", default="")
    p_base.set_defaults(func=cmd_check_base)

    p_cons = sub.add_parser("protected-constraints")
    p_cons.set_defaults(func=cmd_protected_constraints)

    p_rep = sub.add_parser("check-report")
    p_rep.add_argument("report", type=Path)
    p_rep.set_defaults(func=cmd_check_report)

    p_diff = sub.add_parser("diff-protected")
    p_diff.add_argument("before", type=Path)
    p_diff.set_defaults(func=cmd_diff_protected)

    p_int = sub.add_parser("check-interop")
    p_int.set_defaults(func=cmd_check_interop)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
