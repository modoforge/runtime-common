"""Compare an installed runtime's provider declarations with its source manifests."""

import argparse
import json
import subprocess
import sysconfig
import tempfile
from pathlib import Path


def check_provider_manifests(runtime: Path) -> None:
    # CI can invoke a venv's Python without activating it on PATH.
    executable = Path(sysconfig.get_path("scripts")) / f"modoforge-{runtime.name}-runtime"
    manifests = runtime / "manifests"
    with tempfile.TemporaryDirectory() as work:
        def run(*args: str) -> str:
            return subprocess.check_output([executable, *args], cwd=work, encoding="utf-8")

        run("--help")
        providers = [json.loads(line) for line in run("providers", "list").splitlines()]
        if not providers:
            raise ValueError("providers list returned no providers")

        expected = {f"{p['kind']}-{p['provider']}.json" for p in providers}
        if len(expected) != len(providers):
            raise ValueError("multiple providers map to the same manifest filename")
        files = {path.name for path in manifests.glob("*.json")}
        if files != expected:
            raise ValueError(
                f"{manifests}: missing {sorted(expected - files)}, unexpected {sorted(files - expected)}"
            )

        for provider in providers:
            kind, name = provider["kind"], provider["provider"]
            path = manifests / f"{kind}-{name}.json"
            output = run(
                "manifest", "provider", "--kind", kind, "--provider", name,
                "--include-supported-models",
            )
            try:
                actual = json.loads(output)
                declared = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON comparing CLI output with {path}: {exc}") from exc
            if not isinstance(actual, dict) or not isinstance(declared, dict):
                raise ValueError(f"expected JSON objects for the CLI output and {path}")
            identity = actual.pop("runtime", None)
            if identity != runtime.name:
                raise ValueError(f"{path}: CLI reported runtime {identity!r}, expected {runtime.name!r}")
            if actual != declared:
                fields = sorted(
                    key for key in actual.keys() | declared.keys()
                    if key not in actual or key not in declared or actual[key] != declared[key]
                )
                raise ValueError(f"installed CLI disagrees with {path} on fields {fields}")
        print(f"{runtime.name}: verified installed CLI and {len(files)} provider manifests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path, help="runtime source directory containing manifests/")
    runtime = parser.parse_args().runtime.resolve()
    try:
        check_provider_manifests(runtime)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"{runtime.name}: {exc}") from exc
