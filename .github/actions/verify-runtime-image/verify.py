"""Verify the locally loaded image on every platform before publishing its tags."""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


def verify(image_info: Path) -> None:
    info = json.loads(image_info.read_text())
    image = info["tags"][0]
    manifests = Path("runtimes") / info["runtime"] / "manifests"
    expected = Counter(json.loads(path.read_text())["provider"] for path in manifests.glob("*.json"))
    if not expected or not info["platforms"]:
        raise SystemExit(f"{image}: missing provider manifests or platforms")

    for platform in info["platforms"]:
        print(f"Checking {image} on {platform}", flush=True)
        run = ["docker", "run", "--rm", "--pull=never", "--platform", platform, image]
        subprocess.run([*run, "--version"], check=True)
        result = subprocess.run([*run, "doctor", "--environment-only"], stdout=subprocess.PIPE, text=True)
        print(result.stdout, flush=True)
        result.check_returncode()
        # Some runtimes report MISSING without returning a failure status. A provider
        # can also appear under multiple kinds, so count each required health check.
        if re.search(r"\bMISSING\b", result.stdout):
            raise SystemExit(f"{image} ({platform}): doctor reported missing dependencies")
        healthy = Counter(re.findall(r"^[ \t]*(?:provider )?([^:\s]+): OK\b", result.stdout, re.MULTILINE))
        missing = expected - healthy
        if missing:
            raise SystemExit(f"{image} ({platform}): missing successful checks for {list(missing.elements())}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
