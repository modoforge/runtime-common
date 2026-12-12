# ModoForge Runtime Common

Canonical, dependency-light support package shared by standalone ModoForge runtimes.

The package contains runtime-neutral CLI execution, structured errors, parameter and
manifest helpers, model discovery, download reporting, device probing, path helpers,
and request auditing. It deliberately does not import FastAPI, uvicorn, Torch, or any
provider implementation at package import time.

## Developing with a runtime repository

Each runtime repository pins this repository as the `runtime-common/` submodule.
Clone a consumer with `git clone --recurse-submodules`. After switching consumer
branches, run `git submodule update --init` to restore its recorded revision.

Develop shared changes on a branch inside the submodule and open a pull request
against `modoforge/runtime-common`. Several consumers can test the same candidate.
After it merges, fetch and check out the final upstream commit inside the submodule.
Commit the submodule pointer and consumer adaptations together. The repository
uses the pinned common source directly for local and image installations.

## Unified phased installer engine

The canonical installer engine lives under `scripts/install/` and is physically
partitioned into three directories so Docker BuildKit layer caching is insulated
from unrelated script edits:

- `scripts/install/deps/`: `common.sh`, `extract_deps.py`, `base_guard.py`, and
  `image_deps.sh` (Stage 1: base validation, apt packages, third-party sources,
  compiled extensions, and third-party Python dependencies).
- `scripts/install/app/`: `image_install_pkg.sh`, `image_app.sh`, and
  `write_contract.py` (Stage 2: offline `--no-deps --no-build-isolation` package
  install, dependency check, base protection verification, launcher auto-discovery,
  and `manifest.json` generation).
- `scripts/install/local/`: `engine.sh` (host-only local venv installer supporting
  `--phase all|deps|app`; never mounted into container builds).

Each runtime provides a thin `runtimes/<runtime>/scripts/install/install.sh`
entrypoint that sets `RUNTIME_DIR` and `RUNTIME_COMMON_DIR`, sources
`runtime-common/scripts/install/local/engine.sh`, and calls `installer_main "$@"`.
All environment requirements, dependency constraints (`constraints`), and apt
packages (`apt.runtime` / `apt.build`) are declared in `pyproject.toml`
([runtime-config.md](runtime-config.md)); standalone `constraints.txt` files and
`image-install-hook.sh` scripts are not used.

Optional per-runtime hooks are split by phase and shared between local and image
installs:

- `scripts/install/deps/deps.sh`: `runtime_validate_host`,
  `runtime_prepare_sources`, `runtime_install_extra_deps`, `runtime_after_deps`,
  plus optional `runtime_usage_extra` / `runtime_parse_option`.
- `scripts/install/app/app.sh`: `RUNTIME_MODEL_DOMAIN`,
  `RUNTIME_EXTRA_LAUNCHERS`, `runtime_configure_launchers`,
  `runtime_manifest_extra_json`, `runtime_after_app`, and
  `runtime_print_summary_extra`.

Minimal runtime entrypoint (`runtimes/<runtime>/scripts/install/install.sh`):

```bash
#!/usr/bin/env bash
set -euo pipefail

RUNTIME_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
RUNTIME_COMMON_DIR="$(cd "${RUNTIME_DIR}/../../runtime-common" && pwd)"
export RUNTIME_DIR RUNTIME_COMMON_DIR
source "${RUNTIME_COMMON_DIR}/scripts/install/local/engine.sh"
installer_main "$@"
```

Known CLI failures optionally use a JSON envelope written only to stderr via
`--envelope-error`; successful protocol output remains on stdout. Environment
configuration, argument preparation, and command execution share that boundary,
while native argparse usage errors remain argparse-owned.
