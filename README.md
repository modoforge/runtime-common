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
From the consumer repository root, run:

```sh
python runtime-common/scripts/sync_packages.py .
python runtime-common/scripts/sync_packages.py . --check
```

Commit the submodule pointer, generated packages, installer copies and consumer
adaptations together. Each consumer upgrades or reverts this change independently.
Standalone runtime wheels include the shared packages declared by each runtime.

## Shell installer engine

The canonical sourceable installer engine lives at `scripts/install.sh`. It owns
runtime-neutral profile/install-directory parsing, path initialization, GitHub
mirror setup, Python and venv management, pip dispatch, launcher generation,
JSON-safe install-manifest generation, manifest finalization, and lifecycle
ordering. Runtime-specific dependency resolution remains in explicit hooks.

The engine has API version `MODOFORGE_RUNTIME_INSTALLER_API_VERSION=1` and is not
a standalone installer. A runtime entrypoint declares its identity, profiles,
Python policy, launchers, and required `runtime_install_dependencies` hook before
sourcing its local vendored `scripts/install-common.sh` and calling
`installer_main "$@"`.

Supported lifecycle hooks are:

- `runtime_validate_profile` and `runtime_validate_host`;
- `runtime_prepare_sources`;
- `runtime_python_is_compatible` and `runtime_print_python_hint`;
- `runtime_create_environment` for non-standard environment managers;
- required `runtime_install_dependencies`;
- `runtime_configure_launchers` and `runtime_manifest_extra_json`;
- `runtime_after_install` and `runtime_print_summary_extra`.

Declaring a non-empty `RUNTIME_CUDA_TAGS` array enables `--cuda` for
CUDA-backed profiles. The literal `cuda` profile is CUDA-backed by default;
`RUNTIME_CUDA_PROFILES` declares a complete custom set such as
`(cuda deepspeed)`. The base manifest records `cudaTag` only for an installed
CUDA-backed profile with a tag selection. Launcher hooks may set fixed
`RUNTIME_LAUNCHER_ENV_NAMES`/`VALUES` pairs or validated
`RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES`/`VALUES` pairs whose caller-provided value
wins at launcher execution time.

Source runtimes may use `runtime_parse_option` for runtime-owned installer
flags, set `RUNTIME_PREPARE_SOURCES_AFTER_DEPENDENCIES=1` when dependency order
requires a late checkout, and declare validated
`RUNTIME_LAUNCHER_PREPEND_PATH_NAMES`/`VALUES` pairs. Path prepends retain the
caller's existing value at launcher execution time without raw shell injection.

Common detailed Python installation guidance derives its requirement from
`RUNTIME_PYTHON_MIN`/`RUNTIME_PYTHON_MAX_EXCLUSIVE` and its concrete install
example from `RUNTIME_UV_PYTHON_VERSION`. Homebrew guidance is included
automatically on macOS. `RUNTIME_PYTHON_DESCRIPTION` and
`RUNTIME_PYTHON_HINT_MESSAGE` remain optional overrides. Cache paths and their environment
variables belong to each Python runtime's `configure_runtime_environment()`;
the shell installer only prepares install, launcher, and model-domain roots.

Lockfile-owned environments may set
`RUNTIME_PREPARE_SOURCES_PHASE=before-environment` when the environment manager
needs an upstream project and lock before creating the environment. Setting
`RUNTIME_ENVIRONMENT_OWNS_PYTHON=1` skips common Python selection and requires a
`runtime_create_environment` hook; the hook must create an executable
`${VENV_DIR}/bin/python`. ACE-Step combines both declarations so upstream `uv`
owns Python 3.11 discovery and performs its exact frozen sync before the local
ModoForge runtime package is installed and checked.

Strict CUDA/source-build adopters use `installer_resolve_cuda_toolkit()` and
`installer_require_cpp_compiler()` for build prerequisites,
`installer_env_flag_enabled()` for validated opt-out flags,
`installer_replace_managed_symlink()` for upstream model links, and the optional
clone-filter argument of `installer_checkout_source()`. Native dependency names,
versions, ordering, and diagnostics remain runtime-owned.

Minimal adopter shape:

```bash
#!/usr/bin/env bash
set -euo pipefail

RUNTIME_NAME="example"
RUNTIME_PROFILES=(cpu cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_UV_PYTHON_VERSION="3.12"
RUNTIME_LAUNCHERS=(generate generate doctor doctor models-list "models list")

runtime_install_dependencies() {
    installer_venv_pip install --upgrade pip wheel
    installer_venv_pip install "${PACKAGE_ROOT}"
}

source "$(dirname "$0")/install-common.sh"
installer_main "$@"
```

The engine deliberately does not contain Torch/CUDA matrices, model/provider
names, system-package installation, source patches, or native-extension build
policy.

Known CLI failures optionally use a JSON envelope written only to stderr via
`--envelope-error`; successful protocol output remains on stdout. Environment
configuration, argument preparation, and command execution share that boundary,
while native argparse usage errors remain argparse-owned.
