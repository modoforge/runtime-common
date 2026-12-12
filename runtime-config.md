# Runtime configuration

Each runtime owns its `pyproject.toml`. The installer and external tools read
the same file. Run the validator with Python 3.11 or newer.

```bash
python3 runtime-common/scripts/runtime_config.py check .
python3 runtime-common/scripts/runtime_config.py json runtimes/asr/pyproject.toml
```

The Bash installer uses a Python with `tomllib` to read configuration. When
only uv is available, it runs the reader with uv-managed Python 3.12. The
interpreter used to read the file can differ from the runtime interpreter.
For example, FireRed ASR installs into Python 3.10.

## Package and installer profile

Use `project.name` and `project.scripts` for the package and CLI identity.
Use `project.requires-python` for the Python range. Schema version 1 accepts
`>=3.MIN` or `>=3.MIN,<3.MAX` because the installer selects by Python minor
and tests the selected interpreter against those boundaries. Use
`project.dependencies` and `project.optional-dependencies` for package
requirements. Use `default-python` for the installer’s uv fallback. An explicit
`PYTHON_BIN` must satisfy the range. `UV_PYTHON_VERSION` overrides the fallback
for an individual install.

```toml
[tool.modoforge.runtime]
schema-version = 1
default-python = "3.12"
profiles = ["cpu", "apple-silicon", "cuda"]

[tool.modoforge.runtime.platforms]
apple-silicon = ["darwin/arm64"]

[tool.modoforge.runtime.cuda]
profiles = ["cuda"]
tags = ["cu126", "cu128", "cu129"]
default-tag = "cu128"

[tool.modoforge.runtime.pytorch]
default = ["torch==2.8.0", "torchaudio==2.8.0"]
```

- `profiles` lists the local install profiles. `platforms` is optional and
  names the OS or OS and architecture for each restricted profile.
- The CUDA table applies to every profile in `cuda.profiles`. Its default tag
  must be in `cuda.tags`.
- The optional `extras` table maps profiles and CUDA tags to names already
  declared under `project.optional-dependencies`. The installer combines the
  selected profile and CUDA tag extras, in that order.
- The optional `pytorch` table selects the exact wheel requirements passed to
  the install hook. CUDA tag takes precedence, then profile, then `default`.
  Each selection is a complete array. Reference a package by name when
  `project.dependencies` already has an exact pin for it. Otherwise give the
  exact install pin.
- Optional `constraints` array declares transitive dependency bounds applied to
  every `pip install` pass (no standalone `constraints.txt` file is permitted).
- Optional `apt` table declares Debian/Ubuntu system packages for container
  builds under `apt.runtime` (kept in the final image) and `apt.build`
  (purged at the end of the `deps` stage).
- Provider-specific operations such as cloning a model implementation, selecting
  a derivative wheel, or compiling an extension run in the runtime's phased
  hooks under `scripts/install/deps/` and `scripts/install/app/`.

`json` returns the validated metadata for tooling. With `--profile` and an
optional `--cuda-tag`, it validates the requested install against the current
host and includes the resolved CUDA tag, PyTorch wheel pins, and extras. A
repository-level `check` validates every runtime in that repository.

## Discovery metadata

Provider Hub reads the same schema version 1 table and the static
`manifests/<kind>-<provider>.json` files. Each manifest declares its own
`kind` and `provider`. Do not duplicate this mapping in the project file.

```toml
[tool.modoforge.runtime]
schema-version = 1
default-python = "3.12"
profiles = ["cpu", "cuda"]
display-name = "Qwen TTS"
core-dependencies = ["qwen-tts", "torch", "torchaudio"]

[tool.modoforge.runtime.models]
download-dirs = ["./", "./_cache/huggingface/hub", "./_cache/torch"]
```

The display name, core dependency names and model table are optional.
Core dependency names select requirements already declared in the project
for diagnostic reports. Provider Hub reads the declared image variants.
The registry and namespace are selected at build or deployment time.
Override `home-env` only when the runtime does not use
`MODOFORGE_<RUNTIME_NAME>_HOME`.

Model download directories are relative to the model root. For credentials
needed by all providers, set `requires-keys = ["hf_token"]` under `models`.
For a single provider, declare `"requires_keys": ["hf_token"]` in its JSON
manifest. Store credential values outside the repository.

## Image variants

An optional `[[tool.modoforge.runtime.images]]` entry selects an explicit base
image and at least one Linux platform for a profile. A CUDA image can specify
a supported `cuda-tag`. If omitted, the build uses `cuda.default-tag` for
dependencies without publishing a CUDA version alias. The optional `extras` array overrides the
selected profile/CUDA extras for the image build (including `[]` when the base
image already supplies the extra's packages). When supplied, the `toolkit` inline
table identifies an image and its absolute toolkit directory.

```toml
[[tool.modoforge.runtime.images]]
profile = "cuda"
cuda-tag = "cu128"
platforms = ["linux/amd64"]
base = "ghcr.io/modoforge/runtime-base:torch2.8.0-py3.10-cu128-ffmpeg6.1.6"
```

Automatic tags use `ghcr.io/modoforge/<runtime-name>-runtime`. Pass
`--repository registry.example.org:5000/team` to build under a different
registry or namespace, keeping the runtime name and automatic tags.

The default CUDA image gets `:cuda` and, when `cuda-tag` is declared,
the same build also gets that tag (for example `:cu128`). For each platform,
a sole variant owns `:cuda` even if the local installer defaults to another
version. With multiple variants only the one matching `cuda.default-tag`
gets `:cuda`. If none matches, select a version explicitly and publish only
its version tag. CPU images use `:cpu`. Pass `--include-base-tag` to retain
a distinct base version alias. Explicit `--tag` arguments replace all automatic tags.

Local builds (including `--load`, `--no-load` and cache warming) select one
platform. The builder prefers the host architecture and falls back to the
sole declared platform. Use `--platform linux/amd64` to select one explicitly.

With `--push`, the builder sends all platforms for the selected variant to
one Buildx invocation, for example `--platform linux/amd64,linux/arm64`.
The builder must support each target architecture. Separate declarations
can share a build if every field except `platforms` matches. When the base,
CUDA tag, extras or toolkit differ, the combined push fails before staging.

A partial push cannot replace a shared profile, CUDA, base-version or
`deps-` tag. This check also applies to explicit tag names in any registry.
For a single-platform test push, pass both `--platform` and a distinct tag
such as `--tag registry.example.org/team/ocr-rapidocr-runtime:test-arm64`.
Use `--push --dry-run` to inspect the platform list and tags without publishing.

The validator rejects overlapping variants for the same profile, tag, and
platform. Image entries describe intended builds. Registry availability,
installed base contents, and provider inference are verified by the image
build and smoke tests. The phase-one audit records candidate base mappings
before their admission into the runtime configurations.


From a runtime repository root, initialize the shared submodule and run the
builder directly with Python 3.11 or newer. For example, in `runtime-tts`:

```bash
git submodule update --init runtime-common
python3 runtime-common/scripts/build_runtime_image.py --repo . --runtime tts-qwen --profile cuda --dry-run
```

If Python 3.11+ is unavailable, replace `python3` with
`uv run --no-project --python 3.12`. Remove `--dry-run` to build and load the
image locally. The builder projects
dependency-only metadata (`requirements.txt`, `constraints.txt`, `apt-*.txt`,
and `scripts/install/deps/`) into a deterministic `deps_input` staging context
and `scripts/install/app/` + `manifests/` into `app_input`, passing both along
with `runtime_common` as BuildKit named contexts. The two-stage Dockerfiles
(`deps` -> `runtime`) bind-mount only the files needed for each stage so
non-dependency edits never invalidate the `deps` stage cache. Use `--target deps`
to warm the dependency cache without exporting or tagging an image. Add
`--load` or `--push` to export this stage. Its automatic tags have a
`deps-` prefix (e.g. `:deps-cpu`, `:deps-cuda`, `:deps-cu124`).
An explicit `--tag` replaces those names and requires an export mode for this stage.


Set `MODOFORGE_PYPI_INDEX_URL` or `MODOFORGE_PYPI_EXTRA_INDEX_URL` to select a
PyPI mirror for a build. Set `PIP_DEFAULT_TIMEOUT` to change the pip download
timeout in seconds. The builder forwards these settings to the installation
step. Use `MODOFORGE_USE_CHINA_MIRRORS=1` to enable the default China mirrors
or set `MODOFORGE_GITHUB_MIRROR` to override the GitHub clone prefix.

## Checking runtime images

Run these commands from the consumer repository root.

```shell
python3 runtime-common/scripts/runtime_config.py check .
python3 runtime-common/scripts/runtime_config.py check . --base-images-dir ../runtime-base-images
```

The first command reads local runtime declarations only. The second also
checks every declared image and platform against the four local matrix JSON
files. Missing files or incompatible declarations fail the check. Neither
command fetches repositories, writes an index or contacts a registry. Use
Python with packaging or pip for the matrix check.

Verify and image workflows use the shared check-runtime-images action to
check out one snapshot of runtime-base-images main before validation.
To reproduce a CI result locally, use the base commit printed by the action.

PyTorch and vLLM rows provide Python, CUDA, package versions and platforms.
FFmpeg variants inherit the PyTorch parent selected by base_tag. Toolkit
references must match the CUDA version and copy directory. Validation uses
the selected profile pins and effective image extras. The external Python
3.12 slim Bookworm CPU image is reported separately. Other unknown image
references fail. For tag plus digest references, only the tag is checked.
The actual packages, registry availability and binary compatibility still
require an image build and smoke test.

## Publishing runtime images

In a consumer repository, manually run **Build runtime image** with the
runtime directory name, profile and optional CUDA tag. The default run has
read-only permissions and tests one platform. To publish, select `main` and
enable `publish`. The release job needs `packages: write` and Actions write
access to any existing GHCR package. Releases for one runtime and profile
run serially.

The build action uses `--load-for-publish` to load the complete variant into
Docker's containerd image store. Leave `platform` empty for a multi-platform
release. The builder rejects partial coverage of shared aliases. Its
`--image-info` JSON lists the runtime, platforms and ordered local tags.
The verification action runs `--version` and `doctor --environment-only` on
each platform and checks provider health against the runtime's manifests.
After every platform passes, the same job logs in and publishes that local
image to `ghcr.io/<owner>/<runtime>-runtime`. It pushes the commit tag
(`<profile>-<sha>` or `<cuda-tag>-<sha>` for a non-default variant) first,
then the other version aliases and finally the primary tag.

## Building and testing

Use `--dry-run` to inspect the Buildx command, `--target deps` to
build only the dependency stage, repeat `--tag` to set multiple output tags,
and pass `--push` for registry output. Container builds execute
`runtime-common/scripts/install/deps/image_deps.sh` and
`runtime-common/scripts/install/app/image_app.sh`; local installations use the
runtime's `scripts/install/install.sh` (supporting `--phase all|deps|app`).
