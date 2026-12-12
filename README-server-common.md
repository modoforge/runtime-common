# ModoForge runtime server common

`modoforge_runtime_server_common` provides shared HTTP server code for runtimes
that expose persistent server commands. The `modoforge-runtime-common`
distribution provides this module along with `modoforge_runtime_common` and
`modoforge_runtime_protocol`.

The package root and domain package initializers are intentionally lightweight.
Consumers import only the domain module they need, for example
`modoforge_runtime_server_common.tts.server`.

Each consumer repository pins a `runtime-common/` submodule. Its runtimes
declare `modoforge-runtime-common` as a dependency and resolve it from the
submodule using a local uv source:

```toml
[tool.uv.sources]
modoforge-runtime-common = { path = "../../runtime-common" }
```

Local and image installers install the shared distribution directly from the
pinned submodule source. For shared server changes, edit
`src/modoforge_runtime_server_common/` in the shared repository, then update the
consumer's submodule pointer to the desired commit and test the affected
runtimes. See [Developing with a runtime repository](README.md#developing-with-a-runtime-repository).
