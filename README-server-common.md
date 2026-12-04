# ModoForge runtime server common

Canonical source for `modoforge_runtime_server_common`, the shared HTTP server
package vendored into runtime wheels that expose persistent server commands.

The package root and domain package initializers are intentionally lightweight.
Consumers import only the domain module they need, for example
`modoforge_runtime_server_common.tts.server`.

Edit the package in the consumer's `runtime-common/src/` checkout. From the
consumer repository root run `python runtime-common/scripts/sync_packages.py .`,
then repeat with `--check`. The runtime wheel includes its own copy.
