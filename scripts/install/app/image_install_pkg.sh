#!/usr/bin/env bash
# Offline single-package installer for Stage 2 (runtime-common or runtime app).
# Copies the read-only mounted source directory to a temporary path so build
# backends never fail on a read-only bind mount.

set -euo pipefail

SRC_DIR="${1:?usage: image_install_pkg.sh <package-source-dir>}"
IMAGE_PYTHON="${MODOFORGE_IMAGE_PYTHON:-python}"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

cp -R "${SRC_DIR}/." "${TMP_DIR}/"
"${IMAGE_PYTHON}" -m pip install --no-deps --no-build-isolation "${TMP_DIR}"
