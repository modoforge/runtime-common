#!/usr/bin/env bash
# Stage 2b (app) image installer.
# Installs the runtime package offline, verifies dependency health and base
# protection, generates launchers and manifest.json, and runs optional app hooks.

set -euo pipefail

PKG_SRC_DIR="${1:?usage: image_app.sh <runtime-src-dir> <app-input-dir>}"
APP_INPUT="${2:?usage: image_app.sh <runtime-src-dir> <app-input-dir>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${RUNTIME_DIR:?}"
: "${MODOFORGE_RUNTIME_NAME:?}"
: "${MODOFORGE_RUNTIME_PROFILE:?}"
: "${RUNTIME_CUDA_TAG:?}"

export INSTALL_MODE=image
export PROFILE="${MODOFORGE_RUNTIME_PROFILE}"
export CUDA_TAG="${RUNTIME_CUDA_TAG}"
export INSTALL_DIR="${RUNTIME_DIR}"
export BIN_DIR="${RUNTIME_DIR}/bin"
export THIRD_PARTY_DIR="${RUNTIME_DIR}/third_party"
export RUNTIME_APP_HOOK_DIR="${APP_INPUT}/hooks"

IMAGE_PYTHON="${MODOFORGE_IMAGE_PYTHON:-python}"
export INSTALLER_PYTHON="${IMAGE_PYTHON}"

BUILD_STATE_DIR="${MODOFORGE_BUILD_STATE_DIR:-/var/tmp/modoforge-build}"
PROTECTED_BEFORE="${BUILD_STATE_DIR}/protected-before.txt"
PIP_CHECK_BEFORE="${BUILD_STATE_DIR}/pip-check-before.txt"
PIP_CHECK_AFTER="$(mktemp)"

cleanup() {
  rm -f "${PIP_CHECK_AFTER}"
}
trap cleanup EXIT

installer_is_image_mode() {
  return 0
}

installer_has_function() {
  declare -F "$1" >/dev/null 2>&1
}

installer_python() {
  "${IMAGE_PYTHON}" "$@"
}

bash "${SCRIPT_DIR}/image_install_pkg.sh" "${PKG_SRC_DIR}"

if [[ -d "${APP_INPUT}/manifests" ]] && [[ -n "$(ls -A "${APP_INPUT}/manifests" 2>/dev/null)" ]]; then
  mkdir -p "${INSTALL_DIR}/manifests"
  cp -R "${APP_INPUT}/manifests/." "${INSTALL_DIR}/manifests/"
fi

if [[ -n "${MODOFORGE_BASE_VLLM_VERSION:-}" && -f "${PIP_CHECK_BEFORE}" ]]; then
  if ! "${IMAGE_PYTHON}" -m pip check > "${PIP_CHECK_AFTER}" 2>&1; then
    sort -u -o "${PIP_CHECK_AFTER}" "${PIP_CHECK_AFTER}"
    new_pip_issues="$(comm -13 "${PIP_CHECK_BEFORE}" "${PIP_CHECK_AFTER}" || true)"
    if [[ -n "${new_pip_issues}" ]]; then
      echo "error: runtime layer introduced broken requirements:" >&2
      echo "${new_pip_issues}" >&2
      exit 1
    fi
  fi
else
  "${IMAGE_PYTHON}" -m pip check
fi

if [[ -f "${RUNTIME_APP_HOOK_DIR}/app.sh" ]]; then
  source "${RUNTIME_APP_HOOK_DIR}/app.sh"
fi

if installer_has_function runtime_configure_launchers; then
  runtime_configure_launchers
fi

if [[ -f "${PROTECTED_BEFORE}" ]]; then
  "${IMAGE_PYTHON}" "${SCRIPT_DIR}/../deps/base_guard.py" diff-protected "${PROTECTED_BEFORE}"
fi

contract_args=(
  --mode image
  --runtime-name "${MODOFORGE_RUNTIME_NAME}"
  --profile "${PROFILE}"
  --cuda-tag "${CUDA_TAG}"
  --install-dir "${INSTALL_DIR}"
  --bin-dir "${BIN_DIR}"
  --modoforge-home /opt/modoforge
  --models-dir /models
)

if declare -p RUNTIME_EXTRA_LAUNCHERS >/dev/null 2>&1; then
  for ((idx = 0; idx < ${#RUNTIME_EXTRA_LAUNCHERS[@]}; idx += 2)); do
    contract_args+=(--extra-launcher "${RUNTIME_EXTRA_LAUNCHERS[idx]}=${RUNTIME_EXTRA_LAUNCHERS[idx + 1]}")
  done
fi

if declare -p RUNTIME_LAUNCHER_ENV_NAMES >/dev/null 2>&1; then
  for ((idx = 0; idx < ${#RUNTIME_LAUNCHER_ENV_NAMES[@]}; idx++)); do
    contract_args+=(--env "${RUNTIME_LAUNCHER_ENV_NAMES[idx]}=${RUNTIME_LAUNCHER_ENV_VALUES[idx]}")
  done
fi

if declare -p RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES >/dev/null 2>&1; then
  for ((idx = 0; idx < ${#RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES[@]}; idx++)); do
    contract_args+=(--default-env "${RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES[idx]}=${RUNTIME_LAUNCHER_DEFAULT_ENV_VALUES[idx]}")
  done
fi

if declare -p RUNTIME_LAUNCHER_PREPEND_PATH_NAMES >/dev/null 2>&1; then
  for ((idx = 0; idx < ${#RUNTIME_LAUNCHER_PREPEND_PATH_NAMES[@]}; idx++)); do
    contract_args+=(--prepend-path "${RUNTIME_LAUNCHER_PREPEND_PATH_NAMES[idx]}=${RUNTIME_LAUNCHER_PREPEND_PATH_VALUES[idx]}")
  done
fi

if installer_has_function runtime_manifest_extra_json; then
  manifest_extra_json="$(runtime_manifest_extra_json)"
  if [[ -n "${manifest_extra_json}" && "${manifest_extra_json}" != "{}" ]]; then
    contract_args+=(--manifest-extra-json "${manifest_extra_json}")
  fi
fi

"${IMAGE_PYTHON}" "${SCRIPT_DIR}/write_contract.py" "${contract_args[@]}"

image_package="modoforge-${MODOFORGE_RUNTIME_NAME}-runtime"
"${BIN_DIR}/${image_package}" manifest install \
  --input "${INSTALL_DIR}/manifest.json" \
  --output "${INSTALL_DIR}/manifest.json"

if installer_has_function runtime_after_app; then
  runtime_after_app
fi

rm -rf "${BUILD_STATE_DIR}"
