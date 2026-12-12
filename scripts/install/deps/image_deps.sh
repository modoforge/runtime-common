#!/usr/bin/env bash
# Stage 1 (deps) image installer.
# Installs system libraries, third-party sources, compiled extensions, and
# third-party Python dependencies without touching runtime source code.

set -euo pipefail

DEPS_INPUT="${1:?usage: image_deps.sh <deps-input-dir>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${RUNTIME_DIR:?}"
: "${MODOFORGE_RUNTIME_NAME:?}"
: "${MODOFORGE_RUNTIME_PROFILE:?}"
: "${RUNTIME_CUDA_TAG:?}"
: "${RUNTIME_PYTHON_MIN:?}"

export INSTALL_MODE=image
export PROFILE="${MODOFORGE_RUNTIME_PROFILE}"
export CUDA_TAG="${RUNTIME_CUDA_TAG}"
export INSTALL_DIR="${RUNTIME_DIR}"
export THIRD_PARTY_DIR="${RUNTIME_DIR}/third_party"
export RUNTIME_DEPS_HOOK_DIR="${DEPS_INPUT}/hooks"

IMAGE_PYTHON="${MODOFORGE_IMAGE_PYTHON:-python}"
export INSTALLER_PYTHON="${IMAGE_PYTHON}"

BUILD_STATE_DIR="${MODOFORGE_BUILD_STATE_DIR:-/var/tmp/modoforge-build}"
mkdir -p "${BUILD_STATE_DIR}"

PROTECTED_BEFORE="${BUILD_STATE_DIR}/protected-before.txt"
PIP_CHECK_BEFORE="${BUILD_STATE_DIR}/pip-check-before.txt"
INSTALLER_CONSTRAINTS_FILE="$(mktemp)"
REPORT="$(mktemp)"
export INSTALLER_CONSTRAINTS_FILE

source "${SCRIPT_DIR}/common.sh"

image_deps_cleanup() {
  local exit_code=$?
  trap - EXIT
  installer_apt_cleanup || exit_code=$?
  rm -f "${INSTALLER_CONSTRAINTS_FILE}" "${REPORT}"
  exit "${exit_code}"
}
trap image_deps_cleanup EXIT

if [[ "${MODOFORGE_BASE_CUDA_TAG:-cpu}" != "${RUNTIME_CUDA_TAG}" ]]; then
  installer_error "base CUDA tag ${MODOFORGE_BASE_CUDA_TAG:-cpu} does not match selected tag ${RUNTIME_CUDA_TAG}"
  exit "${INSTALLER_USAGE_ERROR}"
fi
export MODOFORGE_BASE_CUDA_TAG="${RUNTIME_CUDA_TAG}"

[[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" && \
   -z "${UV_PROJECT_ENVIRONMENT:-}" && -z "${PYTHONHOME:-}" && \
   -z "${PYTHONPATH:-}" ]] || {
  installer_error "image install must use the base image system Python, not a virtual environment"
  exit "${INSTALLER_USAGE_ERROR}"
}

"${IMAGE_PYTHON}" "${SCRIPT_DIR}/base_guard.py" check-python \
  --min "${RUNTIME_PYTHON_MIN}" \
  --max-exclusive "${RUNTIME_PYTHON_MAX_EXCLUSIVE:-}" \
  --require-base-prefix

"${IMAGE_PYTHON}" "${SCRIPT_DIR}/base_guard.py" check-base \
  --pytorch-pins "${RUNTIME_PYTORCH_PINS:-}"

if [[ -n "${MODOFORGE_BASE_VLLM_VERSION:-}" ]]; then
  "${IMAGE_PYTHON}" -m pip check > "${PIP_CHECK_BEFORE}" 2>&1 || true
  sort -u -o "${PIP_CHECK_BEFORE}" "${PIP_CHECK_BEFORE}"
fi

"${IMAGE_PYTHON}" "${SCRIPT_DIR}/base_guard.py" protected-constraints > "${PROTECTED_BEFORE}"
cat "${PROTECTED_BEFORE}" > "${INSTALLER_CONSTRAINTS_FILE}"
if [[ -s "${DEPS_INPUT}/constraints.txt" ]]; then
  cat "${DEPS_INPUT}/constraints.txt" >> "${INSTALLER_CONSTRAINTS_FILE}"
fi

installer_apply_network_mirrors
installer_apply_github_mirror

read_lines_into_array() {
  local file="$1"
  local target_var="$2"
  local line
  eval "${target_var}=()"
  [[ -s "${file}" ]] || return 0
  while IFS= read -r line; do
    [[ -n "${line}" ]] || continue
    eval "${target_var}+=(\"\${line}\")"
  done < "${file}"
}

read_lines_into_array "${DEPS_INPUT}/apt-runtime.txt" APT_RUNTIME_PKGS
read_lines_into_array "${DEPS_INPUT}/apt-build.txt" APT_BUILD_PKGS
if (( ${#APT_RUNTIME_PKGS[@]} > 0 )); then
  installer_apt_runtime "${APT_RUNTIME_PKGS[@]}"
fi
if (( ${#APT_BUILD_PKGS[@]} > 0 )); then
  installer_apt_build "${APT_BUILD_PKGS[@]}"
fi

if [[ -s "${DEPS_INPUT}/requirements.txt" ]] && grep -q 'git+' "${DEPS_INPUT}/requirements.txt" && ! command -v git >/dev/null 2>&1; then
  installer_apt_build git
fi

# Pre-install uv_build in deps stage so Stage 2 (common + app) installs offline
# with --no-deps --no-build-isolation in under one second.
if ! "${IMAGE_PYTHON}" -c 'import uv_build' >/dev/null 2>&1; then
  installer_pip install "uv_build>=0.10,<0.12"
fi

if [[ -f "${RUNTIME_DEPS_HOOK_DIR}/deps.sh" ]]; then
  source "${RUNTIME_DEPS_HOOK_DIR}/deps.sh"
fi

source_phase="${RUNTIME_PREPARE_SOURCES_PHASE:-before-dependencies}"
if [[ "${source_phase}" == "before-dependencies" ]] && installer_has_function runtime_prepare_sources; then
  runtime_prepare_sources
fi

if installer_has_function runtime_install_extra_deps; then
  runtime_install_extra_deps
fi

if [[ -s "${DEPS_INPUT}/requirements.txt" ]]; then
  pip_has_report=0
  install_args=()
  [[ ! -s "${INSTALLER_CONSTRAINTS_FILE}" ]] || install_args+=(--constraint "${INSTALLER_CONSTRAINTS_FILE}")
  if "${IMAGE_PYTHON}" -m pip install --help 2>/dev/null | grep -F -- '--report' >/dev/null; then
    install_args+=(--report "${REPORT}")
    pip_has_report=1
  fi
  "${IMAGE_PYTHON}" -m pip install ${install_args[@]+"${install_args[@]}"} -r "${DEPS_INPUT}/requirements.txt"

  if [[ "${pip_has_report}" == "1" ]]; then
    "${IMAGE_PYTHON}" "${SCRIPT_DIR}/base_guard.py" check-report "${REPORT}"
  fi
fi

if [[ "${source_phase}" == "after-dependencies" ]] && installer_has_function runtime_prepare_sources; then
  runtime_prepare_sources
fi

if installer_has_function runtime_after_deps; then
  runtime_after_deps
fi

"${IMAGE_PYTHON}" "${SCRIPT_DIR}/base_guard.py" check-interop
"${IMAGE_PYTHON}" "${SCRIPT_DIR}/base_guard.py" diff-protected "${PROTECTED_BEFORE}"
