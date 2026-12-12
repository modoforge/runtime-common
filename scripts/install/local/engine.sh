#!/usr/bin/env bash
# Local ModoForge runtime installer engine.
#
# Sourced by runtimes/<runtime>/scripts/install/install.sh.
# Reuses install/deps/common.sh, install/deps/extract_deps.py, and
# install/app/write_contract.py so local and image installs share one logic source.

if [[ -n "${MODOFORGE_LOCAL_INSTALLER_LOADED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
readonly MODOFORGE_LOCAL_INSTALLER_LOADED=1

LOCAL_ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_ROOT_DIR="$(cd "${LOCAL_ENGINE_DIR}/.." && pwd)"
DEPS_SUPPORT_DIR="${INSTALL_ROOT_DIR}/deps"
APP_SUPPORT_DIR="${INSTALL_ROOT_DIR}/app"

export INSTALL_MODE=local

source "${DEPS_SUPPORT_DIR}/common.sh"

installer_require_variable() {
  local name="$1"
  local value
  if ! declare -p "${name}" >/dev/null 2>&1; then
    installer_error "required installer declaration is missing: ${name}"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
  value="${!name}"
  if [[ -z "${value}" ]]; then
    installer_error "required installer declaration is empty: ${name}"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
}

installer_require_array() {
  local name="$1"
  if ! declare -p "${name}" >/dev/null 2>&1; then
    installer_error "required installer array is missing: ${name}"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
}

installer_find_uv() {
  UV_BIN="${UV_BIN:-}"
  if [[ -z "${UV_BIN}" ]] && command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
  fi
}

installer_find_config_python() {
  local candidate
  for candidate in "${PYTHON_BIN:-}" python3 python3.13 python3.12 python3.11 python3.10 python; do
    [[ -n "${candidate}" ]] || continue
    if "${candidate}" -c '
try:
    import tomllib
except ImportError:
    from pip._vendor import tomli
' >/dev/null 2>&1; then
      INSTALLER_CONFIG_PYTHON=("${candidate}")
      return 0
    fi
  done
  installer_find_uv
  if [[ -n "${UV_BIN}" ]]; then
    INSTALLER_CONFIG_PYTHON=("${UV_BIN}" run --no-project --python 3.12)
    return 0
  fi
  installer_error "reading pyproject.toml requires Python 3.10+ with pip/tomllib, or uv"
  return "${INSTALLER_SOFTWARE_ERROR}"
}

installer_read_config() {
  local declarations
  declarations="$("${INSTALLER_CONFIG_PYTHON[@]}" "${RUNTIME_COMMON_DIR}/scripts/runtime_config.py" \
    bash "${RUNTIME_DIR}/pyproject.toml" "$@")" || return $?
  eval "${declarations}"
}

installer_initialize_runtime_identity() {
  local normalized_name
  normalized_name="${RUNTIME_NAME//-/_}"
  RUNTIME_HOME_ENV="MODOFORGE_$(printf '%s' "${normalized_name}" | tr '[:lower:]' '[:upper:]')_HOME"
  RUNTIME_MODEL_DOMAIN="${RUNTIME_MODEL_DOMAIN:-${normalized_name}}"
}

installer_initialize_python_candidates() {
  local maximum maximum_major maximum_minor minimum_major minimum_minor minor
  installer_require_variable RUNTIME_PYTHON_MIN || return $?
  maximum="${RUNTIME_PYTHON_MAX_EXCLUSIVE:-${RUNTIME_DEFAULT_PYTHON}}"
  if [[ -z "${maximum}" ]]; then
    installer_error "configuration is missing a Python upper bound and default"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
  minimum_major="${RUNTIME_PYTHON_MIN%%.*}"
  minimum_minor="${RUNTIME_PYTHON_MIN#*.}"
  maximum_major="${maximum%%.*}"
  maximum_minor="${maximum#*.}"
  if [[ "${minimum_major}" != "${maximum_major}" ]]; then
    installer_error "Python candidate inference does not support cross-major ranges"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
  if [[ -n "${RUNTIME_PYTHON_MAX_EXCLUSIVE:-}" ]]; then
    maximum_minor=$((maximum_minor - 1))
  fi
  RUNTIME_PYTHON_CANDIDATES=()
  for ((minor = maximum_minor; minor >= minimum_minor; minor--)); do
    RUNTIME_PYTHON_CANDIDATES+=("python${minimum_major}.${minor}")
  done
  RUNTIME_PYTHON_CANDIDATES+=(python3)
}

installer_profile_uses_cuda() {
  local profile="$1"
  if declare -p RUNTIME_CUDA_PROFILES >/dev/null 2>&1 && (( ${#RUNTIME_CUDA_PROFILES[@]} > 0 )); then
    installer_value_in_array "${profile}" "${RUNTIME_CUDA_PROFILES[@]}"
  else
    [[ "${profile}" == "cuda" ]]
  fi
}

installer_profile_supports_cuda_tag() {
  local profile="$1"
  installer_profile_uses_cuda "${profile}" || return 1
  declare -p RUNTIME_CUDA_TAGS >/dev/null 2>&1 || return 1
  (( ${#RUNTIME_CUDA_TAGS[@]} > 0 ))
}

installer_runtime_supports_cuda_tag() {
  local profile
  for profile in "${RUNTIME_PROFILES[@]}"; do
    installer_profile_supports_cuda_tag "${profile}" && return 0
  done
  return 1
}

installer_usage() {
  local profiles cuda_tags_description
  profiles="$(installer_join_by ', ' "${RUNTIME_PROFILES[@]}")"
  echo -n "usage: ${INSTALLER_ENTRYPOINT:-$0} <profile> [install_dir]" >&2
  installer_runtime_supports_cuda_tag && echo -n " [--cuda <tag>]" >&2
  echo " [--phase all|deps|app]" >&2
  echo "profiles: ${profiles}" >&2
  echo "python: ${RUNTIME_REQUIRES_PYTHON}" >&2
  if installer_runtime_supports_cuda_tag; then
    cuda_tags_description="$(installer_join_by ', ' "${RUNTIME_CUDA_TAGS[@]}")"
    if (( ${#RUNTIME_CUDA_TAGS[@]} > 1 )); then
      cuda_tags_description="${cuda_tags_description} (default: ${RUNTIME_DEFAULT_CUDA_TAG})"
    fi
    echo "cuda tags: ${cuda_tags_description}" >&2
  fi
  if installer_has_function runtime_usage_extra; then
    runtime_usage_extra >&2
  fi
}

installer_parse_args() {
  PROFILE=""
  INSTALL_DIR="${INSTALL_DIR:-}"
  CUDA_TAG="${CUDA_TAG:-}"
  INSTALL_PHASE="${INSTALL_PHASE:-all}"
  INSTALLER_HELP_REQUESTED=0

  while [[ $# -gt 0 ]]; do
    case "$1" in
      -h|--help)
        installer_usage
        INSTALLER_HELP_REQUESTED=1
        shift
        ;;
      --cuda)
        shift
        [[ -n "${1:-}" ]] || { installer_error "--cuda requires a tag"; return "${INSTALLER_USAGE_ERROR}"; }
        CUDA_TAG="$1"
        shift
        ;;
      --cuda=*)
        CUDA_TAG="${1#--cuda=}"
        [[ -n "${CUDA_TAG}" ]] || { installer_error "--cuda requires a tag"; return "${INSTALLER_USAGE_ERROR}"; }
        shift
        ;;
      --phase)
        shift
        [[ -n "${1:-}" ]] || { installer_error "--phase requires all, deps, or app"; return "${INSTALLER_USAGE_ERROR}"; }
        INSTALL_PHASE="$1"
        shift
        ;;
      --phase=*)
        INSTALL_PHASE="${1#--phase=}"
        shift
        ;;
      --*)
        if ! installer_has_function runtime_parse_option; then
          installer_error "unknown flag: $1"
          installer_usage
          return "${INSTALLER_USAGE_ERROR}"
        fi
        RUNTIME_OPTION_CONSUMED=0
        runtime_parse_option "$@" || return $?
        case "${RUNTIME_OPTION_CONSUMED}" in
          1) shift ;;
          2) shift 2 ;;
          *)
            installer_error "runtime_parse_option must set RUNTIME_OPTION_CONSUMED to 1 or 2"
            return "${INSTALLER_SOFTWARE_ERROR}"
            ;;
        esac
        ;;
      -*)
        installer_error "unknown flag: $1"
        installer_usage
        return "${INSTALLER_USAGE_ERROR}"
        ;;
      *)
        if [[ -z "${PROFILE}" ]]; then
          PROFILE="$1"
        elif [[ -z "${INSTALL_DIR}" ]]; then
          INSTALL_DIR="$1"
        else
          installer_error "unexpected positional argument: $1"
          installer_usage
          return "${INSTALLER_USAGE_ERROR}"
        fi
        shift
        ;;
    esac
  done

  [[ "${INSTALLER_HELP_REQUESTED}" == "1" ]] && return 0
  if [[ -z "${PROFILE}" ]]; then
    installer_error "profile is required"
    installer_usage
    return "${INSTALLER_USAGE_ERROR}"
  fi
  case "${INSTALL_PHASE}" in
    all|deps|app) ;;
    *)
      installer_error "--phase must be all, deps, or app; got ${INSTALL_PHASE}"
      return "${INSTALLER_USAGE_ERROR}"
      ;;
  esac
}

installer_initialize_paths() {
  installer_initialize_runtime_identity
  INSTALLER_ENTRYPOINT="${INSTALLER_ENTRYPOINT:-$0}"
  MODOFORGE_HOME="${MODOFORGE_HOME:-${HOME}/.modoforge}"
  RUNTIMES_ROOT="${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME}/runtimes}"
  MODELS_ROOT="${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME}/models}"
  [[ -n "${INSTALL_DIR}" ]] || INSTALL_DIR="${RUNTIMES_ROOT}/${RUNTIME_NAME}/${PROFILE}"
  VENV_DIR="${VENV_DIR:-${INSTALL_DIR}/.venv}"
  BIN_DIR="${BIN_DIR:-${INSTALL_DIR}/bin}"
  MANIFEST="${MANIFEST:-${INSTALL_DIR}/manifest.json}"
  DOMAIN_MODELS_DIR="${DOMAIN_MODELS_DIR:-${MODELS_ROOT}/${RUNTIME_MODEL_DOMAIN}}"
  THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-${INSTALL_DIR}/third_party}"
  # Launchers and manifests must work from any working directory. Anchor
  # relative overrides before hooks run, preserving the venv's Python symlink.
  local name value
  for name in MODOFORGE_HOME RUNTIMES_ROOT MODELS_ROOT INSTALL_DIR VENV_DIR BIN_DIR \
              MANIFEST DOMAIN_MODELS_DIR THIRD_PARTY_DIR; do
    value="${!name}"
    if [[ "${value}" != /* ]]; then
      printf -v "${name}" '%s/%s' "${PWD%/}" "${value#./}"
    fi
  done
  VENV_PY="${VENV_DIR}/bin/python"
  INSTALLER_PYTHON="${VENV_PY}"
  export INSTALL_DIR VENV_DIR VENV_PY INSTALLER_PYTHON BIN_DIR THIRD_PARTY_DIR DOMAIN_MODELS_DIR MODELS_ROOT
}

installer_python_is_compatible() {
  local executable="$1"
  "${executable}" "${DEPS_SUPPORT_DIR}/base_guard.py" check-python \
    --min "${RUNTIME_PYTHON_MIN}" \
    --max-exclusive "${RUNTIME_PYTHON_MAX_EXCLUSIVE:-}" >/dev/null 2>&1
}

installer_print_python_hint() {
  local example_version="${INSTALLER_UV_PYTHON_VERSION:-${RUNTIME_DEFAULT_PYTHON}}"
  {
    echo "================================================================"
    echo "Please install Python ${RUNTIME_REQUIRES_PYTHON}, then re-run this script."
    echo
    echo "Examples:"
    echo "  Ubuntu / Debian: sudo apt-get install -y python${example_version} python${example_version}-venv python${example_version}-dev"
    if [[ "$(uname -s)" == "Darwin" ]]; then
      echo "  macOS (Homebrew): brew install python@${example_version}"
    fi
    echo "  uv: uv python install ${example_version}"
    echo
    echo "Or set PYTHON_BIN=/abs/path/to/python before running this script."
    echo "================================================================"
  } >&2
}

installer_select_python() {
  local candidate
  PYTHON_BIN="${PYTHON_BIN:-}"
  installer_find_uv

  if [[ -n "${PYTHON_BIN}" ]]; then
    command -v "${PYTHON_BIN}" >/dev/null 2>&1 || {
      installer_error "PYTHON_BIN points to a missing interpreter: ${PYTHON_BIN}"
      installer_print_python_hint
      return "${INSTALLER_USAGE_ERROR}"
    }
    if ! installer_python_is_compatible "${PYTHON_BIN}"; then
      installer_error "${RUNTIME_NAME} requires Python ${RUNTIME_REQUIRES_PYTHON}"
      installer_print_python_hint
      return "${INSTALLER_USAGE_ERROR}"
    fi
    return 0
  fi

  for candidate in "${RUNTIME_PYTHON_CANDIDATES[@]}"; do
    command -v "${candidate}" >/dev/null 2>&1 || continue
    if installer_python_is_compatible "${candidate}"; then
      PYTHON_BIN="${candidate}"
      return 0
    fi
  done

  if [[ -n "${UV_BIN}" && -n "${INSTALLER_UV_PYTHON_VERSION:-}" ]]; then
    echo "info: no compatible Python found; installing Python ${INSTALLER_UV_PYTHON_VERSION} with uv" >&2
    "${UV_BIN}" python install "${INSTALLER_UV_PYTHON_VERSION}"
    PYTHON_BIN="$("${UV_BIN}" python find --no-project "${INSTALLER_UV_PYTHON_VERSION}")"
    installer_python_is_compatible "${PYTHON_BIN}" && return 0
  fi

  installer_error "no compatible Python interpreter found for ${RUNTIME_NAME}"
  installer_print_python_hint
  return "${INSTALLER_USAGE_ERROR}"
}

installer_create_environment() {
  if [[ -x "${VENV_PY}" ]]; then
    if ! installer_python_is_compatible "${VENV_PY}"; then
      installer_error "existing venv at ${VENV_DIR} uses incompatible Python; remove it or choose a new install_dir"
      installer_print_python_hint
      return "${INSTALLER_USAGE_ERROR}"
    fi
    return 0
  fi
  if [[ -n "${UV_BIN}" ]]; then
    "${UV_BIN}" venv --python "${PYTHON_BIN}" "${VENV_DIR}"
  else
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  fi
  [[ -x "${VENV_PY}" ]] || {
    installer_error "environment creation did not produce ${VENV_PY}"
    return "${INSTALLER_SOFTWARE_ERROR}"
  }
}

installer_run_venv_pip() {
  local command="${1:-}"
  local isolate_extra_indexes="${2:-0}"
  local wheelhouse="${MODOFORGE_WHEELHOUSE:-}"
  local argument
  shift 2

  local -a constraint_args=()
  if [[ "${command}" == "install" && -n "${INSTALLER_CONSTRAINTS_FILE:-}" && -s "${INSTALLER_CONSTRAINTS_FILE}" ]]; then
    constraint_args=(--constraint "${INSTALLER_CONSTRAINTS_FILE}")
  fi

  if [[ -n "${UV_BIN:-}" ]]; then
    local -a uv_environment=()
    local -a uv_arguments=()
    if [[ -n "${wheelhouse}" && ( "${command}" == "install" || "${command}" == "download" ) ]]; then
      uv_arguments+=(--find-links "${wheelhouse}")
    fi
    if [[ -n "${PIP_INDEX_URL:-}" && -z "${UV_DEFAULT_INDEX:-}" && -z "${UV_INDEX_URL:-}" ]]; then
      uv_environment+=("UV_DEFAULT_INDEX=${PIP_INDEX_URL}")
    fi
    if [[ "${isolate_extra_indexes}" == "1" ]]; then
      uv_environment+=("PIP_EXTRA_INDEX_URL=" "UV_EXTRA_INDEX_URL=")
    elif [[ -n "${PIP_EXTRA_INDEX_URL:-}" && -z "${UV_EXTRA_INDEX_URL:-}" ]]; then
      uv_environment+=("UV_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}")
    fi
    env ${uv_environment[@]+"${uv_environment[@]}"} "${UV_BIN}" pip "${command}" --python "${VENV_PY}" \
      ${uv_arguments[@]+"${uv_arguments[@]}"} ${constraint_args[@]+"${constraint_args[@]}"} "$@"
  else
    local -a pip_arguments=()
    if [[ -n "${wheelhouse}" && ( "${command}" == "install" || "${command}" == "download" ) ]]; then
      pip_arguments+=(--find-links "${wheelhouse}")
    fi
    while (( $# > 0 )); do
      argument="$1"
      case "${argument}" in
        --refresh-package) shift 2 ;;
        --refresh-package=*) shift ;;
        *) pip_arguments+=("${argument}"); shift ;;
      esac
    done
    if [[ "${isolate_extra_indexes}" == "1" ]]; then
      env PIP_EXTRA_INDEX_URL= "${VENV_PY}" -m pip "${command}" ${constraint_args[@]+"${constraint_args[@]}"} ${pip_arguments[@]+"${pip_arguments[@]}"}
    else
      "${VENV_PY}" -m pip "${command}" ${constraint_args[@]+"${constraint_args[@]}"} ${pip_arguments[@]+"${pip_arguments[@]}"}
    fi
  fi
}

installer_complete_pytorch_dependencies() {
  local command="$1"
  local caller_disabled_dependencies="$2"
  local pytorch_install="$3"
  local argument
  local skip_value=0
  local -a dependency_arguments=()
  shift 3
  [[ "${command}" == "install" && "${caller_disabled_dependencies}" == "0" && "${pytorch_install}" == "1" ]] || return 0
  while (( $# > 0 )); do
    argument="$1"
    if [[ "${skip_value}" == "1" ]]; then
      skip_value=0
      shift
      continue
    fi
    case "${argument}" in
      --index-url|--extra-index-url|--find-links|--refresh-package) skip_value=1 ;;
      --index-url=*|--extra-index-url=*|--find-links=*|--refresh-package=*|--no-index|--no-deps) ;;
      *) dependency_arguments+=("${argument}") ;;
    esac
    shift
  done
  echo "info: resolving PyTorch runtime dependencies from the general package indexes" >&2
  installer_run_venv_pip "${command}" 0 ${dependency_arguments[@]+"${dependency_arguments[@]}"}
}

installer_local_pip() {
  local command="${1:-}"
  local argument
  local expect_index_url=0
  local explicit_extra_index=0
  local no_deps=0
  local isolate_extra_indexes=0
  local pytorch_index_base="${MODOFORGE_PYTORCH_INDEX_BASE:-}"
  local pytorch_index_url=""
  local pytorch_find_links_base="${MODOFORGE_PYTORCH_FIND_LINKS_BASE:-}"
  local pytorch_fallback_index_url=""
  local pytorch_repository=""
  local replace_index_url=0
  local -a fallback_arguments=()
  local -a original_arguments=()
  local -a mirror_arguments=()
  shift
  original_arguments=("$@")

  for argument in ${original_arguments[@]+"${original_arguments[@]}"}; do
    if [[ "${expect_index_url}" == "1" ]]; then
      if [[ -n "${pytorch_index_base}" && "${argument}" == "${pytorch_index_base}/"* ]]; then
        isolate_extra_indexes=1
        pytorch_index_url="${argument}"
      fi
      expect_index_url=0
      continue
    fi
    case "${argument}" in
      --index-url) expect_index_url=1 ;;
      --index-url=*)
        if [[ -n "${pytorch_index_base}" && "${argument#--index-url=}" == "${pytorch_index_base}/"* ]]; then
          isolate_extra_indexes=1
          pytorch_index_url="${argument#--index-url=}"
        fi
        ;;
      --extra-index-url|--extra-index-url=*) explicit_extra_index=1 ;;
      --no-deps) no_deps=1 ;;
    esac
  done
  if [[ "${explicit_extra_index}" == "1" ]]; then
    isolate_extra_indexes=0
    pytorch_index_url=""
  fi
  if [[ "${isolate_extra_indexes}" == "1" && "${no_deps}" == "0" ]]; then
    original_arguments=(--no-deps ${original_arguments[@]+"${original_arguments[@]}"})
  fi
  if [[ -n "${pytorch_index_url}" ]]; then
    pytorch_repository="${pytorch_index_url#${pytorch_index_base}/}"
  fi
  if [[ -n "${pytorch_index_url}" && -n "${pytorch_find_links_base}" ]]; then
    mirror_arguments=(--no-index --find-links "${pytorch_find_links_base}/${pytorch_repository}/")
    expect_index_url=0
    for argument in "${original_arguments[@]}"; do
      if [[ "${expect_index_url}" == "1" ]]; then
        expect_index_url=0
        continue
      fi
      case "${argument}" in
        --index-url) expect_index_url=1 ;;
        --index-url=*) ;;
        *) mirror_arguments+=("${argument}") ;;
      esac
    done
    echo "info: trying PyTorch wheels from ${pytorch_find_links_base}/${pytorch_repository}/" >&2
    if installer_run_venv_pip "${command}" 1 "${mirror_arguments[@]}"; then
      installer_complete_pytorch_dependencies \
        "${command}" "${no_deps}" "${isolate_extra_indexes}" "${original_arguments[@]}"
      return $?
    fi
    echo "info: PyTorch wheel mirror did not satisfy the request; falling back to ${pytorch_index_url}" >&2
  fi

  if installer_run_venv_pip "${command}" "${isolate_extra_indexes}" ${original_arguments[@]+"${original_arguments[@]}"}; then
    installer_complete_pytorch_dependencies \
      "${command}" "${no_deps}" "${isolate_extra_indexes}" ${original_arguments[@]+"${original_arguments[@]}"}
    return $?
  fi
  if [[ -z "${pytorch_index_url}" || "${INSTALLER_DEFAULT_PYTORCH_INDEX_BASE}" == "${pytorch_index_base}" ]]; then
    return 1
  fi

  pytorch_fallback_index_url="${INSTALLER_DEFAULT_PYTORCH_INDEX_BASE}/${pytorch_repository}"
  for argument in "${original_arguments[@]}"; do
    if [[ "${replace_index_url}" == "1" ]]; then
      fallback_arguments+=("${pytorch_fallback_index_url}")
      replace_index_url=0
      continue
    fi
    case "${argument}" in
      --index-url) fallback_arguments+=("${argument}"); replace_index_url=1 ;;
      --index-url=*) fallback_arguments+=("--index-url=${pytorch_fallback_index_url}") ;;
      *) fallback_arguments+=("${argument}") ;;
    esac
  done
  echo "info: PyTorch index did not satisfy the request; falling back to ${pytorch_fallback_index_url}" >&2
  installer_run_venv_pip "${command}" 1 "${fallback_arguments[@]}" || return $?
  installer_complete_pytorch_dependencies \
    "${command}" "${no_deps}" "${isolate_extra_indexes}" "${original_arguments[@]}"
}

installer_install_default_pytorch() {
  [[ "${RUNTIME_SKIP_DEFAULT_PYTORCH:-0}" != "1" ]] || return 0
  (( ${#RUNTIME_PYTORCH[@]} > 0 )) || return 0
  if installer_profile_uses_cuda "${PROFILE}"; then
    installer_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" "${RUNTIME_PYTORCH[@]}"
  elif [[ "${PROFILE}" == "cpu" && "$(uname -s)" == "Linux" ]]; then
    installer_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/cpu" "${RUNTIME_PYTORCH[@]}"
  else
    installer_pip install "${RUNTIME_PYTORCH[@]}"
  fi
}

installer_write_local_contract() {
  if installer_has_function runtime_configure_launchers; then
    runtime_configure_launchers
  fi

  local -a contract_args=(
    --mode local
    --runtime-name "${RUNTIME_NAME}"
    --profile "${PROFILE}"
    --install-dir "${INSTALL_DIR}"
    --bin-dir "${BIN_DIR}"
    --venv-dir "${VENV_DIR}"
    --manifest "${MANIFEST}"
    --modoforge-home "${MODOFORGE_HOME}"
    --models-dir "${MODELS_ROOT}"
    --python-executable "${VENV_PY}"
  )
  if installer_profile_supports_cuda_tag "${PROFILE}"; then
    contract_args+=(--cuda-tag "${CUDA_TAG}")
  fi

  local idx
  if declare -p RUNTIME_EXTRA_LAUNCHERS >/dev/null 2>&1 && (( ${#RUNTIME_EXTRA_LAUNCHERS[@]} > 0 )); then
    for ((idx = 0; idx < ${#RUNTIME_EXTRA_LAUNCHERS[@]}; idx += 2)); do
      contract_args+=(--extra-launcher "${RUNTIME_EXTRA_LAUNCHERS[idx]}=${RUNTIME_EXTRA_LAUNCHERS[idx + 1]}")
    done
  fi
  if declare -p RUNTIME_LAUNCHER_ENV_NAMES >/dev/null 2>&1 && (( ${#RUNTIME_LAUNCHER_ENV_NAMES[@]} > 0 )); then
    for ((idx = 0; idx < ${#RUNTIME_LAUNCHER_ENV_NAMES[@]}; idx++)); do
      contract_args+=(--env "${RUNTIME_LAUNCHER_ENV_NAMES[idx]}=${RUNTIME_LAUNCHER_ENV_VALUES[idx]}")
    done
  fi
  if declare -p RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES >/dev/null 2>&1 && (( ${#RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES[@]} > 0 )); then
    for ((idx = 0; idx < ${#RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES[@]}; idx++)); do
      contract_args+=(--default-env "${RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES[idx]}=${RUNTIME_LAUNCHER_DEFAULT_ENV_VALUES[idx]}")
    done
  fi
  if declare -p RUNTIME_LAUNCHER_PREPEND_PATH_NAMES >/dev/null 2>&1 && (( ${#RUNTIME_LAUNCHER_PREPEND_PATH_NAMES[@]} > 0 )); then
    for ((idx = 0; idx < ${#RUNTIME_LAUNCHER_PREPEND_PATH_NAMES[@]}; idx++)); do
      contract_args+=(--prepend-path "${RUNTIME_LAUNCHER_PREPEND_PATH_NAMES[idx]}=${RUNTIME_LAUNCHER_PREPEND_PATH_VALUES[idx]}")
    done
  fi
  if installer_has_function runtime_manifest_extra_json; then
    local extra_json
    extra_json="$(runtime_manifest_extra_json)" || return $?
    if [[ -n "${extra_json}" && "${extra_json}" != "{}" ]]; then
      contract_args+=(--manifest-extra-json "${extra_json}")
    fi
  fi

  "${VENV_PY}" "${APP_SUPPORT_DIR}/write_contract.py" "${contract_args[@]}" || return $?
  if [[ "${RUNTIME_FINALIZE_MANIFEST:-1}" != "0" ]]; then
    "${BIN_DIR}/${RUNTIME_PACKAGE}" manifest install \
      --input "${MANIFEST}" \
      --output "${MANIFEST}"
  fi
}

installer_print_summary() {
  echo "installed ${RUNTIME_NAME} runtime at ${INSTALL_DIR}"
  echo "  venv:     ${VENV_DIR}"
  echo "  bin:      ${BIN_DIR}"
  echo "  models:   ${DOMAIN_MODELS_DIR}"
  echo "  manifest: ${MANIFEST}"
  if installer_has_function runtime_print_summary_extra; then
    runtime_print_summary_extra
  fi
}

installer_main() {
  RUNTIME_DEPS_HOOK_DIR="${RUNTIME_DIR}/scripts/install/deps"
  RUNTIME_APP_HOOK_DIR="${RUNTIME_DIR}/scripts/install/app"
  export RUNTIME_DEPS_HOOK_DIR RUNTIME_APP_HOOK_DIR

  if [[ -f "${RUNTIME_DEPS_HOOK_DIR}/deps.sh" ]]; then
    source "${RUNTIME_DEPS_HOOK_DIR}/deps.sh"
  fi
  if [[ -f "${RUNTIME_APP_HOOK_DIR}/app.sh" ]]; then
    source "${RUNTIME_APP_HOOK_DIR}/app.sh"
  fi

  installer_find_config_python || return $?
  installer_read_config || return $?
  INSTALLER_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-${RUNTIME_DEFAULT_PYTHON}}"
  installer_initialize_runtime_identity
  installer_initialize_python_candidates || return $?
  INSTALLER_ENTRYPOINT="${INSTALLER_ENTRYPOINT:-$0}"
  installer_parse_args "$@" || return $?
  [[ "${INSTALLER_HELP_REQUESTED}" == "1" ]] && return 0

  installer_read_config --profile "${PROFILE}" --cuda-tag "${CUDA_TAG}" || return "${INSTALLER_USAGE_ERROR}"
  installer_initialize_paths || return $?

  if installer_has_function runtime_validate_profile; then
    runtime_validate_profile || return $?
  fi

  INSTALLER_TMP_DEPS_DIR="$(mktemp -d)"
  trap 'rm -rf "${INSTALLER_TMP_DEPS_DIR:-}"' EXIT

  if [[ "${INSTALL_PHASE}" == "all" || "${INSTALL_PHASE}" == "deps" ]]; then
    if installer_has_function runtime_validate_host; then
      runtime_validate_host || return $?
    fi
    mkdir -p "${INSTALL_DIR}" "${BIN_DIR}" "${DOMAIN_MODELS_DIR}"
    installer_apply_network_mirrors || return $?
    installer_apply_github_mirror || return $?
    installer_select_python || return $?
    installer_create_environment || return $?

    "${INSTALLER_CONFIG_PYTHON[@]}" "${DEPS_SUPPORT_DIR}/extract_deps.py" \
      "${RUNTIME_DIR}/pyproject.toml" \
      --profile "${PROFILE}" \
      --cuda-tag "${CUDA_TAG}" \
      --output-dir "${INSTALLER_TMP_DEPS_DIR}" || return $?
    INSTALLER_CONSTRAINTS_FILE="${INSTALLER_TMP_DEPS_DIR}/constraints.txt"
    export INSTALLER_CONSTRAINTS_FILE

    installer_pip install --upgrade pip wheel || return $?
    installer_install_default_pytorch || return $?

    local source_phase="${RUNTIME_PREPARE_SOURCES_PHASE:-before-dependencies}"
    if [[ "${source_phase}" == "before-dependencies" ]] && installer_has_function runtime_prepare_sources; then
      runtime_prepare_sources || return $?
    fi
    if installer_has_function runtime_install_extra_deps; then
      runtime_install_extra_deps || return $?
    fi
    if [[ -s "${INSTALLER_TMP_DEPS_DIR}/requirements.txt" ]]; then
      installer_pip install -r "${INSTALLER_TMP_DEPS_DIR}/requirements.txt" ${RUNTIME_PYTORCH[@]+"${RUNTIME_PYTORCH[@]}"} || return $?
    fi
    if [[ "${source_phase}" == "after-dependencies" ]] && installer_has_function runtime_prepare_sources; then
      runtime_prepare_sources || return $?
    fi
    if installer_has_function runtime_after_deps; then
      runtime_after_deps || return $?
    fi
  fi

  if [[ "${INSTALL_PHASE}" == "all" || "${INSTALL_PHASE}" == "app" ]]; then
    [[ -x "${VENV_PY}" ]] || {
      installer_error "venv not found at ${VENV_DIR}; run --phase deps or --phase all first"
      return "${INSTALLER_USAGE_ERROR}"
    }
    installer_find_uv
    mkdir -p "${INSTALL_DIR}" "${BIN_DIR}" "${DOMAIN_MODELS_DIR}"
    installer_apply_network_mirrors || return $?
    installer_pip install --no-deps "${RUNTIME_COMMON_DIR}" "${RUNTIME_DIR}" || return $?
    if [[ "${RUNTIME_RUN_PIP_CHECK:-1}" != "0" ]]; then
      installer_pip check || return $?
    fi
    installer_write_local_contract || return $?
    if installer_has_function runtime_after_app; then
      runtime_after_app || return $?
    fi
  fi

  installer_print_summary
}
