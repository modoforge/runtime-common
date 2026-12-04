#!/usr/bin/env bash
# Canonical ModoForge runtime installer engine.
#
# This file is a sourceable Bash library, not a standalone runtime installer.
# A runtime installer declares its contract, defines runtime-specific hooks, then
# sources this file and calls installer_main "$@".

if [[ -n "${MODOFORGE_RUNTIME_INSTALLER_LOADED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
readonly MODOFORGE_RUNTIME_INSTALLER_LOADED=1
readonly MODOFORGE_RUNTIME_INSTALLER_API_VERSION=1
readonly INSTALLER_USAGE_ERROR=64
readonly INSTALLER_SOFTWARE_ERROR=70
readonly INSTALLER_DEFAULT_PYTORCH_INDEX_BASE="https://download.pytorch.org/whl"
readonly INSTALLER_CHINA_PYPI_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
readonly INSTALLER_CHINA_PYPI_EXTRA_INDEX_URL="https://mirrors.aliyun.com/pypi/simple https://mirrors.cloud.tencent.com/pypi/simple"
readonly INSTALLER_CHINA_PYTORCH_INDEX_BASE="https://mirrors.nju.edu.cn/pytorch/whl"
readonly INSTALLER_CHINA_PYTORCH_FIND_LINKS_BASE="https://mirrors.aliyun.com/pytorch-wheels"
readonly INSTALLER_CHINA_GITHUB_MIRROR="https://gh-proxy.com/"
readonly INSTALLER_CHINA_HF_ENDPOINT="https://hf-mirror.com"

installer_has_function() {
  declare -F "$1" >/dev/null 2>&1
}

installer_error() {
  echo "error: $*" >&2
}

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

installer_initialize_runtime_identity() {
  local normalized_name
  normalized_name="${RUNTIME_NAME//-/_}"
  RUNTIME_PACKAGE="modoforge-${RUNTIME_NAME}-runtime"
  RUNTIME_MODULE="modoforge_${normalized_name}_runtime"
  RUNTIME_HOME_ENV="MODOFORGE_$(printf '%s' "${normalized_name}" | tr '[:lower:]' '[:upper:]')_HOME"
  RUNTIME_MODEL_DOMAIN="${RUNTIME_MODEL_DOMAIN:-${normalized_name}}"
}

installer_initialize_python_candidates() {
  local maximum
  local maximum_major
  local maximum_minor
  local minimum_major
  local minimum_minor
  local minor
  if declare -p RUNTIME_PYTHON_CANDIDATES >/dev/null 2>&1; then
    return 0
  fi
  if [[ "${RUNTIME_ENVIRONMENT_OWNS_PYTHON:-0}" == "1" ]]; then
    RUNTIME_PYTHON_CANDIDATES=()
    return 0
  fi
  installer_require_variable RUNTIME_PYTHON_MIN || return $?
  maximum="${RUNTIME_PYTHON_MAX_EXCLUSIVE:-${RUNTIME_UV_PYTHON_VERSION:-}}"
  if [[ -z "${maximum}" ]]; then
    installer_error "Python candidate inference requires RUNTIME_PYTHON_MAX_EXCLUSIVE or RUNTIME_UV_PYTHON_VERSION"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
  case "${RUNTIME_PYTHON_MIN}|${maximum}" in
    *[!0-9.|]*)
      installer_error "Python candidate inference requires major.minor version declarations"
      return "${INSTALLER_SOFTWARE_ERROR}"
      ;;
  esac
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
  if (( maximum_minor < minimum_minor )); then
    installer_error "Python candidate inference found an empty version range"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
  RUNTIME_PYTHON_CANDIDATES=()
  for ((minor = maximum_minor; minor >= minimum_minor; minor--)); do
    RUNTIME_PYTHON_CANDIDATES+=("python${minimum_major}.${minor}")
  done
  RUNTIME_PYTHON_CANDIDATES+=(python3)
}

installer_validate_declarations() {
  local name
  installer_require_variable RUNTIME_NAME || return $?
  case "${RUNTIME_NAME}" in
    *[!a-z0-9-]*|-*|*-|*--*)
      installer_error "RUNTIME_NAME must be kebab-case"
      return "${INSTALLER_SOFTWARE_ERROR}"
      ;;
  esac
  installer_initialize_runtime_identity
  installer_initialize_python_candidates || return $?
  installer_require_array RUNTIME_PROFILES || return $?
  installer_require_array RUNTIME_PYTHON_CANDIDATES || return $?
  installer_require_array RUNTIME_LAUNCHERS || return $?
  if ! installer_has_function runtime_install_dependencies; then
    installer_error "runtime_install_dependencies hook is required"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
  case "${RUNTIME_HOME_ENV}" in
    MODOFORGE_[A-Z0-9_]*) ;;
    *)
      installer_error "RUNTIME_HOME_ENV must be a MODOFORGE_* variable name"
      return "${INSTALLER_SOFTWARE_ERROR}"
      ;;
  esac
  if (( ${#RUNTIME_LAUNCHERS[@]} % 2 != 0 )); then
    installer_error "RUNTIME_LAUNCHERS must contain name/subcommand pairs"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
  if declare -p RUNTIME_LAUNCHER_ENV_NAMES >/dev/null 2>&1 || \
     declare -p RUNTIME_LAUNCHER_ENV_VALUES >/dev/null 2>&1; then
    installer_require_array RUNTIME_LAUNCHER_ENV_NAMES || return $?
    installer_require_array RUNTIME_LAUNCHER_ENV_VALUES || return $?
    if (( ${#RUNTIME_LAUNCHER_ENV_NAMES[@]} != ${#RUNTIME_LAUNCHER_ENV_VALUES[@]} )); then
      installer_error "launcher environment name/value arrays must have equal length"
      return "${INSTALLER_SOFTWARE_ERROR}"
    fi
  fi
  if declare -p RUNTIME_CUDA_PROFILES >/dev/null 2>&1; then
    installer_require_array RUNTIME_CUDA_PROFILES || return $?
    for name in "${RUNTIME_CUDA_PROFILES[@]}"; do
      if ! installer_value_in_array "${name}" "${RUNTIME_PROFILES[@]}"; then
        installer_error "RUNTIME_CUDA_PROFILES contains an unknown profile: ${name}"
        return "${INSTALLER_SOFTWARE_ERROR}"
      fi
    done
  fi
  if declare -p RUNTIME_CUDA_TAGS >/dev/null 2>&1; then
    installer_require_array RUNTIME_CUDA_TAGS || return $?
    if (( ${#RUNTIME_CUDA_TAGS[@]} > 0 )); then
      installer_require_variable RUNTIME_DEFAULT_CUDA_TAG || return $?
      if ! installer_value_in_array "${RUNTIME_DEFAULT_CUDA_TAG}" "${RUNTIME_CUDA_TAGS[@]}"; then
        installer_error "RUNTIME_DEFAULT_CUDA_TAG must be listed in RUNTIME_CUDA_TAGS"
        return "${INSTALLER_SOFTWARE_ERROR}"
      fi
    fi
  fi
  case "${RUNTIME_PREPARE_SOURCES_PHASE:-before-dependencies}" in
    before-environment|before-dependencies|after-dependencies) ;;
    *)
      installer_error "RUNTIME_PREPARE_SOURCES_PHASE must be before-environment, before-dependencies, or after-dependencies"
      return "${INSTALLER_SOFTWARE_ERROR}"
      ;;
  esac
  if [[ "${RUNTIME_ENVIRONMENT_OWNS_PYTHON:-0}" == "1" ]] && \
     ! installer_has_function runtime_create_environment; then
    installer_error "RUNTIME_ENVIRONMENT_OWNS_PYTHON requires runtime_create_environment"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
}

installer_join_by() {
  local separator="$1"
  shift
  local result=""
  local value
  for value in "$@"; do
    if [[ -n "${result}" ]]; then
      result="${result}${separator}"
    fi
    result="${result}${value}"
  done
  printf '%s' "${result}"
}

installer_profile_uses_cuda() {
  local profile="$1"
  if declare -p RUNTIME_CUDA_PROFILES >/dev/null 2>&1; then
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

installer_python_description() {
  if [[ -n "${RUNTIME_PYTHON_DESCRIPTION:-}" ]]; then
    printf '%s' "${RUNTIME_PYTHON_DESCRIPTION}"
  elif [[ -n "${RUNTIME_PYTHON_MIN:-}" && -n "${RUNTIME_PYTHON_MAX_EXCLUSIVE:-}" ]]; then
    printf '>=%s,<%s' "${RUNTIME_PYTHON_MIN}" "${RUNTIME_PYTHON_MAX_EXCLUSIVE}"
  elif [[ -n "${RUNTIME_PYTHON_MIN:-}" ]]; then
    printf '>=%s' "${RUNTIME_PYTHON_MIN}"
  elif [[ -n "${RUNTIME_PYTHON_MAX_EXCLUSIVE:-}" ]]; then
    printf '<%s' "${RUNTIME_PYTHON_MAX_EXCLUSIVE}"
  fi
  return 0
}

installer_usage() {
  local cuda_tags_description
  local profiles
  local python_description
  profiles="$(installer_join_by ', ' "${RUNTIME_PROFILES[@]}")"
  python_description="$(installer_python_description)"
  echo -n "usage: ${INSTALLER_ENTRYPOINT:-$0} <profile> [install_dir]" >&2
  installer_runtime_supports_cuda_tag && echo -n " [--cuda <tag>]" >&2
  echo >&2
  echo "profiles: ${profiles}" >&2
  if [[ -n "${python_description}" ]]; then
    echo "python: ${python_description}" >&2
  fi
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

installer_value_in_array() {
  local expected="$1"
  shift
  local value
  for value in "$@"; do
    [[ "${value}" == "${expected}" ]] && return 0
  done
  return 1
}

installer_parse_args() {
  PROFILE=""
  INSTALL_DIR="${INSTALL_DIR:-}"
  CUDA_TAG="${CUDA_TAG:-}"
  CUDA_TAG_REQUESTED=0
  [[ -n "${CUDA_TAG}" ]] && CUDA_TAG_REQUESTED=1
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
        if [[ -z "${1:-}" ]]; then
          installer_error "--cuda requires a tag"
          installer_usage
          return "${INSTALLER_USAGE_ERROR}"
        fi
        CUDA_TAG="$1"
        CUDA_TAG_REQUESTED=1
        shift
        ;;
      --cuda=*)
        CUDA_TAG="${1#--cuda=}"
        [[ -n "${CUDA_TAG}" ]] || {
          installer_error "--cuda requires a tag"
          return "${INSTALLER_USAGE_ERROR}"
        }
        CUDA_TAG_REQUESTED=1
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
  if ! installer_value_in_array "${PROFILE}" "${RUNTIME_PROFILES[@]}"; then
    installer_error "unknown profile: ${PROFILE}"
    return "${INSTALLER_USAGE_ERROR}"
  fi
  if installer_profile_supports_cuda_tag "${PROFILE}"; then
    CUDA_TAG="${CUDA_TAG:-${RUNTIME_DEFAULT_CUDA_TAG}}"
    if ! installer_value_in_array "${CUDA_TAG}" "${RUNTIME_CUDA_TAGS[@]}"; then
      installer_error "unsupported CUDA tag for ${RUNTIME_NAME}: ${CUDA_TAG}"
      return "${INSTALLER_USAGE_ERROR}"
    fi
  else
    if [[ "${CUDA_TAG_REQUESTED}" == "1" ]]; then
      installer_error "--cuda is not supported by profile: ${PROFILE}"
      return "${INSTALLER_USAGE_ERROR}"
    fi
    CUDA_TAG=""
  fi
}

installer_initialize_paths() {
  installer_initialize_runtime_identity
  INSTALLER_ENTRYPOINT="${INSTALLER_ENTRYPOINT:-$0}"
  MODOFORGE_HOME="${MODOFORGE_HOME:-${HOME}/.modoforge}"
  RUNTIMES_ROOT="${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME}/runtimes}"
  MODELS_ROOT="${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME}/models}"
  PACKAGE_ROOT="${PACKAGE_ROOT:-$(cd "$(dirname "${INSTALLER_ENTRYPOINT}")/.." && pwd)}"
  [[ -n "${INSTALL_DIR}" ]] || INSTALL_DIR="${RUNTIMES_ROOT}/${RUNTIME_NAME}/${PROFILE}"
  VENV_DIR="${VENV_DIR:-${INSTALL_DIR}/.venv}"
  VENV_PY="${VENV_DIR}/bin/python"
  BIN_DIR="${BIN_DIR:-${INSTALL_DIR}/bin}"
  MANIFEST="${MANIFEST:-${INSTALL_DIR}/manifest.json}"
  DOMAIN_MODELS_DIR="${DOMAIN_MODELS_DIR:-${MODELS_ROOT}/${RUNTIME_MODEL_DOMAIN}}"
  THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-${INSTALL_DIR}/third_party}"
}

installer_prepare_directories() {
  mkdir -p "${INSTALL_DIR}" "${BIN_DIR}" "${DOMAIN_MODELS_DIR}"
}

installer_apply_github_mirror() {
  local mirror="${MODOFORGE_GITHUB_MIRROR:-}"
  [[ -n "${mirror}" ]] || return 0
  case "${mirror}" in
    */) ;;
    *) mirror="${mirror}/" ;;
  esac
  echo "info: routing github.com clones through ${mirror}" >&2
  export GIT_CONFIG_GLOBAL=/dev/null
  export GIT_CONFIG_COUNT=2
  export GIT_CONFIG_KEY_0="url.${mirror}https://github.com/.insteadOf"
  export GIT_CONFIG_VALUE_0="https://github.com/"
  export GIT_CONFIG_KEY_1="url.${mirror}https://github.com/.insteadOf"
  export GIT_CONFIG_VALUE_1="git@github.com:"
}

installer_apply_network_mirrors() {
  local china_mirrors="${MODOFORGE_USE_CHINA_MIRRORS:-0}"
  case "${china_mirrors}" in
    1|true|TRUE|yes|YES)
      : "${PIP_INDEX_URL:=${INSTALLER_CHINA_PYPI_INDEX_URL}}"
      : "${PIP_EXTRA_INDEX_URL:=${INSTALLER_CHINA_PYPI_EXTRA_INDEX_URL}}"
      : "${MODOFORGE_PYTORCH_INDEX_BASE:=${INSTALLER_CHINA_PYTORCH_INDEX_BASE}}"
      : "${MODOFORGE_PYTORCH_FIND_LINKS_BASE:=${INSTALLER_CHINA_PYTORCH_FIND_LINKS_BASE}}"
      : "${MODOFORGE_GITHUB_MIRROR:=${INSTALLER_CHINA_GITHUB_MIRROR}}"
      if [[ -z "${MODOFORGE_HF_ENDPOINT:-}" && -z "${HF_ENDPOINT:-}" ]]; then
        MODOFORGE_HF_ENDPOINT="${INSTALLER_CHINA_HF_ENDPOINT}"
      fi
      ;;
    ''|0|false|FALSE|no|NO) ;;
    *)
      installer_error "MODOFORGE_USE_CHINA_MIRRORS must be a boolean value; got ${china_mirrors}"
      return "${INSTALLER_USAGE_ERROR}"
      ;;
  esac

  if [[ -n "${MODOFORGE_PYPI_INDEX_URL:-}" ]]; then
    PIP_INDEX_URL="${MODOFORGE_PYPI_INDEX_URL}"
  fi
  if [[ -n "${MODOFORGE_PYPI_EXTRA_INDEX_URL:-}" ]]; then
    PIP_EXTRA_INDEX_URL="${MODOFORGE_PYPI_EXTRA_INDEX_URL}"
  fi
  MODOFORGE_PYTORCH_INDEX_BASE="${MODOFORGE_PYTORCH_INDEX_BASE:-${INSTALLER_DEFAULT_PYTORCH_INDEX_BASE}}"
  MODOFORGE_PYTORCH_INDEX_BASE="${MODOFORGE_PYTORCH_INDEX_BASE%/}"
  MODOFORGE_PYTORCH_FIND_LINKS_BASE="${MODOFORGE_PYTORCH_FIND_LINKS_BASE:-}"
  MODOFORGE_PYTORCH_FIND_LINKS_BASE="${MODOFORGE_PYTORCH_FIND_LINKS_BASE%/}"
  if [[ -n "${MODOFORGE_HF_ENDPOINT:-}" && -z "${HF_ENDPOINT:-}" ]]; then
    HF_ENDPOINT="${MODOFORGE_HF_ENDPOINT}"
  elif [[ -n "${HF_ENDPOINT:-}" && -z "${MODOFORGE_HF_ENDPOINT:-}" ]]; then
    MODOFORGE_HF_ENDPOINT="${HF_ENDPOINT}"
  fi
  export PIP_INDEX_URL PIP_EXTRA_INDEX_URL MODOFORGE_PYTORCH_INDEX_BASE
  export MODOFORGE_PYTORCH_FIND_LINKS_BASE MODOFORGE_GITHUB_MIRROR
  export MODOFORGE_HF_ENDPOINT HF_ENDPOINT
}

installer_checkout_source() {
  local repository="$1"
  local target="$2"
  local revision="${3:-}"
  local recursive="${4:-false}"
  local shallow="${5:-false}"
  local clone_filter="${6:-}"

  if [[ -d "${target}/.git" ]]; then
    echo "source already present: ${target}"
  elif [[ -e "${target}" ]]; then
    installer_error "source target exists but is not a git checkout: ${target}"
    return "${INSTALLER_USAGE_ERROR}"
  else
    command -v git >/dev/null 2>&1 || {
      installer_error "git is required to checkout ${repository}"
      return "${INSTALLER_USAGE_ERROR}"
    }
    mkdir -p "$(dirname "${target}")"
    if [[ "${recursive}" == "true" && -n "${clone_filter}" ]]; then
      git clone --filter="${clone_filter}" --recursive "${repository}" "${target}" || return $?
    elif [[ "${recursive}" == "true" ]]; then
      git clone --recursive "${repository}" "${target}" || return $?
    elif [[ -n "${clone_filter}" ]]; then
      git clone --filter="${clone_filter}" "${repository}" "${target}" || return $?
    else
      git clone "${repository}" "${target}" || return $?
    fi
  fi

  if [[ -n "${revision}" ]]; then
    if [[ "${shallow}" == "true" ]]; then
      git -C "${target}" fetch --depth 1 origin "${revision}" || return $?
    else
      git -C "${target}" fetch origin "${revision}" || return $?
    fi
    git -C "${target}" checkout --detach "${revision}" || return $?
  fi
  if [[ "${recursive}" == "true" ]]; then
    git -C "${target}" submodule update --init --recursive || return $?
  fi
}

installer_replace_managed_symlink() {
  local source="$1"
  local target="$2"
  if [[ -e "${target}" && ! -L "${target}" ]]; then
    installer_error "refusing to replace non-symlink path: ${target}"
    return "${INSTALLER_USAGE_ERROR}"
  fi
  mkdir -p "$(dirname "${target}")"
  ln -sfn "${source}" "${target}"
}

installer_env_flag_enabled() {
  local name="$1"
  local value
  installer_validate_environment_name "${name}" || return $?
  value="${!name-}"
  case "${value}" in
    1|true|TRUE|yes|YES) return 0 ;;
    ''|0|false|FALSE|no|NO) return 1 ;;
    *)
      installer_error "${name} must be a boolean value; got ${value}"
      return "${INSTALLER_USAGE_ERROR}"
      ;;
  esac
}

installer_resolve_cuda_toolkit() {
  local scan_standard_locations="${1:-false}"
  local prepend_path="${2:-false}"
  local prepend_library_path="${3:-false}"
  local candidate
  local nvcc_path

  if [[ -n "${CUDA_HOME:-}" ]]; then
    if [[ ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
      installer_error "CUDA_HOME is set to ${CUDA_HOME}, but ${CUDA_HOME}/bin/nvcc is not executable"
      return "${INSTALLER_USAGE_ERROR}"
    fi
  elif command -v nvcc >/dev/null 2>&1; then
    nvcc_path="$(command -v nvcc)"
    CUDA_HOME="$(cd "$(dirname "${nvcc_path}")/.." && pwd)"
  elif [[ "${scan_standard_locations}" == "true" ]]; then
    for candidate in /usr/local/cuda /usr/local/cuda-*; do
      [[ -x "${candidate}/bin/nvcc" ]] || continue
      CUDA_HOME="$(cd "${candidate}" && pwd)"
      break
    done
  fi

  [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]] || return 1
  export CUDA_HOME
  if [[ "${prepend_path}" == "true" ]]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
  fi
  if [[ "${prepend_library_path}" == "true" ]]; then
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
  fi
}

installer_require_cpp_compiler() {
  local compiler
  for compiler in "$@"; do
    command -v "${compiler}" >/dev/null 2>&1 && return 0
  done
  installer_error "a C++ compiler is required (tried: $(installer_join_by ', ' "$@"))"
  return "${INSTALLER_USAGE_ERROR}"
}

installer_venv_run() {
  local executable="$1"
  shift
  [[ -x "${VENV_DIR}/bin/${executable}" ]] || {
    installer_error "runtime environment command is missing: ${VENV_DIR}/bin/${executable}"
    return "${INSTALLER_SOFTWARE_ERROR}"
  }
  "${VENV_DIR}/bin/${executable}" "$@"
}

installer_find_uv() {
  UV_BIN="${UV_BIN:-}"
  if [[ -z "${UV_BIN}" ]] && command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
  fi
}

installer_python_version() {
  "$1" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))'
}

installer_python_is_compatible() {
  local executable="$1"
  if installer_has_function runtime_python_is_compatible; then
    runtime_python_is_compatible "${executable}"
    return
  fi

  local minimum="${RUNTIME_PYTHON_MIN:-}"
  local maximum="${RUNTIME_PYTHON_MAX_EXCLUSIVE:-}"
  "${executable}" - "${minimum}" "${maximum}" <<'PY'
import sys


def parse(value):
    return tuple(int(part) for part in value.split(".")) if value else None


current = sys.version_info[:3]
minimum = parse(sys.argv[1])
maximum = parse(sys.argv[2])
valid = (minimum is None or current >= minimum) and (maximum is None or current < maximum)
raise SystemExit(0 if valid else 1)
PY
}

installer_print_python_hint() {
  local python_description
  local example_version="${RUNTIME_UV_PYTHON_VERSION:-}"
  if installer_has_function runtime_print_python_hint; then
    runtime_print_python_hint
    return
  fi
  if [[ -n "${RUNTIME_PYTHON_HINT_MESSAGE:-}" ]]; then
    echo "${RUNTIME_PYTHON_HINT_MESSAGE}" >&2
    return
  fi
  python_description="$(installer_python_description)"
  if [[ -n "${python_description}" && -n "${example_version}" ]]; then
    {
      echo "================================================================"
      echo "Please install Python ${python_description}, then re-run this script."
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
    return
  fi
  echo "Install a compatible Python ($(installer_python_description || printf 'see runtime documentation')) or set PYTHON_BIN=/absolute/path/to/python." >&2
  if [[ -n "${RUNTIME_UV_PYTHON_VERSION:-}" ]]; then
    echo "uv example: uv python install ${RUNTIME_UV_PYTHON_VERSION}" >&2
  fi
}

installer_install_python_with_uv() {
  [[ -n "${UV_BIN}" && -n "${RUNTIME_UV_PYTHON_VERSION:-}" ]] || return 1
  echo "info: no compatible Python found; installing Python ${RUNTIME_UV_PYTHON_VERSION} with uv" >&2
  "${UV_BIN}" python install "${RUNTIME_UV_PYTHON_VERSION}"
  PYTHON_BIN="$("${UV_BIN}" python find "${RUNTIME_UV_PYTHON_VERSION}")"
  installer_python_is_compatible "${PYTHON_BIN}"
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
      installer_error "${RUNTIME_NAME} requires Python $(installer_python_description || printf 'compatible with its installer'); got $(installer_python_version "${PYTHON_BIN}") from ${PYTHON_BIN}"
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
  if installer_install_python_with_uv; then
    return 0
  fi
  installer_error "no compatible Python interpreter found for ${RUNTIME_NAME}"
  installer_print_python_hint
  return "${INSTALLER_USAGE_ERROR}"
}

installer_create_or_validate_venv() {
  if [[ -x "${VENV_PY}" ]]; then
    if ! installer_python_is_compatible "${VENV_PY}"; then
      installer_error "existing venv at ${VENV_DIR} uses incompatible Python $(installer_python_version "${VENV_PY}"); remove it or choose a new install_dir"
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

installer_create_environment() {
  if installer_has_function runtime_create_environment; then
    runtime_create_environment || return $?
  else
    installer_create_or_validate_venv || return $?
  fi
  VENV_PY="${VENV_DIR}/bin/python"
  [[ -x "${VENV_PY}" ]] || {
    installer_error "runtime environment has no executable Python: ${VENV_PY}"
    return "${INSTALLER_SOFTWARE_ERROR}"
  }
}

installer_run_venv_pip() {
  local command="${1:-}"
  local argument
  local isolate_extra_indexes="${2:-0}"
  local wheelhouse="${MODOFORGE_WHEELHOUSE:-}"
  [[ -n "${command}" ]] || {
    installer_error "installer_run_venv_pip requires a pip subcommand"
    return "${INSTALLER_SOFTWARE_ERROR}"
  }
  shift 2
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
    env "${uv_environment[@]}" "${UV_BIN}" pip "${command}" --python "${VENV_PY}" \
      "${uv_arguments[@]}" "$@"
  else
    local -a pip_arguments=()
    if [[ -n "${wheelhouse}" && ( "${command}" == "install" || "${command}" == "download" ) ]]; then
      pip_arguments+=(--find-links "${wheelhouse}")
    fi
    while (( $# > 0 )); do
      argument="$1"
      case "${argument}" in
        --refresh-package)
          (( $# >= 2 )) || {
            installer_error "--refresh-package requires a package name"
            return "${INSTALLER_SOFTWARE_ERROR}"
          }
          shift 2
          ;;
        --refresh-package=*)
          shift
          ;;
        *)
          pip_arguments+=("${argument}")
          shift
          ;;
      esac
    done
    if [[ "${isolate_extra_indexes}" == "1" ]]; then
      env PIP_EXTRA_INDEX_URL= "${VENV_PY}" -m pip "${command}" "${pip_arguments[@]}"
    else
      "${VENV_PY}" -m pip "${command}" "${pip_arguments[@]}"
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
    [[ "${command}" == "install" && "${caller_disabled_dependencies}" == "0" && \
      "${pytorch_install}" == "1" ]] || return 0
  while (( $# > 0 )); do
    argument="$1"
    if [[ "${skip_value}" == "1" ]]; then
      skip_value=0
      shift
      continue
    fi
    case "${argument}" in
      --index-url|--extra-index-url|--find-links|--refresh-package)
        skip_value=1
        ;;
      --index-url=*|--extra-index-url=*|--find-links=*|--refresh-package=*|--no-index|--no-deps)
        ;;
      *) dependency_arguments+=("${argument}") ;;
    esac
    shift
  done
  echo "info: resolving PyTorch runtime dependencies from the general package indexes" >&2
  installer_run_venv_pip "${command}" 0 "${dependency_arguments[@]}"
}

installer_venv_pip() {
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
  [[ -n "${command}" ]] || {
    installer_error "installer_venv_pip requires a pip subcommand"
    return "${INSTALLER_SOFTWARE_ERROR}"
  }
  shift
  original_arguments=("$@")
  for argument in "$@"; do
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
    original_arguments=(--no-deps "${original_arguments[@]}")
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

  if installer_run_venv_pip "${command}" "${isolate_extra_indexes}" "${original_arguments[@]}"; then
    installer_complete_pytorch_dependencies \
      "${command}" "${no_deps}" "${isolate_extra_indexes}" "${original_arguments[@]}"
    return $?
  fi
    if [[ -z "${pytorch_index_url}" || \
      "${INSTALLER_DEFAULT_PYTORCH_INDEX_BASE}" == "${pytorch_index_base}" ]]; then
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
      --index-url)
        fallback_arguments+=("${argument}")
        replace_index_url=1
        ;;
      --index-url=*) fallback_arguments+=("--index-url=${pytorch_fallback_index_url}") ;;
      *) fallback_arguments+=("${argument}") ;;
    esac
  done
  echo "info: PyTorch index did not satisfy the request; falling back to ${pytorch_fallback_index_url}" >&2
  installer_run_venv_pip "${command}" 1 "${fallback_arguments[@]}" || return $?
  installer_complete_pytorch_dependencies \
    "${command}" "${no_deps}" "${isolate_extra_indexes}" "${original_arguments[@]}"
}

installer_shell_quote() {
  printf '%q' "$1"
}

installer_validate_environment_name() {
  local name="$1"
  case "${name}" in
    ''|[0-9]*|*[!A-Za-z0-9_]*)
      installer_error "invalid launcher environment variable name: ${name}"
      return "${INSTALLER_SOFTWARE_ERROR}"
      ;;
    *) ;;
  esac
}

installer_write_export() {
  local file="$1"
  local name="$2"
  local value="$3"
  installer_validate_environment_name "${name}" || return $?
  printf 'export %s=%s\n' "${name}" "$(installer_shell_quote "${value}")" >> "${file}"
}

installer_write_default_export() {
  local file="$1"
  local name="$2"
  local value="$3"
  installer_validate_environment_name "${name}" || return $?
  printf 'if [[ -z "${%s:-}" ]]; then export %s=%s; else export %s; fi\n' \
    "${name}" "${name}" "$(installer_shell_quote "${value}")" "${name}" >> "${file}"
}

installer_write_path_prepend_export() {
  local file="$1"
  local name="$2"
  local value="$3"
  installer_validate_environment_name "${name}" || return $?
  printf 'export %s=%s"${%s:+:${%s}}"\n' \
    "${name}" "$(installer_shell_quote "${value}")" "${name}" "${name}" >> "${file}"
}

installer_write_main_launcher() {
  local main_launcher="${BIN_DIR}/${RUNTIME_PACKAGE}"
  cat > "${main_launcher}" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
LAUNCHER
  installer_write_export "${main_launcher}" MODOFORGE_HOME "${MODOFORGE_HOME}"
  installer_write_export "${main_launcher}" MODOFORGE_MODELS_DIR "${MODELS_ROOT}"
  installer_write_export "${main_launcher}" "${RUNTIME_HOME_ENV}" "${INSTALL_DIR}"

  if declare -p RUNTIME_LAUNCHER_ENV_NAMES >/dev/null 2>&1; then
    local index
    for ((index = 0; index < ${#RUNTIME_LAUNCHER_ENV_NAMES[@]}; index++)); do
      installer_write_export \
        "${main_launcher}" \
        "${RUNTIME_LAUNCHER_ENV_NAMES[index]}" \
        "${RUNTIME_LAUNCHER_ENV_VALUES[index]}"
    done
  fi
  if declare -p RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES >/dev/null 2>&1; then
    local default_index
    for ((default_index = 0; default_index < ${#RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES[@]}; default_index++)); do
      installer_write_default_export \
        "${main_launcher}" \
        "${RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES[default_index]}" \
        "${RUNTIME_LAUNCHER_DEFAULT_ENV_VALUES[default_index]}"
    done
  fi
  if declare -p RUNTIME_LAUNCHER_PREPEND_PATH_NAMES >/dev/null 2>&1; then
    local path_index
    for ((path_index = 0; path_index < ${#RUNTIME_LAUNCHER_PREPEND_PATH_NAMES[@]}; path_index++)); do
      installer_write_path_prepend_export \
        "${main_launcher}" \
        "${RUNTIME_LAUNCHER_PREPEND_PATH_NAMES[path_index]}" \
        "${RUNTIME_LAUNCHER_PREPEND_PATH_VALUES[path_index]}"
    done
  fi

  printf 'exec %s -m %s "$@"\n' \
    "$(installer_shell_quote "${VENV_PY}")" \
    "$(installer_shell_quote "${RUNTIME_MODULE}")" >> "${main_launcher}"
  chmod +x "${main_launcher}"
}

installer_write_command_launcher() {
  local name="$1"
  local subcommand="$2"
  local launcher="${BIN_DIR}/${name}"
  case "${name}" in
    *[!A-Za-z0-9_-]*|'')
      installer_error "invalid launcher name: ${name}"
      return "${INSTALLER_SOFTWARE_ERROR}"
      ;;
  esac
  if [[ ! "${subcommand}" =~ ^[A-Za-z0-9_-]+([[:space:]][A-Za-z0-9_-]+)*$ ]]; then
    installer_error "invalid launcher subcommand: ${subcommand}"
    return "${INSTALLER_SOFTWARE_ERROR}"
  fi
  cat > "${launcher}" <<LAUNCHER
#!/usr/bin/env bash
set -euo pipefail
exec "\$(dirname "\$0")/${RUNTIME_PACKAGE}" ${subcommand} "\$@"
LAUNCHER
  chmod +x "${launcher}"
}

installer_configure_launchers() {
  if installer_has_function runtime_configure_launchers; then
    runtime_configure_launchers
  fi
  if declare -p RUNTIME_LAUNCHER_ENV_NAMES >/dev/null 2>&1 || \
     declare -p RUNTIME_LAUNCHER_ENV_VALUES >/dev/null 2>&1; then
    installer_require_array RUNTIME_LAUNCHER_ENV_NAMES || return $?
    installer_require_array RUNTIME_LAUNCHER_ENV_VALUES || return $?
    if (( ${#RUNTIME_LAUNCHER_ENV_NAMES[@]} != ${#RUNTIME_LAUNCHER_ENV_VALUES[@]} )); then
      installer_error "launcher environment name/value arrays must have equal length"
      return "${INSTALLER_SOFTWARE_ERROR}"
    fi
  fi
  if declare -p RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES >/dev/null 2>&1 || \
     declare -p RUNTIME_LAUNCHER_DEFAULT_ENV_VALUES >/dev/null 2>&1; then
    installer_require_array RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES || return $?
    installer_require_array RUNTIME_LAUNCHER_DEFAULT_ENV_VALUES || return $?
    if (( ${#RUNTIME_LAUNCHER_DEFAULT_ENV_NAMES[@]} != ${#RUNTIME_LAUNCHER_DEFAULT_ENV_VALUES[@]} )); then
      installer_error "launcher default environment name/value arrays must have equal length"
      return "${INSTALLER_SOFTWARE_ERROR}"
    fi
  fi
  if declare -p RUNTIME_LAUNCHER_PREPEND_PATH_NAMES >/dev/null 2>&1 || \
     declare -p RUNTIME_LAUNCHER_PREPEND_PATH_VALUES >/dev/null 2>&1; then
    installer_require_array RUNTIME_LAUNCHER_PREPEND_PATH_NAMES || return $?
    installer_require_array RUNTIME_LAUNCHER_PREPEND_PATH_VALUES || return $?
    if (( ${#RUNTIME_LAUNCHER_PREPEND_PATH_NAMES[@]} != ${#RUNTIME_LAUNCHER_PREPEND_PATH_VALUES[@]} )); then
      installer_error "launcher prepend path name/value arrays must have equal length"
      return "${INSTALLER_SOFTWARE_ERROR}"
    fi
  fi
}

installer_write_launchers() {
  installer_configure_launchers || return $?
  installer_write_main_launcher
  local index
  for ((index = 0; index < ${#RUNTIME_LAUNCHERS[@]}; index += 2)); do
    installer_write_command_launcher \
      "${RUNTIME_LAUNCHERS[index]}" \
      "${RUNTIME_LAUNCHERS[index + 1]}"
  done
}

installer_manifest_extra_json() {
  if installer_has_function runtime_manifest_extra_json; then
    runtime_manifest_extra_json
  else
    printf '{}'
  fi
}

installer_write_manifest() {
  local extra_json
  local cuda_tag=""
  local include_cuda_tag="0"
  extra_json="$(installer_manifest_extra_json)" || return $?
  if installer_profile_supports_cuda_tag "${PROFILE}"; then
    include_cuda_tag="1"
    cuda_tag="${CUDA_TAG}"
  fi

  env \
    INSTALLER_PACKAGE="${RUNTIME_PACKAGE}" \
    INSTALLER_PROFILE="${PROFILE}" \
    INSTALLER_CUDA_TAG="${cuda_tag}" \
    INSTALLER_INCLUDE_CUDA_TAG="${include_cuda_tag}" \
    INSTALLER_VENV="${VENV_DIR}" \
    INSTALLER_BIN="${BIN_DIR}" \
    INSTALLER_HOME="${MODOFORGE_HOME}" \
    INSTALLER_INSTALL_DIR="${INSTALL_DIR}" \
    INSTALLER_PYTHON="${VENV_PY}" \
    INSTALLER_EXTRA_JSON="${extra_json}" \
    "${VENV_PY}" - "${MANIFEST}" <<'PY'
import datetime
import json
import os
import pathlib
import subprocess
import sys

path = pathlib.Path(sys.argv[1])
extra = json.loads(os.environ["INSTALLER_EXTRA_JSON"])
if not isinstance(extra, dict):
    raise SystemExit("runtime_manifest_extra_json must produce a JSON object")
base = {
    "package": os.environ["INSTALLER_PACKAGE"],
    "profile": os.environ["INSTALLER_PROFILE"],
    "venv": os.environ["INSTALLER_VENV"],
    "bin": os.environ["INSTALLER_BIN"],
    "modoforgeHome": os.environ["INSTALLER_HOME"],
    "installDir": os.environ["INSTALLER_INSTALL_DIR"],
    "python": {
        "executable": os.environ["INSTALLER_PYTHON"],
        "version": subprocess.check_output(
            [os.environ["INSTALLER_PYTHON"], "-c", "import platform; print(platform.python_version())"],
            text=True,
        ).strip(),
    },
    "installed_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
cuda_tag = os.environ["INSTALLER_CUDA_TAG"]
if os.environ["INSTALLER_INCLUDE_CUDA_TAG"] == "1":
    base["cudaTag"] = cuda_tag
overlap = sorted(base.keys() & extra.keys())
if overlap:
    raise SystemExit("runtime manifest extras overwrite base keys: " + ", ".join(overlap))
base.update(extra)
path.parent.mkdir(parents=True, exist_ok=True)
temporary = path.with_name(path.name + ".tmp")
temporary.write_text(json.dumps(base, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
temporary.replace(path)
PY
}

installer_finalize_manifest() {
  [[ "${RUNTIME_FINALIZE_MANIFEST:-1}" != "0" ]] || return 0
  "${BIN_DIR}/${RUNTIME_PACKAGE}" manifest install \
    --input "${MANIFEST}" \
    --output "${MANIFEST}"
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
  local source_phase="${RUNTIME_PREPARE_SOURCES_PHASE:-before-dependencies}"
  if [[ "${RUNTIME_PREPARE_SOURCES_AFTER_DEPENDENCIES:-0}" == "1" ]]; then
    source_phase="after-dependencies"
  fi
  installer_validate_declarations || return $?
  INSTALLER_ENTRYPOINT="${INSTALLER_ENTRYPOINT:-$0}"
  installer_parse_args "$@" || return $?
  [[ "${INSTALLER_HELP_REQUESTED}" == "1" ]] && return 0
  installer_initialize_paths || return $?

  if installer_has_function runtime_validate_profile; then
    runtime_validate_profile || return $?
  fi
  if installer_has_function runtime_validate_host; then
    runtime_validate_host || return $?
  fi

  installer_prepare_directories || return $?
  installer_apply_network_mirrors || return $?
  installer_apply_github_mirror || return $?
  if [[ "${RUNTIME_ENVIRONMENT_OWNS_PYTHON:-0}" == "1" ]]; then
    installer_find_uv || return $?
  else
    installer_select_python || return $?
  fi
  if [[ "${source_phase}" == "before-environment" ]] && \
     installer_has_function runtime_prepare_sources; then
    runtime_prepare_sources || return $?
  fi
  installer_create_environment || return $?

  if [[ "${source_phase}" == "before-dependencies" ]] && \
     installer_has_function runtime_prepare_sources; then
    runtime_prepare_sources || return $?
  fi
  runtime_install_dependencies || return $?
  if [[ "${source_phase}" == "after-dependencies" ]] && \
     installer_has_function runtime_prepare_sources; then
    runtime_prepare_sources || return $?
  fi
  if [[ "${RUNTIME_RUN_PIP_CHECK:-1}" != "0" ]]; then
    installer_venv_pip check || return $?
  fi

  installer_write_launchers || return $?
  installer_write_manifest || return $?
  installer_finalize_manifest || return $?
  if installer_has_function runtime_after_install; then
    runtime_after_install || return $?
  fi
  installer_print_summary
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  installer_error "this is a sourceable installer engine, not a standalone runtime installer"
  echo "source it from runtimes/<runtime>/scripts/install.sh after declaring the runtime contract" >&2
  exit "${INSTALLER_USAGE_ERROR}"
fi
