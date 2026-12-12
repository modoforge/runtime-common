#!/usr/bin/env bash
# Shared installer primitives used by both image deps installs and local installs.

if [[ -n "${MODOFORGE_INSTALL_COMMON_LOADED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
readonly MODOFORGE_INSTALL_COMMON_LOADED=1
readonly INSTALLER_USAGE_ERROR=64
readonly INSTALLER_SOFTWARE_ERROR=70
readonly INSTALLER_DEFAULT_PYTORCH_INDEX_BASE="https://download.pytorch.org/whl"
readonly INSTALLER_CHINA_PYPI_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
readonly INSTALLER_CHINA_PYPI_EXTRA_INDEX_URL="https://mirrors.aliyun.com/pypi/simple https://mirrors.cloud.tencent.com/pypi/simple"
readonly INSTALLER_CHINA_PYTORCH_INDEX_BASE="https://mirrors.nju.edu.cn/pytorch/whl"
readonly INSTALLER_CHINA_PYTORCH_FIND_LINKS_BASE="https://mirrors.aliyun.com/pytorch-wheels"
readonly INSTALLER_CHINA_GITHUB_MIRROR="https://gh-proxy.com/"
readonly INSTALLER_CHINA_HF_ENDPOINT="https://hf-mirror.com"

IMAGE_APT_UPDATED="${IMAGE_APT_UPDATED:-0}"
IMAGE_BUILD_PACKAGES_ADDED=()
IMAGE_APT_BACKUP=""

installer_has_function() {
  declare -F "$1" >/dev/null 2>&1
}

installer_error() {
  echo "error: $*" >&2
}

installer_is_image_mode() {
  [[ "${INSTALL_MODE:-local}" == "image" ]]
}

installer_is_base_provided() {
  local pkg="$1"
  installer_is_image_mode || return 1
  case "${pkg}" in
    torch|torchaudio|torchvision|torchcodec|triton)
      [[ -n "${RUNTIME_PYTORCH_PINS:-}" || "${MODOFORGE_BASE_CUDA_TAG:-cpu}" != "cpu" ]]
      ;;
    vllm)
      [[ -n "${MODOFORGE_BASE_VLLM_VERSION:-}" ]]
      ;;
    *)
      return 1
      ;;
  esac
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

installer_value_in_array() {
  local expected="$1"
  shift
  local value
  for value in "$@"; do
    [[ "${value}" == "${expected}" ]] && return 0
  done
  return 1
}

installer_validate_environment_name() {
  local name="$1"
  case "${name}" in
    ''|[0-9]*|*[!A-Za-z0-9_]*)
      installer_error "invalid environment variable name: ${name}"
      return "${INSTALLER_SOFTWARE_ERROR}"
      ;;
  esac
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
  [[ -z "${PIP_INDEX_URL:-}" ]] || export PIP_INDEX_URL
  [[ -z "${PIP_EXTRA_INDEX_URL:-}" ]] || export PIP_EXTRA_INDEX_URL
  export MODOFORGE_PYTORCH_INDEX_BASE MODOFORGE_PYTORCH_FIND_LINKS_BASE
  export MODOFORGE_GITHUB_MIRROR MODOFORGE_HF_ENDPOINT HF_ENDPOINT
}

installer_apt_update() {
  installer_is_image_mode || return 0
  if [[ "${IMAGE_APT_UPDATED}" == "0" ]]; then
    local file
    IMAGE_APT_BACKUP="$(mktemp -d)" || return $?
    if [[ "${MODOFORGE_USE_CHINA_MIRRORS:-0}" =~ ^(1|true|TRUE|yes|YES)$ ]]; then
      for file in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list; do
        [[ -f "${file}" ]] || continue
        sed 's|http://deb.debian.org|http://mirrors.tuna.tsinghua.edu.cn|g; s|http://security.debian.org|http://mirrors.tuna.tsinghua.edu.cn|g' "${file}" > "${IMAGE_APT_BACKUP}/filtered" || return $?
        mv "${file}" "${IMAGE_APT_BACKUP}/" || return $?
        mv "${IMAGE_APT_BACKUP}/filtered" "${file}" || return $?
      done
    fi
    if [[ -f /etc/apt/apt.conf.d/docker-clean ]]; then
      mv /etc/apt/apt.conf.d/docker-clean "${IMAGE_APT_BACKUP}/" || return $?
    fi
    apt-get -o Acquire::Retries=5 update || return $?
    IMAGE_APT_UPDATED=1
  fi
}

installer_apt_runtime() {
  installer_is_image_mode || return 0
  (( $# > 0 )) || return 0
  installer_apt_update || return $?
  apt-get -o Acquire::Retries=5 install -y --no-install-recommends "$@"
}

installer_apt_build() {
  installer_is_image_mode || return 0
  (( $# > 0 )) || return 0
  local package
  local -a missing=()
  for package in "$@"; do
    if ! dpkg-query -W -f='${db:Status-Abbrev}' "${package}" 2>/dev/null | grep -q '^ii '; then
      missing+=("${package}")
    fi
  done
  (( ${#missing[@]} > 0 )) || return 0
  installer_apt_update || return $?
  apt-get -o Acquire::Retries=5 install -y --no-install-recommends "${missing[@]}"
  IMAGE_BUILD_PACKAGES_ADDED+=("${missing[@]}")
}

installer_apt_cleanup() {
  installer_is_image_mode || return 0
  local exit_code=0
  if (( ${#IMAGE_BUILD_PACKAGES_ADDED[@]} > 0 )); then
    apt-get purge -y --auto-remove "${IMAGE_BUILD_PACKAGES_ADDED[@]}" || exit_code=$?
    IMAGE_BUILD_PACKAGES_ADDED=()
  fi
  if [[ "${IMAGE_APT_UPDATED}" == "1" ]]; then
    rm -rf /var/lib/apt/lists/*
    IMAGE_APT_UPDATED=0
  fi
  # The EXIT trap also runs when apt-get update fails before IMAGE_APT_UPDATED is set.
  if [[ -n "${IMAGE_APT_BACKUP}" ]]; then
    local file saved
    for file in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list /etc/apt/apt.conf.d/docker-clean; do
      saved="${IMAGE_APT_BACKUP}/${file##*/}"
      [[ -e "${saved}" || -L "${saved}" ]] || continue
      mv -f "${saved}" "${file}" || exit_code=$?
    done
    rm -f "${IMAGE_APT_BACKUP}/filtered" || exit_code=$?
    rmdir "${IMAGE_APT_BACKUP}" || exit_code=$?
    IMAGE_APT_BACKUP=""
  fi
  return "${exit_code}"
}

installer_checkout_image_revision() {
  local repository="$1" target="$2" revision="$3" shallow="$4"
  if [[ "${shallow}" == "true" ]]; then
    git init -q "${target}" || return $?
    git -C "${target}" remote add origin "${repository}" || return $?
    if git -C "${target}" fetch --depth 1 origin "${revision}"; then
      git -C "${target}" checkout --detach FETCH_HEAD
      return $?
    fi
    # Some mirrors reject direct fetches of unadvertised commits.
    echo "Shallow fetch failed for ${revision}, retrying with git clone" >&2
    rm -rf "${target}" || return $?
  fi
  git clone --filter=blob:none --no-checkout "${repository}" "${target}" || return $?
  git -C "${target}" checkout --detach "${revision}"
}

installer_checkout_source() {
  local repository="$1"
  local target="$2"
  local revision="${3:-}"
  local recursive="${4:-false}"
  local shallow="${5:-false}"
  local clone_filter="${6:-}"

  if installer_is_image_mode; then
    if ! command -v git >/dev/null 2>&1; then
      installer_apt_build git || return $?
    fi
    rm -rf "${target}" || return $?
    mkdir -p "$(dirname "${target}")" || return $?
    if [[ -n "${revision}" ]]; then
      installer_checkout_image_revision "${repository}" "${target}" "${revision}" "${shallow}" || return $?
    else
      git clone --filter=blob:none --depth 1 "${repository}" "${target}" || return $?
    fi
    if [[ "${recursive}" == "true" ]]; then
      git -C "${target}" submodule update --init --recursive --depth 1 || \
        git -C "${target}" submodule update --init --recursive || return $?
    fi
    find "${target}" -name .git -prune -exec rm -rf {} + || return $?
    return 0
  fi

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

installer_resolve_cuda_toolkit() {
  local scan_standard_locations="${1:-false}"
  local prepend_path="${2:-false}"
  local prepend_library_path="${3:-false}"
  local candidate
  local nvcc_path

  if [[ -z "${CUDA_HOME:-}" ]] && installer_is_image_mode; then
    CUDA_HOME="/usr/local/cuda"
  fi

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
  local -a compilers=("$@")
  if (( ${#compilers[@]} == 0 )); then
    compilers=(c++ g++ clang++)
  fi
  local compiler
  for compiler in "${compilers[@]}"; do
    command -v "${compiler}" >/dev/null 2>&1 && return 0
  done
  installer_error "a C++ compiler is required (tried: $(installer_join_by ', ' "${compilers[@]}"))"
  return "${INSTALLER_USAGE_ERROR}"
}

installer_python() {
  "${INSTALLER_PYTHON:?}" "$@"
}

installer_pip() {
  local subcommand="${1:-}"
  [[ -n "${subcommand}" ]] || {
    installer_error "installer_pip requires a pip subcommand"
    return "${INSTALLER_SOFTWARE_ERROR}"
  }
  shift
  if installer_is_image_mode; then
    local -a extra_args=()
    if [[ "${subcommand}" == "install" && -n "${INSTALLER_CONSTRAINTS_FILE:-}" && -s "${INSTALLER_CONSTRAINTS_FILE}" ]]; then
      extra_args+=(--constraint "${INSTALLER_CONSTRAINTS_FILE}")
    fi
    "${INSTALLER_PYTHON:?}" -m pip "${subcommand}" ${extra_args[@]+"${extra_args[@]}"} "$@"
  else
    installer_local_pip "${subcommand}" "$@"
  fi
}
