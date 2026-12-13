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
readonly INSTALLER_BUILD_BACKEND_SPEC="uv_build>=0.10,<0.12"

IMAGE_APT_UPDATED="${IMAGE_APT_UPDATED:-0}"
IMAGE_BUILD_PACKAGES_ADDED=()
IMAGE_APT_BACKUP=""
INSTALLER_APT_ETC_DIR="${INSTALLER_APT_ETC_DIR:-/etc/apt}"
INSTALLER_APT_LISTS_DIR="${INSTALLER_APT_LISTS_DIR:-/var/lib/apt/lists}"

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

installer_validate_prepare_sources_phase() {
  local phase="$1"
  case "${phase}" in
    before-dependencies|after-dependencies) return 0 ;;
    *)
      installer_error "invalid RUNTIME_PREPARE_SOURCES_PHASE: ${phase} (expected before-dependencies or after-dependencies)"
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
  local flag_code=0
  if installer_env_flag_enabled MODOFORGE_USE_CHINA_MIRRORS; then
    : "${PIP_INDEX_URL:=${INSTALLER_CHINA_PYPI_INDEX_URL}}"
    : "${PIP_EXTRA_INDEX_URL:=${INSTALLER_CHINA_PYPI_EXTRA_INDEX_URL}}"
    : "${MODOFORGE_PYTORCH_INDEX_BASE:=${INSTALLER_CHINA_PYTORCH_INDEX_BASE}}"
    : "${MODOFORGE_PYTORCH_FIND_LINKS_BASE:=${INSTALLER_CHINA_PYTORCH_FIND_LINKS_BASE}}"
    : "${MODOFORGE_GITHUB_MIRROR:=${INSTALLER_CHINA_GITHUB_MIRROR}}"
  else
    flag_code=$?
    [[ "${flag_code}" == "1" ]] || return "${flag_code}"
  fi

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
  [[ -z "${PIP_INDEX_URL:-}" ]] || export PIP_INDEX_URL
  [[ -z "${PIP_EXTRA_INDEX_URL:-}" ]] || export PIP_EXTRA_INDEX_URL
  export MODOFORGE_PYTORCH_INDEX_BASE MODOFORGE_PYTORCH_FIND_LINKS_BASE MODOFORGE_GITHUB_MIRROR
}

installer_apt_update() {
  installer_is_image_mode || return 0
  if [[ "${IMAGE_APT_UPDATED}" == "0" ]]; then
    local file mirror_code=0
    IMAGE_APT_BACKUP="$(mktemp -d)" || return $?
    if installer_env_flag_enabled MODOFORGE_USE_CHINA_MIRRORS; then
      for file in "${INSTALLER_APT_ETC_DIR}/sources.list.d/debian.sources" "${INSTALLER_APT_ETC_DIR}/sources.list"; do
        [[ -f "${file}" ]] || continue
        sed 's|http://deb.debian.org|http://mirrors.tuna.tsinghua.edu.cn|g; s|http://security.debian.org|http://mirrors.tuna.tsinghua.edu.cn|g' "${file}" > "${IMAGE_APT_BACKUP}/filtered" || return $?
        mv "${file}" "${IMAGE_APT_BACKUP}/" || return $?
        mv "${IMAGE_APT_BACKUP}/filtered" "${file}" || return $?
      done
    else
      mirror_code=$?
      [[ "${mirror_code}" == "1" ]] || return "${mirror_code}"
    fi
    if [[ -f "${INSTALLER_APT_ETC_DIR}/apt.conf.d/docker-clean" ]]; then
      mv "${INSTALLER_APT_ETC_DIR}/apt.conf.d/docker-clean" "${IMAGE_APT_BACKUP}/" || return $?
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
    rm -rf "${INSTALLER_APT_LISTS_DIR:?}"/*
    IMAGE_APT_UPDATED=0
  fi
  # The EXIT trap also runs when apt-get update fails before IMAGE_APT_UPDATED is set.
  if [[ -n "${IMAGE_APT_BACKUP}" ]]; then
    local file saved
    for file in "${INSTALLER_APT_ETC_DIR}/sources.list.d/debian.sources" "${INSTALLER_APT_ETC_DIR}/sources.list" "${INSTALLER_APT_ETC_DIR}/apt.conf.d/docker-clean"; do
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

installer_git_checkout_ref() {
  local target="$1" revision="$2"
  local resolved
  if resolved="$(git -C "${target}" rev-parse --verify --quiet "refs/tags/${revision}^{commit}" 2>/dev/null)" \
    || resolved="$(git -C "${target}" rev-parse --verify --quiet "refs/remotes/origin/${revision}^{commit}" 2>/dev/null)" \
    || resolved="$(git -C "${target}" rev-parse --verify --quiet "${revision}^{commit}" 2>/dev/null)"; then
    git -C "${target}" checkout --detach "${resolved}"
  else
    installer_error "revision not found in ${target}: ${revision}"
    return 1
  fi
}

installer_git_checkout_fresh() {
  local repository="$1" target="$2" revision="$3" shallow="$4" clone_filter="$5"
  local -a clone_args=()
  [[ -z "${clone_filter}" ]] || clone_args+=(--filter="${clone_filter}")

  if [[ -z "${revision}" ]]; then
    [[ "${shallow}" != "true" ]] || clone_args+=(--depth 1)
    git clone ${clone_args[@]+"${clone_args[@]}"} "${repository}" "${target}"
    return $?
  fi

  if [[ "${shallow}" == "true" ]]; then
    if git init -q "${target}" \
      && git -C "${target}" remote add origin "${repository}" \
      && git -C "${target}" fetch --depth 1 origin "${revision}"; then
      if git -C "${target}" checkout --detach FETCH_HEAD; then
        return 0
      fi
      rm -rf "${target}"
      return 1
    fi
    # Some mirrors reject direct fetches of unadvertised commits.
    echo "Shallow fetch failed for ${revision}, retrying with git clone" >&2
    rm -rf "${target}" || return $?
  fi

  git clone ${clone_args[@]+"${clone_args[@]}"} --no-checkout "${repository}" "${target}" || return $?
  if ! installer_git_checkout_ref "${target}" "${revision}"; then
    rm -rf "${target}"
    return 1
  fi
}

installer_git_update_existing() {
  local target="$1" revision="$2" shallow="$3"
  [[ -n "${revision}" ]] || return 0

  if [[ "${revision}" =~ ^[0-9a-fA-F]{40}$ ]] \
    && git -C "${target}" cat-file -e "${revision}^{commit}" 2>/dev/null; then
    git -C "${target}" checkout --detach "${revision}"
    return $?
  fi

  local is_shallow
  is_shallow="$(git -C "${target}" rev-parse --is-shallow-repository 2>/dev/null || echo false)"
  local -a fetch_args=()
  if [[ "${shallow}" == "true" && "${is_shallow}" == "true" ]]; then
    fetch_args+=(--depth 1)
  fi

  if git -C "${target}" fetch ${fetch_args[@]+"${fetch_args[@]}"} origin "${revision}"; then
    git -C "${target}" checkout --detach FETCH_HEAD
    return $?
  fi

  echo "Direct fetch failed for ${revision}, retrying with git fetch origin" >&2
  if [[ "${is_shallow}" == "true" ]]; then
    git -C "${target}" fetch --unshallow origin || return $?
  else
    git -C "${target}" fetch origin || return $?
  fi
  installer_git_checkout_ref "${target}" "${revision}"
}

installer_git_update_submodules() {
  local target="$1" shallow="$2"
  if [[ "${shallow}" == "true" ]]; then
    git -C "${target}" submodule update --init --recursive --depth 1 || \
      git -C "${target}" submodule update --init --recursive
  else
    git -C "${target}" submodule update --init --recursive
  fi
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
    clone_filter="${clone_filter:-blob:none}"
  else
    if [[ ( -e "${target}" || -L "${target}" ) && ! -d "${target}/.git" ]]; then
      installer_error "source target exists but is not a git checkout: ${target}"
      return "${INSTALLER_USAGE_ERROR}"
    fi
    command -v git >/dev/null 2>&1 || {
      installer_error "git is required to checkout ${repository}"
      return "${INSTALLER_USAGE_ERROR}"
    }
  fi

  if [[ -d "${target}/.git" ]]; then
    echo "source already present: ${target}"
    installer_git_update_existing "${target}" "${revision}" "${shallow}" || return $?
  else
    mkdir -p "$(dirname "${target}")" || return $?
    local fresh_shallow="${shallow}"
    if installer_is_image_mode && [[ -z "${revision}" ]]; then
      fresh_shallow="true"
    fi
    installer_git_checkout_fresh "${repository}" "${target}" "${revision}" "${fresh_shallow}" "${clone_filter}" || return $?
  fi

  if [[ "${recursive}" == "true" ]]; then
    local sub_shallow="${shallow}"
    if installer_is_image_mode; then
      sub_shallow="true"
    fi
    installer_git_update_submodules "${target}" "${sub_shallow}" || return $?
  fi

  if installer_is_image_mode; then
    find "${target}" -name .git -prune -exec rm -rf {} + || return $?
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
    installer_run_venv_pip "${subcommand}" 0 "$@"
  fi
}

installer_has_build_backend() {
  installer_python -c 'import uv_build' >/dev/null 2>&1
}

installer_ensure_build_backend() {
  if ! installer_has_build_backend; then
    installer_pip install "${INSTALLER_BUILD_BACKEND_SPEC}"
  fi
}
