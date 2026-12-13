# syntax=docker/dockerfile:1
# Two-stage CUDA extension build. The CUDA toolkit is mounted only during the
# deps stage and is never copied into the final runtime image.

ARG BASE_IMAGE=scratch
ARG CUDA_TOOLKIT_IMAGE=scratch
ARG CUDA_TOOLKIT_SOURCE
ARG RUNTIME_NAME=unset
ARG RUNTIME_PROFILE=cuda

FROM ${CUDA_TOOLKIT_IMAGE} AS cuda-toolkit

FROM ${BASE_IMAGE} AS deps

ARG CUDA_TOOLKIT_SOURCE
ARG RUNTIME_NAME
ARG RUNTIME_PROFILE
ARG RUNTIME_CUDA_TAG
ARG RUNTIME_PYTORCH_PINS
ARG RUNTIME_PYTHON_MIN
ARG RUNTIME_PYTHON_MAX_EXCLUSIVE
ARG MODOFORGE_USE_CHINA_MIRRORS=0
ARG MODOFORGE_GITHUB_MIRROR
ARG MODOFORGE_PYPI_INDEX_URL
ARG MODOFORGE_PYPI_EXTRA_INDEX_URL
ARG PIP_DEFAULT_TIMEOUT=60

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    MODOFORGE_RUNTIME_NAME=${RUNTIME_NAME} \
    MODOFORGE_RUNTIME_PROFILE=${RUNTIME_PROFILE} \
    RUNTIME_DIR=/opt/runtime

WORKDIR /opt/runtime

ARG TARGETARCH
RUN --mount=from=cuda-toolkit,source=${CUDA_TOOLKIT_SOURCE},target=/usr/local/cuda,ro \
    --mount=type=bind,from=deps_input,target=/tmp/deps-input,ro \
    --mount=type=bind,from=runtime_common,source=scripts/install/deps,target=/tmp/common-deps,ro \
    --mount=type=cache,id=apt-${TARGETARCH},target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=pip-${TARGETARCH},target=/root/.cache/pip,sharing=locked \
    env -u PIP_NO_CACHE_DIR PIP_CACHE_DIR=/root/.cache/pip \
    bash /tmp/common-deps/image_deps.sh /tmp/deps-input

FROM deps AS runtime

ARG BASE_IMAGE
ARG RUNTIME_NAME
ARG RUNTIME_PROFILE
ARG RUNTIME_CUDA_TAG

LABEL io.modoforge.runtime.name="${RUNTIME_NAME}" \
      io.modoforge.runtime.profile="${RUNTIME_PROFILE}" \
      io.modoforge.runtime.base="${BASE_IMAGE}"

RUN --mount=type=bind,from=runtime_common,source=pyproject.toml,target=/tmp/common/pyproject.toml,ro \
    --mount=type=bind,from=runtime_common,source=src,target=/tmp/common/src,ro \
    --mount=type=bind,from=runtime_common,source=scripts/install/app,target=/tmp/common-app,ro \
    bash /tmp/common-app/image_install_pkg.sh /tmp/common

# Mount only base_guard.py from deps/ so edits to unrelated deps scripts do not
# invalidate Stage 2 while keeping one source of truth for protected packages.
RUN --mount=type=bind,source=pyproject.toml,target=/tmp/rt/pyproject.toml,ro \
    --mount=type=bind,source=src,target=/tmp/rt/src,ro \
    --mount=type=bind,from=runtime_common,source=scripts/install/app,target=/tmp/common/app,ro \
    --mount=type=bind,from=runtime_common,source=scripts/install/deps/base_guard.py,target=/tmp/common/deps/base_guard.py,ro \
    --mount=type=bind,from=app_input,target=/tmp/app-input,ro \
    bash /tmp/common/app/image_app.sh /tmp/rt /tmp/app-input

ENTRYPOINT ["/opt/runtime/bin/runtime-entrypoint"]
