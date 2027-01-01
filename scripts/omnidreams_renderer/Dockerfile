# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The OmniDreams renderer image of RENDERER=omnidreams (docs/design/generative-simulation.md D5): scripts/
# alpasim_renderer.sh builds it on the AlpaSim instance under a timeout, on the default bridge network (the IMDS drop
# applies), and never tags it for or pushes it to a registry. Ported from FlashDreams (Apache-2.0) and modified by
# Amazon (scripts/omnidreams_renderer/NOTICE): the system stage of docker/Dockerfile at FLASHDREAMS_GRPC_REF and the
# install of its removed docker/Dockerfile.alpasim (the NOTICE names the commit).
#
# CUDA_BASE: pins OMNIDREAMS_CUDA_BASE, the nvidia/cuda tag of upstream's docker/Dockerfile by digest (NVIDIA Deep
# Learning Container License: the image stays on the instance). The build context that alpasim_renderer.sh makes:
#   flashdreams/        the checkout at FLASHDREAMS_GRPC_REF (its uv.lock holds the versions and hashes)
#   cosmos-framework/   the checkout at COSMOS_FRAMEWORK_REF (the guardrail worker's uv.lock)
#   pai/                guard_proxy.py and scripts/desktop/lib/sim_auto_guard.py
#   uv                  the pinned uv of the host (scripts/fetch_verified.sh install_uv)
# checkov:skip=CKV_DOCKER_7: FROM ${CUDA_BASE}: alpasim_renderer.sh gives the OMNIDREAMS_CUDA_BASE pin (tag and sha256 digest); an empty argument stops the build
ARG CUDA_BASE
FROM ${CUDA_BASE}

# Upstream's system packages for Python 3.12, ffmpeg and the JIT builds (the Ludus map renderer), without its
# interactive tools and without the AWS CLI (no AWS tooling next to third-party code)
RUN apt-get update -qq \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        python3 python3-dev python3-venv ffmpeg gcc g++ ninja-build libnccl-dev git ca-certificates procps \
    && rm -rf /var/lib/apt/lists/*
COPY uv /usr/local/bin/uv
RUN useradd --create-home --shell /bin/bash flashdreams && mkdir -p /workspace && chown flashdreams:flashdreams /workspace

# FlashDreams: the whole workspace (uv sync --locked checks the lock against every member), installed editable into
# /opt/flashdreams with the system Python 3.12, so the package files stay at their paths in /workspace/flashdreams
COPY flashdreams/ /workspace/flashdreams/
WORKDIR /workspace/flashdreams
RUN UV_PROJECT_ENVIRONMENT=/opt/flashdreams UV_PYTHON=/usr/bin/python3.12 UV_PYTHON_DOWNLOADS=never \
        UV_CACHE_DIR=/tmp/uv-cache uv sync --locked --no-dev --package flashdreams-omnidreams \
    && rm -rf /tmp/uv-cache

# The guardrail worker: cosmos-framework with the uv sync of pai-install sim-auto (and run_cosmos3.sh). Python 3.13 is
# uv's managed interpreter, kept in the image
COPY cosmos-framework/ /opt/cosmos-framework/
WORKDIR /opt/cosmos-framework
RUN export COSMOS_TRAINING=0 COSMOS_INTERNAL=0 UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache \
    && uv sync --locked --python 3.13 --group cu130-train --extra train --extra guardrail \
    && rm -rf /tmp/uv-cache
# The framework's own hf CLI environment: the worker finds each model with `uv run --project … hf download`, which
# writes to that environment and to its uv cache. So both belong to the user that runs the worker, with the cache kept
# (alpasim_renderer.sh renderer_command), as on the desktop drive; run_cosmos3.sh gives its offline user a writable copy
RUN UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PYTHON_DOWNLOADS=never UV_CACHE_DIR=/home/flashdreams/.cache/uv-hf-cli \
        UV_PROJECT_ENVIRONMENT=/home/flashdreams/hf-cli-env \
        uv sync --locked --no-default-groups --python 3.13 --project cosmos_framework/utils/hf_cli \
    && chown -R flashdreams:flashdreams /home/flashdreams/hf-cli-env /home/flashdreams/.cache

COPY pai/ /opt/pai-renderer/
# Offline at run time: every file is in the read-only HF caches that the run mounts
ENV VIRTUAL_ENV=/opt/flashdreams PATH=/opt/flashdreams/bin:${PATH} PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
# The AlpaSim runtime waits for the renderer's endpoint (runtime.endpoints.startup_timeout_s), not for a health check
HEALTHCHECK NONE
USER flashdreams
WORKDIR /workspace/flashdreams
