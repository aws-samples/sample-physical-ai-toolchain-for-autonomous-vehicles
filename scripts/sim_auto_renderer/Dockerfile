# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The Cosmos3-Nano-Sim-Auto renderer image of RENDERER=sim-auto (docs/design/generative-simulation.md D5, D36):
# scripts/sim_auto_renderer/sim_auto.sh builds it on the AlpaSim instance under a timeout, on the default bridge network
# (the IMDS drop applies), and never tags it for or pushes it to a registry. A port of AlpaSim's
# src/cosmos3_sim_auto/Dockerfile at ALPASIM_REF (Apache-2.0, NVIDIA; scripts/sim_auto_renderer/NOTICE), modified by
# Amazon: the two upstream checkouts come from the host at exactly the pinned commits (no network fetch of source in
# the build), the model server listens on the loopback only, the guardrail worker has its own environment (the
# cosmos-framework of COSMOS_FRAMEWORK_REF, as the OmniDreams image and the desktop drive), and the image runs as a
# non-root user.
#
# CUDA_BASE: pins OMNIDREAMS_CUDA_BASE, the nvidia/cuda tag of upstream's Dockerfile by digest (NVIDIA Deep Learning
# Container License: the image stays on the instance). The build context that sim_auto.sh makes:
#   flashdreams/        FlashDreams at SIM_AUTO_FLASHDREAMS_REF: the Ludus map renderer's environment (/opt/ludus)
#   cosmos-framework/   cosmos-framework at SIM_AUTO_COSMOS_FRAMEWORK_REF: the generator's environment (/opt/cosmos)
#   guard-framework/    cosmos-framework at COSMOS_FRAMEWORK_REF: the guardrail worker's environment
#   src/                AlpaSim's src/cosmos3_sim_auto/ (the adapter, its block-preview patch) and the three .proto
#                       files of src/grpc/alpasim_grpc/v0/ that upstream compiles (build arg WIRE_PIP: their compiler)
#   pai/                guard_proxy.py, sim_auto_proxy.py and sim_auto_guard.py
#   uv                  the pinned uv of the host (scripts/fetch_verified.sh install_uv)
# checkov:skip=CKV_DOCKER_7: FROM ${CUDA_BASE}: sim_auto.sh gives the OMNIDREAMS_CUDA_BASE pin (tag and sha256 digest); an empty argument stops the build
ARG CUDA_BASE
FROM ${CUDA_BASE}

ARG COSMOS_CUDA_GROUP=cu130
ARG FLASHDREAMS_CUDA_GROUP=cuda13
# grpcio, grpcio-tools and protobuf of the wire step below: pins/pip/sim-auto-wire (PIN_SIM_AUTO_WIRE_PIP)
ARG WIRE_PIP

# Upstream's system packages (ffmpeg, the JIT builds of the Ludus rasterizer, OpenCV's libraries), with the system
# Python 3.12 of Ubuntu 24.04 for Ludus, and without the AWS CLI (no AWS tooling next to third-party code)
RUN apt-get update -qq \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        python3 python3-dev python3-venv ca-certificates ffmpeg gcc g++ git libgl1 libglib2.0-0 ninja-build \
        libnccl-dev procps \
    && rm -rf /var/lib/apt/lists/*
COPY uv /usr/local/bin/uv
RUN useradd --create-home --shell /bin/bash flashdreams && mkdir -p /workspace && chown flashdreams:flashdreams /workspace

# Ludus (the map and actor controls): upstream's own uv sync of the FlashDreams workspace, with its CUDA group
COPY flashdreams/ /opt/flashdreams-source/
WORKDIR /opt/flashdreams-source
RUN UV_PROJECT_ENVIRONMENT=/opt/ludus UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_CACHE_DIR=/tmp/uv-cache \
        uv sync --frozen --no-editable --python /usr/bin/python3.12 --no-default-groups \
        --package flashdreams-omnidreams --package flashdreams --group "$FLASHDREAMS_CUDA_GROUP" \
    && rm -rf /tmp/uv-cache

# The generator: the cosmos-framework of upstream's Dockerfile with its block-preview patch (the 100 ms mode), Python
# 3.13 as uv's managed interpreter, kept in the image
COPY cosmos-framework/ /opt/cosmos-source/
COPY src/cosmos3_sim_auto/cosmos-framework-block-preview.patch /tmp/block-preview.patch
WORKDIR /opt/cosmos-source
RUN git apply --check /tmp/block-preview.patch && git apply /tmp/block-preview.patch \
    && COSMOS_TRAINING=0 COSMOS_INTERNAL=0 UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy UV_CACHE_DIR=/tmp/uv-cache \
        UV_PROJECT_ENVIRONMENT=/opt/cosmos \
        uv sync --frozen --no-editable --python 3.13 --no-default-groups --group "$COSMOS_CUDA_GROUP" \
    && rm -rf /tmp/uv-cache

# The same wire schema as AlpaSim's, compiled into the generator's environment (upstream's step)
COPY src/grpc/alpasim_grpc/v0/common.proto src/grpc/alpasim_grpc/v0/sensorsim.proto \
     src/grpc/alpasim_grpc/v0/video_model.proto /tmp/wire/alpasim_grpc/v0/
RUN UV_CACHE_DIR=/tmp/uv-cache uv pip install --python /opt/cosmos/bin/python $WIRE_PIP \
    && mkdir -p /opt/wire \
    && /opt/cosmos/bin/python -m grpc_tools.protoc -I/tmp/wire \
        --python_out=/opt/wire --grpc_python_out=/opt/wire /tmp/wire/alpasim_grpc/v0/*.proto \
    && rm -rf /tmp/uv-cache

# The guardrail worker: cosmos-framework at COSMOS_FRAMEWORK_REF with the uv sync of pai-install sim-auto, run_cosmos3.sh
# and the OmniDreams image, so it is the same code and models as the desktop drive's worker (D18, D20)
COPY guard-framework/ /opt/cosmos-framework/
WORKDIR /opt/cosmos-framework
RUN export COSMOS_TRAINING=0 COSMOS_INTERNAL=0 UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache \
    && uv sync --locked --python 3.13 --group cu130-train --extra train --extra guardrail \
    && rm -rf /tmp/uv-cache

# Each framework finds its auxiliary models with `uv run --project … hf download`, which writes to the hf CLI's own
# environment and to uv's cache: both belong to the user that runs the processes, and each run's container starts
# from the image's copy (as the OmniDreams image and run_cosmos3.sh do)
RUN export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PYTHON_DOWNLOADS=never UV_CACHE_DIR=/home/flashdreams/.cache/uv-hf-cli \
    && UV_PROJECT_ENVIRONMENT=/home/flashdreams/hf-cli-env uv sync --locked --no-default-groups --python 3.13 \
        --project /opt/cosmos/lib/python3.13/site-packages/cosmos_framework/utils/hf_cli \
    && UV_PROJECT_ENVIRONMENT=/home/flashdreams/hf-cli-env-guard uv sync --locked --no-default-groups --python 3.13 \
        --project /opt/cosmos-framework/cosmos_framework/utils/hf_cli \
    && chown -R flashdreams:flashdreams /home/flashdreams

# The adapter. The build sets the one bind of server.py to 127.0.0.1, so that only the guardrail proxy reaches the
# server (D3, D36). The build stops unless the file has exactly that one bind
WORKDIR /opt/alpasim
COPY src/cosmos3_sim_auto/*.py ./cosmos3_sim_auto/
RUN test "$(grep -c 'add_insecure_port(f"\[::\]:{args.port}")' cosmos3_sim_auto/server.py)" = 1 \
    && sed -i 's/add_insecure_port(f"\[::\]:{args.port}")/add_insecure_port(f"127.0.0.1:{args.port}")/' \
        cosmos3_sim_auto/server.py \
    && test "$(grep -c 'add_insecure_port(f"127.0.0.1:{args.port}")' cosmos3_sim_auto/server.py)" = 1 \
    && ! grep -n '\[::\]\|0\.0\.0\.0' cosmos3_sim_auto/server.py
ENV PYTHONPATH=/opt/alpasim:/opt/wire PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_NO_SYNC=1
RUN COSMOS_TRAINING=0 COSMOS_INTERNAL=0 /opt/cosmos/bin/python -m cosmos3_sim_auto.server --help \
    && /opt/ludus/bin/python -m cosmos3_sim_auto.ludus_server --help

COPY pai/ /opt/pai-renderer/
# Offline at run time: every file is in the read-only HF caches that the run mounts. The generator's hf CLI (and uv)
# run from the user's own copies, offline
ENV HOME=/home/flashdreams NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    IMAGINAIRE_HF_CLI_ENVIRONMENT=/home/flashdreams/hf-cli-env UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/home/flashdreams/.cache/uv-hf-cli
# The AlpaSim runtime waits for the renderer's endpoint (runtime.endpoints.startup_timeout_s), not for a health check
HEALTHCHECK NONE
USER flashdreams
WORKDIR /workspace
