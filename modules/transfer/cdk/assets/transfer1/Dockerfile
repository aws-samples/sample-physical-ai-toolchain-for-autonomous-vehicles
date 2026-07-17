# Cosmos Transfer 1 container — follows NVIDIA's official Dockerfile approach
# Uses tritonserver base (has transformer_engine/apex/flash_attn pre-compiled)
# + NVIDIA pre-built wheels for remaining CUDA packages
# + requirements_docker.txt (not requirements.txt — excludes build-time deps)
#
# Ref: https://github.com/nvidia-cosmos/cosmos-transfer1/blob/main/Dockerfile

# Approved external GPU dependency - no ECR Public equivalent; digest-pinned for integrity
# nosec non-ecr-docker-image — NGC Triton Server image, documented approved external GPU dependency
# Digest corresponds to tag: 25.04-vllm-python-py3 (inline comments after FROM are rejected by BuildKit)
FROM nvcr.io/nvidia/tritonserver@sha256:1350145d83bb8b4d4f71859f2260f44747eae8a2055cfd554378bc19e80b8ace

# System packages
RUN apt-get update && apt-get install -y \
    git ffmpeg wget unzip fuse jq libglib2.0-0 libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# AWS CLI v2
RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip \
    && unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install \
    && rm -rf /tmp/aws /tmp/awscliv2.zip

# mount-s3
RUN curl -L -o mount-s3.deb https://s3.amazonaws.com/mountpoint-s3-release/latest/x86_64/mount-s3.deb \
    && apt-get update && apt-get install -y ./mount-s3.deb \
    && rm mount-s3.deb && rm -rf /var/lib/apt/lists/*

# Fix known tritonserver issue (conflicts with cosmos blinker dep)
RUN rm -rf /usr/lib/python3/dist-packages/blinker-1.7.0.dist-info 2>/dev/null || true
# Fix /bin/sh → bash (required by some install scripts)
RUN rm /bin/sh && ln -s /bin/bash /bin/sh

# Clone cosmos-transfer1 (pinned to a specific commit for reproducibility)
WORKDIR /opt
ARG COSMOS_TRANSFER1_COMMIT=5005e823dbd478ad8e51f6bc28a913a13a994b5f
RUN git clone https://github.com/nvidia-cosmos/cosmos-transfer1.git \
    && git -C cosmos-transfer1 checkout ${COSMOS_TRANSFER1_COMMIT}
WORKDIR /opt/cosmos-transfer1

# Install deps from requirements_docker.txt (excludes build-time CUDA packages)
RUN echo "Installing cosmos-transfer1 deps..." && \
    pip install --no-cache-dir -r requirements_docker.txt

# Install NVIDIA pre-compiled CUDA wheels (apex, flash_attn, natten, transformer_engine, torch, torchvision)
# These require CUDA compilation — use NVIDIA's pre-built binaries instead
RUN pip install https://github.com/nvidia-cosmos/cosmos-dependencies/releases/download/v1.1.0/apex-0.1+cu128.torch271-cp312-cp312-linux_x86_64.whl && \
    pip install https://github.com/nvidia-cosmos/cosmos-dependencies/releases/download/v1.1.0/flash_attn-2.6.3+cu128.torch271-cp312-cp312-linux_x86_64.whl && \
    pip install https://github.com/nvidia-cosmos/cosmos-dependencies/releases/download/v1.1.0/natten-0.21.0+cu128.torch271-cp312-cp312-linux_x86_64.whl && \
    pip install https://github.com/nvidia-cosmos/cosmos-dependencies/releases/download/v1.1.0/transformer_engine-1.13.0+cu128.torch271-cp312-cp312-linux_x86_64.whl && \
    pip install https://github.com/nvidia-cosmos/cosmos-dependencies/releases/download/v1.1.0/torch-2.7.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl && \
    pip install https://github.com/nvidia-cosmos/cosmos-dependencies/releases/download/v1.1.0/torchvision-0.22.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl

# Install sam2 without deps (special case per official Dockerfile)
RUN pip install -v --upgrade --no-build-isolation --no-dependencies sam2==1.1.0 && \
    pip install -v decord==0.6.0

# Install cosmos-transfer1 itself
RUN pip install -e . --no-deps

# Python symlink (tritonserver uses python3.12, some scripts call 'python')
RUN ln -sf /usr/bin/python3.12 /usr/bin/python

# Copy our entrypoint scripts
COPY entrypoint_transfer1_multiview.sh /app/entrypoint_transfer1_multiview.sh
COPY patch_guardrail_bypass.py /app/patch_guardrail_bypass.py
COPY split_and_tile_multiview.py /app/split_and_tile_multiview.py
RUN chmod +x /app/entrypoint_transfer1_multiview.sh

ENV PYTHONPATH="/opt/cosmos-transfer1:${PYTHONPATH}"

WORKDIR /app
ENTRYPOINT ["/app/entrypoint_transfer1_multiview.sh"]
