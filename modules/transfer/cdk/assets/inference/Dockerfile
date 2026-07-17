# Approved external GPU dependency - no ECR Public equivalent; digest-pinned for integrity
# nosec non-ecr-docker-image — NVIDIA CUDA base image, documented approved external GPU dependency
# Digest corresponds to tag: 12.8.1-cudnn-devel-ubuntu24.04 (inline comments after FROM are rejected by BuildKit)
FROM nvidia/cuda@sha256:24c8e3581ea6330038b0d374920721983312627f8adbfcf390bdb4b399d280ed

# Install system dependencies + AWS CLI v2
RUN apt-get update && apt-get install -y \
    git \
    curl \
    python3 \
    python3-dev \
    unzip \
    fuse \
    jq \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip \
    && unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install && rm -rf /tmp/aws /tmp/awscliv2.zip

# Install mount-s3
RUN curl -L -o mount-s3.deb https://s3.amazonaws.com/mountpoint-s3-release/latest/x86_64/mount-s3.deb \
    && apt-get update && apt-get install -y ./mount-s3.deb \
    && rm mount-s3.deb && rm -rf /var/lib/apt/lists/*

# Install uv (fast Python package manager) via official installer
COPY --from=ghcr.io/astral-sh/uv:0.8.12 /uv /uvx /usr/local/bin/

# Clone cosmos-transfer2.5 repository (pinned to a specific commit for reproducibility)
WORKDIR /opt
ARG COSMOS_TRANSFER25_COMMIT=2ff49d0717af02057ae79bc75c00fbff9da1b4e7
RUN git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git \
    && git -C cosmos-transfer2.5 checkout ${COSMOS_TRANSFER25_COMMIT}
WORKDIR /opt/cosmos-transfer2.5

# Patch: NVIDIA removed tokenizer.pth from the HF repo at the pinned revision.
# Update the checkpoint revision to current main (f176dc9) where the file exists.
RUN sed -i 's/6787e176dce74a101d922174a95dba29fa5f0c55/f176dc95b4a70f53ce01c4b302851595e7322b00/' \
    packages/cosmos-oss/cosmos_oss/checkpoints.py

# Install cosmos-transfer2.5 dependencies with CUDA 12.8 support
# Pin Python 3.10: flash-attn only has cp310 wheels from NVIDIA's index
RUN uv sync --python 3.10 --extra=cu128

# Install nvidia-ncore (--no-deps to avoid torch conflicts) + transitive deps
RUN uv pip install --python /opt/cosmos-transfer2.5/.venv/bin/python nvidia-ncore --no-deps
RUN uv pip install --python /opt/cosmos-transfer2.5/.venv/bin/python \
    boto3 \
    zarr \
    fsspec \
    s3fs \
    asciitree \
    cbor2 \
    fasteners \
    marshmallow \
    mypy-extensions \
    numcodecs \
    dataclasses-json \
    typing-inspect \
    universal-pathlib \
    pathlib-abc

# Copy inference entrypoint script
COPY inference_entrypoint.sh /app/inference_entrypoint.sh
RUN chmod +x /app/inference_entrypoint.sh

# Set up environment
ENV PYTHONPATH="/opt/cosmos-transfer2.5:${PYTHONPATH}"
ENV PATH="/opt/cosmos-transfer2.5/.venv/bin:${PATH}"

WORKDIR /app

# Use entrypoint script for S3 mounting and inference orchestration
ENTRYPOINT ["/app/inference_entrypoint.sh"]