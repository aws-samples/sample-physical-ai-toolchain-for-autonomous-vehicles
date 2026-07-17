FROM public.ecr.aws/docker/library/python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    curl \
    unzip \
    fuse \
    && rm -rf /var/lib/apt/lists/*

# Install mount-s3 (for EC2/non-Fargate) + awscli (for s3 cp on Fargate)
RUN curl -L -o mount-s3.deb https://s3.amazonaws.com/mountpoint-s3-release/latest/x86_64/mount-s3.deb \
    && apt-get update && apt-get install -y ./mount-s3.deb \
    && rm mount-s3.deb && rm -rf /var/lib/apt/lists/*

RUN pip install awscli

# Install uv (fast Python package manager)
RUN pip install uv

# Install nvidia-ncore with all dependencies, then ensure boto3 + mediapy are present
# torch CPU-only for LiDAR projection (no GPU needed in preprocess)
RUN uv pip install --system nvidia-ncore boto3 mediapy
RUN uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu

# Copy preprocess scripts and entrypoint
COPY preprocess_ncore.py /app/preprocess_ncore.py
COPY ncore_lidar_render.py /app/ncore_lidar_render.py
COPY preprocess_entrypoint.sh /app/preprocess_entrypoint.sh
RUN chmod +x /app/preprocess_entrypoint.sh

WORKDIR /app

# Use entrypoint script for idempotency and mount-s3 handling
ENTRYPOINT ["/app/preprocess_entrypoint.sh"]