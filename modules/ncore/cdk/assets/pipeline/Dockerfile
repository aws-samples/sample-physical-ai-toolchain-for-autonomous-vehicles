FROM public.ecr.aws/docker/library/python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        git unzip build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    nvidia-ncore \
    "imageio[ffmpeg]" \
    opencv-python-headless \
    boto3 \
    requests \
    remotezip \
    pandas \
    pyarrow \
    click \
    DracoPy \
    debugpy \
    tqdm \
    matplotlib \
    point-cloud-utils

# Pinned to a specific commit for reproducibility.
# NOTE: pinned to the last ffmpeg-era commit (6ea118e, 2026-05-18). The very
# next upstream commit (711ff8e) replaced imageio-ffmpeg with PyNvVideoCodec for
# H.264 decode, which REQUIRES an NVIDIA GPU (Turing+). This convert task runs on
# Fargate (CPU-only), so we stay on the ffmpeg-based converter. If this pin is
# bumped past 711ff8e, the convert task must move to a GPU launch type.
ARG NCORE_COMMIT=6ea118eb423094d8b63871823057db6b251dc363
RUN git clone https://github.com/NVIDIA/ncore.git /opt/ncore-src \
    && git -C /opt/ncore-src checkout ${NCORE_COMMIT}

# Legacy compatibility shim: older ncore revisions referenced
# sensor_presence.parquet while the dataset ships feature_presence.parquet. The
# pinned commit already uses feature_presence.parquet, so this is a harmless
# no-op kept as defense-in-depth if the pin is bumped backwards.
RUN find /opt/ncore-src -name "*.py" -exec sed -i "s/sensor_presence\.parquet/feature_presence.parquet/g" {} +

ENV PYTHONPATH=/opt/ncore-src
ENV MPLBACKEND=Agg

COPY entrypoint.py /opt/entrypoint.py
ENTRYPOINT ["python3", "/opt/entrypoint.py"]
