# Asset Harvester — Containerized Build for ECS Pipeline
# Pins PyTorch 2.6 + CUDA 12.4 to avoid CUBLAS compatibility issues
# with Mask2Former JIT checkpoint and diffusers VAE encoder.
#
# IMPORTANT: Do NOT upgrade to PyTorch 2.10+ or CUDA 12.8.
#
# Base: PyTorch 2.6 + CUDA 12.4 (tested working combo for AH checkpoints)
# Approved external GPU dependency - no ECR Public equivalent; digest-pinned for integrity
# nosec non-ecr-docker-image — Docker Hub PyTorch GPU image, documented approved external GPU dependency
# Digest corresponds to tag: 2.6.0-cuda12.4-cudnn9-devel (inline comments after FROM are rejected by BuildKit)
FROM pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56

LABEL maintainer="oli@aws" \
      description="NVIDIA Asset Harvester — NCore -> 3D Gaussian PLY assets" \
      version="26.02"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps (GCC for gsplat CUDA build, ffmpeg for video encoding, awscli for S3)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ git ffmpeg unzip curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/asset-harvester

# ── 1. Clone repo + submodules ────────────────────────────────────────
# Pin to latest release — includes orient_gaussians_for_nurec.py utility
# for applying the 90° Y rotation needed for NRE rendering.
# Note: the inference code is identical across all commits; only this
# utility script was added at e08b1b2.
ARG AH_COMMIT=e08b1b2
RUN git clone --recurse-submodules https://github.com/NVIDIA/asset-harvester.git . \
    && git checkout ${AH_COMMIT} \
    && git submodule update --init --recursive

# ── 2. Install xformers (must match PyTorch 2.6 exactly) ─────────────
RUN pip install --no-cache-dir xformers==0.0.29.post3 \
        --index-url https://download.pytorch.org/whl/cu124

# ── 3. Install multiview diffusion deps (override torch pin) ─────────
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        torchvision==0.21.0 \
        "diffusers>=0.33.0,<0.37.0" \
        "transformers==4.48.3" \
        "accelerate>=0.25.0" \
        "huggingface_hub>=0.20.0" \
        "Pillow>=12.1.1" \
        "imageio>=2.31.0" \
        "imageio-ffmpeg>=0.4.0" \
        "numpy>=1.24.0" \
        "einops>=0.7.0" \
        "webdataset>=0.2.48" \
        "omegaconf>=2.3.0" \
        "scipy>=1.10.0" \
        opencv-python-headless \
        timm \
        open_clip_torch \
        torchmetrics

# ── 4. Install asset-harvester package (ncore_parser + tokengs code) ──
# The repo's pyproject.toml pins torch==2.10 in extras, but we need 2.6
# for xformers + Mask2Former JIT compat. Install --no-deps to get the
# code only; all runtime deps are already satisfied by steps 2-3.
RUN pip install --no-cache-dir nvidia-ncore \
    && pip install --no-cache-dir --no-deps -e .

# ── 5. Install ncore-parser + tokenGS runtime deps (gsplat built next) ─
RUN pip install --no-cache-dir \
        click pydantic \
        tyro lpips packaging safetensors scikit-image tqdm roma \
        tensorboard decord 'wandb==0.17.5' matplotlib kiui

# ── 6. Build gsplat from source (CUDA-compatible) ────────────────────
ENV CUDA_HOME=/usr/local/cuda
ENV TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0"
ARG GSPLAT_COMMIT=b60e917c95afc449c5be33a634f1f457e116ff5e
RUN pip install --no-cache-dir --no-build-isolation \
        "git+https://github.com/nerfstudio-project/gsplat.git@${GSPLAT_COMMIT}" \
    && python -c "from gsplat.cuda._backend import _C; print('gsplat CUDA OK')"

# ── 7. Download model checkpoints from HuggingFace ───────────────────
RUN pip install --no-cache-dir huggingface_hub[cli] \
    && huggingface-cli download nvidia/asset-harvester --local-dir checkpoints \
    && ls -lh checkpoints/

# ── 8. Verify final state ────────────────────────────────────────────
RUN test -f checkpoints/AH_object_seg_jit.pt \
    && test -f checkpoints/AH_multiview_diffusion.safetensors \
    && test -f checkpoints/AH_tokengs_lifting.safetensors \
    && echo "All checkpoints present" \
    && python -c "\
import torch; \
print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}'); \
import xformers; print(f'xformers {xformers.__version__}'); \
import diffusers; print(f'diffusers {diffusers.__version__}'); \
from gsplat.cuda._backend import _C; print('gsplat OK'); \
assert '2.6' in torch.__version__, f'Wrong torch: {torch.__version__}'; \
print('All checks passed')"

CMD ["bash"]
