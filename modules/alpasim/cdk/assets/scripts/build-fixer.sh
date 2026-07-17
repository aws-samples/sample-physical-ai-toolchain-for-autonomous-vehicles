#!/bin/bash
# build-fixer.sh — Build and prepare Fixer sidecar container.
# Called by bootstrap.sh after model weights are downloaded.
#
# Prerequisites:
#   - Docker installed with nvidia-container-toolkit
#   - HuggingFace CLI authenticated
#   - Fixer weights at ~/fixer-models/
#
# Usage:
#   ./build-fixer.sh [--replicas N] [--gpu-start G]
#
# The script:
#   1. Clones the Fixer repo from GitHub
#   2. Builds the Docker image
#   3. Downloads model weights from HuggingFace (if not present)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FIXER_ASSET_DIR="$(dirname "$SCRIPT_DIR")/fixer"
FIXER_DIR="/home/ubuntu/fixer"
FIXER_MODELS="/home/ubuntu/fixer-models"
FIXER_REPO="https://github.com/nv-tlabs/Fixer.git"
FIXER_COMMIT="46b10119eae8d6ee0627ee3a2cab3ab9f7e3f34a"
FIXER_IMAGE="alpasim-fixer:0.1.0"

echo "=================================================="
echo "  Building Fixer sidecar"
echo "=================================================="

# 1. Clone Fixer repo (skip LFS — we only need source code, not demo assets)
if [ ! -d "$FIXER_DIR" ]; then
    echo "Cloning Fixer repo (LFS skipped)..."
    GIT_LFS_SKIP_SMUDGE=1 git clone "$FIXER_REPO" "$FIXER_DIR"
    git -C "$FIXER_DIR" checkout "$FIXER_COMMIT"
else
    echo "Fixer repo already cloned"
fi

# 2. Download model weights from HuggingFace
if [ ! -f "$FIXER_MODELS/pretrained/pretrained_fixer.pkl" ]; then
    echo "Downloading Fixer model weights from HuggingFace..."
    mkdir -p "$FIXER_MODELS"
    # Use 'hf' CLI (huggingface-cli is deprecated)
    HF_CLI=""
    if command -v hf &>/dev/null; then
        HF_CLI="hf"
    elif [ -f "$HOME/alpasim/.venv/bin/hf" ]; then
        HF_CLI="$HOME/alpasim/.venv/bin/hf"
    elif command -v huggingface-cli &>/dev/null; then
        HF_CLI="huggingface-cli"  # legacy fallback
    elif [ -f "$HOME/alpasim/.venv/bin/huggingface-cli" ]; then
        HF_CLI="$HOME/alpasim/.venv/bin/huggingface-cli"
    else
        pip install --quiet huggingface_hub[cli] 2>/dev/null || true
        HF_CLI="hf"
    fi
    $HF_CLI download nvidia/Fixer --local-dir "$FIXER_MODELS"
    echo "Fixer weights downloaded to $FIXER_MODELS"
else
    echo "Fixer weights already present"
fi

# Verify required files
for f in "pretrained/pretrained_fixer.pkl" "base/model_fast_tokenizer.pt" "base/tokenizer_fast.pth"; do
    if [ ! -f "$FIXER_MODELS/$f" ]; then
        echo "ERROR: Missing required file: $FIXER_MODELS/$f"
        exit 1
    fi
done

# 3. Prepare Docker build context
BUILD_CTX=$(mktemp -d)
cp "$FIXER_ASSET_DIR/Dockerfile" "$BUILD_CTX/"
cp "$FIXER_ASSET_DIR/requirements.txt" "$BUILD_CTX/"
cp "$FIXER_ASSET_DIR/server.py" "$BUILD_CTX/"
cp -r "$FIXER_ASSET_DIR/proto" "$BUILD_CTX/proto"

# Copy Fixer source code into build context
mkdir -p "$BUILD_CTX/fixer-src"
cp -r "$FIXER_DIR/src" "$BUILD_CTX/fixer-src/src"

# 4. Build Docker image
# NOTE: Requires NGC credentials for the cosmos-predict2 base image.
# NGC login should already be done by bootstrap Step 4.
echo "Building Fixer Docker image: $FIXER_IMAGE"
docker build -t "$FIXER_IMAGE" "$BUILD_CTX" 2>&1 || {
    echo "ERROR: Docker build failed. This may be due to NGC auth for cosmos-predict2-container."
    echo "  Try: docker login nvcr.io  (then re-run)"
    rm -rf "$BUILD_CTX"
    exit 1
}

# Cleanup
rm -rf "$BUILD_CTX"

echo "=================================================="
echo "  Fixer sidecar built: $FIXER_IMAGE"
echo "  Weights at: $FIXER_MODELS"
echo "=================================================="
echo ""
echo "To run manually:"
echo "  docker run --gpus '\"device=3\"' -v $FIXER_MODELS:/models $FIXER_IMAGE --gpu 0 --port 50060"
echo ""
echo "Multiple replicas (different GPUs):"
echo "  docker run --gpus '\"device=3\"' -v $FIXER_MODELS:/models $FIXER_IMAGE --gpu 0 --port 50060"
echo "  docker run --gpus '\"device=2\"' -v $FIXER_MODELS:/models $FIXER_IMAGE --gpu 0 --port 50061"
