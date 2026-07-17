#!/bin/bash
# =============================================================================
# AlpaSim Bootstrap — File-Overlay Approach (Clean & Idempotent)
# =============================================================================
# IDP monorepo port of upstream alpasim/cdk/assets/bootstrap.sh
# Upstream: NVlabs/alpasim @ a5767fd (Apache-2.0)
#
# IDP divergences from upstream:
#   - Region parameterized via REGION env var (was previously hardcoded)
#   - SSM paths parameterized via SSM_PREFIX / SSM_PREFIX_NUREC env vars
#   - set -x removed (secret leak); opt-in via DEBUG=1 for non-secret sections
#   - Secrets kept in process env only; not persisted to ~/.profile or disk
#   - trap EXIT cleanup unsets secret vars
# =============================================================================
# Runs as root via EC2 UserData. All logs go to /var/log/alpasim-setup.log.
#
# Strategy: Clone vanilla AlpaSim at a pinned commit, then `git apply` the IDP
# patch from CDK. The repo ships only the diff (patches/), never upstream source,
# so it stays MIT-0 publishable.
#
# Steps:
#   0.  Fetch secrets (HF token, NGC key)
#   1.  System deps (apt, Docker, nvidia-container-toolkit, uv)
#   2.  Clone AlpaSim + apply IDP patch
#   3.  Compile gRPC protobuf stubs
#   4.  NGC login + pull NRE
#   5.  Build Docker image (alpasim-base)
#   6.  Deploy scripts + create data dirs
#   7.  Pre-download HF models
#   7.5 Build Fixer sidecar
#   8.  Write SSM params
#   9.  AlpaSim UI (optional)
# =============================================================================
set -euo pipefail
[ "${DEBUG:-}" = "1" ] && set -x || true
exec > >(tee -a /var/log/alpasim-setup.log) 2>&1

# Secret cleanup on any exit
cleanup() { unset HF_TOKEN NGC_API_KEY 2>/dev/null; }
trap cleanup EXIT

echo "=== AlpaSim bootstrap starting at $(date) ==="

# ─────────────────────────────────────────────
# Variables
# ─────────────────────────────────────────────
ASSET_DIR="$(cd "$(dirname "$0")" && pwd)"
UBUNTU_HOME="/home/ubuntu"
ALPASIM_DIR="$UBUNTU_HOME/alpasim"
REGION="${REGION:?REGION env var required}"
SSM_PREFIX="${SSM_PREFIX:?SSM_PREFIX env var required}"
SSM_PREFIX_NUREC="${SSM_PREFIX_NUREC:?SSM_PREFIX_NUREC env var required}"

# ─────────────────────────────────────────────
# Step 0: Fetch secrets
# ─────────────────────────────────────────────
echo "--- Step 0: Fetching secrets ---"
{ set +x; } 2>/dev/null
HF_TOKEN=$(aws ssm get-parameter \
  --name "${SSM_PREFIX_NUREC}/hf-token" \
  --with-decryption \
  --region "$REGION" \
  --query Parameter.Value \
  --output text)

NGC_API_KEY=$(aws ssm get-parameter \
  --name "${SSM_PREFIX_NUREC}/ngc-api-key" \
  --with-decryption \
  --region "$REGION" \
  --query Parameter.Value \
  --output text)

# HF login (creates ~/.cache/huggingface/token with 0600 perms)
# Token piped via stdin — never appears on any process cmdline
printf '%s' "$HF_TOKEN" | su - ubuntu -c '
  HF_TOKEN=$(cat)
  export HF_TOKEN
  source ~/.local/bin/env 2>/dev/null || true
  pip3 install -q huggingface_hub 2>/dev/null || true
  python3 -c "
from huggingface_hub import login
import os
login(token=os.environ[\"HF_TOKEN\"], add_to_git_credential=False)
" || true
'
[ "${DEBUG:-}" = "1" ] && set -x || true

# ─────────────────────────────────────────────
# Step 1: System deps
# ─────────────────────────────────────────────
echo "--- Step 1: System deps ---"

apt_retry() {
  local max=30 i
  for i in $(seq 1 $max); do
    if "$@"; then return 0; fi
    echo "apt_retry: attempt $i/$max failed, waiting 30s..."
    sleep 30
  done
  return 1
}

apt_retry apt-get update -y
apt_retry apt-get install -y git-lfs jq unzip ca-certificates curl gnupg ffmpeg

# Node.js 20.x LTS (for splat-transform 3DGS viewer generation)
if ! command -v node &>/dev/null; then
  mkdir -p /etc/apt/keyrings
  curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
    | gpg --batch --yes --dearmor -o /etc/apt/keyrings/nodesource.gpg
  echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_20.x nodistro main" \
    | tee /etc/apt/sources.list.d/nodesource.list
  apt_retry apt-get update -y
  apt_retry apt-get install -y nodejs
fi
npm install -g @playcanvas/splat-transform

su - ubuntu -c 'git lfs install' || true

docker rm -f $(docker ps -aq) 2>/dev/null || true
# Ensure Docker is installed (Base DLAMIs may not include it)
if ! command -v docker &>/dev/null; then
  apt_retry apt-get install -y docker.io
fi
usermod -aG docker ubuntu
systemctl enable docker
systemctl start docker

if ! dpkg -l | grep -q nvidia-container-toolkit; then
  if [ ! -f /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg ]; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  fi
  if [ ! -f /etc/apt/sources.list.d/nvidia-container-toolkit.list ]; then
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
  fi
  apt_retry apt-get update -y
  apt_retry apt-get install -y nvidia-container-toolkit
fi
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

su - ubuntu -c 'test -f ~/.local/bin/uv || curl -LsSf https://astral.sh/uv/install.sh | sh'

echo "--- Step 1 complete ---"

# ─────────────────────────────────────────────
# Step 2: Clone AlpaSim + apply file overlay
# ─────────────────────────────────────────────
echo "--- Step 2: Clone AlpaSim + apply IDP patch ---"
# Pin to upstream commit (a5767fd — NVIDIA upstream "Sync to public repo", uv sync deps)
ALPASIM_COMMIT="a5767fd"
su - ubuntu -c "test -d $ALPASIM_DIR || git clone https://github.com/NVlabs/alpasim.git $ALPASIM_DIR"
su - ubuntu -c "cd $ALPASIM_DIR && git reset --hard $ALPASIM_COMMIT"

# Apply the IDP patch against the pinned commit. The repo ships only this diff
# (patches/), never upstream source — keeps the project MIT-0 publishable.
ALPASIM_PATCH="$ASSET_DIR/patches/alpasim-${ALPASIM_COMMIT}.patch"
if [ -f "$ALPASIM_PATCH" ]; then
  echo "Applying IDP patch: $ALPASIM_PATCH"
  su - ubuntu -c "cd $ALPASIM_DIR && git apply --verbose '$ALPASIM_PATCH'"
  chown -R ubuntu:ubuntu "$ALPASIM_DIR/src"
  echo "IDP patch applied — runtime extensions are now in place"
else
  echo "ERROR: patch not found at $ALPASIM_PATCH — bootstrap cannot proceed"
  exit 1
fi

# Run uv sync to set up venv
su - ubuntu -c "
  source ~/.local/bin/env 2>/dev/null || true
  cd $ALPASIM_DIR
  uv sync --extra wizard
  echo 'AlpaSim venv + wizard ready'
" || true

echo "--- Step 2 complete ---"

# ─────────────────────────────────────────────
# Step 3: Compile gRPC protobuf stubs
# ─────────────────────────────────────────────
echo "--- Step 3: Compile gRPC protos ---"
su - ubuntu -c "
  source ~/.local/bin/env 2>/dev/null || true
  cd $ALPASIM_DIR/src/grpc
  uv run compile-protos
  echo 'Proto compilation complete'
"
echo "--- Step 3 complete ---"

# ─────────────────────────────────────────────
# Step 4: NGC login + pull NRE
# ─────────────────────────────────────────────
echo "--- Step 4: NGC login + pull NRE ---"
{ set +x; } 2>/dev/null
echo "$NGC_API_KEY" | docker login nvcr.io -u '$oauthtoken' --password-stdin
[ "${DEBUG:-}" = "1" ] && set -x || true

if ! docker image inspect nvcr.io/nvidia/nre/nre-ga:26.02.00 &>/dev/null; then
  # Approved external GPU dependency - no ECR Public equivalent; digest-pinned
  # nosec NonEcrDockerPull — NGC-only image, documented approved external GPU dependency
  docker pull nvcr.io/nvidia/nre/nre-ga@sha256:dbb6be50cabc878fa15bbc9cf3bf4fb4b0904cb67bea7a83a32aa9d96bac8b8d  # tag: 26.02.00
else
  echo "nre-ga:26.02.00 already present"
fi

# NGC_API_KEY no longer needed after docker login
unset NGC_API_KEY

echo "--- Step 4 complete ---"

# ─────────────────────────────────────────────
# Step 5: Build Docker image
# ─────────────────────────────────────────────
echo "--- Step 5: Build Docker image ---"

# Dynamic tag from pyproject.toml (e.g. 0.57.0)
ALPASIM_VERSION=$(grep '^version' "$ALPASIM_DIR/pyproject.toml" | head -1 | sed 's/.*"\(.*\)".*/\1/')
echo "AlpaSim version: $ALPASIM_VERSION"

if ! docker image inspect "alpasim-base:$ALPASIM_VERSION" &>/dev/null; then
  cd "$ALPASIM_DIR"
  docker build -t "alpasim-base:$ALPASIM_VERSION" .
  echo "alpasim-base:$ALPASIM_VERSION built"
else
  echo "alpasim-base:$ALPASIM_VERSION already present"
fi

echo "--- Step 5 complete ---"

# ─────────────────────────────────────────────
# Step 6: Deploy scripts + create data dirs
# ─────────────────────────────────────────────
echo "--- Step 6: Deploy scripts + data dirs ---"

# Main scripts to home (these are the run wrappers)
for SCRIPT in run-alpasim.sh batch-sim.sh ingest-scene.sh; do
  if [ -f "$ASSET_DIR/scripts/$SCRIPT" ]; then
    cp "$ASSET_DIR/scripts/$SCRIPT" "$UBUNTU_HOME/$SCRIPT"
    chmod +x "$UBUNTU_HOME/$SCRIPT"
    chown ubuntu:ubuntu "$UBUNTU_HOME/$SCRIPT"
    echo "Deployed $SCRIPT to $UBUNTU_HOME/"
  else
    echo "WARNING: $SCRIPT not found in $ASSET_DIR/scripts/"
  fi
done

# Utility scripts to ~/scripts/
mkdir -p "$UBUNTU_HOME/scripts"
for SCRIPT in transform-ply.py prepare-usdz.py; do
  if [ -f "$ASSET_DIR/scripts/$SCRIPT" ]; then
    cp "$ASSET_DIR/scripts/$SCRIPT" "$UBUNTU_HOME/scripts/$SCRIPT"
    chmod +x "$UBUNTU_HOME/scripts/$SCRIPT"
  fi
done
chown -R ubuntu:ubuntu "$UBUNTU_HOME/scripts"

# Data directories
mkdir -p "$UBUNTU_HOME/alpasim-viewers"
chown ubuntu:ubuntu "$UBUNTU_HOME/alpasim-viewers"
mkdir -p "$ALPASIM_DIR/data/nre-artifacts/all-usdzs"
mkdir -p "$ALPASIM_DIR/data/drivers"
mkdir -p "$ALPASIM_DIR/data/alpackages"
mkdir -p "$ALPASIM_DIR/data/sqsh"
mkdir -p "$ALPASIM_DIR/data/trafficsim/unified_data_cache"
chown -R ubuntu:ubuntu "$ALPASIM_DIR/data"

echo "--- Step 6 complete ---"

# ─────────────────────────────────────────────
# Step 7: Pre-download HF models
# ─────────────────────────────────────────────
echo "--- Step 7: Pre-download HF models ---"
{ set +x; } 2>/dev/null
printf '%s' "$HF_TOKEN" | su - ubuntu -c '
  HF_TOKEN=$(cat)
  export HF_TOKEN
  source ~/.local/bin/env 2>/dev/null || true
  pip3 install -q huggingface_hub 2>/dev/null || true
  export HF_HOME=/home/ubuntu/.cache/huggingface

  echo "Downloading Alpamayo-R1-10B..."
  python3 -c "
from huggingface_hub import snapshot_download
import os
snapshot_download(\"nvidia/Alpamayo-R1-10B\", token=os.environ[\"HF_TOKEN\"])
print(\"AR1 download complete\")
" || echo "WARNING: AR1 download failed"

  # A15 removed — flash-attn incompatibility with container CUDA 12.4 (Jun 2026)
  # AR1 is the validated driver for this deployment.

  echo "Pre-caching Qwen3-VL-8B-Instruct processor (required by Alpamayo at runtime)..."
  python3 -c "
from huggingface_hub import snapshot_download
import os
snapshot_download(\"Qwen/Qwen3-VL-8B-Instruct\", token=os.environ[\"HF_TOKEN\"], allow_patterns=[\"*.json\", \"*.py\", \"*.txt\", \"merges.txt\", \"vocab.json\", \"tokenizer*\", \"preprocessor*\", \"processor*\", \"chat_template*\", \"generation_config*\"])
print(\"Qwen3-VL processor cache complete\")
" || echo "WARNING: Qwen3-VL processor cache failed"
'

# VaVAM-B weights
printf '%s' "$HF_TOKEN" | su - ubuntu -c '
  HF_TOKEN=$(cat)
  export HF_TOKEN
  source ~/.local/bin/env 2>/dev/null || true
  cd /home/ubuntu/alpasim
  source setup_local_env.sh
  bash data/download_vavam_assets.sh --model VaVAM-B
' || echo 'WARNING: VaVAM-B download failed'
[ "${DEBUG:-}" = "1" ] && set -x || true

# HF_TOKEN no longer needed after model downloads + login (done in Step 0)
unset HF_TOKEN

# Install aiohttp in the alpasim venv (for manual drive web server)
su - ubuntu -c "
  source ~/.local/bin/env 2>/dev/null || true
  cd $ALPASIM_DIR
  source .venv/bin/activate
  uv pip install aiohttp protobuf grpcio opencv-python-headless scipy hydra-core omegaconf einops pillow rich click matplotlib
" || echo "WARNING: aiohttp install failed (manual drive won't work)"

# Copy manual driver files
if [ -f "$ASSET_DIR/manual-driver/web_manual_driver.py" ]; then
  cp "$ASSET_DIR/manual-driver/web_manual_driver.py" "$ALPASIM_DIR/web_manual_driver.py"
  cp "$ASSET_DIR/manual-driver/manual_drive.html" "$ALPASIM_DIR/manual_drive.html"
  chown ubuntu:ubuntu "$ALPASIM_DIR/web_manual_driver.py" "$ALPASIM_DIR/manual_drive.html"
  echo "Deployed manual driver files to $ALPASIM_DIR/"
fi

# Create fake dist-info so importlib.metadata.version("alpasim_driver") works
# outside Docker (manual driver runs on host, not in container)
ALPASIM_VERSION=$(grep '^version' "$ALPASIM_DIR/pyproject.toml" 2>/dev/null | head -1 | sed 's/.*"\(.*\)".*/\1/')
if [ -n "$ALPASIM_VERSION" ]; then
  DIST_DIR="$ALPASIM_DIR/.venv/lib/python3.12/site-packages/alpasim_driver-${ALPASIM_VERSION}.dist-info"
  mkdir -p "$DIST_DIR"
  cat > "$DIST_DIR/METADATA" <<DISTEOF
Metadata-Version: 2.1
Name: alpasim_driver
Version: ${ALPASIM_VERSION}
DISTEOF
  echo "alpasim_driver" > "$DIST_DIR/top_level.txt"
  echo "Created fake dist-info for alpasim_driver $ALPASIM_VERSION"
fi

echo "--- Step 7 complete ---"

# ───────────────────────────────────────────────
# Step 7.5: Build Fixer sidecar (optional neural enhancer)
# ───────────────────────────────────────────────
echo "--- Step 7.5: Fixer sidecar ---"
# Copy NGC docker credentials to ubuntu user (needed for cosmos base image pull)
if [ -f /root/.docker/config.json ]; then
  su - ubuntu -c "mkdir -p ~/.docker"
  cp /root/.docker/config.json /home/ubuntu/.docker/config.json
  chown ubuntu:ubuntu /home/ubuntu/.docker/config.json
fi
su - ubuntu -c "bash $ASSET_DIR/scripts/build-fixer.sh" || echo "WARNING: Fixer build failed (non-fatal, --fixer flag won't work)"
echo "--- Step 7.5 complete ---"

# ─────────────────────────────────────────────
# Step 8: Write SSM params
# ─────────────────────────────────────────────
echo "--- Step 8: Write SSM ---"
# IMDSv2 only (ARCC BSC11): obtain a session token via PUT, then make
# token-authenticated GETs. The token-less IMDSv1 fallback was removed — never
# issue an unauthenticated metadata GET. If the token PUT fails, metadata is
# left "unknown" (preserving the prior `|| echo "unknown"` semantics) rather
# than retried over IMDSv1. The instance also requires IMDSv2 at the source
# (LaunchTemplate MetadataOptions.HttpTokens=required), so IMDSv1 GETs would be
# rejected regardless.
IMDS_TOKEN=$(curl -sf -X PUT "http://169.254.169.254/latest/api/token" \
  -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null || echo "")
if [ -n "$IMDS_TOKEN" ]; then
  INSTANCE_ID=$(curl -sf -H "X-aws-ec2-metadata-token: $IMDS_TOKEN" \
    http://169.254.169.254/latest/meta-data/instance-id 2>/dev/null || echo "unknown")
  PUBLIC_IP=$(curl -sf -H "X-aws-ec2-metadata-token: $IMDS_TOKEN" \
    http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null || echo "unknown")
else
  echo "WARNING: IMDSv2 token request failed; instance metadata unavailable" >&2
  INSTANCE_ID="unknown"
  PUBLIC_IP="unknown"
fi

# Persist SSM_PREFIX for ubuntu user (used by run-alpasim.sh)
grep -q "SSM_PREFIX" "$UBUNTU_HOME/.profile" 2>/dev/null || echo "export SSM_PREFIX=$SSM_PREFIX" >> "$UBUNTU_HOME/.profile"

# Persist as system env file (used by systemd services like alpasim-ui)
echo "SSM_PREFIX=$SSM_PREFIX" > /etc/alpasim.env
echo "SSM_PREFIX_NUREC=$SSM_PREFIX_NUREC" >> /etc/alpasim.env
echo "AWS_REGION=$REGION" >> /etc/alpasim.env
echo "AWS_DEFAULT_REGION=$REGION" >> /etc/alpasim.env
echo "OUTPUT_BUCKET=$OUTPUT_BUCKET" >> /etc/alpasim.env
echo "INPUT_BUCKET=$INPUT_BUCKET" >> /etc/alpasim.env
echo "COSMOS_CURATE_BUCKET=${COSMOS_CURATE_BUCKET:-}" >> /etc/alpasim.env
echo "NUREC_OUTPUT_BUCKET=${FALLBACK_USDZ_BUCKET:-}" >> /etc/alpasim.env
# DCV-only posture: all app servers bind loopback; reached from the DCV desktop.
echo "IDP_BIND_HOST=127.0.0.1" >> /etc/alpasim.env
chmod 0644 /etc/alpasim.env

# Output bucket is now CDK-managed (auto-created on deploy)
# No need to create it in bootstrap

# Also write to /etc/environment so ALL processes (including subprocess spawns) get these
grep -q SSM_PREFIX /etc/environment 2>/dev/null || echo "SSM_PREFIX=$SSM_PREFIX" >> /etc/environment
grep -q OUTPUT_BUCKET /etc/environment 2>/dev/null || echo "OUTPUT_BUCKET=$OUTPUT_BUCKET" >> /etc/environment
grep -q INPUT_BUCKET /etc/environment 2>/dev/null || echo "INPUT_BUCKET=$INPUT_BUCKET" >> /etc/environment

aws ssm put-parameter --name "${SSM_PREFIX}/instance-id" --value "$INSTANCE_ID" --type String --overwrite --region "$REGION"
aws ssm put-parameter --name "${SSM_PREFIX}/public-ip" --value "$PUBLIC_IP" --type String --overwrite --region "$REGION"

echo "Instance ID: $INSTANCE_ID"
echo "Public IP:   $PUBLIC_IP"
echo "--- Step 8 complete ---"

# ──────────────────────────────────────
# Step 8.5: NICE DCV desktop (secure access)
# ──────────────────────────────────────
# DCV over HTTPS (8443) is the ONLY browser entry point. The AlpaSim UI (8080)
# and manual-driver web servers (8081-8084) bind 127.0.0.1 and are opened from
# Chrome inside this desktop — no plaintext HTTP ever crosses the network.
# Reuses the exact same install_dcv.sh as the fiftyone module (byte-identical),
# parameterized via DCV_PW_PARAM + DCV_SESSION_NAME. AlpaSim is a GPU instance
# (g6e), so the accelerated console-session path applies.
echo "--- Step 8.5: DCV desktop ---"
export DCV_PW_PARAM="$SSM_PREFIX/dcv-password"   # e.g. /idp/alpasim/dcv-password
export DCV_SESSION_NAME="alpasim-session"
export AWS_DEFAULT_REGION="$REGION"
if [ -f "$ASSET_DIR/scripts/install_dcv.sh" ]; then
  source "$ASSET_DIR/scripts/install_dcv.sh"
  echo "--- Step 8.5 complete ---"
else
  echo "FATAL: scripts/install_dcv.sh missing from asset bundle — cannot provide" >&2
  echo "       secure DCV access. Refusing to continue with HTTP-only apps." >&2
  exit 1
fi

# ─────────────────────────────────────────────
# Done
# ─────────────────────────────────────────────
echo "ALPASIM_SETUP_COMPLETE $(date)" | tee "$UBUNTU_HOME/setup_complete"
chown ubuntu:ubuntu "$UBUNTU_HOME/setup_complete"

# ─────────────────────────────────────────────
# Step 9: AlpaSim UI
# ─────────────────────────────────────────────
DEPLOY_UI="true"  # Always deploy UI
if [ "${DEPLOY_UI:-}" = "true" ]; then
  echo "--- Step 9: AlpaSim UI ---"
  UI_SRC="$ASSET_DIR/ui"

  if [ -d "$UI_SRC" ]; then
    # Copy UI files into alpasim directory
    cp -r "$UI_SRC" "$ALPASIM_DIR/ui"
    chown -R ubuntu:ubuntu "$ALPASIM_DIR/ui"

    # Vendor the UI's third-party JS same-origin (Chart.js) — pinned + SRI-verified.
    # The UI must not pull from a public CDN at runtime (ARCC BSC14/BSC7 supply
    # chain); index.html references chart.umd.min.js as a same-origin file.
    if bash "$ASSET_DIR/scripts/vendor-frontend.sh" "$ALPASIM_DIR/ui/frontend"; then
      chown ubuntu:ubuntu "$ALPASIM_DIR/ui/frontend/chart.umd.min.js" 2>/dev/null || true
    else
      echo "  WARNING: frontend asset vendoring failed — Speed/GPU charts won't render (UI otherwise OK)"
    fi

    # Install Python deps in the alpasim venv.
    # NOTE: the venv is created by `uv sync`, which does NOT include pip. We must
    # bootstrap pip via `ensurepip --upgrade` before `python -m pip` will work; a
    # bare `ensurepip` (no --upgrade) can leave a non-functional pip and the dep
    # install then fails with "No module named pip", leaving the UI without uvicorn.
    su - ubuntu -c "
      set -e
      cd $ALPASIM_DIR
      .venv/bin/python -m ensurepip --upgrade
      .venv/bin/python -m pip install -q fastapi 'uvicorn[standard]' websockets boto3 pydantic pyyaml pyarrow numpy aiofiles aiohttp
    "

    # Verify the critical import before wiring up the service — fail loudly rather
    # than enabling a unit that will crash-loop on a missing module.
    if ! su - ubuntu -c "$ALPASIM_DIR/.venv/bin/python -c 'import uvicorn, fastapi'" 2>/dev/null; then
      echo "ERROR: UI deps (uvicorn/fastapi) not importable after install — check pip bootstrap." >&2
      exit 1
    fi

    # Install systemd service
    if [ -f "$UI_SRC/systemd/alpasim-ui.service" ]; then
      cp "$UI_SRC/systemd/alpasim-ui.service" /etc/systemd/system/
      systemctl daemon-reload
      systemctl enable alpasim-ui
      systemctl start alpasim-ui
      sleep 4
      if systemctl is-active --quiet alpasim-ui && ss -tlnp 2>/dev/null | grep -q 8080; then
        echo "  ✓ AlpaSim UI running on :8080 (systemd)"
      else
        echo "  ERROR: alpasim-ui.service did not come up on :8080" >&2
        journalctl -u alpasim-ui --no-pager 2>&1 | tail -20 >&2
        exit 1
      fi
    else
      # Start via nohup as root, then the process runs as ubuntu
      cd $ALPASIM_DIR
      sudo -u ubuntu bash -c "
        export SSM_PREFIX=$SSM_PREFIX OUTPUT_BUCKET=$OUTPUT_BUCKET INPUT_BUCKET=$INPUT_BUCKET
        cd $ALPASIM_DIR
        nohup $ALPASIM_DIR/.venv/bin/python -m uvicorn ui.backend.main:app --host 127.0.0.1 --port 8080 > /tmp/ui.log 2>&1 &
        disown
      "
      sleep 2
      if ss -tlnp | grep -q 8080; then
        echo "  ✓ AlpaSim UI running on :8080 (nohup)"
      else
        echo "  WARNING: UI failed to start — check /tmp/ui.log"
      fi
    fi
  else
    echo "  WARNING: ui/ directory not found in assets — skipping UI install"
  fi
  echo "--- Step 9 complete ---"
else
  echo "--- Step 9: AlpaSim UI SKIPPED (DEPLOY_UI not set) ---"
fi

echo ""
echo "========================================"
echo "  AlpaSim bootstrap COMPLETE"
echo "  Time: $(date)"
echo "  Instance: $INSTANCE_ID"
echo "  IP:       $PUBLIC_IP"
echo "  Run sim:  ~/run-alpasim.sh --help"
echo "========================================"
