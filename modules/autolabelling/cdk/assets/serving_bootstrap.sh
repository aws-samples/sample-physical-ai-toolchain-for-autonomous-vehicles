#!/usr/bin/env bash
# serving_bootstrap.sh — CenterPoint V3 inference server setup
# Called by UserData with: MODELS_BUCKET=... bash /tmp/bootstrap.sh
# Expects /tmp/src.zip (CDK src asset) to be present
set -euo pipefail

LOG=/var/log/serving_bootstrap.log
exec > >(tee -a "$LOG") 2>&1
echo "=== Serving bootstrap started at $(date -u) ==="

MODELS_BUCKET="${MODELS_BUCKET:?MODELS_BUCKET not set}"
REGION=$(ec2metadata --availability-zone | sed 's/.$//')
# v3-best-model/ prefix retained for compatibility with BucketDeployment layout
MODEL_S3_PREFIX="s3://${MODELS_BUCKET}/v3-best-model"

# ── 1. Wait for dpkg lock (unattended-upgrades on fresh instances) ────────
# DLAMIs run unattended-upgrades at boot which holds dpkg locks for 5+ min.
# Kill it aggressively — we manage our own packages.
echo "Disabling unattended-upgrades..."
systemctl stop unattended-upgrades 2>/dev/null || true
systemctl disable unattended-upgrades 2>/dev/null || true
killall -9 unattended-upgrades 2>/dev/null || true

echo "Waiting for dpkg lock..."
for i in $(seq 1 60); do
    if fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1 || \
       fuser /var/lib/dpkg/lock >/dev/null 2>&1 || \
       fuser /var/lib/apt/lists/lock >/dev/null 2>&1; then
        echo "  dpkg/apt locked (attempt $i/60), waiting 5s..."
        sleep 5
    else
        break
    fi
done
echo "dpkg lock free."

# ── 2. System packages ──────────────────────────────────────────────────────
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake build-essential python3-pip unzip

# ── 2. Python dependencies ──────────────────────────────────────────────────
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip3 install spconv-cu126 easydict pyyaml fastapi 'uvicorn[standard]' python-multipart
pip3 install scipy SharedArray scikit-image numba tqdm pyquaternion opencv-python-headless boto3

# ── 3. Clone OpenPCDet + apply patches + build CUDA ops ─────────────────────
# Pinned to a specific upstream commit so the patch below applies reproducibly.
OPENPCDET_PIN=233f849829b6ac19afb8af8837a0246890908755
git clone https://github.com/open-mmlab/OpenPCDet.git /opt/openpcdet
git -C /opt/openpcdet checkout "$OPENPCDET_PIN"

# torch_scatter compatibility shim (net-new IDP file — added, not patched)
aws s3 cp "${MODEL_S3_PREFIX}/torch_scatter_compat.py" /opt/openpcdet/pcdet/models/backbones_3d/vfe/ --region "$REGION"

# Apply the dynamic_pillar_vfe torch_scatter fallback as a patch against the
# pinned upstream file (avoids vendoring the Apache-2.0 source file in-repo).
git -C /opt/openpcdet apply /tmp/openpcdet-dynamic-pillar-vfe.patch

# Stub argo2 dataset (not needed for inference)
echo 'class Argo2Dataset: pass' > /opt/openpcdet/pcdet/datasets/argo2/argo2_dataset.py

# Build CUDA extensions (L4 = sm_89)
cd /opt/openpcdet
TORCH_CUDA_ARCH_LIST='8.9' python3 setup.py build_ext --inplace

# ── 4. Download model weights + config ───────────────────────────────────────
mkdir -p /opt/model
aws s3 cp "${MODEL_S3_PREFIX}/centerpoint_v3_epoch20_inference.pth" /opt/model/ --region "$REGION"
aws s3 cp "${MODEL_S3_PREFIX}/centerpoint_pai_finetune_v3.yaml" /opt/model/ --region "$REGION"

# ── 5. Unzip inference server from CDK src asset ─────────────────────────────
mkdir -p /opt/serve
unzip -o /tmp/src.zip -d /opt/serve

# ── 6. Signal readiness + fix permissions ────────────────────────────────────
chown -R ubuntu:ubuntu /opt/openpcdet /opt/model /opt/serve
touch /opt/READY
echo "=== Serving bootstrap DONE at $(date -u) ==="

# ── 7. Start inference API (systemd — auto-restarts on crash) ────────────────
cat > /etc/systemd/system/autolabelling-serving.service << 'SVCUNIT'
[Unit]
Description=CenterPoint V3 Inference Server
After=network.target

[Service]
Type=simple
User=ubuntu
Environment=PYTHONPATH=/opt/openpcdet
WorkingDirectory=/opt/serve
ExecStart=/usr/bin/python3 /opt/serve/inference_server.py
Restart=always
RestartSec=10
StandardOutput=append:/var/log/inference_server.log
StandardError=append:/var/log/inference_server.log

[Install]
WantedBy=multi-user.target
SVCUNIT
systemctl daemon-reload
systemctl enable autolabelling-serving
systemctl start autolabelling-serving
echo "Inference server started (systemd, auto-restart enabled)"

# Wait for API to be ready, then publish SSM parameter for service discovery
for i in $(seq 1 30); do
    if curl -sf http://localhost:8080/health > /dev/null 2>&1; then
        # Use private IP — FiftyOne and serving are in the same VPC
        PRIVATE_IP=$(curl -sf -H "X-aws-ec2-metadata-token: $(curl -sf -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" http://169.254.169.254/latest/meta-data/local-ipv4)
        if [ -z "$PRIVATE_IP" ]; then
            echo "ERROR: PRIVATE_IP is empty — IMDSv2 fetch failed; skipping SSM put" >&2
            exit 1
        fi
        # AWS CLI v2 interprets http:// values as URLs — use boto3 instead
        python3 -c "
import boto3
boto3.client('ssm', region_name='${REGION}').put_parameter(
    Name='/idp/autolabelling/endpoint',
    Value='http://${PRIVATE_IP}:8080',
    Type='String',
    Overwrite=True
)
print('SSM /idp/autolabelling/endpoint → http://${PRIVATE_IP}:8080')
"
        echo "SSM /idp/autolabelling/endpoint → http://${PRIVATE_IP}:8080"
        break
    fi
    sleep 5
done
