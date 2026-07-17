#!/usr/bin/env bash
# install_fiftyone.sh — FiftyOne venv, ML deps, Cosmos pre-download, plugin, systemd service
# Sourced by bootstrap.sh — inherits all env vars and set -euo pipefail.
# Required env: BACKEND_BUCKET, BACKEND_KEY, OPENSEARCH_ENDPOINT, CURATE_BUCKET_NAME,
#               PAI_DATASET_BUCKET_NAME, NCORE_DATASET_BUCKET_NAME,
#               NCORE_OUTPUT_BUCKET_NAME (optional), HF_TOKEN, AWS_DEFAULT_REGION

echo "=== install_fiftyone.sh: FiftyOne setup ==="

# ── Python venv ────────────────────────────────────────────────────────────────
sudo -u ubuntu python3 -m venv /opt/fiftyone/venv
sudo -u ubuntu /opt/fiftyone/venv/bin/pip install --quiet \
    fiftyone fiftyone-brain "opensearch-py==2.5.0" requests-aws4auth boto3 pandas pyarrow umap-learn "defusedxml>=0.7.1"

# ── HuggingFace token ──────────────────────────────────────────────────────────
sudo -u ubuntu mkdir -p /home/ubuntu/.cache/huggingface
echo "${HF_TOKEN}" > /home/ubuntu/.cache/huggingface/token
chown ubuntu:ubuntu /home/ubuntu/.cache/huggingface/token

# ── NVMe cache offload (DL AMI has NVMe at /opt/dlami/nvme) ───────────────────
if [ -d /opt/dlami/nvme ]; then
    mkdir -p /opt/dlami/nvme/hf-cache
    chown ubuntu:ubuntu /opt/dlami/nvme/hf-cache
    export HF_HOME=/opt/dlami/nvme/hf-cache
fi

# ── ML deps for Cosmos-Embed1 encoder ─────────────────────────────────────────
sudo -u ubuntu /opt/fiftyone/venv/bin/pip install --quiet \
    torch torchvision --index-url https://download.pytorch.org/whl/cu124
sudo -u ubuntu /opt/fiftyone/venv/bin/pip install --quiet \
    "transformers>=4.40.0,<5.0.0" accelerate sentencepiece protobuf einops

# ── Pre-download Cosmos-Embed1-336p (prevents cold-start on first search) ──────
# Non-fatal: if HF is rate-limited or unreachable, the backend will download
# lazily on first search request. Don't let a transient 429 kill bootstrap.
echo "Pre-downloading nvidia/Cosmos-Embed1-336p (non-fatal)..."
if sudo -u ubuntu HF_HOME="${HF_HOME:-/home/ubuntu/.cache/huggingface}" HF_TOKEN="${HF_TOKEN}" \
    /opt/fiftyone/venv/bin/python3 -c "
from transformers import AutoModel, AutoProcessor
AutoModel.from_pretrained('nvidia/Cosmos-Embed1-336p', trust_remote_code=True)
AutoProcessor.from_pretrained('nvidia/Cosmos-Embed1-336p', trust_remote_code=True)
print('Cosmos-Embed1-336p cached')
"; then
    echo "Cosmos-Embed1-336p pre-download OK"
else
    echo "WARNING: Cosmos-Embed1-336p pre-download failed (non-fatal, will retry at first search)"
fi

# ── Backend bundle ─────────────────────────────────────────────────────────────
aws s3 cp "s3://${BACKEND_BUCKET}/${BACKEND_KEY}" /tmp/backend.zip
mkdir -p /opt/fiftyone/app
unzip -q /tmp/backend.zip -d /opt/fiftyone/app/
chown -R ubuntu:ubuntu /opt/fiftyone/app/

# ── Plugin install ─────────────────────────────────────────────────────────────
# FiftyOne loads from __plugins__/ — always keep both paths in sync.
# Hot-deploy: scp __init__.py to BOTH paths, then: sudo systemctl restart fiftyone
mkdir -p /home/ubuntu/fiftyone/__plugins__/av-search
cp /opt/fiftyone/app/plugins/av-search/*.py \
   /opt/fiftyone/app/plugins/av-search/*.yml \
   /opt/fiftyone/app/plugins/av-search/*.sh \
   /home/ubuntu/fiftyone/__plugins__/av-search/ 2>/dev/null || true
chown -R ubuntu:ubuntu /home/ubuntu/fiftyone/

# ── systemd service ────────────────────────────────────────────────────────────
cat > /etc/systemd/system/fiftyone.service <<SVCEOF
[Unit]
Description=FiftyOne App Server
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/opt/fiftyone/app
Environment=OPENSEARCH_ENDPOINT=${OPENSEARCH_ENDPOINT}
Environment=CURATE_BUCKET_NAME=${CURATE_BUCKET_NAME}
Environment=OUTPUT_BUCKET=${OUTPUT_BUCKET:-${CURATE_BUCKET_NAME}}
Environment=PAI_DATASET_BUCKET_NAME=${PAI_DATASET_BUCKET_NAME}
Environment=NCORE_DATASET_BUCKET_NAME=${NCORE_DATASET_BUCKET_NAME}
Environment=NCORE_OUTPUT_BUCKET_NAME=${NCORE_OUTPUT_BUCKET_NAME:-}
Environment=AOSS_INDEX_METADATA=${AOSS_INDEX_METADATA:-av-clips-metadata}
Environment=AOSS_INDEX_VISUAL=${AOSS_INDEX_VISUAL:-av-clips-visual}
Environment=AOSS_INDEX_CAPTION=${AOSS_INDEX_CAPTION:-av-clips-caption}
# CDK UserData always sets AWS_DEFAULT_REGION; fail fast if missing.
Environment=AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION}
Environment=FIFTYONE_DATABASE_DIR=/opt/fiftyone/db
Environment=HOME=/home/ubuntu
Environment=HF_TOKEN=${HF_TOKEN}
Environment=HF_HOME=${HF_HOME:-/home/ubuntu/.cache/huggingface}
ExecStart=/opt/fiftyone/venv/bin/python /opt/fiftyone/app/server.py
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
SVCEOF

systemctl daemon-reload
systemctl enable fiftyone
systemctl start fiftyone

echo "=== install_fiftyone.sh: done ==="
