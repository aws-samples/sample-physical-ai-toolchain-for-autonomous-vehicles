#!/usr/bin/env bash
# bootstrap.sh — Autolabelling V3/DSVT benchmark instance setup
# Runs once at EC2 launch via UserData.
#
# ENV vars injected by CDK UserData:
#   NCORE_OUTPUT_BUCKET — S3 bucket with NCore data (training reads from here)
#   MODELS_BUCKET       — S3 bucket for model weights + checkpoints (read-write)
#   NCORE_DATA_PREFIX   — prefix inside bucket (unused in V3 — kept for compat)
#
# What this does:
#   1. System prep (NVMe, dirs, apt packages)
#   2. Unzip src bundle -> /data/src/
#   3. Install Python deps + OpenPCDet
#   4. Restore V2 migration data from S3 (HF clips, weights, configs, patches)
#   5. Apply OpenPCDet patches
#   6. Write /data/READY when all done

set -euo pipefail
LOG=/var/log/bootstrap.log
exec > >(tee -a "$LOG") 2>&1

REGION="${REGION:-$(ec2metadata --availability-zone | sed 's/.$//') }"
MIGRATION_PREFIX="${NCORE_DATA_PREFIX:-autolabelling/v2-migration}"

echo "=== Autolabelling V3 Bootstrap ==="
echo "START: $(date -u)"
echo "NCORE_OUTPUT_BUCKET: ${NCORE_OUTPUT_BUCKET:-unset}"
echo "MODELS_BUCKET: ${MODELS_BUCKET:-unset}"
# Training reads data from NCORE_OUTPUT_BUCKET, writes checkpoints to MODELS_BUCKET
NCORE_OUTPUT_BUCKET="${NCORE_OUTPUT_BUCKET:?NCORE_OUTPUT_BUCKET not set}"
MODELS_BUCKET="${MODELS_BUCKET:?MODELS_BUCKET not set}"

# ── 1. NVMe & directory setup ───────────────────────────────────────────────
echo "[1/6] NVMe + dirs"

# g6e.8xlarge has local NVMe — DLAMI may already have it at /opt/dlami/nvme
if mountpoint -q /opt/dlami/nvme 2>/dev/null; then
    echo "NVMe already mounted at /opt/dlami/nvme by DLAMI ($(df -h /opt/dlami/nvme | tail -1 | awk '{print $2}'))"
elif [ -b /dev/nvme1n1 ]; then
    mkfs.ext4 -F /dev/nvme1n1
    mkdir -p /opt/dlami/nvme
    mount /dev/nvme1n1 /opt/dlami/nvme
    echo "/dev/nvme1n1 /opt/dlami/nvme ext4 defaults,nofail 0 2" >> /etc/fstab
    echo "NVMe mounted at /opt/dlami/nvme"
else
    mkdir -p /opt/dlami/nvme
    echo "No NVMe found — using root volume"
fi

# Move Docker data-root to NVMe
mkdir -p /opt/dlami/nvme/docker
mkdir -p /etc/docker
echo '{"data-root": "/opt/dlami/nvme/docker"}' > /etc/docker/daemon.json
systemctl restart docker || true

# Working dirs
mkdir -p /data/{src,ncore-hf,openpcdet,weights,configs,patches,finetune_v2,results,logs}
chown -R ubuntu:ubuntu /data

# ── 2. Unzip src bundle ──────────────────────────────────────────────────────
echo "[2/6] Unzipping src bundle"
if [ -f /tmp/src.zip ]; then
    apt-get install -y unzip -qq
    unzip -q /tmp/src.zip -d /data/src/
    chown -R ubuntu:ubuntu /data/src/
    echo "Src bundle extracted to /data/src/"
    ls /data/src/
else
    echo "WARNING: /tmp/src.zip not found — src scripts not available"
fi

# ── 3. Python deps + OpenPCDet ───────────────────────────────────────────────
echo "[3/6] Installing Python dependencies + OpenPCDet"

apt_retry() {
    for i in $(seq 1 30); do
        apt-get "$@" && return 0
        sleep 10
    done
    return 1
}
apt_retry install -y -qq git curl wget cmake build-essential libboost-all-dev python3-pip python3-dev

# Python packages
sudo -u ubuntu pip3 install --quiet \
    nvidia-ncore \
    numpy scipy open3d \
    matplotlib tqdm numba \
    SharedArray easydict tensorboardX llvmlite gdown

# OpenPCDet
# OpenPCDet — pinned to a specific upstream commit so openpcdet-v2.patch applies reproducibly
OPENPCDET_DIR=/data/openpcdet
OPENPCDET_PIN=233f849829b6ac19afb8af8837a0246890908755
if [ ! -d "$OPENPCDET_DIR/.git" ]; then
    git clone --quiet https://github.com/open-mmlab/OpenPCDet.git "$OPENPCDET_DIR"
fi
cd "$OPENPCDET_DIR"
git checkout --quiet "$OPENPCDET_PIN"
sudo -u ubuntu pip3 install --quiet spconv-cu120 || \
    sudo -u ubuntu pip3 install --quiet spconv-cu118 || true
sudo -u ubuntu pip3 install --quiet -r requirements.txt || true
sudo -u ubuntu python3 setup.py develop 2>&1 | tail -5 || true
echo "OpenPCDet setup done"

# ── 4. Restore V2 migration data from S3 ────────────────────────────────────
echo "[4/6] Restoring V2 migration data from S3"

# Weights (~92 MB) — model artifacts live in models-bucket
echo "  Restoring weights..."
aws s3 sync "s3://${MODELS_BUCKET}/${MIGRATION_PREFIX}/weights/" /data/weights/ --region "$REGION" --no-progress

# Migration tarball (configs, labels, ImageSets, pkl files — 163 MB) — training data from ncore
echo "  Restoring migration tarball..."
aws s3 cp "s3://${NCORE_OUTPUT_BUCKET}/${MIGRATION_PREFIX}/autolabel-migration.tar.gz" /tmp/autolabel-migration.tar.gz --region "$REGION" --no-progress
cd /data && tar xzf /tmp/autolabel-migration.tar.gz
rm /tmp/autolabel-migration.tar.gz

# OpenPCDet patch — model artifact
echo "  Restoring OpenPCDet patch..."
aws s3 cp "s3://${MODELS_BUCKET}/${MIGRATION_PREFIX}/openpcdet-v2.patch" /data/patches/openpcdet-v2.patch --region "$REGION" --no-progress

# Clip manifests — training data references
aws s3 cp "s3://${NCORE_OUTPUT_BUCKET}/${MIGRATION_PREFIX}/train_clips.txt" /data/train_clips.txt --region "$REGION" --no-progress 2>/dev/null || true
aws s3 cp "s3://${NCORE_OUTPUT_BUCKET}/${MIGRATION_PREFIX}/eval_clips.txt" /data/eval_clips.txt --region "$REGION" --no-progress 2>/dev/null || true

# HF clips (~64 GB — run in background, this takes a while) — training data from ncore
echo "  Restoring HF clips (64 GB, background)..."
nohup aws s3 sync \
    "s3://${NCORE_OUTPUT_BUCKET}/${MIGRATION_PREFIX}/ncore-hf/" \
    /data/ncore-hf/ \
    --region "$REGION" \
    --no-progress \
    > /data/logs/s3-hf-sync.log 2>&1 &
HF_SYNC_PID=$!
echo "  HF clip sync started (PID $HF_SYNC_PID) — check /data/logs/s3-hf-sync.log"

chown -R ubuntu:ubuntu /data

# ── 5. Apply OpenPCDet patches ───────────────────────────────────────────────
echo "[5/6] Applying OpenPCDet patches"
cd /data/openpcdet
if [ -f /data/patches/openpcdet-v2.patch ]; then
    git apply /data/patches/openpcdet-v2.patch 2>&1 || echo "Patch may already be applied or needs manual review"
    echo "OpenPCDet patches applied"
else
    echo "WARNING: No patch file found"
fi

# ── 6. Finalize ──────────────────────────────────────────────────────────────
echo "[6/6] Finalizing"

cat > /home/ubuntu/.benchmark_env << 'ENV'
export OPENPCDET_DIR=/data/openpcdet
export NCORE_DIR=/data/ncore-hf
export WEIGHTS_DIR=/data/weights
export RESULTS_DIR=/data/results
export SRC_DIR=/data/src
export PYTHONPATH=/data/openpcdet:/data/src:$PYTHONPATH
ENV
echo "source ~/.benchmark_env" >> /home/ubuntu/.bashrc
chown ubuntu:ubuntu /home/ubuntu/.benchmark_env

echo "Bootstrap completed at $(date -u)" > /data/BOOTSTRAP_DONE
echo "HF sync PID: $HF_SYNC_PID (tail /data/logs/s3-hf-sync.log to monitor)" >> /data/BOOTSTRAP_DONE

echo ""
echo "=== Bootstrap DONE: $(date -u) ==="
echo "Next steps:"
echo "  1. Wait for HF clip sync: tail -f /data/logs/s3-hf-sync.log"
echo "  2. Verify class output: python3 -c \"from ncore_gt_converter import ...\""
echo "  3. Run step_prepare() with fixed class mapping"
echo "  4. Train CenterPoint V3, then DSVT"
