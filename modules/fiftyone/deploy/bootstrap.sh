#!/usr/bin/env bash
# bootstrap.sh — FiftyOne instance orchestrator
# Downloads this file from S3 as a zip (deploy/ directory), sets up system prereqs,
# mounts S3 buckets, then sources modular install scripts in order.
#
# Env vars injected by CDK UserData (see fiftyone_stack.py):
#   BACKEND_BUCKET, BACKEND_KEY        — S3 location of backend/ bundle
#   OPENSEARCH_ENDPOINT                — AOSS host (no https://)
#   CURATE_BUCKET_NAME                 — curated clips bucket
#   PAI_DATASET_BUCKET_NAME            — PAI source dataset bucket
#   NCORE_DATASET_BUCKET_NAME          — NCore dataset bucket
#   NCORE_OUTPUT_BUCKET_NAME           — NCore output bucket (optional)
#   AWS_DEFAULT_REGION                 — deployment region (set by CDK)
#   HF_TOKEN                           — HuggingFace access token

set -euo pipefail
exec > >(tee -a /var/log/fiftyone-bootstrap.log) 2>&1
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/scripts" && pwd)"

# ── Disable unattended-upgrades (DL AMI runs it at boot, holds dpkg lock) ─────
systemctl stop unattended-upgrades 2>/dev/null || true
systemctl disable unattended-upgrades 2>/dev/null || true
# Wait for any running dpkg process to finish (up to 5 min)
for _w in $(seq 1 30); do
    fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1 || break
    echo "Waiting for dpkg lock to be released (attempt $_w/30)..."
    sleep 10
done

# ── apt helper (retry loop for transient failures) ────────────────────────────
apt_retry() {
    local attempt=0
    until apt-get "$@"; do
        attempt=$((attempt + 1))
        [ "$attempt" -ge 30 ] && { echo "apt-get failed after 30 attempts"; exit 1; }
        echo "apt-get failed, retrying in 10s (attempt $attempt/30)..."
        sleep 10
    done
}

# ── System packages ────────────────────────────────────────────────────────────
apt_retry update
apt_retry install -y python3-pip python3-venv git curl wget jq unzip ffmpeg

# Install AWS CLI v2 (skip if already present — DL AMI has it pre-installed)
if ! command -v aws &>/dev/null; then
    curl -fsSL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscliv2.zip
    unzip -q /tmp/awscliv2.zip -d /tmp
    /tmp/aws/install
fi

# ── Common dirs ────────────────────────────────────────────────────────────────
mkdir -p /opt/fiftyone
chown ubuntu:ubuntu /opt/fiftyone

# ── Mountpoint for S3 ─────────────────────────────────────────────────────────
cd /tmp
wget -q https://s3.amazonaws.com/mountpoint-s3-release/latest/x86_64/mount-s3.deb
apt_retry install -y ./mount-s3.deb
rm -f mount-s3.deb
echo "user_allow_other" >> /etc/fuse.conf

# Mount curated clips bucket (Cosmos Curate output)
mkdir -p /opt/fiftyone/s3curate
mount-s3 "${CURATE_BUCKET_NAME}" /opt/fiftyone/s3curate \
    --region "${AWS_DEFAULT_REGION}" --read-only --allow-other
echo "Mountpoint curate: $(ls /opt/fiftyone/s3curate/av-curate-output/clips/ | wc -l) clips visible"

# Mount NCore output bucket (optional — graceful skip if NCore stack not deployed)
# Provides: projection images + zarr/itar files for viser viewer
if [ -n "${NCORE_OUTPUT_BUCKET_NAME:-}" ]; then
    mkdir -p /opt/fiftyone/s3ncore
    mount-s3 "${NCORE_OUTPUT_BUCKET_NAME}" /opt/fiftyone/s3ncore \
        --region "${AWS_DEFAULT_REGION}" --read-only --allow-other
    echo "Mountpoint ncore: $(ls /opt/fiftyone/s3ncore/ncore-v4-validation/ 2>/dev/null | wc -l) clips with validation data"
else
    echo "Mountpoint ncore: NCORE_OUTPUT_BUCKET_NAME not set — skipping (NCore stack not deployed)"
fi

# ── Modular install scripts ───────────────────────────────────────────────────
# Each script is sourced (not executed) so env vars and shell functions (apt_retry) flow through.
# Order matters: FiftyOne must be up before viser can be verified.

# shellcheck source=scripts/install_fiftyone.sh
source "${SCRIPTS_DIR}/install_fiftyone.sh"

# shellcheck source=scripts/install_dcv.sh
source "${SCRIPTS_DIR}/install_dcv.sh"

# shellcheck source=scripts/install_viser.sh
source "${SCRIPTS_DIR}/install_viser.sh"


# ── Auto-import clips (all available in AOSS) ─────────────────────────────────
# Retry loop: AOSS data-access policy propagation can take ~2 min after role creation.
echo "Importing AV clips into FiftyOne (with AOSS propagation retries)..."
sleep 15  # let FiftyOne fully start
IMPORT_OK=0
for attempt in 1 2 3 4 5 6 7 8 9 10; do
    echo "Import attempt ${attempt}/10..."
    if sudo -u ubuntu \
        OPENSEARCH_ENDPOINT="${OPENSEARCH_ENDPOINT}" \
        AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION}" \
        OUTPUT_BUCKET="${CURATE_BUCKET_NAME}" \
        AOSS_INDEX_METADATA="${AOSS_INDEX_METADATA:-}" \
        AOSS_INDEX_VISUAL="${AOSS_INDEX_VISUAL:-}" \
        AOSS_INDEX_CAPTION="${AOSS_INDEX_CAPTION:-}" \
        /opt/fiftyone/venv/bin/python /opt/fiftyone/app/import_clips.py \
        >> /var/log/fiftyone-bootstrap.log 2>&1; then
        echo "Import complete (attempt ${attempt})"
        IMPORT_OK=1
        break
    fi
    echo "Import attempt ${attempt} failed — waiting 60s for AOSS propagation..."
    sleep 60
done
[ "$IMPORT_OK" -eq 0 ] && echo "Import failed after 10 attempts — run manually: \
cd /opt/fiftyone/app && /opt/fiftyone/venv/bin/python import_clips.py"



# ── Periodic auto-import timer (every 30 min) ──────────────────────────────────
# Incrementally imports new clips from AOSS into FiftyOne dataset.
# Idempotent: skips existing clips, only adds new ones.

# Write resolved environment to a file systemd can source.
# This avoids the heredoc variable-expansion trap and survives reboots.
cat > /etc/fiftyone-import.env <<EOF
OPENSEARCH_ENDPOINT=${OPENSEARCH_ENDPOINT}
AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION}
OUTPUT_BUCKET=${CURATE_BUCKET_NAME}
AOSS_INDEX_METADATA=${AOSS_INDEX_METADATA:-av-clips-metadata}
AOSS_INDEX_VISUAL=${AOSS_INDEX_VISUAL:-av-clips-visual}
AOSS_INDEX_CAPTION=${AOSS_INDEX_CAPTION:-av-clips-caption}
EOF
chmod 644 /etc/fiftyone-import.env

cat > /etc/systemd/system/fiftyone-import.service << 'UNIT'
[Unit]
Description=FiftyOne incremental AOSS clip import
After=network.target mongod.service

[Service]
Type=oneshot
User=ubuntu
EnvironmentFile=/etc/fiftyone-import.env
WorkingDirectory=/opt/fiftyone/app
ExecStart=/opt/fiftyone/venv/bin/python /opt/fiftyone/app/import_clips.py
StandardOutput=append:/var/log/fiftyone-import.log
StandardError=append:/var/log/fiftyone-import.log
UNIT

cat > /etc/systemd/system/fiftyone-import.timer << 'TIMER'
[Unit]
Description=Run FiftyOne clip import every 30 minutes

[Timer]
OnBootSec=5min
OnUnitActiveSec=30min
RandomizedDelaySec=60

[Install]
WantedBy=timers.target
TIMER

systemctl daemon-reload
systemctl enable --now fiftyone-import.timer
echo "fiftyone-import.timer enabled (every 30 min)"

# shellcheck source=scripts/install_dd_toolkit.sh
source "${SCRIPTS_DIR}/install_dd_toolkit.sh"

# shellcheck source=scripts/install_cvat.sh
source "${SCRIPTS_DIR}/install_cvat.sh"
echo "bootstrap complete"
