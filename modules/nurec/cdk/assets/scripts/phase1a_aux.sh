#!/usr/bin/env bash
# Phase 1a: Generate auxiliary data (Mask2Former, depth, DINOv2, LiDAR projection)
# Runs inside: nvcr.io/nvidia/nre/nre-tools-ga:26.02.00
# NVIDIA uses "pycena" - a Bazel hermetic Python runtime. The actual entrypoint is:
#   /app/internal/scripts/pycena/runtime/pycena_nre_tools
set -euo pipefail

echo "=== Phase 1a: Aux Data for ${CLIP_ID} ==="

# ── Pre-flight: check disk space ─────────────────────────────────────
AVAIL_GB=$(df --output=avail /workspace 2>/dev/null | tail -1 | awk '{printf "%.0f", $1/1048576}')
echo "Available disk space: ${AVAIL_GB} GB"
if [ "${AVAIL_GB}" -lt 20 ]; then
  echo "ERROR: Only ${AVAIL_GB} GB available on /workspace — need at least 20 GB"
  echo "Stale clip data may need cleanup. Aborting to prevent disk-full corruption."
  exit 1
fi

DATASET_DIR="/workspace/${CLIP_ID}/dataset"
AUX_DIR="/workspace/${CLIP_ID}/aux"
MERGED_DIR="/workspace/${CLIP_ID}/merged"

# ── Idempotency check: skip if output already exists ─────────────────
if [ -f "${MERGED_DIR}/pai_${CLIP_ID}.json" ] && \
   [ "$(find ${MERGED_DIR} -name '*.zarr.itar' 2>/dev/null | wc -l)" -gt 0 ]; then
  echo "Phase 1a output already exists in ${MERGED_DIR} — skipping"
  ls -lh "${MERGED_DIR}/"
  exit 0
fi

mkdir -p "${DATASET_DIR}" "${AUX_DIR}" "${MERGED_DIR}"

# ── Install AWS CLI ──────────────────────────────────────────────────
# Install aws-cli v2 (NGC containers have no curl/wget/unzip — use Python)
# Extract to /workspace (not /tmp which may be noexec in NGC containers)
if ! command -v aws &>/dev/null; then
  python3 -c "
import urllib.request, zipfile, os, subprocess, stat
INSTALL_DIR = '/workspace/.aws-cli-install'
os.makedirs(INSTALL_DIR, exist_ok=True)
zip_path = f'{INSTALL_DIR}/awscliv2.zip'
print('Downloading aws-cli v2...')
urllib.request.urlretrieve('https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip', zip_path)
print('Extracting...')
with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall(INSTALL_DIR)
# Make installer + binaries executable
for root, dirs, files in os.walk(f'{INSTALL_DIR}/aws'):
    for f in files:
        p = os.path.join(root, f)
        os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
print('Installing...')
subprocess.run([f'{INSTALL_DIR}/aws/install', '--bin-dir', '/usr/local/bin', '--install-dir', '/workspace/.aws-cli', '--update'], check=True)
print('Cleaning up...')
import shutil
shutil.rmtree(INSTALL_DIR)
"
fi

# ── Input validation: verify NCore clip exists in S3 ─────────────────
echo "Validating NCore clip at s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/"
CLIP_FILES=$(aws s3 ls "s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/" --region "${AWS_DEFAULT_REGION}" 2>&1)
if [ $? -ne 0 ] || [ -z "${CLIP_FILES}" ]; then
  echo "ERROR: NCore clip not found at s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/"
  echo "Check clip_id for typos. S3 response: ${CLIP_FILES}"
  exit 1
fi
FILE_COUNT=$(echo "${CLIP_FILES}" | wc -l)
echo "Found ${FILE_COUNT} files in NCore clip prefix"

# ── Download NCore clip from S3 ─────────────────────────────────────
echo "Downloading from s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/"
aws s3 sync "s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/" "${DATASET_DIR}/" \
  --region "${AWS_DEFAULT_REGION}"
echo "Dataset size: $(du -sh ${DATASET_DIR}/ | cut -f1)"
ls -lh "${DATASET_DIR}/"

# ── Run nre-tools-ga via pycena ──────────────────────────────────────
# NVIDIA packages this as a hermetic pycena runtime
PYCENA_NRE_TOOLS="/app/internal/scripts/pycena/runtime/pycena_nre_tools"

echo "=== Running: ${PYCENA_NRE_TOOLS} ==="
"${PYCENA_NRE_TOOLS}" \
  --dataset-path="${DATASET_DIR}/pai_${CLIP_ID}.json" \
  --output-dir="${AUX_DIR}" \
  --camera-id=camera_front_wide_120fov \
  --camera-id=camera_cross_left_120fov \
  --camera-id=camera_cross_right_120fov \
  --camera-id=camera_rear_left_70fov \
  --camera-id=camera_rear_right_70fov \
  --camera-id=camera_front_tele_30fov \
  --store-meta \
  --no-seg-logits \
  --lidar-seg-camvis

echo "Aux data size: $(du -sh ${AUX_DIR}/ | cut -f1)"

# ── Merge dataset (NCore + aux) ─────────────────────────────────────
cp "${DATASET_DIR}/pai_${CLIP_ID}".json "${MERGED_DIR}/"
cp "${DATASET_DIR}/pai_${CLIP_ID}".ncore4*.zarr.itar "${MERGED_DIR}/"
cp "${AUX_DIR}"/*.aux.*.zarr.itar "${MERGED_DIR}/"
cp "${AUX_DIR}/pai_${CLIP_ID}".json "${MERGED_DIR}/" 2>/dev/null || true

echo "Merged dataset contents:"
ls -lh "${MERGED_DIR}/"

# ── Upload merged dataset to S3 staging (enables multi-instance scaling) ─
echo "--- Uploading merged dataset to S3 staging ---"
STAGING_PREFIX="s3://${OUTPUT_BUCKET}/staging/${CLIP_ID}/merged"
aws s3 sync "${MERGED_DIR}/" "${STAGING_PREFIX}/" --region "${AWS_DEFAULT_REGION}"
echo "Staged to ${STAGING_PREFIX}/"

echo "=== Phase 1a complete: $(du -sh ${AUX_DIR}/ | cut -f1) aux data ==="
