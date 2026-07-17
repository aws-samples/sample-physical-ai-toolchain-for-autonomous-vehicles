#!/usr/bin/env bash
# Phase 1b: NRE-GA training + USDZ export
# Runs inside: nvcr.io/nvidia/nre/nre-ga:26.02.00
# NOTE: nre-ga has no curl, wget, or aws CLI — only python3 + boto3
# Env vars:
#   CLIP_ID      — NCore clip identifier (from SFN)
set -euo pipefail

echo "=== Phase 1b: Train + Export for ${CLIP_ID} ==="

MERGED_DIR="/workspace/${CLIP_ID}/merged"
OUTPUT_DIR="/workspace/${CLIP_ID}/training"
PYCENA_RUN="/app/internal/scripts/pycena/runtime/pycena_run"

# ── Idempotency check: skip if USDZ already exists ──────────────────
ARTIFACTS_DIR="/workspace/${CLIP_ID}/artifacts"
if [ -f "${ARTIFACTS_DIR}/last.usdz" ] || \
   ls "${OUTPUT_DIR}"/*/artifacts/*.usdz 2>/dev/null | head -1 | grep -q .; then
  echo "Phase 1b output already exists (USDZ found) — skipping"
  ls -lh "${ARTIFACTS_DIR}/"*.usdz 2>/dev/null || ls -lh "${OUTPUT_DIR}"/*/artifacts/*.usdz 2>/dev/null
  exit 0
fi

mkdir -p "${OUTPUT_DIR}"

# ── Verify Phase 1a output exists (local or S3 staging) ──────────────
if [ ! -f "${MERGED_DIR}/pai_${CLIP_ID}.json" ]; then
  echo "Merged dataset not on local disk — downloading from S3 staging..."
  pip install --break-system-packages boto3 2>/dev/null || pip3 install --break-system-packages boto3 2>/dev/null || python3 -m pip install --break-system-packages boto3
  mkdir -p "${MERGED_DIR}"
  python3 << 'DLEOF'
import os, boto3, pathlib

s3 = boto3.client("s3", region_name=os.environ["AWS_DEFAULT_REGION"])
bucket = os.environ["OUTPUT_BUCKET"]
clip_id = os.environ["CLIP_ID"]
prefix = f"staging/{clip_id}/merged/"
local_dir = pathlib.Path(f"/workspace/{clip_id}/merged")

paginator = s3.get_paginator("list_objects_v2")
count = 0
for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
    for obj in page.get("Contents", []):
        rel = obj["Key"][len(prefix):]
        if not rel:
            continue
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  <- s3://{bucket}/{obj['Key']} ({obj['Size']/1e6:.1f} MB)")
        s3.download_file(bucket, obj["Key"], str(dest))
        count += 1
print(f"Downloaded {count} files from S3 staging")
DLEOF

  if [ ! -f "${MERGED_DIR}/pai_${CLIP_ID}.json" ]; then
    echo "ERROR: Merged dataset not found on disk or in S3 staging."
    echo "Phase 1a must run first to generate aux data."
    exit 1
  fi
  echo "Merged dataset downloaded from S3 staging: $(du -sh ${MERGED_DIR}/ | cut -f1)"
fi

echo "Merged dataset size: $(du -sh ${MERGED_DIR}/ | cut -f1)"
ls -lh "${MERGED_DIR}/"

# ── Train reconstruction (~76 min on L40S, 40K steps) ────────────────
# NRE-GA 26.02: pycena_run sets up venv + calls pycena_run_cc
"${PYCENA_RUN}" main \
  --config-name=configs/apps/prod/Hyperion-8.1/car2sim_6cam.yaml \
  mode=train \
  out_dir="${OUTPUT_DIR}" \
  dataset.path="${MERGED_DIR}/pai_${CLIP_ID}.json" \
  "dataset.camera_ids=[camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov,camera_rear_left_70fov,camera_rear_right_70fov,camera_front_tele_30fov]" \
  "dataset.lidar_ids=[lidar_top_360fov]" \
  dataset.aux_data=True

# Find the run ID (first directory that looks like a run ID)
RUN_ID=$(ls -d "${OUTPUT_DIR}"/*/ 2>/dev/null | xargs -I{} basename {} | grep -v artifacts | grep -v checkpoints | grep -v config | head -1)
echo "Run ID: ${RUN_ID}"

# ── Verify USDZ was created during training ─────────────────────────
USDZ_FILE="${OUTPUT_DIR}/${RUN_ID}/artifacts/040000.usdz"
if [ -f "${USDZ_FILE}" ]; then
  echo "USDZ exported during training: $(ls -lh ${USDZ_FILE})"
else
  echo "WARNING: Expected USDZ not found at ${USDZ_FILE}"
  ls -lh "${OUTPUT_DIR}/${RUN_ID}/artifacts/" 2>/dev/null || echo "No artifacts dir"
fi

# ── Copy to shared location for Phase 3/4 ───────────────────────────
ARTIFACTS_DIR="/workspace/${CLIP_ID}/artifacts"
mkdir -p "${ARTIFACTS_DIR}"
cp -v "${OUTPUT_DIR}/${RUN_ID}/artifacts/"*.usdz "${ARTIFACTS_DIR}/" 2>/dev/null || true
echo "${RUN_ID}" > "/workspace/${CLIP_ID}/RUN_ID"

# ── Upload artifacts to S3 (using python3/boto3 — no aws CLI in nre-ga) ──
# nre-ga has python3 but no boto3 pre-installed — install it
pip install --break-system-packages boto3 2>/dev/null || pip3 install --break-system-packages boto3 2>/dev/null || python3 -m pip install --break-system-packages boto3
BUCKET="${OUTPUT_BUCKET}"
S3_PREFIX="training/${CLIP_ID}"
echo "Uploading training artifacts to s3://${BUCKET}/${S3_PREFIX}/"

python3 << PYEOF
import os, boto3, pathlib

s3 = boto3.client("s3", region_name=os.environ["AWS_DEFAULT_REGION"])
bucket = "${BUCKET}"
prefix = "${S3_PREFIX}"
run_id = "${RUN_ID}"
output_dir = "${OUTPUT_DIR}"

def upload_dir(local_dir, s3_subdir):
    local = pathlib.Path(local_dir)
    if not local.exists():
        print(f"  SKIP (not found): {local_dir}")
        return 0
    count = 0
    for f in local.rglob("*"):
        if f.is_file():
            key = f"{prefix}/{s3_subdir}/{f.relative_to(local)}"
            print(f"  -> s3://{bucket}/{key} ({f.stat().st_size / 1e6:.1f} MB)")
            s3.upload_file(str(f), bucket, key)
            count += 1
    return count

n = 0
n += upload_dir(f"{output_dir}/{run_id}/artifacts", "artifacts")
n += upload_dir(f"{output_dir}/{run_id}/checkpoints", "checkpoints")
n += upload_dir(f"{output_dir}/{run_id}/config", "config")
print(f"Uploaded {n} files to s3://{bucket}/{prefix}/")

# Upload USDZ to staging (for cross-instance Phase 4 access)
staging_prefix = f"staging/${CLIP_ID}/artifacts"
artifacts_dir = f"/workspace/${CLIP_ID}/artifacts"
n_staging = 0
for f in pathlib.Path(artifacts_dir).rglob("*"):
    if f.is_file():
        key = f"{staging_prefix}/{f.relative_to(pathlib.Path(artifacts_dir))}"
        print(f"  -> s3://{bucket}/{key} (staging)")
        s3.upload_file(str(f), bucket, key)
        n_staging += 1
print(f"Staged {n_staging} artifact files")
PYEOF

echo "=== Phase 1b complete ==="
