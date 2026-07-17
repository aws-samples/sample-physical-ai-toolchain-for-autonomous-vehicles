#!/usr/bin/env bash
# Phase 4: Repackage USDZ with harvested assets + upload to S3
# Runs inside: nvcr.io/nvidia/nre/nre-ga:26.02.00
# NOTE: nre-ga has no curl, wget, or aws CLI — only python3 + boto3
# Env vars: CLIP_ID, OUTPUT_BUCKET (from SFN override)
set -euo pipefail

echo "=== Phase 4: Repackage + Upload for ${CLIP_ID} ==="

PYCENA_RUN="/app/internal/scripts/pycena/runtime/pycena_run"
ASSETS_DIR="/workspace/${CLIP_ID}/harvest/assets"
FINAL_DIR="/workspace/${CLIP_ID}/final"
EDIT_FILE="${FINAL_DIR}/edit_assets.json"
OUTPUT_USDZ="${FINAL_DIR}/repackaged.usdz"

mkdir -p "${FINAL_DIR}"

# ── Locate training USDZ ─────────────────────────────────────────────
# Phase 1b writes USDZ in two places:
#   1. /workspace/${CLIP_ID}/training/${RUN_ID}/artifacts/last.usdz (pycena output)
#   2. /workspace/${CLIP_ID}/artifacts/last.usdz (shared copy)
# Try the shared copy first, then glob for the pycena output, then fall back to S3.
USDZ_PATH=""
if [ -f "/workspace/${CLIP_ID}/artifacts/last.usdz" ]; then
  USDZ_PATH="/workspace/${CLIP_ID}/artifacts/last.usdz"
  echo "Found USDZ at shared location: ${USDZ_PATH}"
elif ls /workspace/${CLIP_ID}/training/*/artifacts/last.usdz 2>/dev/null | head -1 | grep -q .; then
  USDZ_PATH=$(ls /workspace/${CLIP_ID}/training/*/artifacts/last.usdz 2>/dev/null | head -1)
  echo "Found USDZ at pycena output: ${USDZ_PATH}"
else
  echo "USDZ not on disk — downloading from S3..."
  pip install --break-system-packages boto3 2>/dev/null || true
  USDZ_PATH="/workspace/${CLIP_ID}/artifacts/last.usdz"
  mkdir -p "$(dirname ${USDZ_PATH})"
  python3 -c "
import boto3, os
s3 = boto3.client('s3', region_name=os.environ['AWS_DEFAULT_REGION'])
bucket = os.environ['OUTPUT_BUCKET']
clip_id = os.environ['CLIP_ID']
# Try staging path first (v3), then legacy training path
for key in [f'staging/{clip_id}/artifacts/last.usdz', f'training/{clip_id}/artifacts/last.usdz']:
    try:
        print(f'  Trying s3://{bucket}/{key}')
        s3.download_file(bucket, key, '${USDZ_PATH}')
        print(f'  Downloaded from {key}')
        break
    except Exception as e:
        print(f'  Not found: {e}')
else:
    raise FileNotFoundError('USDZ not found in S3 staging or training prefix')
"
fi

echo "USDZ:   $(ls -lh ${USDZ_PATH} | awk '{print $5}') at ${USDZ_PATH}"
echo "Assets: $(find ${ASSETS_DIR} -name '*.ply' 2>/dev/null | wc -l) PLY files in ${ASSETS_DIR}"

if [ ! -f "${USDZ_PATH}" ]; then
  echo "ERROR: USDZ not found anywhere"
  exit 1
fi

# ── Download harvest assets from S3 staging if not on disk ────────────
if [ ! -d "${ASSETS_DIR}" ] || [ "$(find ${ASSETS_DIR} -name '*.ply' 2>/dev/null | wc -l)" -eq 0 ]; then
  echo "Harvest assets not on local disk — downloading from S3 staging..."
  mkdir -p "${ASSETS_DIR}"
  python3 << 'DLEOF'
import os, boto3, pathlib

s3 = boto3.client("s3", region_name=os.environ["AWS_DEFAULT_REGION"])
bucket = os.environ["OUTPUT_BUCKET"]
clip_id = os.environ["CLIP_ID"]
prefix = f"staging/{clip_id}/harvest/assets/"
local_dir = pathlib.Path(f"/workspace/{clip_id}/harvest/assets")

paginator = s3.get_paginator("list_objects_v2")
count = 0
for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
    for obj in page.get("Contents", []):
        rel = obj["Key"][len(prefix):]
        if not rel:
            continue
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, obj["Key"], str(dest))
        count += 1
ply_count = len(list(local_dir.rglob("*.ply")))
print(f"Downloaded {count} files ({ply_count} PLY assets) from S3 staging")
DLEOF

  PLY_AFTER=$(find ${ASSETS_DIR} -name '*.ply' 2>/dev/null | wc -l)
  if [ "${PLY_AFTER}" -eq 0 ]; then
    echo "ERROR: No PLY assets found on disk or in S3 staging"
    exit 1
  fi
  echo "Harvest assets downloaded: ${PLY_AFTER} PLY files"
fi

# Phase 4a: Repackage USDZ with harvested external assets
echo "--- Phase 4a: Repackaging USDZ ---"
"${PYCENA_RUN}" export-external-assets \
  --artifact-path "${USDZ_PATH}" \
  --external-assets-dir "${ASSETS_DIR}" \
  --output-edit-file "${EDIT_FILE}" \
  --output-artifact-path "${OUTPUT_USDZ}"

echo "Repackaged USDZ: $(ls -lh ${OUTPUT_USDZ} 2>/dev/null | awk '{print $5}')"
echo "Edit file: $(ls -lh ${EDIT_FILE} 2>/dev/null | awk '{print $5}')"

# Phase 4b: Upload to S3 (using python3/boto3 — no aws CLI in nre-ga)
echo "--- Phase 4b: Uploading to S3 ---"
pip install --break-system-packages boto3 2>/dev/null || pip3 install --break-system-packages boto3 2>/dev/null || python3 -m pip install --break-system-packages boto3
python3 << PYEOF
import os, json, boto3, pathlib

s3 = boto3.client("s3", region_name=os.environ["AWS_DEFAULT_REGION"])
bucket = "${OUTPUT_BUCKET}"
clip_id = "${CLIP_ID}"

def sync_dir(local_dir, s3_prefix, exclude_ext=None):
    local = pathlib.Path(local_dir)
    if not local.exists():
        print(f"  SKIP (not found): {local_dir}")
        return 0
    count = 0
    for f in local.rglob("*"):
        if f.is_file():
            if exclude_ext and f.suffix == exclude_ext:
                continue
            key = f"{s3_prefix}/{f.relative_to(local)}"
            print(f"  -> s3://{bucket}/{key} ({f.stat().st_size / 1e6:.1f} MB)")
            s3.upload_file(str(f), bucket, key)
            count += 1
    return count

n = 0
n += sync_dir(f"/workspace/{clip_id}/final", f"{clip_id}/usdz", exclude_ext=".ckpt")
n += sync_dir(f"/workspace/{clip_id}/harvest/assets", f"{clip_id}/assets")

# Write status marker
status = json.dumps({"status": "SUCCESS", "clip_id": clip_id})
s3.put_object(Bucket=bucket, Key=f"{clip_id}/status.json", Body=status)
print(f"Uploaded {n} files + status marker to s3://{bucket}/{clip_id}/")
PYEOF

echo "=== Phase 4 complete: s3://${OUTPUT_BUCKET}/${CLIP_ID}/ ==="

# ── Workspace cleanup (conditional on successful S3 upload) ──────────
# The python block above exits non-zero on boto3 errors (set -e propagates),
# so reaching here means S3 upload succeeded.
echo "--- Cleaning up workspace for ${CLIP_ID} ---"
echo "Before cleanup: $(df -h /workspace | tail -1)"
rm -rf "/workspace/${CLIP_ID}"
echo "After cleanup:  $(df -h /workspace | tail -1)"
echo "Workspace cleaned successfully."

# ── S3 staging cleanup ───────────────────────────────────────────────
# Staging data served its purpose — clean up to save S3 storage.
# Lifecycle rule (7d) is a safety net; explicit cleanup is cheaper.
echo "--- Cleaning up S3 staging for ${CLIP_ID} ---"
python3 -c "
import os, boto3
s3 = boto3.client('s3', region_name=os.environ['AWS_DEFAULT_REGION'])
bucket = os.environ['OUTPUT_BUCKET']
clip_id = os.environ['CLIP_ID']
prefix = f'staging/{clip_id}/'
paginator = s3.get_paginator('list_objects_v2')
count = 0
for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
    objects = [{'Key': obj['Key']} for obj in page.get('Contents', [])]
    if objects:
        s3.delete_objects(Bucket=bucket, Delete={'Objects': objects})
        count += len(objects)
print(f'Deleted {count} staging objects from s3://{bucket}/{prefix}')
"
echo "S3 staging cleaned."
