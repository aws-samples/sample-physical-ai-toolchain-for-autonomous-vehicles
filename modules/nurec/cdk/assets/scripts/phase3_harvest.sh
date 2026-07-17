#!/usr/bin/env bash
# Phase 3: Asset Harvester — NCore clip -> 3D Gaussian PLY assets
# Runs inside: nurec-asset-harvester:latest (ECR)
# Env vars: CLIP_ID, INPUT_BUCKET, AWS_DEFAULT_REGION (from SFN override)
set -euo pipefail

echo "=== Phase 3: Asset Harvest for ${CLIP_ID} ==="

DATASET_DIR="/workspace/${CLIP_ID}/dataset"
CLIP_JSON="${DATASET_DIR}/pai_${CLIP_ID}.json"
PARSE_OUT="/workspace/${CLIP_ID}/harvest/parsed"
HARVEST_OUT="/workspace/${CLIP_ID}/harvest/assets"

# ── Idempotency check: skip if PLY assets already exist ──────────────
if [ -d "${HARVEST_OUT}" ] && \
   [ "$(find ${HARVEST_OUT} -name '*.ply' 2>/dev/null | wc -l)" -gt 0 ]; then
  PLY_COUNT=$(find "${HARVEST_OUT}" -name '*.ply' | wc -l)
  echo "Phase 3 output already exists (${PLY_COUNT} PLY assets) — skipping"
  exit 0
fi

mkdir -p "${DATASET_DIR}" "${PARSE_OUT}" "${HARVEST_OUT}"

# ── Download NCore clip from S3 if not already present ───────────────
if [ ! -f "${CLIP_JSON}" ]; then
    echo "--- Downloading NCore clip from S3 ---"
    # Install aws-cli + boto3 (asset-harvester container has pip + curl)
    if ! command -v aws &>/dev/null; then
      pip install -q --break-system-packages awscli boto3 2>/dev/null || \
        pip install -q awscli boto3 2>/dev/null || true
    fi
    aws s3 sync "s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/" "${DATASET_DIR}/" \
      --region "${AWS_DEFAULT_REGION}"
    echo "Downloaded: $(du -sh ${DATASET_DIR}/ | cut -f1)"
fi

cd /opt/asset-harvester

# Step 1: Parse NCore clip
echo "--- Step 1: NCore Parsing ---"
rm -rf "${PARSE_OUT}"
bash scripts/run_ncore_parser.sh \
  --component-store "${CLIP_JSON}" \
  --output-path "${PARSE_OUT}"

SAMPLE_COUNT=$(python3 -c "import json; d=json.load(open('${PARSE_OUT}/sample_paths.json')); print(len(d))")
echo "Parsed ${SAMPLE_COUNT} samples"

# Step 2: Multiview diffusion + Gaussian lifting
echo "--- Step 2: Multiview Diffusion + Gaussian Lifting ---"
rm -rf "${HARVEST_OUT}"
bash run.sh \
  --data-root "${PARSE_OUT}" \
  --output-dir "${HARVEST_OUT}"

PLY_COUNT=$(find "${HARVEST_OUT}" -name "gaussians.ply" | wc -l)
echo "Generated ${PLY_COUNT} PLY assets"

# Step 2.5: Orient PLYs for NRE rendering (90° Y rotation)
# NVIDIA's orient_gaussians_for_nurec.py applies the rotation needed for
# correct rendering when PLYs are embedded in NRE USDZs.
echo "--- Step 2.5: Orienting PLYs for NuRec (90° Y rotation) ---"
python -m asset_harvester.utils.orient_gaussians_for_nurec \
  --input-dir "${HARVEST_OUT}" \
  --in-place \
  --degrees 90
echo "Oriented ${PLY_COUNT} PLY assets for NRE"

# Step 3: Generate metadata.yaml
echo "--- Step 3: Generate metadata.yaml ---"
python asset_harvester/utils/generate_external_assets_metadata.py --input-dir "${HARVEST_OUT}"

echo "=== Phase 3 complete: ${PLY_COUNT} assets, $(du -sh ${HARVEST_OUT} | cut -f1) ==="

# ── Upload harvest output to S3 staging (enables multi-instance scaling) ─
echo "--- Uploading harvest output to S3 staging ---"
if ! command -v aws &>/dev/null; then
  pip install -q --break-system-packages awscli 2>/dev/null || pip install -q awscli 2>/dev/null || true
fi
STAGING_PREFIX="s3://${OUTPUT_BUCKET}/staging/${CLIP_ID}/harvest"
aws s3 sync "${HARVEST_OUT}/" "${STAGING_PREFIX}/assets/" --region "${AWS_DEFAULT_REGION}"
echo "Staged ${PLY_COUNT} assets to ${STAGING_PREFIX}/assets/"
