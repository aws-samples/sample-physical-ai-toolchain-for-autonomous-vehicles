#!/bin/bash
set -euo pipefail

# ============================================================================
# R2R Trim Entrypoint — V6 Parametric Trim + Downscale for Transfer 1
# ============================================================================
# Transfer 2.5 outputs frames @ 1280x704/720.
# Transfer 1 multiview expects 57 frames @ 1024x576.
# This task bridges the gap with ffmpeg trim + scale.
#
# V6: Uses DURATION_SEC to compute frame math (no CHUNK/MODE).
# Non-chunked path only (chunked path uses split_trim).
#   PREPROCESS_FRAMES = DURATION_SEC * 16
#   Subsample PREPROCESS_FRAMES → 57 frames @ 1024x576
#   Output FPS: 57 / DURATION_SEC
#
# Expected environment variables:
#   CLIP_ID, WEATHER_VARIANT, WORK_BUCKET, AWS_DEFAULT_REGION, DURATION_SEC

DURATION_SEC="${DURATION_SEC:-5}"
PREPROCESS_FRAMES=$((DURATION_SEC * 16))
OUTPUT_FPS_NUM=57
OUTPUT_FPS_DEN="${DURATION_SEC}"

echo "=== R2R Trim Starting: $(date) ==="
echo "  CLIP_ID: ${CLIP_ID}"
echo "  WEATHER_VARIANT: ${WEATHER_VARIANT}"
echo "  DURATION_SEC: ${DURATION_SEC}"
echo "  PREPROCESS_FRAMES: ${PREPROCESS_FRAMES}"
echo "  OUTPUT_FPS: ${OUTPUT_FPS_NUM}/${OUTPUT_FPS_DEN}"

REGION="${AWS_DEFAULT_REGION:-us-east-2}"

# S3 paths (no chunk prefix — non-chunked path only)
INPUT_KEY="preprocessed/${CLIP_ID}/${WEATHER_VARIANT}/view_condition.mp4"
OUTPUT_KEY="preprocessed/${CLIP_ID}/${WEATHER_VARIANT}/view_condition_trimmed.mp4"

# Check idempotency
echo "=== Checking idempotency ==="
if aws s3 ls "s3://${WORK_BUCKET}/${OUTPUT_KEY}" --region "${REGION}" >/dev/null 2>&1; then
    echo "Output already exists: s3://${WORK_BUCKET}/${OUTPUT_KEY}"
    echo "Skipping trim (idempotent)"
    exit 0
fi

# Download view_condition from work bucket
LOCAL_INPUT="/tmp/view_condition.mp4"
LOCAL_OUTPUT="/tmp/view_condition_trimmed.mp4"

echo "=== Downloading view_condition ==="
aws s3 cp "s3://${WORK_BUCKET}/${INPUT_KEY}" "${LOCAL_INPUT}" \
    --region "${REGION}"

echo "Input video info:"
ffprobe -v error -show_entries stream=width,height,nb_frames,r_frame_rate -of default "${LOCAL_INPUT}"

# Trim to 57 frames and scale to 1024x576
echo "=== Trimming + Downscaling ==="
echo "  Subsampling ${PREPROCESS_FRAMES}→57 frames, scaling to 1024x576, CFR ${OUTPUT_FPS_NUM}/${OUTPUT_FPS_DEN} fps"

INDICES=$(python3 -c "import numpy as np; idx=np.linspace(0,${PREPROCESS_FRAMES}-1,57,dtype=int); print('+'.join(f'eq(n\,{i})' for i in idx))")
ffmpeg -y -i "${LOCAL_INPUT}" \
    -vf "select='${INDICES}',setpts=N/(${OUTPUT_FPS_NUM}/${OUTPUT_FPS_DEN})/TB,scale=1024:576" \
    -r "${OUTPUT_FPS_NUM}/${OUTPUT_FPS_DEN}" \
    -c:v libx264 -crf 18 -preset fast \
    -pix_fmt yuv420p \
    "${LOCAL_OUTPUT}"

echo "Output video info:"
ffprobe -v error -show_entries stream=width,height,nb_frames,r_frame_rate -of default "${LOCAL_OUTPUT}"

# Upload trimmed video back to work bucket
echo "=== Uploading trimmed video ==="
aws s3 cp "${LOCAL_OUTPUT}" "s3://${WORK_BUCKET}/${OUTPUT_KEY}" \
    --region "${REGION}"

echo "Uploaded: s3://${WORK_BUCKET}/${OUTPUT_KEY}"
echo "=== R2R Trim Complete: $(date) ==="
