#!/bin/bash
set -euo pipefail

# ============================================================================
# R2R Split+Trim Entrypoint — Split T2.5 10s output into 2x trimmed chunks
# ============================================================================
# Takes T2.5 sliding window output (160 frames @ 16fps), splits at midpoint,
# subsamples each half from 80→57 frames, and scales to 1024x576.
#
# Expected environment variables:
#   CLIP_ID, WEATHER_VARIANT, WORK_BUCKET, AWS_DEFAULT_REGION

echo "=== R2R Split+Trim Starting: $(date) ==="
echo "  CLIP_ID: ${CLIP_ID}"
echo "  WEATHER_VARIANT: ${WEATHER_VARIANT}"
echo "  WORK_BUCKET: ${WORK_BUCKET}"

REGION="${AWS_DEFAULT_REGION:-us-east-2}"

# S3 paths
INPUT_KEY="preprocessed/${CLIP_ID}/${WEATHER_VARIANT}/view_condition.mp4"
OUTPUT_KEY_A="preprocessed/${CLIP_ID}/${WEATHER_VARIANT}/chunkA/view_condition_trimmed.mp4"
OUTPUT_KEY_B="preprocessed/${CLIP_ID}/${WEATHER_VARIANT}/chunkB/view_condition_trimmed.mp4"

# ── Idempotency check ────────────────────────────────────────────────────
echo "=== Checking idempotency ==="
A_EXISTS=false
B_EXISTS=false
aws s3 ls "s3://${WORK_BUCKET}/${OUTPUT_KEY_A}" --region "${REGION}" >/dev/null 2>&1 && A_EXISTS=true
aws s3 ls "s3://${WORK_BUCKET}/${OUTPUT_KEY_B}" --region "${REGION}" >/dev/null 2>&1 && B_EXISTS=true

if [[ "${A_EXISTS}" == "true" && "${B_EXISTS}" == "true" ]]; then
    echo "Both outputs already exist — skipping split+trim (idempotent)"
    exit 0
fi

# ── Download T2.5 output ─────────────────────────────────────────────────
LOCAL_INPUT="/tmp/view_condition.mp4"
echo "=== Downloading T2.5 output ==="
aws s3 cp "s3://${WORK_BUCKET}/${INPUT_KEY}" "${LOCAL_INPUT}" \
    --region "${REGION}"

echo "Input video info:"
ffprobe -v error -show_entries stream=width,height,nb_frames,r_frame_rate -of default "${LOCAL_INPUT}"

# ── Split into 2x80 frames ──────────────────────────────────────────────
echo "=== Splitting into chunkA (first 80 frames) and chunkB (last 80 frames) ==="
CHUNK_A_RAW="/tmp/chunkA_raw.mp4"
CHUNK_B_RAW="/tmp/chunkB_raw.mp4"

ffmpeg -y -i "${LOCAL_INPUT}" \
    -vf "select='lt(n\,80)',setpts=N/FRAME_RATE/TB" \
    -r 16 \
    -c:v libx264 -crf 18 -preset fast \
    -pix_fmt yuv420p \
    "${CHUNK_A_RAW}"

ffmpeg -y -i "${LOCAL_INPUT}" \
    -vf "select='gte(n\,80)',setpts=N/FRAME_RATE/TB" \
    -r 16 \
    -c:v libx264 -crf 18 -preset fast \
    -pix_fmt yuv420p \
    "${CHUNK_B_RAW}"

# ── Subsample 80→57 frames each + scale to 1024x576 ─────────────────────
echo "=== Subsampling 80→57 frames and scaling to 1024x576 ==="
INDICES=$(python3 -c "import numpy as np; idx=np.linspace(0,79,57,dtype=int); print('+'.join(f'eq(n\,{i})' for i in idx))")

CHUNK_A_OUT="/tmp/chunkA_trimmed.mp4"
CHUNK_B_OUT="/tmp/chunkB_trimmed.mp4"

ffmpeg -y -i "${CHUNK_A_RAW}" \
    -vf "select='${INDICES}',setpts=N/(57/5)/TB,scale=1024:576" \
    -r 57/5 \
    -c:v libx264 -crf 18 -preset fast \
    -pix_fmt yuv420p \
    "${CHUNK_A_OUT}"

ffmpeg -y -i "${CHUNK_B_RAW}" \
    -vf "select='${INDICES}',setpts=N/(57/5)/TB,scale=1024:576" \
    -r 57/5 \
    -c:v libx264 -crf 18 -preset fast \
    -pix_fmt yuv420p \
    "${CHUNK_B_OUT}"

echo "ChunkA output info:"
ffprobe -v error -show_entries stream=width,height,nb_frames,r_frame_rate -of default "${CHUNK_A_OUT}"
echo "ChunkB output info:"
ffprobe -v error -show_entries stream=width,height,nb_frames,r_frame_rate -of default "${CHUNK_B_OUT}"

# ── Upload results ───────────────────────────────────────────────────────
echo "=== Uploading split+trimmed chunks ==="
aws s3 cp "${CHUNK_A_OUT}" "s3://${WORK_BUCKET}/${OUTPUT_KEY_A}" \
    --region "${REGION}"
echo "Uploaded: s3://${WORK_BUCKET}/${OUTPUT_KEY_A}"

aws s3 cp "${CHUNK_B_OUT}" "s3://${WORK_BUCKET}/${OUTPUT_KEY_B}" \
    --region "${REGION}"
echo "Uploaded: s3://${WORK_BUCKET}/${OUTPUT_KEY_B}"

echo "=== R2R Split+Trim Complete: $(date) ==="
