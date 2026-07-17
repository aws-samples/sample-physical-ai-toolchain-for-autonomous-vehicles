#!/bin/bash
set -euo pipefail

# ============================================================================
# R2R Inference Entrypoint - V6 Cosmos Transfer 2.5 Weather Augmentation
# ============================================================================
# Handles S3 mounting, config download, spec generation, and inference execution.
# V6: Uses MULTIVIEW + DURATION_SEC instead of MODE.
#   - Inference always runs on the FULL front camera video (no chunk logic)
#   - Sliding window auto-engages when PREPROCESS_FRAMES > 93
#   - Upload routing: MULTIVIEW=true → work bucket, MULTIVIEW=false → output bucket
#
# Expected environment variables from ECS task:
#   CLIP_ID, WEATHER_VARIANT, NUM_STEPS, GUIDANCE, SEED
#   MULTIVIEW, DURATION_SEC
#   WORK_BUCKET, MODELS_BUCKET, OUTPUT_BUCKET, CONFIGS_BUCKET
#   GPU_COUNT (optional, default=1)

DURATION_SEC="${DURATION_SEC:-10}"
MULTIVIEW="${MULTIVIEW:-false}"
PREPROCESS_FRAMES=$((DURATION_SEC * 16))

echo "=== R2R Inference Starting: $(date) ==="
echo "  CLIP_ID: ${CLIP_ID}"
echo "  WEATHER_VARIANT: ${WEATHER_VARIANT}"
echo "  MULTIVIEW: ${MULTIVIEW}"
echo "  DURATION_SEC: ${DURATION_SEC}"
echo "  PREPROCESS_FRAMES: ${PREPROCESS_FRAMES}"
echo "  NUM_STEPS: ${NUM_STEPS}"
echo "  GUIDANCE: ${GUIDANCE}"
echo "  SEED: ${SEED}"
echo "  GPU_COUNT: ${GPU_COUNT:-1}"

# Mount points
MODELS_MOUNT="/mnt/models"
WORK_MOUNT="/mnt/work"
OUTPUT_DIR="/tmp/output"

# Cleanup function
cleanup() {
    echo "=== Cleanup ==="
    fusermount -u "${MODELS_MOUNT}" 2>/dev/null || true
    fusermount -u "${WORK_MOUNT}" 2>/dev/null || true
    rmdir "${MODELS_MOUNT}" "${WORK_MOUNT}" 2>/dev/null || true
}
trap cleanup EXIT

# Create mount points and output directory
mkdir -p "${MODELS_MOUNT}" "${WORK_MOUNT}" "${OUTPUT_DIR}"

# Mount S3 buckets
echo "=== Mounting S3 buckets ==="
echo "  Mounting models bucket: s3://${MODELS_BUCKET}"
mount-s3 "${MODELS_BUCKET}" "${MODELS_MOUNT}" \
    --region "${AWS_DEFAULT_REGION}" \
    --read-only \
    --allow-other

echo "  Mounting work bucket: s3://${WORK_BUCKET}"
mount-s3 "${WORK_BUCKET}" "${WORK_MOUNT}" \
    --region "${AWS_DEFAULT_REGION}" \
    --read-only \
    --allow-other

# Set HuggingFace environment — pre-warm from S3 models bucket.
# Models bucket stores HF hub cache format (hub/models--<org>--<model>/snapshots/...).
# Direct S3 sync is ~150 MB/s same-region → 27GB in ~3 min vs 15 min from HuggingFace.
export HF_HOME="/tmp/hf-cache"
mkdir -p "${HF_HOME}"

echo "=== Pre-warming HF cache from S3 models bucket ==="
aws s3 sync "s3://${MODELS_BUCKET}/hub/" "${HF_HOME}/hub/" \
    --region "${AWS_DEFAULT_REGION}" \
    --size-only \
    --only-show-errors
echo "  HF cache size: $(du -sh ${HF_HOME}/hub/ 2>/dev/null | cut -f1 || echo 'empty')"

# Fetch HF token from SSM
if [[ -n "${HF_TOKEN_PARAM:-}" ]]; then
    export HF_TOKEN=$(aws ssm get-parameter --name "${HF_TOKEN_PARAM}" --with-decryption --query Parameter.Value --output text --region "${AWS_DEFAULT_REGION}")
    echo "HF token loaded from SSM"
fi

echo "S3 buckets mounted"

# Download weather config from S3
echo "=== Downloading weather config ==="
CONFIG_FILE="/tmp/${WEATHER_VARIANT}.json"
aws s3 cp "s3://${CONFIGS_BUCKET}/${WEATHER_VARIANT}.json" "${CONFIG_FILE}" \
    --region "${AWS_DEFAULT_REGION}"

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "ERROR: Config file not found: ${CONFIG_FILE}"
    exit 1
fi

echo "Downloaded config: ${CONFIG_FILE}"
cat "${CONFIG_FILE}" | jq .

# Verify input video exists (always full front camera, no chunk prefix)
INPUT_VIDEO="${WORK_MOUNT}/preprocessed/${CLIP_ID}/camera_front_wide_120fov.mp4"
if [[ ! -f "${INPUT_VIDEO}" ]]; then
    echo "ERROR: Input video not found: ${INPUT_VIDEO}"
    echo "Available files in work bucket:"
    ls -la "${WORK_MOUNT}/preprocessed/${CLIP_ID}/" 2>/dev/null || echo "  (clip directory not found)"
    exit 1
fi

echo "Found input video: ${INPUT_VIDEO}"

# Build inference spec JSON from config + env vars
echo "=== Building inference spec ==="
SPEC_FILE="/tmp/${WEATHER_VARIANT}_spec.json"

# Add sliding window parameters if frames > 93
if [[ ${PREPROCESS_FRAMES} -gt 93 ]]; then
    echo "  Sliding window enabled (${PREPROCESS_FRAMES} > 93 frames)"
    jq --arg video_path "${INPUT_VIDEO}" \
       --arg num_steps "${NUM_STEPS}" \
       --arg guidance "${GUIDANCE}" \
       --arg seed "${SEED}" \
       '. + {
         "video_path": $video_path,
         "num_steps": ($num_steps | tonumber),
         "guidance": ($guidance | tonumber),
         "seed": ($seed | tonumber),
         "num_conditional_frames": 2,
         "num_video_frames_per_chunk": 93
       }' "${CONFIG_FILE}" > "${SPEC_FILE}"
else
    jq --arg video_path "${INPUT_VIDEO}" \
       --arg num_steps "${NUM_STEPS}" \
       --arg guidance "${GUIDANCE}" \
       --arg seed "${SEED}" \
       '. + {
         "video_path": $video_path,
         "num_steps": ($num_steps | tonumber),
         "guidance": ($guidance | tonumber),
         "seed": ($seed | tonumber)
       }' "${CONFIG_FILE}" > "${SPEC_FILE}"
fi

echo "Generated spec: ${SPEC_FILE}"
cat "${SPEC_FILE}" | jq .

# Run Cosmos Transfer 2.5 inference
echo "=== Running Cosmos Transfer 2.5 inference ==="
cd /opt/cosmos-transfer2.5

# Set GPU visibility for multi-GPU setups
if [[ "${GPU_COUNT:-1}" == "8" ]]; then
    export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
    echo "  Multi-GPU mode: 8 GPUs"
else
    export CUDA_VISIBLE_DEVICES="0"
    echo "  Single-GPU mode: 1 GPU"
fi

# Run inference
python examples/inference.py \
    -i "${SPEC_FILE}" \
    -o "${OUTPUT_DIR}" \
    control:edge

echo "Inference complete"

# Upload outputs to S3
# MULTIVIEW=true: upload to work bucket as view_condition.mp4 (for Trim/T1 downstream)
# MULTIVIEW=false: upload to output bucket (final SV output)
echo "=== Uploading outputs to S3 ==="
S3_PREFIX="${CLIP_ID}/${WEATHER_VARIANT}"

for file in "${OUTPUT_DIR}"/*; do
    if [[ -f "${file}" ]]; then
        filename=$(basename "${file}")
        if [[ "${MULTIVIEW}" == "true" && "${filename}" == *.mp4 && "${filename}" != *control* ]]; then
            s3_key="preprocessed/${CLIP_ID}/${WEATHER_VARIANT}/view_condition.mp4"
            echo "  Uploading view_condition: ${filename} -> s3://${WORK_BUCKET}/${s3_key}"
            aws s3 cp "${file}" "s3://${WORK_BUCKET}/${s3_key}" \
                --region "${AWS_DEFAULT_REGION}"
        else
            s3_key="${S3_PREFIX}/${filename}"
            echo "  Uploading: ${filename} -> s3://${OUTPUT_BUCKET}/${s3_key}"
            aws s3 cp "${file}" "s3://${OUTPUT_BUCKET}/${s3_key}" \
                --region "${AWS_DEFAULT_REGION}"
        fi
    fi
done

echo "All outputs uploaded"
echo "=== R2R Inference Complete: $(date) ==="
