#!/bin/bash
set -euo pipefail

# ============================================================================
# R2R Preprocess Entrypoint - V6 Unified Parametric
# ============================================================================
# Downloads NCore clip from S3, preprocesses to 720p MP4, uploads result.
# No mount-s3 needed — uses aws s3 cp for Fargate compatibility.
#
# Parametric: driven by DURATION_SEC + MULTIVIEW (no MODE switching).
#   MULTIVIEW=false — Front camera only
#   MULTIVIEW=true  — All 6 cameras + 6 LiDAR depth conditions
#   FPS always 16 for T2.5
#   PREPROCESS_FRAMES = DURATION_SEC * 16
#   Chunking if PREPROCESS_FRAMES > 93 (i.e., duration_sec > 5)
#
# Expected environment variables from ECS task:
#   CLIP_ID, INPUT_BUCKET, WORK_BUCKET, AWS_DEFAULT_REGION
#   DURATION_SEC (default: 10), MULTIVIEW (default: "false")

DURATION_SEC="${DURATION_SEC:-10}"
MULTIVIEW="${MULTIVIEW:-false}"
FPS=16
PREPROCESS_FRAMES=$((DURATION_SEC * FPS))

echo "=== R2R Preprocess Starting: $(date) ==="
echo "  CLIP_ID: ${CLIP_ID}"
echo "  INPUT_BUCKET: ${INPUT_BUCKET}"
echo "  WORK_BUCKET: ${WORK_BUCKET}"
echo "  DURATION_SEC: ${DURATION_SEC}"
echo "  MULTIVIEW: ${MULTIVIEW}"
echo "  FPS: ${FPS}"
echo "  PREPROCESS_FRAMES: ${PREPROCESS_FRAMES}"
echo "  AWS_DEFAULT_REGION: ${AWS_DEFAULT_REGION:-us-east-2}"

REGION="${AWS_DEFAULT_REGION:-us-east-2}"

# Determine if chunking is needed (T2.5 sliding window threshold: 93 frames)
if [[ ${PREPROCESS_FRAMES} -gt 93 ]]; then
    CHUNKED=true
    echo "  CHUNKED: true (${PREPROCESS_FRAMES} > 93)"
else
    CHUNKED=false
    echo "  CHUNKED: false (${PREPROCESS_FRAMES} <= 93)"
fi

LOCAL_INPUT="/tmp/input/${CLIP_ID}"
LOCAL_OUTPUT="/tmp/output"
mkdir -p "${LOCAL_INPUT}" "${LOCAL_OUTPUT}"

# Camera definitions
FRONT_CAMERA="camera_front_wide_120fov"

# All cameras for multiview (6 total)
ALL_CAMERAS=(
    "camera_front_wide_120fov"
    "camera_cross_left_120fov"
    "camera_cross_right_120fov"
    "camera_rear_tele_30fov"
    "camera_rear_left_70fov"
    "camera_rear_right_70fov"
)

# NCore camera -> Transfer 1 view name mapping (6 cameras for LiDAR)
declare -A CAMERA_TO_VIEW=(
    ["camera_front_wide_120fov"]="front"
    ["camera_cross_left_120fov"]="front_left"
    ["camera_cross_right_120fov"]="front_right"
    ["camera_rear_tele_30fov"]="rear"
    ["camera_rear_left_70fov"]="rear_left"
    ["camera_rear_right_70fov"]="rear_right"
)

# ── Idempotency check ────────────────────────────────────────────────────
echo "=== Checking idempotency ==="
if [[ "${MULTIVIEW}" == "true" && "${CHUNKED}" == "true" ]]; then
    IDEM_KEY="preprocessed/${CLIP_ID}/chunkB/lidar_rear_right.mp4"
elif [[ "${MULTIVIEW}" == "true" ]]; then
    IDEM_KEY="preprocessed/${CLIP_ID}/lidar_rear_right.mp4"
else
    IDEM_KEY="preprocessed/${CLIP_ID}/${FRONT_CAMERA}.mp4"
fi

if aws s3 ls "s3://${WORK_BUCKET}/${IDEM_KEY}" --region "${REGION}" >/dev/null 2>&1; then
    echo "Output already exists: s3://${WORK_BUCKET}/${IDEM_KEY}"
    echo "Skipping preprocessing (idempotent)"
    exit 0
fi
echo "Output not found, proceeding with preprocessing"

# ── Download NCore clip from S3 ──────────────────────────────────────────
echo "=== Downloading NCore clip from S3 ==="

# Always download main zarr + metadata
MAIN_ZARR_KEY="ncore-v4/${CLIP_ID}/${CLIP_ID}.ncore4.zarr.itar"
echo "  Downloading main zarr: ${MAIN_ZARR_KEY}"
aws s3 cp "s3://${INPUT_BUCKET}/${MAIN_ZARR_KEY}" "${LOCAL_INPUT}/${CLIP_ID}.ncore4.zarr.itar" \
    --region "${REGION}" || {
    echo "WARN: Main zarr not found, may not be needed"
}

echo "  Downloading metadata"
aws s3 cp "s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/${CLIP_ID}.json" "${LOCAL_INPUT}/${CLIP_ID}.json" \
    --region "${REGION}" 2>/dev/null || echo "  (no metadata json)"

if [[ "${MULTIVIEW}" == "true" ]]; then
    # Download ALL camera zarrs for multiview
    for cam in "${ALL_CAMERAS[@]}"; do
        ZARR_KEY="ncore-v4/${CLIP_ID}/${CLIP_ID}.ncore4-${cam}.zarr.itar"
        echo "  Downloading camera zarr: ${cam}"
        aws s3 cp "s3://${INPUT_BUCKET}/${ZARR_KEY}" "${LOCAL_INPUT}/${CLIP_ID}.ncore4-${cam}.zarr.itar" \
            --region "${REGION}" || {
            echo "ERROR: Failed to download ${ZARR_KEY}"
            exit 1
        }
    done

    # Also download LiDAR zarr
    LIDAR_ZARR_KEY="ncore-v4/${CLIP_ID}/${CLIP_ID}.ncore4-lidar_top_360fov.zarr.itar"
    echo "  Downloading LiDAR zarr"
    aws s3 cp "s3://${INPUT_BUCKET}/${LIDAR_ZARR_KEY}" "${LOCAL_INPUT}/${CLIP_ID}.ncore4-lidar_top_360fov.zarr.itar" \
        --region "${REGION}" || {
        echo "ERROR: Failed to download LiDAR zarr"
        exit 1
    }
else
    # Single view: only download front camera zarr
    ZARR_KEY="ncore-v4/${CLIP_ID}/${CLIP_ID}.ncore4-${FRONT_CAMERA}.zarr.itar"
    echo "  Downloading camera zarr: ${ZARR_KEY}"
    aws s3 cp "s3://${INPUT_BUCKET}/${ZARR_KEY}" "${LOCAL_INPUT}/${CLIP_ID}.ncore4-${FRONT_CAMERA}.zarr.itar" \
        --region "${REGION}" || {
        echo "ERROR: Failed to download ${ZARR_KEY}"
        exit 1
    }
fi

echo "Download complete"

# ── Run preprocessing ─────────────────────────────────────────────────────
echo "=== Preprocessing (DURATION_SEC=${DURATION_SEC}, MULTIVIEW=${MULTIVIEW}) ==="

# Step 1: Extract front camera at PREPROCESS_FRAMES @ 16fps (always, all modes)
echo "--- Extracting front camera video (${PREPROCESS_FRAMES} frames @ ${FPS}fps) ---"
python /app/preprocess_ncore.py "${CLIP_ID}" \
    --input-dir "${LOCAL_INPUT}" \
    --work-bucket "${WORK_BUCKET}" \
    --region "${REGION}" \
    --camera "${FRONT_CAMERA}" \
    --chunk full \
    --max-frames "${PREPROCESS_FRAMES}" \
    --fps "${FPS}" \
    --width 1280 \
    --height 720

# Step 2: Render LiDAR if multiview
if [[ "${MULTIVIEW}" == "true" ]]; then
    META_FILE="${LOCAL_INPUT}/${CLIP_ID}.json"
    if [[ ! -f "${META_FILE}" ]]; then
        META_FILE=$(find "${LOCAL_INPUT}" -name "*.json" -type f | head -1)
        if [[ -z "${META_FILE}" ]]; then
            echo "ERROR: No metadata JSON found in ${LOCAL_INPUT}"
            exit 1
        fi
    fi

    if [[ "${CHUNKED}" == "true" ]]; then
        # Chunked: render LiDAR for both halves (chunkA + chunkB), 80 frames each
        for HALF_CHUNK in first_half second_half; do
            if [[ "${HALF_CHUNK}" == "first_half" ]]; then
                HALF_PREFIX="chunkA/"
            else
                HALF_PREFIX="chunkB/"
            fi

            echo "--- Rendering LiDAR depth conditions (6 cameras, chunk=${HALF_CHUNK}) ---"
            for cam in "${ALL_CAMERAS[@]}"; do
                VIEW_NAME="${CAMERA_TO_VIEW[${cam}]}"
                LIDAR_OUTPUT="${LOCAL_OUTPUT}/lidar_${VIEW_NAME}_${HALF_CHUNK}.mp4"

                echo "  Rendering LiDAR for ${cam} -> lidar_${VIEW_NAME}.mp4 (chunk=${HALF_CHUNK})"
                python /app/ncore_lidar_render.py \
                    --meta "${META_FILE}" \
                    --output "${LIDAR_OUTPUT}" \
                    --camera "${cam}" \
                    --lidar "lidar_top_360fov" \
                    --width 1024 \
                    --height 576 \
                    --fps "${FPS}" \
                    --frames 80 \
                    --chunk "${HALF_CHUNK}"

                S3_KEY="preprocessed/${CLIP_ID}/${HALF_PREFIX}lidar_${VIEW_NAME}.mp4"
                echo "  Uploading: s3://${WORK_BUCKET}/${S3_KEY}"
                aws s3 cp "${LIDAR_OUTPUT}" "s3://${WORK_BUCKET}/${S3_KEY}" \
                    --region "${REGION}"
            done
        done
        echo "All LiDAR conditions rendered and uploaded for both halves"
    else
        # Non-chunked: render once using all PREPROCESS_FRAMES
        echo "--- Rendering LiDAR depth conditions (6 cameras, non-chunked, ${PREPROCESS_FRAMES} frames) ---"
        for cam in "${ALL_CAMERAS[@]}"; do
            VIEW_NAME="${CAMERA_TO_VIEW[${cam}]}"
            LIDAR_OUTPUT="${LOCAL_OUTPUT}/lidar_${VIEW_NAME}.mp4"

            echo "  Rendering LiDAR for ${cam} -> lidar_${VIEW_NAME}.mp4"
            python /app/ncore_lidar_render.py \
                --meta "${META_FILE}" \
                --output "${LIDAR_OUTPUT}" \
                --camera "${cam}" \
                --lidar "lidar_top_360fov" \
                --width 1024 \
                --height 576 \
                --fps "${FPS}" \
                --frames "${PREPROCESS_FRAMES}"

            S3_KEY="preprocessed/${CLIP_ID}/lidar_${VIEW_NAME}.mp4"
            echo "  Uploading: s3://${WORK_BUCKET}/${S3_KEY}"
            aws s3 cp "${LIDAR_OUTPUT}" "s3://${WORK_BUCKET}/${S3_KEY}" \
                --region "${REGION}"
        done
        echo "All 6 LiDAR conditions rendered and uploaded"
    fi
fi

echo "Preprocessing complete: $(date)"
