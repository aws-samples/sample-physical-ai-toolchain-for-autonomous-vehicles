#!/bin/bash
set -euo pipefail

# ============================================================================
# R2R Concat Entrypoint — Concatenate chunkA + chunkB multiview outputs
# ============================================================================
# After parallel chunk processing, this step:
#   1. Downloads 6 view videos for chunkA + 6 for chunkB from output bucket
#   2. ffmpeg concat each pair -> 6 full-length (10s) videos
#   3. Creates 3x2 tiled composite from the 6 concatenated views
#   4. Uploads final outputs
#
# Expected environment variables:
#   CLIP_ID, WEATHER_VARIANT, WORK_BUCKET, OUTPUT_BUCKET, AWS_DEFAULT_REGION

echo "=== R2R Concat Starting: $(date) ==="
echo "  CLIP_ID: ${CLIP_ID}"
echo "  WEATHER_VARIANT: ${WEATHER_VARIANT}"
echo "  OUTPUT_BUCKET: ${OUTPUT_BUCKET}"

REGION="${AWS_DEFAULT_REGION:-us-east-2}"
LOCAL_DIR="/tmp/concat"
mkdir -p "${LOCAL_DIR}"

VIEWS=("front" "front_left" "front_right" "rear" "rear_left" "rear_right")
PREFIX="${CLIP_ID}/${WEATHER_VARIANT}"

# Note: no idempotency check here — if we need to re-run concat
# (e.g. fps fix), we want it to always execute. SFN redrive handles
# the re-trigger case.
TILE_KEY="${PREFIX}/multiview_${WEATHER_VARIANT}_tile_3x2.mp4"

# Download chunkA + chunkB view videos from output bucket
echo "=== Downloading chunk videos ==="
for view in "${VIEWS[@]}"; do
    for chunk in chunkA chunkB; do
        S3_KEY="${PREFIX}/${chunk}/multiview_${WEATHER_VARIANT}_${view}.mp4"
        LOCAL_FILE="${LOCAL_DIR}/${chunk}_${view}.mp4"
        echo "  Downloading: ${S3_KEY}"
        aws s3 cp "s3://${OUTPUT_BUCKET}/${S3_KEY}" "${LOCAL_FILE}" \
            --region "${REGION}"
    done
done

# Concatenate chunkA + chunkB for each view
echo "=== Concatenating chunks ==="
for view in "${VIEWS[@]}"; do
    CHUNK_A="${LOCAL_DIR}/chunkA_${view}.mp4"
    CHUNK_B="${LOCAL_DIR}/chunkB_${view}.mp4"
    CONCAT_OUT="${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_${view}.mp4"

    # Create concat list file
    CONCAT_LIST="${LOCAL_DIR}/${view}_concat.txt"
    echo "file '${CHUNK_A}'" > "${CONCAT_LIST}"
    echo "file '${CHUNK_B}'" >> "${CONCAT_LIST}"

    echo "  Concatenating ${view}: chunkA + chunkB -> ${CONCAT_OUT}"
    # Two-pass: 1) stream-copy concat (preserves all frames)
    #           2) re-timestamp to 11.4fps via setpts (no frame drops)
    RAW_CONCAT="${LOCAL_DIR}/raw_${view}.mp4"
    ffmpeg -y -v warning \
        -f concat -safe 0 -i "${CONCAT_LIST}" \
        -c copy \
        "${RAW_CONCAT}"
    ffmpeg -y -v warning \
        -i "${RAW_CONCAT}" \
        -vf "setpts=N/(57/5)/TB" \
        -r 57/5 \
        -c:v libx264 -crf 18 -preset fast \
        -pix_fmt yuv420p \
        "${CONCAT_OUT}"
    rm -f "${RAW_CONCAT}"
done

# Create 3x2 tiled composite
# Layout:
#   +----------+----------+----------+
#   | front_L  |  front   | front_R  |
#   +----------+----------+----------+
#   |  rear_L  |   rear   |  rear_R  |
#   +----------+----------+----------+
echo "=== Creating 3x2 tile composite ==="
TILE_OUT="${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_tile_3x2.mp4"

# Get dimensions from first concatenated video
TILE_W=$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_front.mp4")
TILE_H=$(ffprobe -v error -select_streams v:0 -show_entries stream=height -of csv=p=0 "${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_front.mp4")

ffmpeg -y -v warning \
    -i "${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_front_left.mp4" \
    -i "${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_front.mp4" \
    -i "${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_front_right.mp4" \
    -i "${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_rear_left.mp4" \
    -i "${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_rear.mp4" \
    -i "${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_rear_right.mp4" \
    -filter_complex "\
[0:v]scale=${TILE_W}:${TILE_H}[v0];\
[1:v]scale=${TILE_W}:${TILE_H}[v1];\
[2:v]scale=${TILE_W}:${TILE_H}[v2];\
[3:v]scale=${TILE_W}:${TILE_H}[v3];\
[4:v]scale=${TILE_W}:${TILE_H}[v4];\
[5:v]scale=${TILE_W}:${TILE_H}[v5];\
[v0][v1][v2][v3][v4][v5]xstack=inputs=6:layout=\
0_0|${TILE_W}_0|$((TILE_W*2))_0|\
0_${TILE_H}|${TILE_W}_${TILE_H}|$((TILE_W*2))_${TILE_H}[out]" \
    -map "[out]" \
    -r 57/5 \
    -c:v libx264 -crf 18 -preset fast \
    -pix_fmt yuv420p \
    "${TILE_OUT}"

echo "Tile composite created: ${TILE_OUT}"

# Upload all outputs
echo "=== Uploading outputs ==="
for view in "${VIEWS[@]}"; do
    FILE="${LOCAL_DIR}/multiview_${WEATHER_VARIANT}_${view}.mp4"
    S3_KEY="${PREFIX}/multiview_${WEATHER_VARIANT}_${view}.mp4"
    echo "  Uploading: ${S3_KEY}"
    aws s3 cp "${FILE}" "s3://${OUTPUT_BUCKET}/${S3_KEY}" \
        --region "${REGION}"
done

# Upload tile
echo "  Uploading tile: ${TILE_KEY}"
aws s3 cp "${TILE_OUT}" "s3://${OUTPUT_BUCKET}/${TILE_KEY}" \
    --region "${REGION}"

echo "All outputs uploaded to s3://${OUTPUT_BUCKET}/${PREFIX}/"
echo "=== R2R Concat Complete: $(date) ==="
