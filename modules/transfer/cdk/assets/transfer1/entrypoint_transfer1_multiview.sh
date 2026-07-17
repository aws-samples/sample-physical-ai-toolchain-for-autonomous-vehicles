#!/bin/bash
set -euo pipefail

# ============================================================================
# R2R Transfer 1 Multiview Entrypoint
# ============================================================================
# Generates 6-camera synchronized video using Cosmos Transfer 1 multiview.
# Inputs: Transfer 2.5 single-view output (trimmed) + 6 LiDAR depth conditions.
#
# Expected environment variables from ECS task:
#   CLIP_ID, WEATHER_VARIANT, NUM_STEPS, GUIDANCE, SEED, PROMPT
#   WORK_BUCKET, MODELS_BUCKET, OUTPUT_BUCKET, CONFIGS_BUCKET
#   AWS_DEFAULT_REGION

echo "=== R2R Transfer 1 Multiview Starting: $(date) ==="
echo "  CLIP_ID: ${CLIP_ID}"
echo "  WEATHER_VARIANT: ${WEATHER_VARIANT}"
echo "  CHUNK: ${CHUNK:-}"
echo "  NUM_STEPS: ${NUM_STEPS:-35}"
echo "  GUIDANCE: ${GUIDANCE:-5.0}"
echo "  SEED: ${SEED:-42}"
echo "  V2W_MODE: ${V2W_MODE:-false}"
echo "  INITIAL_CONDITION_VIDEO: ${INITIAL_CONDITION_VIDEO:-}"
echo "  NUM_INPUT_FRAMES: ${NUM_INPUT_FRAMES:-1}"

REGION="${AWS_DEFAULT_REGION:-us-east-2}"
CHUNK="${CHUNK:-}"
NUM_STEPS="${NUM_STEPS:-35}"
GUIDANCE="${GUIDANCE:-5.0}"
SEED="${SEED:-42}"
V2W_MODE="${V2W_MODE:-false}"
INITIAL_CONDITION_VIDEO="${INITIAL_CONDITION_VIDEO:-}"
NUM_INPUT_FRAMES="${NUM_INPUT_FRAMES:-1}"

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
    --region "${REGION}" \
    --read-only \
    --allow-other

echo "  Mounting work bucket: s3://${WORK_BUCKET}"
mount-s3 "${WORK_BUCKET}" "${WORK_MOUNT}" \
    --region "${REGION}" \
    --read-only \
    --allow-other

echo "S3 buckets mounted"

# Set HuggingFace environment for tokenizer downloads
export HF_HOME="/tmp/hf-cache"
mkdir -p "${HF_HOME}"

# Fetch HF token from SSM if param name provided
if [[ -n "${HF_TOKEN_PARAM:-}" ]]; then
    export HF_TOKEN=$(aws ssm get-parameter --name "${HF_TOKEN_PARAM}" --with-decryption --query Parameter.Value --output text --region "${REGION}")
    echo "HF token loaded from SSM"
fi

# Apply guardrail bypass patch (idempotent)
echo "=== Applying guardrail bypass patch ==="
python3 /app/patch_guardrail_bypass.py /opt/cosmos-transfer1

# Download weather config for prompt
echo "=== Downloading weather config ==="
CONFIG_FILE="/tmp/${WEATHER_VARIANT}.json"
aws s3 cp "s3://${CONFIGS_BUCKET}/${WEATHER_VARIANT}.json" "${CONFIG_FILE}" \
    --region "${REGION}"

# Extract prompt from config
PROMPT=$(jq -r '.prompt // empty' "${CONFIG_FILE}")
if [[ -z "${PROMPT}" ]]; then
    PROMPT="A photorealistic driving scene in ${WEATHER_VARIANT} weather conditions."
    echo "  Using default prompt: ${PROMPT}"
else
    echo "  Prompt from config: ${PROMPT}"
fi

# Verify view condition video exists (Transfer 2.5 output, trimmed to 57f)
if [[ -n "${CHUNK}" ]]; then
    VIEW_CONDITION="${WORK_MOUNT}/preprocessed/${CLIP_ID}/${WEATHER_VARIANT}/${CHUNK}/view_condition_trimmed.mp4"
else
    VIEW_CONDITION="${WORK_MOUNT}/preprocessed/${CLIP_ID}/${WEATHER_VARIANT}/view_condition_trimmed.mp4"
fi
if [[ ! -f "${VIEW_CONDITION}" ]]; then
    echo "ERROR: View condition video not found: ${VIEW_CONDITION}"
    exit 1
fi
echo "Found view condition: ${VIEW_CONDITION}"

# Verify LiDAR condition videos exist
if [[ -n "${CHUNK}" ]]; then
    LIDAR_DIR="${WORK_MOUNT}/preprocessed/${CLIP_ID}/${CHUNK}"
else
    LIDAR_DIR="${WORK_MOUNT}/preprocessed/${CLIP_ID}"
fi
LIDAR_VIEWS=("front" "front_left" "front_right" "rear" "rear_left" "rear_right")
for view in "${LIDAR_VIEWS[@]}"; do
    LIDAR_FILE="${LIDAR_DIR}/lidar_${view}.mp4"
    if [[ ! -f "${LIDAR_FILE}" ]]; then
        echo "ERROR: LiDAR condition not found: ${LIDAR_FILE}"
        exit 1
    fi
done
echo "All 6 LiDAR condition videos found"

# Download initial condition video for V2W mode
CONDITION_VIDEO_LOCAL=""
if [[ -n "${INITIAL_CONDITION_VIDEO}" ]]; then
    echo "=== Downloading initial condition video for V2W mode ==="
    CONDITION_VIDEO_LOCAL="/tmp/condition_video.mp4"
    aws s3 cp "${INITIAL_CONDITION_VIDEO}" "${CONDITION_VIDEO_LOCAL}" --region "${REGION}"
    echo "  Downloaded: ${INITIAL_CONDITION_VIDEO} -> ${CONDITION_VIDEO_LOCAL}"
fi

# Select controlnet checkpoint based on mode
if [[ "${V2W_MODE}" == "true" ]]; then
    CONTROLNET_CKPT="nvidia/Cosmos-Transfer1-7B-Sample-AV-Single2MultiView/v2w_lidar_control.pt"
    echo "  Using V2W controlnet: ${CONTROLNET_CKPT}"
else
    CONTROLNET_CKPT="nvidia/Cosmos-Transfer1-7B-Sample-AV-Single2MultiView/t2w_lidar_control.pt"
    echo "  Using T2W controlnet: ${CONTROLNET_CKPT}"
fi

# Build controlnet_specs.json
# Key must be 'lidar' (not camera names). Paths are Docker-internal.
echo "=== Building controlnet specs ==="
SPEC_FILE="/tmp/controlnet_specs.json"
cat > "${SPEC_FILE}" <<EOF
{
    "lidar": {
        "control_weight": 0,
        "input_control": [
            "${LIDAR_DIR}/lidar_front.mp4",
            "${LIDAR_DIR}/lidar_front_left.mp4",
            "${LIDAR_DIR}/lidar_front_right.mp4",
            "${LIDAR_DIR}/lidar_rear.mp4",
            "${LIDAR_DIR}/lidar_rear_left.mp4",
            "${LIDAR_DIR}/lidar_rear_right.mp4"
        ],
        "ckpt_path": "${CONTROLNET_CKPT}"
    }
}
EOF

echo "Spec file:"
cat "${SPEC_FILE}" | jq .

# Run Transfer 1 multiview inference
echo "=== Running Transfer 1 Multiview Inference ==="
echo "  Steps: ${NUM_STEPS}, Guidance: ${GUIDANCE}, Seed: ${SEED}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

cd /opt/cosmos-transfer1

V2W_ARGS=""
if [[ -n "${CONDITION_VIDEO_LOCAL}" ]]; then
    V2W_ARGS="--initial_condition_video ${CONDITION_VIDEO_LOCAL} --num_input_frames ${NUM_INPUT_FRAMES}"
    echo "  V2W args: ${V2W_ARGS}"
fi

python3 cosmos_transfer1/diffusion/inference/transfer_multiview.py \
    --checkpoint_dir "${MODELS_MOUNT}" \
    --controlnet_specs "${SPEC_FILE}" \
    --video_save_folder "${OUTPUT_DIR}" \
    --video_save_name "multiview_${WEATHER_VARIANT}" \
    --view_condition_video "${VIEW_CONDITION}" \
    --prompt "${PROMPT}" \
    --num_steps "${NUM_STEPS}" \
    --guidance "${GUIDANCE}" \
    --seed "${SEED}" \
    --disable_guardrail \
    --offload_diffusion_transformer \
    --offload_text_encoder_model \
    ${V2W_ARGS}

echo "Inference complete"

# Split multiview output into individual views + create tile
echo "=== Post-processing: Split + Tile ==="
MULTIVIEW_OUTPUT="${OUTPUT_DIR}/multiview_${WEATHER_VARIANT}.mp4"
if [[ -f "${MULTIVIEW_OUTPUT}" ]]; then
python3 /app/split_and_tile_multiview.py \
        "${MULTIVIEW_OUTPUT}" \
        --output-dir "${OUTPUT_DIR}" \
        --prefix "multiview_${WEATHER_VARIANT}"
    echo "Split + tile complete"
else
    echo "WARNING: Expected multiview output not found: ${MULTIVIEW_OUTPUT}"
    echo "Available files in output dir:"
    ls -la "${OUTPUT_DIR}/"
fi

# Upload all outputs to S3
echo "=== Uploading outputs to S3 ==="
if [[ -n "${CHUNK}" ]]; then
    S3_PREFIX="${CLIP_ID}/${WEATHER_VARIANT}/${CHUNK}"
else
    S3_PREFIX="${CLIP_ID}/${WEATHER_VARIANT}"
fi

for file in "${OUTPUT_DIR}"/*; do
    if [[ -f "${file}" ]]; then
        filename=$(basename "${file}")
        s3_key="${S3_PREFIX}/${filename}"
        echo "  Uploading: ${filename} -> s3://${OUTPUT_BUCKET}/${s3_key}"
        aws s3 cp "${file}" "s3://${OUTPUT_BUCKET}/${s3_key}" \
            --region "${REGION}"
    fi
done

echo "All outputs uploaded to s3://${OUTPUT_BUCKET}/${S3_PREFIX}"
echo "=== R2R Transfer 1 Multiview Complete: $(date) ==="
