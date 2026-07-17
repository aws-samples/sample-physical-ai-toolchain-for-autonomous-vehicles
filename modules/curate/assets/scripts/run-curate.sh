#!/bin/bash
# =============================================================================
# Cosmos-Curate Pipeline Runner (v2.0.0)
#
# Runs ON the ASG instance via SSM RunCommand. Called by the Step Functions
# pipeline (idp-curate-pipeline) after scale-up and instance readiness check.
#
# With a custom AMI (built by Image Builder):
#   - Docker image in /var/lib/docker (EBS default storage)
#   - Scripts at /opt/curate-scripts/ (EBS)
#   - Models synced from S3 at boot (~30s via aws s3 sync)
#
# On a base DLAMI (fallback): builds Docker image on the fly.
#
# Expected environment variables (set by SSM RunCommand from Lambda):
#   DATASET_BUCKET  — S3 source bucket with downloaded sensor data
#   OUTPUT_BUCKET   — S3 output bucket for curate results
#   REGION          — AWS region
#   CHUNK_START     — Starting chunk index (integer)
#   CHUNK_END       — Ending chunk index (integer)
#   SENSORS         — Sensor subset ("all", "minimal", or CSV)
#   LIMIT           — Clip limit (0 = unlimited)
#   HF_TOKEN_PARAM  — SSM parameter path for HuggingFace token
#   MODELS_BUCKET   — S3 bucket name for pre-downloaded models
#   CAPTIONING_ALGO — Captioning algorithm (default: cosmos_r2)
#   EMBEDDING_ALGO  — Embedding algorithm (default: cosmos-embed1-336p)
#   SPLITTING_ALGO  — Splitting algorithm (default: fixed-stride)
# =============================================================================

set -euo pipefail

# ── Constants / defaults ──────────────────────────────────────────────────────
DOCKER_IMAGE='cosmos-curate:1.0.0'
CAPTIONING_ALGO=${CAPTIONING_ALGO:-cosmos_r2}
EMBEDDING_ALGO=${EMBEDDING_ALGO:-cosmos-embed1-336p}
SPLITTING_ALGO=${SPLITTING_ALGO:-fixed-stride}
# Curate processes ONLY the front camera for embeddings/captions/clips.
# Full sensor set (all cameras, lidar) stays in S3 for NCore to consume.
CURATE_CAMERA=${CURATE_CAMERA:-camera_front_wide_120fov}


# Create log dir
mkdir -p /opt/dlami/nvme/logs 2>/dev/null || mkdir -p /tmp/curate-logs
LOG_DIR="/opt/dlami/nvme/logs"
[ -d "$LOG_DIR" ] || LOG_DIR="/tmp/curate-logs"
LOG_FILE="${LOG_DIR}/run-curate-$(date -u +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=========================================="
echo "Cosmos-Curate Pipeline — $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "  DATASET_BUCKET=$DATASET_BUCKET"
echo "  OUTPUT_BUCKET=$OUTPUT_BUCKET"
echo "  CHUNK_START=$CHUNK_START CHUNK_END=$CHUNK_END"
echo "  SENSORS=$SENSORS LIMIT=$LIMIT"
echo "  REGION=$REGION"
echo "=========================================="

# =============================================================================
# STEP 1: Verify Docker image + models
# =============================================================================
echo "[1/6] Checking Docker image and models..."

if docker image inspect "$DOCKER_IMAGE" &>/dev/null; then
    echo "[1/6] Docker image $DOCKER_IMAGE found."
else
    echo "FATAL: Docker image '$DOCKER_IMAGE' not found." >&2
    echo "This instance is NOT running the custom pre-baked AMI." >&2
    echo "The curate pipeline requires the Image Builder AMI with cosmos-curate pre-installed." >&2
    echo "Run: aws imagebuilder start-image-pipeline-execution ..." >&2
    echo "Then redeploy: ./deploy.sh deploy curate" >&2
    exit 1
fi

MODELS_DIR="/opt/dlami/nvme/models"
mkdir -p "$MODELS_DIR"

# =============================================================================
# STEP 2: Sync raw data from S3 → NVMe
# =============================================================================
echo "[2/6] Checking for download-complete marker..."
if ! aws s3api head-object --bucket "${DATASET_BUCKET}" --key "markers/download-complete.json" --region "${REGION}" &>/dev/null; then
    echo "WARNING: download-complete.json not found. Proceeding anyway (data may be incomplete)."
fi

echo "[2/6] Syncing raw data from s3://${DATASET_BUCKET}/ → /opt/dlami/nvme/av-raw/"
mkdir -p /opt/dlami/nvme/av-raw
# Build include patterns for only the requested chunks
INCLUDE_ARGS=""
for c in $(seq $CHUNK_START $CHUNK_END); do
    CHUNK_TAG=$(printf "chunk_%04d" $c)
    INCLUDE_ARGS="$INCLUDE_ARGS --include \"*${CHUNK_TAG}*\""
done

# Also include non-chunked files (metadata, clip_index, features)
echo "[2/6] Syncing raw data (chunks ${CHUNK_START}-${CHUNK_END} only)..."
eval aws s3 sync \
    "s3://${DATASET_BUCKET}/" \
    /opt/dlami/nvme/av-raw/ \
    --region "${REGION}" \
    --exclude "*" \
    $INCLUDE_ARGS \
    --include "clip_index.parquet" \
    --include "features.csv" \
    --include "metadata/*" \
    --exclude "markers/*" \
    --no-progress
echo "[2/6] Raw data synced (chunks ${CHUNK_START}-${CHUNK_END})."

# =============================================================================
# STEP 3: Configure HF token from SSM
# =============================================================================
echo "[3/6] Configuring HF token..."
HF_TOKEN=$(aws ssm get-parameter \
    --name "$HF_TOKEN_PARAM" \
    --with-decryption \
    --query Parameter.Value \
    --output text \
    --region "${REGION}")

mkdir -p /opt/dlami/nvme/cosmos_curate_config
cat > /opt/dlami/nvme/cosmos_curate_config/cosmos_curate.yaml << YAML
huggingface:
  api_key: ${HF_TOKEN}
YAML
echo "[3/6] HF token configured."

# =============================================================================
# STEP 3b: Sync models from S3
# =============================================================================
echo "[3b] Syncing models from S3 (s3://${MODELS_BUCKET}/)..."
aws s3 sync "s3://${MODELS_BUCKET}/" "$MODELS_DIR/" --region "$REGION" --no-progress
echo "[3b] Models synced: $(du -sh "$MODELS_DIR" 2>/dev/null | cut -f1)"

# =============================================================================
# STEP 4: Verify Docker image (no more fallback build — AMI must be pre-baked)
# =============================================================================
echo "[4/6] Verifying Docker image is available..."
if ! docker image inspect "$DOCKER_IMAGE" &>/dev/null; then
    echo "FATAL: Docker image '$DOCKER_IMAGE' disappeared after initial check." >&2
    exit 1
fi
echo "[4/6] Docker image verified: $DOCKER_IMAGE"

# =============================================================================
# STEP 5: Per-chunk processing loop
#   For each chunk: extract → run pipeline → upload to per-chunk prefix
# =============================================================================
LIMIT_ARG=""
if [ "${LIMIT}" -gt 0 ] 2>/dev/null; then
    LIMIT_ARG="--limit ${LIMIT}"
fi

TOTAL_CLIP_COUNT=0

for CHUNK in $(seq $CHUNK_START $CHUNK_END); do
    CHUNK_STR=$(printf 'chunk_%04d' $CHUNK)
    echo "=========================================="
    echo "[5] BEGIN ${CHUNK_STR} — $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "=========================================="

    # ── 5a. Extract: only this chunk's zips ────────────────────────────────
    echo "[5a] Extracting ${CHUNK_STR} zips..."
    rm -rf /opt/dlami/nvme/av-data/
    mkdir -p /opt/dlami/nvme/av-data

    EXTRACT_COUNT=0
    for zipfile in /opt/dlami/nvme/av-raw/camera/${CURATE_CAMERA}/*.${CHUNK_STR}.zip; do
        [ -f "$zipfile" ] || continue
        BASENAME=$(basename "$zipfile" .zip)
        echo "  Extracting: $BASENAME"
        unzip -o -q "$zipfile" '*.mp4' -d /opt/dlami/nvme/av-data/
        EXTRACT_COUNT=$((EXTRACT_COUNT + 1))
    done

    MP4_COUNT=$(find /opt/dlami/nvme/av-data -name "*.mp4" 2>/dev/null | wc -l)
    echo "[5a] Extracted ${EXTRACT_COUNT} zips → ${MP4_COUNT} MP4 clips for ${CHUNK_STR}."

    if [ "$MP4_COUNT" -eq 0 ]; then
        echo "WARNING: No MP4 files for ${CHUNK_STR} — skipping."
        continue
    fi

    # ── 5b. Run pipeline on this chunk ─────────────────────────────────────
    echo "[5b] Running Cosmos-Curate pipeline for ${CHUNK_STR}..."
    rm -rf /opt/dlami/nvme/av-curate-output/
    mkdir -p /opt/dlami/nvme/av-curate-output

    docker run --rm --gpus all --shm-size=16g \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -e VLLM_GPU_MEMORY_UTILIZATION=0.80 \
      -v /opt/dlami/nvme:/opt/dlami/nvme \
      -v /opt/dlami/nvme/cosmos_curate_config:/cosmos_curate/config \
      -v "${MODELS_DIR}":/config/models \
      $DOCKER_IMAGE \
      pixi run python -m cosmos_curate.pipelines.video.run_pipeline split \
        --input-video-path /opt/dlami/nvme/av-data/ \
        --output-clip-path /opt/dlami/nvme/av-curate-output/ \
        --splitting-algorithm "$SPLITTING_ALGO" \
        --embedding-algorithm "$EMBEDDING_ALGO" \
        --captioning-algorithm "$CAPTIONING_ALGO" \
        --captioning-prompt-variant av \
        --captioning-window 256 \
        $LIMIT_ARG \
        --verbose

    echo "[5b] Pipeline complete for ${CHUNK_STR}."

    # ── 5b2. Fix moov atom for web streaming ─────────────────────────────
    # cosmos-curate outputs mp4 with moov at EOF — browsers can't stream them.
    # qt-faststart (ffmpeg -movflags +faststart) moves moov to front without re-encoding.
    if ! command -v ffmpeg &>/dev/null; then
        echo "[5b2] Installing ffmpeg..."
        apt-get update -qq && apt-get install -y -qq ffmpeg 2>/dev/null
        if ! command -v ffmpeg &>/dev/null; then
            echo "[5b2] ERROR: ffmpeg install failed — clips will not be web-streamable"
        fi
    fi
    echo "[5b2] Fixing moov atom position for web playback..."
    FIXED=0
    for mp4 in /opt/dlami/nvme/av-curate-output/clips/*.mp4; do
        [ -f "$mp4" ] || continue
        TMPFILE="${mp4%.mp4}_faststart.mp4"
        ffmpeg -y -i "$mp4" -c copy -movflags +faststart "$TMPFILE" -loglevel error 2>/dev/null && \
            mv "$TMPFILE" "$mp4" && FIXED=$((FIXED + 1))
    done
    echo "[5b2] Fixed moov atom on ${FIXED} clips."

    # ── 5b3. Enrich metadata with ncore_convertible ─────────────────────────
    # Checks feature_presence.parquet for offline calibration and tags each
    # clip's metadata JSON with ncore_convertible=true/false + source_clip_id.
    echo "[5b3] Enriching metadata with ncore_convertible..."
    # Ensure pyarrow is available (not in base DLAMI Python, only inside Docker)
    python3 -c 'import pyarrow' 2>/dev/null || pip3 install --quiet pyarrow
    python3 /opt/curate-scripts/enrich_metadata.py \
        /opt/dlami/nvme/av-raw \
        /opt/dlami/nvme/av-curate-output
    echo "[5b3] Metadata enrichment complete."

    # ── 5b4. Convert pickle embeddings to numpy (.npy) format ────────────────
    # cosmos-curate outputs embeddings as .pickle files. Convert to .npy for
    # safe deserialization (no arbitrary code execution). Per ARCC BSC12.
    #
    # FAIL-LOUD: a silent no-op here leaves raw .pickle in S3, the AOSS ingest
    # Lambda (which reads .npy only) finds 0 clips, and FiftyOne stays empty
    # while the pipeline still reports success. Guard against that:
    #   - target the EXACT embedding dir (cosmos-curate v1.4.0 also emits a
    #     sibling '<algo>_parquet' dir with no .pickle — never pick that up)
    #   - require numpy to import (no silent pip fallback)
    #   - assert every .pickle converted and none remain
    echo "[5b4] Converting .pickle embeddings to .npy format..."
    # numpy runs on the base DLAMI host Python (outside Docker). Must be present.
    python3 -c 'import numpy' 2>/dev/null || pip3 install --quiet numpy
    python3 -c 'import numpy' || { echo "[5b4] FATAL: numpy unavailable on host Python" >&2; exit 1; }
    EMBEDDING_ALGO_DIR="${EMBEDDING_ALGO//-/_}" python3 <<'PYEOF'
import os, pickle, numpy as np, pathlib, sys

BASE = pathlib.Path('/opt/dlami/nvme/av-curate-output')
algo_dir = os.environ.get('EMBEDDING_ALGO_DIR', '')

# Resolve the embedding dir precisely: prefer the algo-named dir, else the
# 'ce1_embd*' dir that actually holds .pickle files. Explicitly exclude the
# '*_parquet' sibling, which contains parquet copies and zero .pickle.
candidates = []
if algo_dir:
    candidates.append(BASE / algo_dir)
candidates += sorted(
    d for d in BASE.glob('ce1_embd*')
    if d.is_dir() and not d.name.endswith('_parquet')
)
embd_dir = next((d for d in candidates if d.exists()), None)
if embd_dir is None:
    print("[5b4] FATAL: no embedding directory found under", BASE, file=sys.stderr)
    sys.exit(1)

pickles = sorted(embd_dir.glob('*.pickle'))
if not pickles:
    # No .pickle could mean already-converted (.npy present) or a real miss.
    npys = list(embd_dir.glob('*.npy'))
    if npys:
        print(f"[5b4] {len(npys)} .npy already present in {embd_dir}; nothing to convert")
        sys.exit(0)
    print(f"[5b4] FATAL: no .pickle and no .npy embeddings in {embd_dir}", file=sys.stderr)
    sys.exit(1)

converted = 0
for pkl_file in pickles:
    with open(pkl_file, 'rb') as f:
        arr = pickle.loads(f.read())
    np.save(pkl_file.with_suffix('.npy'), np.asarray(arr))
    pkl_file.unlink()
    converted += 1

remaining = list(embd_dir.glob('*.pickle'))
if converted != len(pickles) or remaining:
    print(f"[5b4] FATAL: converted {converted}/{len(pickles)}, {len(remaining)} .pickle remain in {embd_dir}", file=sys.stderr)
    sys.exit(1)

print(f"[5b4] Converted {converted} embeddings from .pickle to .npy in {embd_dir}")
PYEOF
    echo "[5b4] Embedding format conversion complete."

    # ── 5c. Upload to per-chunk S3 prefix ──────────────────────────────────
    CLIP_COUNT=$(find /opt/dlami/nvme/av-curate-output -name "*.mp4" 2>/dev/null | wc -l)
    TOTAL_CLIP_COUNT=$((TOTAL_CLIP_COUNT + CLIP_COUNT))

    echo "[5c] Uploading ${CHUNK_STR} output to s3://${OUTPUT_BUCKET}/av-curate-output/${CHUNK_STR}/"
    aws s3 sync /opt/dlami/nvme/av-curate-output/ \
        "s3://${OUTPUT_BUCKET}/av-curate-output/${CHUNK_STR}/" \
        --region "${REGION}" \
        --delete \
        --no-progress

    echo "[5c] Writing summary.json for ${CHUNK_STR} (${CLIP_COUNT} clips)..."
    aws s3 cp - "s3://${OUTPUT_BUCKET}/av-curate-output/${CHUNK_STR}/summary.json" \
        --content-type application/json \
        --region "${REGION}" <<JSON
{
  "status": "DONE",
  "chunk": "${CHUNK_STR}",
  "sensors": "${SENSORS}",
  "clip_count": ${CLIP_COUNT},
  "ts_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

    echo "=========================================="
    echo "[5d] DONE ${CHUNK_STR} — ${CLIP_COUNT} clips — $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "=========================================="
done

# =============================================================================
# STEP 6: Done
# =============================================================================
echo "=========================================="
echo "[6] All chunks complete! $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "  Chunks: ${CHUNK_START}–${CHUNK_END}"
echo "  Total clips: ${TOTAL_CLIP_COUNT}"
echo "  Output: s3://${OUTPUT_BUCKET}/av-curate-output/chunk_NNNN/"
echo "=========================================="
