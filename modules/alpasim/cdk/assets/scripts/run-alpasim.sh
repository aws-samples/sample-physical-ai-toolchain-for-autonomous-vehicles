#!/bin/bash
# =============================================================================
# run-alpasim.sh — AlpaSim multi-policy simulation runner
# =============================================================================
#
# Usage:
#   ./run-alpasim.sh                        # list available local USDZs
#   ./run-alpasim.sh --list                 # same
#   ./run-alpasim.sh --sync                 # pull fresh USDZs from S3 (then list)
#   ./run-alpasim.sh <scene_id>             # AR1 (default policy — primary VLA)
#   ./run-alpasim.sh <scene_id> --ar1       # Alpamayo-R1-10B (explicit)
#   ./run-alpasim.sh <scene_id> --a15       # Alpamayo-1.5-10B (reasoning/CoC output)
#   ./run-alpasim.sh <scene_id> --sync           # sync from S3 first, then run
#   ./run-alpasim.sh <scene_id> --a15 --exclude-objects 107,106
#                                               # remove cars 107+106 (novel scenario)
#   ./run-alpasim.sh <scene_id> --a15 --cfg      # enable Classifier-Free Guidance nav
#   ./run-alpasim.sh <scene_id> --a15 --fixer    # enable Fixer neural enhancer
#   ./run-alpasim.sh <scene_id> --a15 --fixer --fixer-replicas 2
#                                               # 2 Fixer replicas (need 2 spare GPUs)
#
# --exclude-objects <id[,id...]>
#   Comma-separated list of traffic object IDs to hide from simulation.
#   Objects are removed visually (NRE-GA) AND from TrafficSim trajectories.
#   IDs come from: get_available_trajectories gRPC, or NuRec AssetHarvester metadata.
#   Corresponds to AlpaSim's SimulationConfig.excluded_object_ids field.
#   NOTE: Internally uses Hydra '+' prefix (field not in base YAML, added by patch).
#
# Scene ID = USDZ filename without the .usdz extension. Examples:
#   scene1                                  # → ~/...all-usdzs/scene1.usdz
#   05bb8212-63e1-40a8-b4fc-3142c0e94646   # → ...all-usdzs/05bb8212-....usdz
#   clipgt-05bb8212-...                     # clipgt- prefix is stripped automatically
#
# S3 scene source (AlpaSim-owned — NOT NuRec, NOT HuggingFace):
#   Input bucket : SSM ${SSM_PREFIX}/input-bucket → s3://alpasim-input-<acct>-<region>/
#   Structure    : mirrors NuRec output — pai_<id>/usdz/ + pai_<id>/assets/ per scene
#   To populate  : aws s3 sync s3://nurec-output-<acct>-<region>/ \
#                    s3://alpasim-input-<acct>-<region>/ \
#                    --exclude "training/*" --region <region>
#                  (excludes top-level training/ dump; keeps usdz + harvested assets)
#
# Output:
#   ~/alpasim-runs/<timestamp>/             # all outputs per run
#   ~/alpasim-runs/<timestamp>/videos/      # mp4 videos
#   ~/alpasim-runs/<timestamp>/metrics/     # parquet metrics
#   ~/alpasim-runs/<timestamp>/report.json  # aggregated metrics
# =============================================================================
set -euo pipefail

export HOME="${HOME:-/home/ubuntu}"
export PATH="$HOME/.local/bin:$PATH"
ALPASIM_DIR="$HOME/alpasim"
USDZ_DIR="$ALPASIM_DIR/data/nre-artifacts/all-usdzs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
DATE_PART=$(date +%Y-%m-%d)
TIME_PART=$(date +%H%M%S)
# RUN_DIR is set later, after SCENE_ID and POLICY are resolved.

# ── Sync USDZs from AlpaSim input bucket ──
# Input bucket mirrors NuRec output structure: pai_<id>/usdz/repackaged.usdz + pai_<id>/assets/
# This function pulls only the USDZs for local simulation runs (flattened to <scene_id>.usdz).
# Harvested assets (PLY) remain in S3 and are accessed via gRPC during scenario editing.
#
# To populate the input bucket from NuRec (run once after each NuRec pipeline run):
#   aws s3 sync s3://nurec-output-<acct>-<region>/ \
#               s3://alpasim-input-<acct>-<region>/ \
#               --exclude "training/*" --region <region>
sync_scenes() {
  local REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-us-east-2}}"
  local INPUT_BUCKET
  INPUT_BUCKET=$(aws ssm get-parameter \
    --name ${SSM_PREFIX:-/idp/alpasim}/input-bucket \
    --region "$REGION" \
    --query Parameter.Value \
    --output text 2>/dev/null || echo "")

  if [ -z "$INPUT_BUCKET" ]; then
    echo "ERROR: SSM ${SSM_PREFIX:-/idp/alpasim}/input-bucket not set — has the CDK stack been deployed?"
    exit 1
  fi

  mkdir -p "$USDZ_DIR"
  echo "Syncing USDZs from s3://${INPUT_BUCKET} ..."

  # Enumerate scene IDs (top-level pai_* prefixes), pull repackaged.usdz for each.
  # Flattens to <scene_id>.usdz locally — the format AlpaSim wizard expects.
  local scenes
  scenes=$(aws s3 ls "s3://${INPUT_BUCKET}/" --region "$REGION" \
    | awk '/PRE pai_/ {gsub(/\/$/, "", $2); print $2}')

  if [ -z "$scenes" ]; then
    echo "WARNING: no pai_* scene dirs found in s3://${INPUT_BUCKET}/"
    echo "  Populate with: aws s3 sync s3://nurec-output-<acct>-<region>/ s3://${INPUT_BUCKET}/ --exclude 'training/*' --region $REGION"
    return 1
  fi

  local count=0
  for scene in $scenes; do
    local src="s3://${INPUT_BUCKET}/${scene}/usdz/repackaged.usdz"
    local dst="${USDZ_DIR}/${scene}.usdz"
    if aws s3 cp "$src" "$dst" --region "$REGION" 2>/dev/null; then
      echo "  ✓ ${scene}"
      count=$((count + 1))
    else
      echo "  ✗ ${scene} — repackaged.usdz not found, skipping"
    fi
  done

  echo "Sync complete: ${count} scene(s). Local scenes:"
  list_scenes
}

# ── List available USDZs ──
list_scenes() {
  echo "Available local USDZs:"
  echo "--------------------------------------"
  if [ -d "$USDZ_DIR" ] && ls "$USDZ_DIR"/*.usdz &>/dev/null 2>&1; then
    local i=1
    for f in "$USDZ_DIR"/*.usdz; do
      local name size
      name=$(basename "$f" .usdz)
      size=$(du -h "$f" | cut -f1)
      printf "  %2d) %-30s %s\n" "$i" "$name" "$size"
      i=$((i + 1))
    done
  else
    echo "  (no .usdz files found in $USDZ_DIR)"
    echo "  Run: ~/run-alpasim.sh --sync   (pulls from s3://alpasim-input-<acct>/pai_*/usdz/repackaged.usdz)"
  fi
  echo "--------------------------------------"
}

# ── Handle --list / --sync / no-args ──
if [[ "${1:-}" == "--list" ]] || [[ -z "${1:-}" ]]; then
  echo ""
  list_scenes
  echo ""
  echo "Usage: $0 <scene_name_or_uuid> [--vavam|--ar1|--a15|--manual] [--sync] [--cfg] [--exclude-objects <id[,id]>] [--swap-assets <orig:repl[,orig:repl]>] [--fixer [--fixer-replicas N]] [--sim-duration <secs|-1>]"
  echo "       $0 scene1 --ar1"
  echo "       $0 pai_1bf89dc9-... --a15 --exclude-objects 107,106"
  echo "       $0 pai_b1ef2170-... --a15 --swap-assets 4:12 --cfg"
  exit 0
fi

if [[ "${1:-}" == "--sync" ]]; then
  sync_scenes
  echo ""
  list_scenes
  exit 0
fi

# ── Parse args ──
SCENE_ARG="${1#clipgt-}"    # strip clipgt- prefix if present
POLICY="ar1"              # default — AR1 is the primary VLA (A15 for reasoning/CoC)
DO_SYNC=false
EXCLUDE_OBJECTS=""          # comma-separated object IDs to hide from simulation
SWAP_ASSETS=""              # asset replacement pairs: "orig:repl,orig:repl"
CFG_ENABLED=false            # Enable Classifier-Free Guidance for A15 nav
CFG_WEIGHT=""               # Optional CFG guidance weight override
DIFFUSION_TEMP=""           # Optional diffusion temperature override (default 0.6)
TRAJ_OPTIMIZER=""           # Trajectory optimizer override (empty = default)
NAV_TEXT=""                  # Navigation instruction for A15 (e.g. "Turn left in 40m")
CONTROL_HZ=""               # Control/replanning frequency override (e.g. 2, 5, 10)
SIM_DURATION=0               # 0=scene length, >0=seconds, -1=infinite
SUITE_FILE=""                  # --suite <file>: one scene_id per line (multi-scene mode)
FIXER_ENABLED=false          # Enable Fixer neural enhancer sidecar
FIXER_REPLICAS=1             # Number of Fixer replicas (each needs ~10GB VRAM)
FIXER_BASE_PORT=50060        # gRPC port for first Fixer replica
GPU_OFFSET=0                 # Shift all GPU indices by N (for parallel stacks)
BASEPORT=''                  # wizard.baseport override (default: wizard uses 6000)
MANUAL_PORT_OVERRIDE=''      # Override manual driver web port (default 8081)
RUN_DIR_SUFFIX=''            # Append to RUN_DIR name (unique per stack)

i=2
while [ "$i" -le "$#" ]; do
  arg="${!i}"
  case "$arg" in
    --ar1)   POLICY="ar1" ;;
    --a15)   POLICY="a15" ;;
    --vavam)  POLICY="vavam" ;;
    --manual) POLICY="manual" ;;
    --sync)   DO_SYNC=true ;;
    --exclude-objects)
      i=$((i + 1))
      EXCLUDE_OBJECTS="${!i}"
      ;;
    --exclude-objects=*)
      EXCLUDE_OBJECTS="${arg#--exclude-objects=}"
      ;;
    --swap-assets)
      i=$((i + 1))
      SWAP_ASSETS="${!i}"
      ;;
    --swap-assets=*)
      SWAP_ASSETS="${arg#--swap-assets=}"
      ;;
    --cfg) CFG_ENABLED=true ;;
    --cfg-weight)
      i=$((i + 1))
      CFG_WEIGHT="${!i}"
      ;;
    --cfg-weight=*)
      CFG_WEIGHT="${arg#*=}"
      ;;
    --diffusion-temp)
      i=$((i + 1))
      DIFFUSION_TEMP="${!i}"
      ;;
    --diffusion-temp=*)
      DIFFUSION_TEMP="${arg#*=}"
      ;;
    --nav-text)
      i=$((i + 1))
      NAV_TEXT="${!i}"
      ;;
    --nav-text=*)
      NAV_TEXT="${arg#*=}"
      ;;
    --control-hz)
      i=$((i + 1))
      CONTROL_HZ="${!i}"
      ;;
    --control-hz=*)
      CONTROL_HZ="${arg#--control-hz=}"
      ;;
    --fixer) FIXER_ENABLED=true ;;
    --fixer-replicas)
      i=$((i + 1))
      FIXER_REPLICAS="${!i}"
      FIXER_ENABLED=true
      ;;
    --fixer-replicas=*)
      FIXER_REPLICAS="${arg#--fixer-replicas=}"
      FIXER_ENABLED=true
      ;;
    --suite)
      i=$((i + 1))
      SUITE_FILE="${!i}"
      ;;
    --suite=*)
      SUITE_FILE="${arg#--suite=}"
      ;;
    --no-traj-optimizer) TRAJ_OPTIMIZER=false ;;
    --gpu-offset)
      i=$((i + 1))
      GPU_OFFSET="${!i}"
      ;;
    --gpu-offset=*)
      GPU_OFFSET="${arg#--gpu-offset=}"
      ;;
    --baseport)
      i=$((i + 1))
      BASEPORT="${!i}"
      ;;
    --baseport=*)
      BASEPORT="${arg#--baseport=}"
      ;;
    --manual-port)
      i=$((i + 1))
      MANUAL_PORT_OVERRIDE="${!i}"
      ;;
    --manual-port=*)
      MANUAL_PORT_OVERRIDE="${arg#--manual-port=}"
      ;;
    --run-dir-suffix)
      i=$((i + 1))
      RUN_DIR_SUFFIX="${!i}"
      ;;
    --run-dir-suffix=*)
      RUN_DIR_SUFFIX="${arg#--run-dir-suffix=}"
      ;;
    --sim-duration)
      i=$((i + 1))
      SIM_DURATION="${!i}"
      ;;
    --sim-duration=*)
      SIM_DURATION="${arg#--sim-duration=}"
      ;;
    *) echo "Unknown flag: $arg. Use --vavam, --ar1, --a15, --manual, --sync, --cfg, --cfg-weight, --diffusion-temp, --no-traj-optimizer, --exclude-objects, --swap-assets, --fixer, --fixer-replicas, --nav-text, --control-hz, --sim-duration, --suite, --gpu-offset, --baseport, --manual-port, --run-dir-suffix" && exit 1 ;;
  esac
  i=$((i + 1))
done

# ── Optional S3 sync before run ──
if [ "$DO_SYNC" = true ]; then
  sync_scenes
  echo ""
fi

# ── Resolve scene to local USDZ path ──
SCENE_USDZ=""
if [ -f "$USDZ_DIR/${SCENE_ARG}.usdz" ]; then
  SCENE_USDZ="$USDZ_DIR/${SCENE_ARG}.usdz"
elif [ -f "$USDZ_DIR/${SCENE_ARG}" ]; then
  SCENE_USDZ="$USDZ_DIR/${SCENE_ARG}"
else
  # Try partial match (UUID prefix)
  MATCH=$(ls "$USDZ_DIR"/*.usdz 2>/dev/null | grep "$SCENE_ARG" | head -1 || echo "")
  if [ -n "$MATCH" ]; then
    SCENE_USDZ="$MATCH"
  else
    echo "ERROR: No USDZ found for scene '$SCENE_ARG' in $USDZ_DIR"
    list_scenes
    exit 1
  fi
fi
SCENE_ID=$(basename "$SCENE_USDZ" .usdz)

# ── Source environment ──
source "$HOME/.local/bin/env" 2>/dev/null || true
# Defensive cleanup: unset HF_TOKEN on any script exit (regardless of how it
# was set — SSM fetch below OR inherited from parent env).
trap 'unset HF_TOKEN' EXIT

if [ -z "${HF_TOKEN:-}" ]; then
  # Fetch HF_TOKEN from SSM at runtime (bootstrap no longer persists to disk).
  HF_TOKEN=$(aws ssm get-parameter \
    --name "${SSM_PREFIX_NUREC:-/idp/credentials}/hf-token" \
    --with-decryption --region "${AWS_DEFAULT_REGION:-${AWS_REGION:-us-east-2}}" \
    --query Parameter.Value --output text 2>/dev/null || echo "")
  export HF_TOKEN
fi

# ── Check prerequisites ──
# Image tag is dynamic (from pyproject.toml version). Detect it.
ALPASIM_VERSION=$(grep '^version' "$ALPASIM_DIR/pyproject.toml" 2>/dev/null | head -1 | sed 's/.*"\(.*\)".*/\1/')
if [ -z "$ALPASIM_VERSION" ]; then
  echo "ERROR: Cannot read version from $ALPASIM_DIR/pyproject.toml"
  exit 1
fi
if ! docker image inspect "alpasim-base:$ALPASIM_VERSION" &>/dev/null; then
  echo "ERROR: alpasim-base:$ALPASIM_VERSION not found. Bootstrap may not be complete."
  echo "  Check: tail -f /var/log/alpasim-setup.log"
  exit 1
fi

# ── Ensure required data dirs exist ──
mkdir -p "$ALPASIM_DIR/data/drivers"
mkdir -p "$ALPASIM_DIR/data/alpackages"
mkdir -p "$ALPASIM_DIR/data/sqsh"
mkdir -p "$ALPASIM_DIR/data/trafficsim/unified_data_cache"

# ── Policy-specific wizard args ──
# Upstream wizard handles GPU assignment via topology=2gpu.
case "$POLICY" in
  vavam)
    DRIVER_ARG="driver=vavam"
    DRIVER_REPLICAS_ARG=""
    DRIVER_CONCURRENCY_ARGS=()
    POLICY_LABEL="VaVAM"
    ;;
  ar1)
    DRIVER_ARG="driver=alpamayo1"
    # AR1 is a 10B model (~15 GiB) — 1 replica to avoid OOM.
    DRIVER_REPLICAS_ARG="services.driver.replicas_per_container=1"
    DRIVER_CONCURRENCY_ARGS=()
    POLICY_LABEL="Alpamayo-R1-10B"
    ;;
  a15)
    DRIVER_ARG="driver=alpamayo1_5"
    POLICY_LABEL="Alpamayo-1.5-10B"
    # A15 model is ~21 GiB — 1 replica to avoid OOM.
    DRIVER_REPLICAS_ARG="services.driver.replicas_per_container=1"
    # Single-threaded driver: A15 CFG needs ~5.5s/step, avoid GPU contention
    DRIVER_CONCURRENCY_ARGS=("runtime.endpoints.driver.n_concurrent_rollouts=1" "runtime.nr_workers=1")
    ;;
  manual)
    DRIVER_ARG=""  # Not used — external driver
    DRIVER_REPLICAS_ARG=""
    DRIVER_CONCURRENCY_ARGS=()
    POLICY_LABEL="Manual Drive (Web)"
    ;;
esac

# ── Disk cleanup: prune old runs if space is low ──
# Sensorsim needs scratch space for symlinks + model cache. If the disk is
# above 80% usage, remove the oldest alpasim-runs dirs until below 70%.
RUNS_DIR="$HOME/alpasim-runs"
DISK_PCT=$(df --output=pcent / | tail -1 | tr -dc '0-9')
if [ "$DISK_PCT" -ge 80 ] 2>/dev/null; then
  echo "⚠️  Disk ${DISK_PCT}% full — pruning old runs..."
  # Sort dirs oldest first by name (timestamp prefix gives chronological order)
  for old_dir in $(ls -d "$RUNS_DIR"/2* 2>/dev/null | sort); do
    # Never delete the current run (hasn't been created yet, but guard anyway)
    [ "$old_dir" = "$RUN_DIR" ] && continue
    echo "  Removing $(basename "$old_dir") ($(du -sh "$old_dir" 2>/dev/null | cut -f1))"
    rm -rf "$old_dir"
    DISK_PCT=$(df --output=pcent / | tail -1 | tr -dc '0-9')
    if [ "$DISK_PCT" -lt 70 ]; then
      echo "  Disk now ${DISK_PCT}% — done pruning."
      break
    fi
  done
  # Also prune Docker build cache if still tight
  DISK_PCT=$(df --output=pcent / | tail -1 | tr -dc '0-9')
  if [ "$DISK_PCT" -ge 80 ]; then
    echo "  Still ${DISK_PCT}% — pruning Docker build cache..."
    docker builder prune -f 2>/dev/null || true
  fi
  echo "  Final disk: $(df -h --output=used,avail,pcent / | tail -1)"
fi

# ── Create run dir + USDZ subdir ──
# RUN_DIR includes policy + scene for human-readable local sorting.
# S3 path is hierarchical: runs/<scene_id>/<policy>/<date>/<time>/
SCENE_SHORT="${SCENE_ID:0:12}"   # first 12 chars — enough to distinguish
if [ -n "$SUITE_FILE" ]; then
  RUN_DIR="$HOME/alpasim-runs/${TIMESTAMP}_${POLICY}_suite${RUN_DIR_SUFFIX}"
else
  RUN_DIR="$HOME/alpasim-runs/${TIMESTAMP}_${POLICY}_${SCENE_SHORT}${RUN_DIR_SUFFIX}"
fi
S3_RUN_KEY="${SCENE_ID}/${POLICY}/${DATE_PART}/${TIME_PART}"

# Wizard discovers scenes by scanning a directory. To run exactly one scene
# without needing to look up the internal scene_id, we COPY the target
# USDZ into a per-run dir so wizard sees only one scene.
# (Symlinks don't work: Docker mounts the symlink but the target path
# doesn't exist inside the container.)
mkdir -p "$RUN_DIR"
RUN_USDZ_DIR="$RUN_DIR/usdz"
mkdir -p "$RUN_USDZ_DIR"

if [ -n "$SUITE_FILE" ]; then
  # Suite mode: copy ALL listed USDZs into the run USDZ dir
  if [ ! -f "$SUITE_FILE" ]; then
    echo "ERROR: Suite file not found: $SUITE_FILE"
    exit 1
  fi
  SUITE_COUNT=0
  while IFS= read -r suite_scene || [ -n "$suite_scene" ]; do
    suite_scene="${suite_scene#clipgt-}"  # strip clipgt- prefix
    suite_scene=$(echo "$suite_scene" | tr -d '[:space:]')
    [ -z "$suite_scene" ] && continue
    SUITE_USDZ=""
    if [ -f "$USDZ_DIR/${suite_scene}.usdz" ]; then
      SUITE_USDZ="$USDZ_DIR/${suite_scene}.usdz"
    else
      MATCH=$(ls "$USDZ_DIR"/*.usdz 2>/dev/null | grep "$suite_scene" | head -1 || echo "")
      if [ -n "$MATCH" ]; then
        SUITE_USDZ="$MATCH"
      fi
    fi
    if [ -z "$SUITE_USDZ" ]; then
      echo "WARNING: No USDZ found for suite scene '$suite_scene' — skipping"
      continue
    fi
    cp "$SUITE_USDZ" "$RUN_USDZ_DIR/$(basename "$SUITE_USDZ")"
    SUITE_COUNT=$((SUITE_COUNT + 1))
    echo "  Suite scene $SUITE_COUNT: $(basename "$SUITE_USDZ" .usdz)"
  done < "$SUITE_FILE"
  if [ "$SUITE_COUNT" -eq 0 ]; then
    echo "ERROR: No valid scenes found in suite file $SUITE_FILE"
    exit 1
  fi
  echo ""
  echo "=================================================="
  echo "  AlpaSim Drive Suite"
  echo "  Scenes:   $SUITE_COUNT scenes"
  echo "  Policy:   $POLICY_LABEL"
  echo "  Output:   $RUN_DIR"
  echo "  Time:     $(date)"
  echo "=================================================="
else
  cp "$SCENE_USDZ" "$RUN_USDZ_DIR/$(basename "$SCENE_USDZ")"
  echo ""
  echo "=================================================="
  echo "  AlpaSim Simulation"
  echo "  Scene:    $SCENE_ID"
  echo "  Policy:   $POLICY_LABEL"
  echo "  Output:   $RUN_DIR"
  echo "  Time:     $(date)"
  echo "=================================================="
fi

cd "$ALPASIM_DIR"
# Clean up containers from previous runs. If RUN_DIR_SUFFIX is set (parallel stack),
# only kill containers from this stack's compose project to avoid nuking the other stack.
if [ -n "$RUN_DIR_SUFFIX" ]; then
  # Skip global cleanup for parallel stacks — suite runner handles pre-launch cleanup
  true
else
  docker rm -f $(docker ps -aq) 2>/dev/null || true
fi

# ── Start Fixer sidecar(s) if enabled ──
FIXER_ENDPOINTS=""
if [ "$FIXER_ENABLED" = true ]; then
  FIXER_IMAGE="alpasim-fixer:0.1.0"
  FIXER_MODELS="$HOME/fixer-models"

  if ! docker image inspect "$FIXER_IMAGE" &>/dev/null; then
    echo "ERROR: $FIXER_IMAGE not found. Run build-fixer.sh first."
    exit 1
  fi

  if [ ! -f "$FIXER_MODELS/pretrained/pretrained_fixer.pkl" ]; then
    echo "ERROR: Fixer model weights not found at $FIXER_MODELS"
    exit 1
  fi

  # GPU assignment for Fixer replicas:
  # Default: GPU 3 (co-located with physics, ~40GB free).
  # Additional replicas go on lower GPU indices.
  # Future: with 8+ GPUs, replicas use GPUs 4-7.
  FIXER_GPU_START=3

  # Determine the host IP that Docker containers can reach.
  # Fixer runs on --network host, so compose containers reach it via the gateway.
  FIXER_HOST=$(docker network inspect bridge --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}' 2>/dev/null || echo "172.17.0.1")
  echo "  Fixer host (Docker gateway): $FIXER_HOST"

  echo "Starting $FIXER_REPLICAS Fixer replica(s)..."
  for r in $(seq 0 $((FIXER_REPLICAS - 1))); do
    FIXER_GPU=$((FIXER_GPU_START - r))
    FIXER_PORT=$((FIXER_BASE_PORT + r))
    FIXER_NAME="fixer-${r}"

    echo "  Replica $r: GPU $FIXER_GPU, port $FIXER_PORT"
    docker run -d --rm \
      --name "$FIXER_NAME" \
      --gpus "\"device=${FIXER_GPU}\"" \
      --network host \
      -v "$FIXER_MODELS:/models:ro" \
      "$FIXER_IMAGE" \
      --model /models/pretrained/pretrained_fixer.pkl \
      --gpu 0 \
      --port "$FIXER_PORT"

    if [ -z "$FIXER_ENDPOINTS" ]; then
      FIXER_ENDPOINTS="$FIXER_HOST:$FIXER_PORT"
    else
      FIXER_ENDPOINTS="$FIXER_ENDPOINTS,$FIXER_HOST:$FIXER_PORT"
    fi
  done

  echo "  Fixer endpoints: $FIXER_ENDPOINTS"
  echo "  Waiting for Fixer warmup (~60s on first run, ~15s cached)..."

  # Wait for all replicas to report ready
  for r in $(seq 0 $((FIXER_REPLICAS - 1))); do
    for attempt in $(seq 1 60); do
      if docker logs "fixer-${r}" 2>&1 | grep -q "Fixer model ready" 2>/dev/null; then
        echo "  ✓ Replica $r ready"
        break
      fi
      if [ "$attempt" -eq 60 ]; then
        echo "  ✗ Replica $r did not become ready after 5min"
        echo "    Check: docker logs fixer-${r}"
        exit 1
      fi
      sleep 5
    done
  done
  echo "  All Fixer replicas ready."
fi

# Wait for GPU memory to drain after container cleanup.
# CUDA contexts can linger a few seconds after docker rm — starting a new run
# immediately causes OOM from the previous run's allocations.
echo "Waiting for GPU memory to clear..."
for i in $(seq 1 30); do
  USED=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l || echo 0)
  [ "$USED" -eq 0 ] && break
  sleep 2
done
echo "GPU clear ($(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' '))"

# ── Manual driver: start external web driver ──
MANUAL_PID=""
if [ "$POLICY" = "manual" ]; then
  MANUAL_PORT=${MANUAL_PORT_OVERRIDE:-8081}
  # gRPC port for the driver service (runtime containers connect here).
  # When using parallel stacks with --baseport, derive from baseport to avoid collision.
  if [ -n "$BASEPORT" ]; then
    DRIVER_GRPC_PORT=$((BASEPORT + 789))  # Stack A: 6789, Stack B: 7789
  else
    DRIVER_GRPC_PORT=6789
  fi
  MANUAL_DRIVER="$HOME/alpasim/web_manual_driver.py"
  MANUAL_HTML="$HOME/alpasim/manual_drive.html"

  if [ ! -f "$MANUAL_DRIVER" ]; then
    echo "ERROR: Manual driver not found at $MANUAL_DRIVER"
    echo "  Check bootstrap or copy from cdk/assets/manual-driver/"
    exit 1
  fi

  # Ensure alpasim_driver dist-info exists (importlib.metadata.version() needs it)
  SITE_PKG="$ALPASIM_DIR/.venv/lib/python3.12/site-packages"
  if ! ls "$SITE_PKG"/alpasim_driver-*.dist-info &>/dev/null 2>&1; then
    DIST_DIR="$SITE_PKG/alpasim_driver-${ALPASIM_VERSION}.dist-info"
    mkdir -p "$DIST_DIR"
    printf 'Metadata-Version: 2.1\nName: alpasim_driver\nVersion: %s\n' "$ALPASIM_VERSION" > "$DIST_DIR/METADATA"
    echo "alpasim_driver" > "$DIST_DIR/top_level.txt"
    echo "  Created fake dist-info for alpasim_driver $ALPASIM_VERSION"
  fi

  # Kill any stale manual driver on this port from a previous run
  # (port-specific to avoid killing other parallel stacks)
  pkill -f "web_manual_driver.py.*--port ${MANUAL_PORT}" 2>/dev/null || true
  pkill -f "web_manual_driver.py.*--grpc-port ${DRIVER_GRPC_PORT}" 2>/dev/null || true
  sleep 0.5

  echo "Starting manual web driver on :${MANUAL_PORT} (gRPC :${DRIVER_GRPC_PORT})..."
  (
    cd "$ALPASIM_DIR"
    source .venv/bin/activate
    export PYTHONPATH="src/driver/src:src/grpc:src/plugins:src/utils:src/controller:src/eval/src:${PYTHONPATH:-}"
    python "$MANUAL_DRIVER" --port "$MANUAL_PORT" --grpc-port "$DRIVER_GRPC_PORT" --html "$MANUAL_HTML"
  ) &
  MANUAL_PID=$!
  sleep 2

  if ! kill -0 "$MANUAL_PID" 2>/dev/null; then
    echo "ERROR: Manual driver failed to start (PID $MANUAL_PID exited)"
    exit 1
  fi

  # Detect public IP for display
  MANUAL_IP=$(curl -sf -H "X-aws-ec2-metadata-token: $(curl -sf -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds:60' 2>/dev/null)" \
    http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null || echo "localhost")
  echo ""
  echo "  ┌─────────────────────────────────────────────────┐"
  echo "  │  Manual Drive UI: http://${MANUAL_IP}:${MANUAL_PORT}  │"
  echo "  └─────────────────────────────────────────────────┘"
  echo ""
fi

# Build wizard command
# deploy=local + topology=2gpu: upstream handles GPU assignment and filesystem config.
# No scenes.scene_ids filter needed — the per-run USDZ dir has exactly one scene.
if [ "$POLICY" = "manual" ]; then
  # Manual mode: use external driver deploy (excludes driver from compose)
  WIZARD_ARGS=(
    "deploy=local_external_driver"
    "topology=2gpu"
    "driver=manual"
    "wizard.log_dir=${RUN_DIR}"
    "scenes.local_usdz_dir=${RUN_USDZ_DIR}"
    "scenes.scene_ids=null"
    # Override driver gRPC address to match our --grpc-port
    "wizard.external_services.driver=[localhost:${DRIVER_GRPC_PORT}]"
    "+runtime.endpoints.trafficsim.n_concurrent_rollouts=1"
    "runtime.nr_workers=1"  # sequential scenes (topology/2gpu.yaml defaults to 4)
    "runtime.endpoints.sensorsim.n_concurrent_rollouts=1"
    "runtime.endpoints.driver.n_concurrent_rollouts=1"
    "runtime.endpoints.physics.n_concurrent_rollouts=1"
    "runtime.endpoints.controller.n_concurrent_rollouts=1"
    # Manual mode: infinite driving (ADR-010 sim_duration=-1)
    # MAP route avoids stopping at recorded trajectory end (~10s)
    "runtime.simulation_config.n_sim_steps=999999"
    "runtime.simulation_config.n_rollouts=1"
    "+runtime.simulation_config.sim_duration=-1"
    "+runtime.simulation_config.zero_initial_velocity=true"
    "runtime.simulation_config.route_generator_type=MAP"
    # No GT forcing: ego starts stationary under manual control immediately
    "runtime.simulation_config.force_gt_duration_us=0"
    # Vehicle dimensions (same as other policies)
    "+runtime.simulation_config.vehicle.aabb_x_m=5.393"
    "+runtime.simulation_config.vehicle.aabb_y_m=2.109"
    "+runtime.simulation_config.vehicle.aabb_z_m=1.503"
    "+runtime.simulation_config.vehicle.aabb_x_offset_m=-1.275"
    "+runtime.simulation_config.vehicle.aabb_y_offset_m=0.0"
    "+runtime.simulation_config.vehicle.aabb_z_offset_m=0.0"
  )
else
WIZARD_ARGS=(
  "deploy=local"
  "topology=2gpu"
  "$DRIVER_ARG"
  "wizard.log_dir=${RUN_DIR}"
  "scenes.local_usdz_dir=${RUN_USDZ_DIR}"
  "scenes.scene_ids=null"  # Use all scenes from local_usdz_dir (override base_config default)
  "+runtime.endpoints.trafficsim.n_concurrent_rollouts=1"  # Required even when skip=true (upstream schema quirk)
  # Offline mode: avoid HuggingFace HEAD requests on cached models (retries waste ~2min when HF is down)
  # Limit HF timeout: processor is pre-cached, but first-ever run may need a download.
  # 5s timeout = fast fail if HF is down, uses cache as fallback.
  '+services.driver.environments=["HF_HUB_DOWNLOAD_TIMEOUT=5"]'
  # Vehicle dimensions (our NuRec USDZs may not embed vehicle config)
  "+runtime.simulation_config.vehicle.aabb_x_m=5.393"
  "+runtime.simulation_config.vehicle.aabb_y_m=2.109"
  "+runtime.simulation_config.vehicle.aabb_z_m=1.503"
  "+runtime.simulation_config.vehicle.aabb_x_offset_m=-1.275"
  "+runtime.simulation_config.vehicle.aabb_y_offset_m=0.0"
  "+runtime.simulation_config.vehicle.aabb_z_offset_m=0.0"
  # Route: use recorded GT trajectory (not map-based)
  "runtime.simulation_config.route_generator_type=RECORDED"
)
fi  # end manual/normal wizard args

[ -n "$DRIVER_REPLICAS_ARG" ] && WIZARD_ARGS+=("$DRIVER_REPLICAS_ARG")
[ ${#DRIVER_CONCURRENCY_ARGS[@]} -gt 0 ] && WIZARD_ARGS+=("${DRIVER_CONCURRENCY_ARGS[@]}")

# Classifier-Free Guidance (A15 only): boolean toggle.
# When --cfg is passed, enable CFG for nav-conditioned driving.
if [ "$CFG_ENABLED" = true ]; then
  if [ "$POLICY" != "a15" ]; then
    echo "WARNING: --cfg only applies to A15 policy (ignoring)"
  else
    WIZARD_ARGS+=("driver.model.use_classifier_free_guidance_nav=true")
    echo "  CFG: enabled"
    # Apply guidance weight (default 1.5 if not specified)
    if [ -n "$CFG_WEIGHT" ]; then
      WIZARD_ARGS+=("+driver.model.inference_guidance_weight=$CFG_WEIGHT")
      echo "  CFG weight: $CFG_WEIGHT"
    fi
  fi
fi

# Diffusion temperature (A15 only): controls FlowMatching initial noise scale.
# Lower values = more stable/deterministic trajectories. NVIDIA recommends 0.6.
if [ -n "$DIFFUSION_TEMP" ]; then
  if [ "$POLICY" != "a15" ]; then
    echo "WARNING: --diffusion-temp only applies to A15 policy (ignoring)"
  else
    WIZARD_ARGS+=("+driver.model.diffusion_temperature=$DIFFUSION_TEMP")
    echo "  Diffusion temperature: $DIFFUSION_TEMP"
  fi
fi

# Navigation text (A15 only): passed to VLM prompt via <|route_start|>...<|route_end|>.
# Uses NVIDIA's helper.create_message(nav_text=...) API.
if [ -n "$NAV_TEXT" ]; then
  if [ "$POLICY" != "a15" ]; then
    echo "WARNING: --nav-text only applies to A15 policy (ignoring)"
  else
    WIZARD_ARGS+=("+driver.model.nav_text=\"$NAV_TEXT\"")
    echo "  Nav text: $NAV_TEXT"
  fi
fi

# Trajectory optimizer: enables smoothness + comfort constraints.
# Default ON for A15, can be disabled with --no-traj-optimizer.
if [ "$POLICY" = "a15" ] && [ "$TRAJ_OPTIMIZER" != "false" ]; then
  WIZARD_ARGS+=("driver.trajectory_optimizer.enabled=true")
  # A15 outputs 64 waypoints — needs more iterations than the default 100.
  # Also relax deviation tolerance: A15 trajectories can be more dynamic.
  # Note: use + prefix because TrajectoryOptimizerConfig is a Hydra struct.
  WIZARD_ARGS+=("+driver.trajectory_optimizer.max_iterations=500")
  WIZARD_ARGS+=("+driver.trajectory_optimizer.max_deviation=4.0")
  WIZARD_ARGS+=("+driver.trajectory_optimizer.comfort_weight=1.0")
  echo "  Trajectory optimizer: enabled"
elif [ "$TRAJ_OPTIMIZER" = "false" ]; then
  echo "  Trajectory optimizer: disabled"
fi

# Control frequency override (replanning rate).
# Alpamayo defaults to 2Hz for closed-loop stability (VaVAM already uses 2Hz).
# Camera frame_interval_us stays at 100ms (10Hz) for smooth video — GroupedRenderEvent
# collects all frames in the control interval window.
if [ -n "$CONTROL_HZ" ]; then
  CONTROL_US=$((1000000 / CONTROL_HZ))
  START_OFFSET_US=$((CONTROL_US * 3))
  # force_gt_duration_us must be a multiple of control_timestep_us
  # Default is 1700000 (1.7s) — round up to next multiple
  FORCE_GT=$((((1700000 + CONTROL_US - 1) / CONTROL_US) * CONTROL_US))
  WIZARD_ARGS+=("runtime.simulation_config.control_timestep_us=$CONTROL_US")
  WIZARD_ARGS+=("runtime.simulation_config.time_start_offset_us=$START_OFFSET_US")
  WIZARD_ARGS+=("runtime.simulation_config.force_gt_duration_us=$FORCE_GT")
  echo "  Control frequency: ${CONTROL_HZ}Hz (${CONTROL_US}us), camera: 10Hz"
elif [ "$POLICY" = "a15" ] || [ "$POLICY" = "ar1" ]; then
  # Default Alpamayo to 5Hz (200ms) — good balance of stability + responsiveness
  # Camera frame_interval stays at 100ms — video will have 2 frames per decision
  WIZARD_ARGS+=("runtime.simulation_config.control_timestep_us=200000")
  WIZARD_ARGS+=("runtime.simulation_config.time_start_offset_us=600000")
  WIZARD_ARGS+=("runtime.simulation_config.force_gt_duration_us=1800000")  # 9 × 200ms (1.7s rounded up)
  echo "  Control frequency: 5Hz (default for Alpamayo closed-loop), camera: 10Hz"
fi

# Video layout: REASONING_OVERLAY for A15/AR1 (shows CoC text + trajectory),
# DEFAULT for VaVAM (no reasoning output).
case "$POLICY" in
  a15|ar1)
    WIZARD_ARGS+=('eval.video.video_layouts=["REASONING_OVERLAY"]')
    echo "  Video layout: REASONING_OVERLAY"
    ;;
  *)
    WIZARD_ARGS+=('eval.video.video_layouts=["DEFAULT"]')
    ;;
esac

# Novel scenario: exclude specific traffic objects (remove-car experiment).
# Uses '+' Hydra prefix because excluded_object_ids is not in the base YAML
# (it's added to SimulationConfig by bootstrap Step 2.8 patch).
if [ -n "$EXCLUDE_OBJECTS" ]; then
  # Convert "107,106" → "[107,106]" for Hydra list syntax
  HYDRA_IDS="[${EXCLUDE_OBJECTS}]"
  WIZARD_ARGS+=("+runtime.simulation_config.excluded_object_ids=${HYDRA_IDS}")
  echo "  Excluding objects: ${EXCLUDE_OBJECTS}"
fi

# Asset replacement: swap dynamic object appearances via NRE-GA edit_assets gRPC.
# Uses '+' Hydra prefix because asset_replacements is not in the base YAML.
if [ -n "$SWAP_ASSETS" ]; then
  # Step 1: Preprocess USDZ — apply scale for NRE edit_assets path.
  # Only scale the SOURCE track PLYs (the ones being swapped IN).
  # Rotation is already applied in the NuRec pipeline (Phase 3).
  echo "  Preprocessing USDZ for asset swap (scale only, swap sources)..."
  USDZ_IN_RUN=$(find "$RUN_USDZ_DIR" -name "*.usdz" | head -1)
  if [ -n "$USDZ_IN_RUN" ]; then
    # Extract source track IDs from swap pairs ("4:12,0:7" → "12,7")
    SWAP_SOURCES=$(echo "$SWAP_ASSETS" | tr ',' '\n' | cut -d: -f2 | paste -sd, -)
    # Use alpasim venv for numpy dependencies
    "$ALPASIM_DIR/.venv/bin/python" "$HOME/scripts/prepare-usdz.py" "$USDZ_IN_RUN" \
      --tracks "$SWAP_SOURCES" --force 2>&1 || {
      echo "WARNING: prepare-usdz.py failed — swap may produce incorrect scale"
    }
  fi

  # Step 2: Convert "4:12,0:7" → ["4:12","0:7"] for Hydra list syntax
  HYDRA_SWAPS=$(echo "$SWAP_ASSETS" | sed 's/,/","/g; s/^/["/; s/$/"]/')
  WIZARD_ARGS+=("+runtime.simulation_config.asset_replacements=${HYDRA_SWAPS}")
  echo "  Swapping assets: ${SWAP_ASSETS}"
fi

# Fixer neural enhancer: pass endpoints to runtime config.
# The runtime's FixerService client connects to these gRPC endpoints
# and applies enhancement between render and driver.
if [ -n "$FIXER_ENDPOINTS" ]; then
  WIZARD_ARGS+=("+runtime.simulation_config.fixer_endpoints=${FIXER_ENDPOINTS}")
  echo "  Fixer: $FIXER_REPLICAS replica(s) at $FIXER_ENDPOINTS"
fi

# Ego-duration decoupling: sim_duration overrides how long the ego drives.
# 0=scene length (default), >0=fixed seconds, -1=infinite.
if [ "$SIM_DURATION" != "0" ]; then
  WIZARD_ARGS+=("+runtime.simulation_config.sim_duration=$SIM_DURATION")
  WIZARD_ARGS+=("runtime.simulation_config.route_generator_type=MAP")
  echo "  Sim duration: ${SIM_DURATION}s (route_generator=MAP)"
  if [ "$SIM_DURATION" = "-1" ]; then
    WIZARD_ARGS+=("runtime.simulation_config.n_sim_steps=999999")
    echo "  n_sim_steps overridden to 999999 (infinite mode)"
  fi
fi

# ── GPU offset: shift all service GPU indices ──
# Default topology 2gpu.yaml: sensorsim=[1], driver=[0], physics=[0,1], trafficsim=[0,1]
if [ "$GPU_OFFSET" -ne 0 ] 2>/dev/null; then
  SS_GPU=$((1 + GPU_OFFSET))
  DR_GPU=$((0 + GPU_OFFSET))
  PH_GPU0=$((0 + GPU_OFFSET))
  PH_GPU1=$((1 + GPU_OFFSET))
  TS_GPU0=$((0 + GPU_OFFSET))
  TS_GPU1=$((1 + GPU_OFFSET))
  WIZARD_ARGS+=("services.sensorsim.gpus=[$SS_GPU]")
  if [ "$POLICY" != "manual" ]; then
    WIZARD_ARGS+=("services.driver.gpus=[$DR_GPU]")
  fi
  WIZARD_ARGS+=("services.physics.gpus=[$PH_GPU0,$PH_GPU1]")
  WIZARD_ARGS+=("services.trafficsim.gpus=[$TS_GPU0,$TS_GPU1]")
  echo "  GPU offset: +${GPU_OFFSET} → sensorsim=[$SS_GPU] driver=[$DR_GPU] physics=[$PH_GPU0,$PH_GPU1] trafficsim=[$TS_GPU0,$TS_GPU1]"
fi

# ── Baseport override ──
if [ -n "$BASEPORT" ]; then
  WIZARD_ARGS+=("wizard.baseport=$BASEPORT")
  echo "  Baseport: $BASEPORT"
fi

uv run alpasim_wizard "${WIZARD_ARGS[@]}"

# ── Stop manual driver if running ──
if [ -n "$MANUAL_PID" ] && kill -0 "$MANUAL_PID" 2>/dev/null; then
  echo "Stopping manual web driver (PID $MANUAL_PID)..."
  kill "$MANUAL_PID" 2>/dev/null || true
  wait "$MANUAL_PID" 2>/dev/null || true
fi

echo ""
echo "=================================================="
echo "  Simulation complete! Checking output..."
echo "=================================================="

# ── Find output ──
VIDEO=$(find "$RUN_DIR" -name "*.mp4" 2>/dev/null | head -1 || echo "")
METRICS=$(find "$RUN_DIR" -name "metrics.parquet" 2>/dev/null | head -1 || echo "")
REPORT=$(find "$RUN_DIR" -name "report.json" 2>/dev/null | head -1 || echo "")

if [ -n "$VIDEO" ]; then
  SIZE=$(du -h "$VIDEO" | cut -f1)
  echo "Video ($SIZE): $VIDEO"
else
  echo "No video found. Check: ls -lR $RUN_DIR"
fi

if [ -n "$REPORT" ]; then
  echo "Report: $(cat "$REPORT" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(f"progress={d.get(\"progress\",\"?\"):.2f} collisions={d.get(\"collisions\",\"?\")} offroad={d.get(\"offroad\",\"?\")}") 2>/dev/null || echo "$REPORT"')"
fi

# ── Upload to S3 ──
REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-us-east-2}}"
OUTPUT_BUCKET=$(aws ssm get-parameter \
  --name ${SSM_PREFIX:-/idp/alpasim}/output-bucket \
  --region "$REGION" \
  --query Parameter.Value \
  --output text 2>/dev/null || echo "")

if [ -n "$OUTPUT_BUCKET" ]; then
  S3_PATH="s3://${OUTPUT_BUCKET}/runs/${S3_RUN_KEY}/"

  # Extract A15 Chain-of-Causation before sync (A15 only — other policies don't produce it)
  if [ "$POLICY" = "a15" ]; then
    COC_FILE="$RUN_DIR/chain_of_causation.txt"
    grep "Chain-of-Causation" "$HOME/$(ls -t ~/sim-*.log 2>/dev/null | head -1)" 2>/dev/null \
      | sed 's/.*Chain-of-Causation: //' \
      | nl > "$COC_FILE" 2>/dev/null || true
    [ -s "$COC_FILE" ] && echo "Chain-of-Causation: $(wc -l < "$COC_FILE") steps → $COC_FILE"
  fi

  aws s3 sync "$RUN_DIR/" "$S3_PATH" --region "$REGION"
  echo "Uploaded to: $S3_PATH"

  # Generate presigned URL for the aggregate mp4 (valid 24h).
  MP4_KEY=$(aws s3 ls "${S3_PATH}aggregate/videos/all/" --region "$REGION" \
    | grep "\.mp4" | awk '{print $4}' | head -1)
  if [ -n "$MP4_KEY" ]; then
    PRESIGN_URL=$(aws s3 presign \
      "${S3_PATH}aggregate/videos/all/${MP4_KEY}" \
      --expires-in 86400 \
      --region "$REGION" 2>/dev/null || echo "")
    if [ -n "$PRESIGN_URL" ]; then
      echo ""
      echo "▶ Watch (24h): $PRESIGN_URL"
    fi
  fi
fi

echo ""
echo "Full output: $RUN_DIR"
echo "Logs:        $RUN_DIR/txt-logs/ (if present)"

# ── Cleanup Fixer sidecars ──
if [ "$FIXER_ENABLED" = true ]; then
  echo "Stopping Fixer replicas..."
  for r in $(seq 0 $((FIXER_REPLICAS - 1))); do
    docker stop "fixer-${r}" 2>/dev/null || true
  done
  echo "Fixer replicas stopped."
fi
