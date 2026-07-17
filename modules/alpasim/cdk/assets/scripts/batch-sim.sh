#!/bin/bash
# =============================================================================
# batch-sim.sh — Run AlpaSim A15 simulations from a config file
# =============================================================================
#
# Runs ON THE INSTANCE. Reads a config file with one run per line and
# executes run-alpasim.sh for each.
#
# Usage:
#   ~/batch-sim.sh <config.txt>
#   ~/batch-sim.sh <config.txt> --continue-on-error
#
# Config file format (one run per line, pipe-separated):
#   <scene_id>
#
# Example config.txt:
#   pai_0ece165e | at the intersection, make a left turn
#   pai_0ece165e | at the intersection, go straight ahead
#   pai_a15cf08d | stay on the right lane to take the next exit
#
# All runs use: A15 policy, 4 cameras, REASONING_OVERLAY video, S3 upload.
#
# Output:
#   Per-run S3 paths + summary table at the end.
# =============================================================================

set -euo pipefail

CONTINUE_ON_ERROR=false

# ── Parse args ──
CONFIG_FILE=""
for arg in "$@"; do
  case "$arg" in
    --continue-on-error) CONTINUE_ON_ERROR=true ;;
    -h|--help) head -25 "$0" | grep '^#' | sed 's/^# \?//'; exit 0 ;;
    *) CONFIG_FILE="$arg" ;;
  esac
done

if [ -z "$CONFIG_FILE" ] || [ ! -f "$CONFIG_FILE" ]; then
  echo "Error: config file required. Usage: $0 <config.txt>"
  exit 1
fi

# ── Verify run-alpasim.sh is available ──
RUN_SCRIPT="$HOME/run-alpasim.sh"
if [ ! -f "$RUN_SCRIPT" ]; then
  echo "ERROR: $RUN_SCRIPT not found. Is this running on an AlpaSim instance?"
  exit 1
fi

# ── Parse config file ──
RUNS=()
while IFS= read -r line; do
  [[ -z "$line" ]] && continue
  [[ "$line" =~ ^[[:space:]]*# ]] && continue
  RUNS+=("$line")
done < "$CONFIG_FILE"

NUM_RUNS=${#RUNS[@]}
if [ "$NUM_RUNS" -eq 0 ]; then
  echo "ERROR: No runs found in $CONFIG_FILE"
  exit 1
fi

# ── Track results ──
RESULTS_FILE=$(mktemp)
echo "run|scene|status|s3_path" > "$RESULTS_FILE"
TOTAL=0
PASSED=0
FAILED=0

echo ""
echo "=========================================="
echo "  AlpaSim Batch Run"
echo "  Runs:     $NUM_RUNS"
echo "  Policy:   A15 (REASONING_OVERLAY)"
echo "=========================================="
echo ""

for line in "${RUNS[@]}"; do
  TOTAL=$((TOTAL + 1))

  # Parse: scene_id
  SCENE=$(echo "$line" | awk '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $0); print $0}')

  # Ensure pai_ prefix
  [[ "$SCENE" != pai_* ]] && SCENE="pai_$SCENE"

  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "[$TOTAL/$NUM_RUNS] Scene: $SCENE"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

  # Run locally
  RUN_OUTPUT=$("$RUN_SCRIPT" "$SCENE" --a15 2>&1) || true

  # Extract S3 path from output
  S3_PATH=$(echo "$RUN_OUTPUT" | grep 'Uploaded to:' | awk '{print $NF}' || echo "")
  PRESIGN_URL=$(echo "$RUN_OUTPUT" | grep 'Watch (24h):' | sed 's/.*Watch (24h): //' || echo "")

  # Check for video
  HAS_VIDEO=$(echo "$RUN_OUTPUT" | grep -c 'reasoning_overlay.mp4' || echo "0")

  if [ "$HAS_VIDEO" -gt 0 ] && [ -n "$S3_PATH" ]; then
    echo "  ✅ PASS — video + S3 upload OK"
    echo "$TOTAL|$SCENE|PASS|$S3_PATH" >> "$RESULTS_FILE"
    PASSED=$((PASSED + 1))
    if [ -n "$PRESIGN_URL" ]; then
      echo "  ▶ $PRESIGN_URL"
    fi
  else
    echo "  ❌ FAIL"
    echo "$TOTAL|$SCENE|FAIL|$S3_PATH" >> "$RESULTS_FILE"
    FAILED=$((FAILED + 1))
    echo "$RUN_OUTPUT" | tail -10
    if [ "$CONTINUE_ON_ERROR" = false ] && [ "$TOTAL" -lt "$NUM_RUNS" ]; then
      echo ""
      echo "Stopping. Use --continue-on-error to skip failures."
      break
    fi
  fi
  echo ""
done

# ── Summary ──
echo "=========================================="
echo "  BATCH SUMMARY"
echo "=========================================="
echo "  Total:  $TOTAL"
echo "  Passed: $PASSED"
echo "  Failed: $FAILED"
echo ""
column -t -s'|' "$RESULTS_FILE" 2>/dev/null || cat "$RESULTS_FILE"
rm -f "$RESULTS_FILE"
echo ""
echo "Done."
