#!/bin/bash
# =============================================================================
# ingest-scene.sh — Ingest NuRec output into AlpaSim
# =============================================================================
#
# Copies NuRec pipeline USDZ output to the AlpaSim input bucket in the
# structure expected by run-alpasim.sh --sync and the AlpaSim UI.
#
# This script is the bridge between NuRec (producer) and AlpaSim (consumer).
# Run it after a successful NuRec pipeline execution to make scenes available.
#
# Usage (from the AlpaSim EC2 instance):
#   ./ingest-scene.sh                     # list available scenes in NuRec output
#   ./ingest-scene.sh --list              # same
#   ./ingest-scene.sh <clip_id>           # ingest one scene (copy + local sync)
#   ./ingest-scene.sh --all               # ingest all available scenes
#   ./ingest-scene.sh <clip_id> --no-sync # copy to S3 only (skip local pull)
#   ./ingest-scene.sh <clip_id> --prepare # also run prepare-usdz.py after sync
#
# What it does:
#   1. Reads NuRec output bucket from SSM (/idp/nurec/output-bucket)
#   2. Reads AlpaSim input bucket from SSM (/idp/alpasim/input-bucket)
#   3. Copies staging/<clip_id>/artifacts/last.usdz
#        → <clip_id>/usdz/repackaged.usdz  (in AlpaSim input bucket)
#   4. Optionally syncs to local USDZ directory (for UI + run-alpasim.sh)
#   5. Optionally runs prepare-usdz.py (PLY transform for asset swap)
#
# Path mapping:
#   NuRec output:    s3://<nurec-output>/staging/<clip_id>/artifacts/last.usdz
#   AlpaSim input:   s3://<alpasim-input>/<clip_id>/usdz/repackaged.usdz
#   Local:           ~/alpasim/data/nre-artifacts/all-usdzs/<clip_id>.usdz
#
# Prerequisites:
#   - AWS CLI configured (instance role or credentials)
#   - SSM parameters /idp/nurec/output-bucket and /idp/alpasim/input-bucket exist
#   - Run from the AlpaSim EC2 instance (for local sync + prepare steps)
#
# Environment overrides (optional):
#   REGION            — AWS region (default: from instance metadata or us-east-2)
#   NUREC_BUCKET      — Override NuRec output bucket name
#   ALPASIM_BUCKET    — Override AlpaSim input bucket name
#
# =============================================================================
set -euo pipefail

# ── Configuration ──
REGION="${REGION:-${AWS_DEFAULT_REGION:-${AWS_REGION:-us-east-2}}}"
# Note: us-east-2 is the default for this pipeline; override via REGION env var.
USDZ_DIR="${HOME}/alpasim/data/nre-artifacts/all-usdzs"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SSM_PREFIX="/idp"

# ── Resolve bucket names ──
resolve_buckets() {
  if [ -z "${NUREC_BUCKET:-}" ]; then
    NUREC_BUCKET=$(aws ssm get-parameter \
      --name "${SSM_PREFIX}/nurec/output-bucket" \
      --region "$REGION" \
      --query Parameter.Value \
      --output text 2>/dev/null || echo "")
    if [ -z "$NUREC_BUCKET" ]; then
      echo "ERROR: Cannot resolve NuRec output bucket from SSM (${SSM_PREFIX}/nurec/output-bucket)"
      echo "  Set NUREC_BUCKET env var or ensure the nurec stack is deployed."
      exit 1
    fi
  fi

  if [ -z "${ALPASIM_BUCKET:-}" ]; then
    ALPASIM_BUCKET=$(aws ssm get-parameter \
      --name "${SSM_PREFIX}/alpasim/input-bucket" \
      --region "$REGION" \
      --query Parameter.Value \
      --output text 2>/dev/null || echo "")
    if [ -z "$ALPASIM_BUCKET" ]; then
      echo "ERROR: Cannot resolve AlpaSim input bucket from SSM (${SSM_PREFIX}/alpasim/input-bucket)"
      echo "  Set ALPASIM_BUCKET env var or ensure the alpasim stack is deployed."
      exit 1
    fi
  fi

  echo "NuRec output bucket:  s3://${NUREC_BUCKET}"
  echo "AlpaSim input bucket: s3://${ALPASIM_BUCKET}"
  echo "Region:               ${REGION}"
  echo ""
}

# ── List available scenes in NuRec output ──
list_available() {
  echo "Available scenes in NuRec output:"
  echo "----------------------------------------------"

  # Look for repackaged USDZs (Phase4 output: <clip_id>/usdz/repackaged.usdz)
  # Fallback: raw training output (staging/<clip_id>/artifacts/last.usdz)
  local scenes
  scenes=$(aws s3 ls "s3://${NUREC_BUCKET}/" --region "$REGION" 2>/dev/null \
    | awk '/PRE pai_/ {gsub(/\/$/, "", $2); print $2}')

  if [ -z "$scenes" ]; then
    echo "  (none found)"
    echo ""
    echo "  NuRec output bucket: s3://${NUREC_BUCKET}/"
    echo "  Run the NuRec pipeline first to produce USDZ scenes."
    return 1
  fi

  local i=1
  for scene in $scenes; do
    # Check repackaged USDZ first (has external_assets), then raw training output
    local has_usdz="✗"
    if aws s3 ls "s3://${NUREC_BUCKET}/${scene}/usdz/repackaged.usdz" --region "$REGION" &>/dev/null; then
      local size
      size=$(aws s3 ls "s3://${NUREC_BUCKET}/${scene}/usdz/repackaged.usdz" --region "$REGION" 2>/dev/null \
        | awk '{print $3}' | numfmt --to=iec 2>/dev/null || echo "?")
      has_usdz="✓ (${size}) [repackaged]"
    elif aws s3 ls "s3://${NUREC_BUCKET}/staging/${scene}/artifacts/last.usdz" --region "$REGION" &>/dev/null; then
      local size
      size=$(aws s3 ls "s3://${NUREC_BUCKET}/staging/${scene}/artifacts/last.usdz" --region "$REGION" 2>/dev/null \
        | awk '{print $3}' | numfmt --to=iec 2>/dev/null || echo "?")
      has_usdz="✓ (${size}) [raw - no assets]"
    fi

    # Check if already in AlpaSim input
    local ingested="not ingested"
    if aws s3 ls "s3://${ALPASIM_BUCKET}/${scene}/usdz/repackaged.usdz" --region "$REGION" &>/dev/null; then
      ingested="already ingested"
    fi

    printf "  %2d) %-45s USDZ: %s  [%s]\n" "$i" "$scene" "$has_usdz" "$ingested"
    i=$((i + 1))
  done
  echo "----------------------------------------------"
}

# ── Ingest a single scene ──
ingest_scene() {
  local clip_id="$1"
  local do_sync="${2:-true}"
  local do_prepare="${3:-false}"

  echo "Ingesting scene: ${clip_id}"
  echo ""

  # 1. Verify source exists (prefer repackaged, fallback to raw training output)
  local scene_dir="s3://${NUREC_BUCKET}/${clip_id}/"
  if ! aws s3 ls "${scene_dir}" --region "$REGION" &>/dev/null; then
    # Try staging path (pre-repackage output)
    if aws s3 ls "s3://${NUREC_BUCKET}/staging/${clip_id}/artifacts/last.usdz" --region "$REGION" &>/dev/null; then
      scene_dir="s3://${NUREC_BUCKET}/staging/${clip_id}/"
      echo "  ⚠ Using raw staging output (no harvested assets)"
    else
      echo "ERROR: Scene not found for ${clip_id}"
      echo "  Checked: s3://${NUREC_BUCKET}/${clip_id}/"
      echo "  Checked: s3://${NUREC_BUCKET}/staging/${clip_id}/"
      return 1
    fi
  fi

  # 2. Sync entire scene directory to AlpaSim input bucket
  local dst="s3://${ALPASIM_BUCKET}/${clip_id}/"
  echo "  [1/3] Syncing scene to AlpaSim input bucket..."
  echo "         ${scene_dir}"
  echo "       → ${dst}"
  aws s3 sync "${scene_dir}" "${dst}" --region "$REGION"
  echo "         ✓ Done"

  # 3. Local sync (pull USDZ to instance for UI + run-alpasim.sh)
  if [ "$do_sync" = "true" ]; then
    echo ""
    echo "  [2/3] Syncing USDZ to local directory..."
    mkdir -p "$USDZ_DIR"
    local local_path="${USDZ_DIR}/${clip_id}.usdz"
    aws s3 cp "s3://${ALPASIM_BUCKET}/${clip_id}/usdz/repackaged.usdz" "$local_path" --region "$REGION" 2>/dev/null || \
      aws s3 cp "s3://${ALPASIM_BUCKET}/${clip_id}/artifacts/last.usdz" "$local_path" --region "$REGION" 2>/dev/null || {
        echo "         ⚠ No USDZ found to sync locally"
      }
    if [ -f "$local_path" ]; then
      local size
      size=$(du -h "$local_path" | cut -f1)
      echo "         ✓ ${local_path} (${size})"
    fi
  else
    echo ""
    echo "  [2/3] Skipping local sync (--no-sync)"
  fi

  # 4. Prepare USDZ (transform PLYs for asset swap)
  if [ "$do_prepare" = "true" ]; then
    echo ""
    echo "  [3/3] Preparing USDZ (PLY transform for asset swap)..."
    local local_path="${USDZ_DIR}/${clip_id}.usdz"
    if [ -f "$local_path" ]; then
      python3 "${SCRIPT_DIR}/prepare-usdz.py" "$local_path" || {
        echo "         ⚠ prepare-usdz.py failed (non-fatal — scene still usable without asset swap)"
      }
    else
      echo "         ⚠ Local USDZ not found — run without --no-sync to enable prepare"
    fi
  else
    echo ""
    echo "  [3/3] Skipping USDZ preparation (use --prepare to enable)"
  fi

  echo ""
  echo "  ════════════════════════════════════════════"
  echo "  ✓ Scene ${clip_id} ingested successfully!"
  echo ""
  echo "  Next steps:"
  echo "    • Open UI: http://$(TOKEN=$(curl -sf -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds:60' 2>/dev/null) && curl -sf -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null || echo '<instance-ip>'):8080"
  echo "    • Or run:  ~/run-alpasim.sh ${clip_id}"
  echo "  ════════════════════════════════════════════"
}

# ── Main ──
main() {
  local action="${1:-}"
  local do_sync=true
  local do_prepare=false
  local clip_id=""

  # Parse arguments
  while [ $# -gt 0 ]; do
    case "$1" in
      --list|-l)       action="list" ;;
      --all|-a)        action="all" ;;
      --no-sync)       do_sync=false ;;
      --prepare|-p)    do_prepare=true ;;
      --help|-h)
        head -40 "$0" | grep "^#" | sed 's/^# \?//'
        exit 0
        ;;
      -*)
        echo "Unknown option: $1"
        echo "Run with --help for usage."
        exit 1
        ;;
      *)
        if [ -z "$clip_id" ]; then
          clip_id="$1"
          action="ingest"
        fi
        ;;
    esac
    shift
  done

  resolve_buckets

  case "${action:-list}" in
    list)
      list_available
      echo ""
      echo "To ingest a scene:  $0 <clip_id>"
      echo "To ingest all:      $0 --all"
      ;;
    all)
      local scenes
      scenes=$(aws s3 ls "s3://${NUREC_BUCKET}/" --region "$REGION" 2>/dev/null \
        | awk '/PRE pai_/ {gsub(/\/$/, "", $2); print $2}')

      if [ -z "$scenes" ]; then
        echo "No scenes found in NuRec output."
        exit 1
      fi

      local count=0
      for scene in $scenes; do
        # Only ingest scenes that have a repackaged USDZ or raw training output
        if aws s3 ls "s3://${NUREC_BUCKET}/${scene}/usdz/repackaged.usdz" --region "$REGION" &>/dev/null || \
           aws s3 ls "s3://${NUREC_BUCKET}/staging/${scene}/artifacts/last.usdz" --region "$REGION" &>/dev/null; then
          ingest_scene "$scene" "$do_sync" "$do_prepare"
          count=$((count + 1))
          echo ""
        fi
      done
      echo "Ingested ${count} scene(s)."
      ;;
    ingest)
      ingest_scene "$clip_id" "$do_sync" "$do_prepare"
      ;;
    *)
      list_available
      ;;
  esac
}

main "$@"
