#!/bin/bash
# =============================================================================
# nurec_novel_views.sh — NuRec novel view synthesis (videos from a camera that is moved and rotated)
#   The official mode=val procedure (docs.nvidia.com/nurec "Generate Novel Views with NuRec"). The views go into the
#   folder of the finished nurec run TRAIN_RUN: the GPU role writes only there. AUX_S3: the aux folder that it reused.
#   SHIFT_M is [x,y,z] in m (default 2 m to the left), ROT_DEG roll-pitch-yaw in degrees.
# =============================================================================
set -uo pipefail

BUCKET="${BUCKET:?}"
SCENE="${SCENE:-}"
TRAIN_RUN="${TRAIN_RUN:-}"
SHIFT_M="${SHIFT_M:-[0,2,0]}"
ROT_DEG="${ROT_DEG:-[0,0,0]}"
VIEW_NAME="${VIEW_NAME:-left2m}"
# PAI_SCRATCH: the NVMe instance store, where the instance has one
DS="${PAI_SCRATCH:-/opt}/dataset"
OUT="${PAI_SCRATCH:-/opt}/output"
brief() { echo "$(date -u +%H:%M:%SZ) $*" | aws s3 cp - "$BRIEF"; }
trap 'shutdown -h +2' EXIT
[ -n "$TRAIN_RUN" ] || { echo "FAIL: TRAIN_RUN=<the run ID of a finished pai launch nurec run> is required"; exit 1; }
[ -n "$SCENE" ] || { echo "FAIL: SCENE=<the folder of datasets/ that TRAIN_RUN trained on> is required"; exit 1; }
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" \
  || { echo "FAIL: no scripts/run_paths.sh or layout.py (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
TRAIN_DIR=$(pai_run_dir artifacts nurec "$TRAIN_RUN") \
  && pai_find_run artifacts nurec "$TRAIN_RUN" "$BUCKET" >/dev/null \
  || { echo "FAIL: TRAIN_RUN=$TRAIN_RUN: no folder of that nurec run in s3://$BUCKET/"; exit 1; }
S3="s3://$BUCKET/${TRAIN_DIR%/}"
BRIEF="$S3/novelview_${VIEW_NAME}.brief"
# Generated from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
brief "boot: pulling the NuRec run image + dataset + training output"
aws s3 cp "s3://$BUCKET/code/scripts/nurec_images.sh" /opt/nurec_images.sh --quiet && . /opt/nurec_images.sh \
  || { brief "FAIL: no code/scripts/nurec_images.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
NUREC_DOCKER=docker nurec_images_pull run || { brief "FAIL: $NUREC_IMAGES_ERR"; exit 1; }
NRE_IMAGE="$NUREC_RUN_IMAGE"
mkdir -p "$DS" "$OUT"
aws s3 sync "s3://$BUCKET/datasets/$SCENE/" "$DS/"
# next to the sequence, as run_nurec.sh trained on it (dataset.aux_data=True)
aws s3 sync "${AUX_S3:-$S3/aux/}" "$DS/" --exclude '*' --include '*.aux*' && ls "$DS"/*.aux* >/dev/null 2>&1 \
  || { brief "FAIL: no *.aux* files in ${AUX_S3:-$S3/aux/} (AUX_S3: the aux folder that TRAIN_RUN reused)"; exit 1; }
aws s3 sync "$S3/output/" "$OUT/"

find_run() {
  ls -1 "$OUT" | while read -r d; do
    [ -f "$OUT/$d/config/parsed.yaml" ] && [ -f "$OUT/$d/checkpoints/last.ckpt" ] && echo "$d" && break
  done
}
RUN_ID=$(find_run)
if [ -z "$RUN_ID" ]; then
  brief "FAIL: no trained run found under $S3/output/"
  exit 1
fi
brief "novel view: run=$RUN_ID shift=$SHIFT_M rot=$ROT_DEG"

# parsed.yaml holds the training fixes (camera_ids, subsample, normal loss): no arguments for them here
docker run --gpus all --shm-size=16g \
  -v "$DS":/workdir/dataset -v "$OUT":/workdir/output \
  "$NRE_IMAGE" main \
  --config-name=/workdir/output/$RUN_ID/config/parsed.yaml \
  mode=val \
  resume=/workdir/output/$RUN_ID/checkpoints/last.ckpt \
  out_dir=/workdir/output \
  dataset.val_sensor_transl_delta_m="$SHIFT_M" \
  dataset.val_sensor_rot_delta_deg="$ROT_DEG"
RC=$?

if [ $RC -eq 0 ]; then
  # MP4 files (render, depth, opacity) and metrics.yaml
  aws s3 sync "$OUT/val/" "$S3/novelviews/$VIEW_NAME/"
  brief "done: rc=0, novel views synced to novelviews/$VIEW_NAME/"
else
  brief "FAIL: rc=$RC"
fi
