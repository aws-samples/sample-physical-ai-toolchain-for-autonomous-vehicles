#!/bin/bash
# =============================================================================
# run_autolabel.sh — Stage 3: lidar 3D cuboid auto-labelling (CenterPoint V3 / OpenPCDet)
#
# CenterPoint adds 3D boxes to lidar point clouds, a greedy tracker makes tracks, and the result is an NCore
# CuboidsComponent (docs/autolabel.md). One CUDA GPU; it runs once and terminates itself.
# Input, one of (default: DEFAULT_CLIP):
#   CLIP_ID=<uuid>                       HF nvidia/PhysicalAI-Autonomous-Vehicles-NCore (gated: NVIDIA AV Dataset
#                                        License)
#   DATASET_S3=s3://<bucket>/datasets/…  an NCore (V4) sequence (one .json + .zarr.itar)
#   POINTS_S3=s3://<bucket>/datasets/…   *.npy / *.bin point clouds, or the points of launch cosmos3-auto LIDAR_OUT=1
# Model: CHECKPOINT_S3, or the checkpoint.pth of launch autolabel-train. The repository ships no weights.
#   Their licence is unverified: check each checkpoint you bring. Fine-tuned weights inherit the licence of the
#   initial weights.
#   Pin it with CHECKPOINT_SHA256, or with the <ckpt>.sha256 next to it (autolabel-train writes it).
# scripts/autolabel/pcdet_env.sh, shared with launch autolabel-train, holds the env, the build and the checkpoint pin.
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
CLIP_ID="${CLIP_ID:-}"
DATASET_S3="${DATASET_S3:-}"
POINTS_S3="${POINTS_S3:-}"
CHECKPOINT_S3="${CHECKPOINT_S3:-s3://$BUCKET/datasets/autolabel/model/centerpoint_v3.pth}"
CHECKPOINT_SHA256="${CHECKPOINT_SHA256:-}"
MODEL_CONFIG_S3="${MODEL_CONFIG_S3:-}"     # empty = the bundled config
LIDAR_ID="${LIDAR_ID:-lidar_top_360fov}"
SCORE_THRESH="${SCORE_THRESH:-0.3}"
FRAME_STEP="${FRAME_STEP:-1}"
MAX_FRAMES="${MAX_FRAMES:-}"
MIN_TRACK_LEN="${MIN_TRACK_LEN:-1}"
CLASS_MAP="${CLASS_MAP:-}"                 # JSON, for example '{"traffic_cone":"traffic_cone"}'
POINT_DIMS="${POINT_DIMS:-4}"              # float32 values per point of a POINTS_S3 *.bin
FRAME_ID="${FRAME_ID:-lidar}"              # the reference_frame_id of the POINTS_S3 points
INTENSITY_SCALE="${INTENSITY_SCALE:-1.0}"  # 0.00392157 for intensity in 0–255; 255 for raw-nuScenes weights on [0, 1]
INPUT_Z_OFFSET="${INPUT_Z_OFFSET:-0}"     # m added to the points' z for the model: -1.84 for nuScenes-frame weights on a rig frame
ALLOW_PICKLE="${ALLOW_PICKLE:-0}"          # 1 = load the checkpoint with weights_only=False (trusted checkpoints only)
ALLOW_UNPINNED="${ALLOW_UNPINNED:-0}"      # 1 = run without sha256 (the manifest records unpinned)
# 1 = reuse the OpenPCDet build from the S3 Files cache. Off by default: every GPU job can write the cache, so no code
# runs from it (base_stack.py).
OPENPCDET_BUILD_CACHE="${OPENPCDET_BUILD_CACHE:-0}"
# pins.env comes after the billing guard
HF_DATASET=nvidia/PhysicalAI-Autonomous-Vehicles-NCore
DEFAULT_CLIP=100ae358-f548-49b8-af4d-c0afdbcfe9ed   # the same sample clip as run_nurec.sh

# Only from the starter of the run: without it, the runner stops after its billing guard
RUN_ID="${RUN_ID:-}"
# PAI_SCRATCH = the NVMe instance store. Instance types without one, Batch and HyperPod use /opt.
WORK="${PAI_SCRATCH:-/opt}/autolabel"
CODE=$WORK/code MODEL=$WORK/model IN=$WORK/input OUT=$WORK/output
mkdir -p "$CODE" "$MODEL" "$IN" "$OUT"
LOG=$WORK/autolabel.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard: the user data's shutdown -h +UD_GUARD_MIN (from the starter of the run)
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch autolabel)"; sudo shutdown -h +2; exit 1; }
sudo shutdown -h +"$UD_GUARD_MIN" 2>/dev/null || true   # the trap below handles a normal end
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch autolabel)"; sudo shutdown -h +2; exit 1; }
# The run's folder: the only one its role writes
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts autolabel "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
# run.json has the format of all runners; manifest.json keeps the auto-label details
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin autolabel "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/autolabel.log" --quiet || true; }
( while sleep 60; do aws s3 cp "$LOG" "$S3/autolabel.log" --quiet; done ) &
LOOP_PID=$!
trap 'RC_EXIT=$?; kill $LOOP_PID 2>/dev/null; phase "EXIT trap: syncing logs"; run_manifest_finish "$RC_EXIT"; sudo shutdown -h +2' EXIT
fail() { phase "FAIL: $*"; exit 1; }
# Pinned values, generated from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
HF_REVISION="${HF_REVISION:-$PIN_HF_DATASET_REV}"   # the dataset commit
HF_HUB_VERSION="$PIN_HF_HUB_VERSION"   # snapshot_download must return snapshots/<commit>

# --- 0. Check the input (fail before the long setup) ---
N=0; for v in "$CLIP_ID" "$DATASET_S3" "$POINTS_S3"; do [ -n "$v" ] && N=$((N + 1)); done
[ "$N" -le 1 ] || fail "set only one of CLIP_ID, DATASET_S3, POINTS_S3"
[ "$N" = 0 ] && CLIP_ID=$DEFAULT_CLIP
# Only Cosmos3InstanceRole can write the cosmos3 run folders. The rule of stages.py cosmos3_points_run, which also
# checks that the dt is the ID's date.
points_ok() {
  [[ "$1" == "s3://$BUCKET/datasets/"* ]] && return 0
  [[ "${1#s3://$BUCKET/}" =~ ^runs/stage=cosmos3/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/run_id=[0-7][0-9a-hjkmnp-tv-z]{25}/outputs/[a-z0-9_]{1,64}/[A-Za-z0-9_-]+_points/?$ ]]
}
[ -z "$DATASET_S3" ] || [[ "$DATASET_S3" == "s3://$BUCKET/datasets/"* || "$DATASET_S3" == "s3://$BUCKET/ncore/"* ]] || fail "$DATASET_S3 must be under s3://$BUCKET/datasets/ or ncore/"
[ -z "$POINTS_S3" ] || points_ok "$POINTS_S3" \
  || fail "$POINTS_S3 must be under s3://$BUCKET/datasets/ or the points of a cosmos3-auto run (<its run folder>outputs/<preset>/<name>_points/)"
# Weights and config only from what other GPU jobs cannot write: datasets/ and the autolabel-train run folders (only
# AutolabelTrainInstanceRole)
for v in "$CHECKPOINT_S3" "$MODEL_CONFIG_S3"; do
  [ -z "$v" ] || [[ "$v" == "s3://$BUCKET/datasets/"* || "$v" == "s3://$BUCKET/runs/stage=autolabel-train/"* ]] && [[ "$v" != *..* ]] \
    || fail "$v must be under s3://$BUCKET/datasets/ or an autolabel-train run folder (not writable by other GPU jobs)"
done
aws s3 cp "s3://$BUCKET/code/scripts/autolabel/" "$CODE/" --recursive --quiet || fail "cannot download scripts/autolabel/"
. "$CODE/pcdet_env.sh" || fail "cannot load scripts/autolabel/pcdet_env.sh (redeploy PhysicalAiAutoBase)"
# The params.py of run-gpu.sh, as inference starts 20–40 minutes later. HF_REVISION must be a 40-hex commit (except
# with ALLOW_UNPINNED=1).
env CLIP_ID="$CLIP_ID" DATASET_S3="$DATASET_S3" POINTS_S3="$POINTS_S3" CHECKPOINT_SHA256="$CHECKPOINT_SHA256" \
  LIDAR_ID="$LIDAR_ID" FRAME_ID="$FRAME_ID" SCORE_THRESH="$SCORE_THRESH" FRAME_STEP="$FRAME_STEP" MAX_FRAMES="$MAX_FRAMES" \
  MIN_TRACK_LEN="$MIN_TRACK_LEN" CLASS_MAP="$CLASS_MAP" POINT_DIMS="$POINT_DIMS" INTENSITY_SCALE="$INTENSITY_SCALE" INPUT_Z_OFFSET="$INPUT_Z_OFFSET" \
  ALLOW_PICKLE="$ALLOW_PICKLE" ALLOW_UNPINNED="$ALLOW_UNPINNED" OPENPCDET_BUILD_CACHE="$OPENPCDET_BUILD_CACHE" \
  HF_REVISION="$HF_REVISION" python3 -I "$CODE/params.py" || fail "invalid parameters (see above)"
echo "run_id=$RUN_ID output=$S3/ input=${CLIP_ID:+clip $CLIP_ID}${DATASET_S3:+ncore $DATASET_S3}${POINTS_S3:+points $POINTS_S3} checkpoint=$CHECKPOINT_S3"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || fail "no NVIDIA GPU"

# --- 1. Model (pinned by sha256) ---
phase "model: $CHECKPOINT_S3"
pcdet_checkpoint "$CHECKPOINT_S3" "$MODEL"   # CKPT / CHECKPOINT_SHA256 / CKPT_PIN_SRC (pcdet_env.sh)
if [ -n "$MODEL_CONFIG_S3" ]; then
  CFG="$MODEL/$(basename "$MODEL_CONFIG_S3")"
  aws s3 cp "$MODEL_CONFIG_S3" "$CFG" --quiet || fail "config not found: $MODEL_CONFIG_S3"
else
  CFG="$CODE/centerpoint_pai_finetune_v3.yaml"
fi

export HOME="${HOME:-/root}"   # cloud-init (user data) starts the runner without HOME
# The S3 Files cache (HF_HOME, PIP_CACHE_DIR), if it is there
aws s3 cp "s3://$BUCKET/code/scripts/cache.sh" /opt/cache.sh --quiet && source /opt/cache.sh
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh && install_uv \
  || fail "uv install (scripts/fetch_verified.sh)"
export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"

# --- 2. Input ---
INPUT_ARGS=(); HF_COMMIT=""
if [ -n "$POINTS_S3" ]; then
  phase "input: point clouds $POINTS_S3"
  aws s3 sync "${POINTS_S3%/}/" "$IN/" --only-show-errors || fail "cannot download $POINTS_S3"
  find "$IN" -maxdepth 1 \( -name '*.npy' -o -name '*.bin' \) | grep -q . || fail "no *.npy / *.bin point clouds under $POINTS_S3"
  INPUT_ARGS=(--points-dir "$IN" --point-dims "$POINT_DIMS" --frame-id "$FRAME_ID")
else
  if [ -n "$DATASET_S3" ]; then
    phase "input: NCore sequence $DATASET_S3"
    aws s3 sync "${DATASET_S3%/}/" "$IN/" --only-show-errors || fail "cannot download $DATASET_S3"
  else
    phase "input: PhysicalAI-AV clip $CLIP_ID ($HF_DATASET@$HF_REVISION, lidar + poses only)"
    # The HF token (Secrets Manager, scripts/hf_token.sh) and the licence acceptance of the gated dataset (stop before
    # the download).
    aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" /opt/hf_token.sh --quiet && . /opt/hf_token.sh && hf_token_export \
      && hf_token_check "$HF_DATASET" || fail "Hugging Face token or licence for $HF_DATASET (the hf lines above)"
    run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account of the licence acceptance (name only, no token)
    # Not the cameras (about 1 GB each): the meta JSON, the pose and intrinsics store and the lidar store only
    SNAP=$(timeout 30m uvx --with "huggingface_hub[hf_xet]==$HF_HUB_VERSION" python -c '
import sys
from huggingface_hub import snapshot_download
cid, lid = sys.argv[2], sys.argv[3]
print(snapshot_download(repo_id=sys.argv[1], repo_type="dataset", revision=sys.argv[4], allow_patterns=[
    f"clips/{cid}/pai_{cid}.json", f"clips/{cid}/pai_{cid}.ncore4.zarr.itar", f"clips/{cid}/pai_{cid}.ncore4-{lid}.zarr.itar"]))
' "$HF_DATASET" "$CLIP_ID" "$LIDAR_ID" "$HF_REVISION" | tail -1)
    [ -d "$SNAP/clips/$CLIP_ID" ] \
      || fail "clip download, snapshot='$SNAP' (a 403 above = accept the NVIDIA AV Dataset License on huggingface.co/datasets/$HF_DATASET)"
    HF_COMMIT=$(basename "$SNAP")   # the snapshot directory name = the resolved commit
    cp -L "$SNAP/clips/$CLIP_ID/"* "$IN/" || fail "copy clip files"
    META="pai_$CLIP_ID.json"
    [ -f "$IN/$META" ] || fail "$META missing in the clip"
    ls "$IN"/*"-$LIDAR_ID.zarr.itar" >/dev/null 2>&1 || fail "clip $CLIP_ID has no $LIDAR_ID store (set LIDAR_ID)"
  fi
  if [ -z "${META:-}" ]; then
    # A sequence has one meta JSON, as in run_nurec.sh
    META=$(cd "$IN" && ls -1 *.json 2>/dev/null)
    [ "$(echo "$META" | grep -c .)" = 1 ] || fail "expected exactly one sequence .json in the input, found: ${META:-none}"
  fi
  INPUT_ARGS=(--ncore-meta "$IN/$META" --lidar-id "$LIDAR_ID")
fi
ls -la "$IN" | head -40

# --- 3. Python environment (pinned; pcdet_env.sh) ---
VENV=$WORK/venv
pcdet_python_env "$VENV"   # PY

# --- 4. OpenPCDet (pinned commit + CUDA extensions, no patches; pcdet_env.sh) ---
PCD=$WORK/OpenPCDet
pcdet_build "$PCD"   # CUDA_HOME

# --- 5. Inference + tracking ---
# The run information for the manifest: Python builds the JSON, never the shell
RUN_ID="$RUN_ID" S3="$S3" CLIP_ID="$CLIP_ID" DATASET_S3="$DATASET_S3" POINTS_S3="$POINTS_S3" HF_DATASET="$HF_DATASET" \
HF_REVISION="$HF_REVISION" HF_COMMIT="$HF_COMMIT" CHECKPOINT_S3="$CHECKPOINT_S3" CHECKPOINT_SHA256="${CHECKPOINT_SHA256,,}" \
CKPT_PIN_SRC="$CKPT_PIN_SRC" CUDA_TOOLKIT="${CUDA_HOME##*/}" MODEL_CONFIG_S3="$MODEL_CONFIG_S3" OPENPCDET_COMMIT="$OPENPCDET_COMMIT" OPENPCDET_REPO="$OPENPCDET_REPO" \
INSTANCE_TYPE="$(curl -sf -H "X-aws-ec2-metadata-token: $(curl -sf -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" http://169.254.169.254/latest/meta-data/instance-type)" \
"$PY" - > $WORK/provenance.json <<'EOF' || fail "write provenance"
import json, os
e = os.environ.get
src = {"clip": {"source": "huggingface", "dataset": e("HF_DATASET"), "clip_id": e("CLIP_ID"),
                "revision": e("HF_REVISION"), "resolved_commit": e("HF_COMMIT")} if e("CLIP_ID") else None,
       "ncore": {"source": "s3", "uri": e("DATASET_S3")} if e("DATASET_S3") else None,
       "points": {"source": "s3", "uri": e("POINTS_S3")} if e("POINTS_S3") else None}
print(json.dumps({
    "run_id": e("RUN_ID"), "output_uri": e("S3") + "/", "instance_type": e("INSTANCE_TYPE") or None,
    "cuda_toolkit": e("CUDA_TOOLKIT"),
    "input": next(v for v in src.values() if v),
    "model": {"checkpoint_s3": e("CHECKPOINT_S3"), "checkpoint_sha256": e("CHECKPOINT_SHA256") or None,
              "checkpoint_pin": e("CKPT_PIN_SRC"), "config_s3": e("MODEL_CONFIG_S3") or "bundled:scripts/autolabel/centerpoint_pai_finetune_v3.yaml",
              "openpcdet_repo": e("OPENPCDET_REPO"), "openpcdet_commit": e("OPENPCDET_COMMIT")},
}))
EOF
[ -n "$CLIP_ID" ] && run_record input "hf://datasets/$HF_DATASET/clips/$CLIP_ID/" "clip:$CLIP_ID" "${HF_COMMIT:-$HF_REVISION}"
[ -n "$DATASET_S3" ] && run_record input "${DATASET_S3%/}/" ncore
[ -n "$POINTS_S3" ] && run_record input "$POINTS_S3" points
run_record input "$CHECKPOINT_S3" checkpoint
[ -n "$MODEL_CONFIG_S3" ] && run_record input "$MODEL_CONFIG_S3" model_config
run_record model "centerpoint:$(basename "$CHECKPOINT_S3")" "${CHECKPOINT_SHA256:+sha256:${CHECKPOINT_SHA256,,}}" s3
run_record code openpcdet "$OPENPCDET_REPO" "$OPENPCDET_COMMIT"
for v in SCORE_THRESH FRAME_STEP MAX_FRAMES MIN_TRACK_LEN LIDAR_ID INTENSITY_SCALE INPUT_Z_OFFSET; do [ -n "${!v:-}" ] && run_record param "${v,,}" "${!v}"; done
phase "infer + track (score>=$SCORE_THRESH, step=$FRAME_STEP${MAX_FRAMES:+, max $MAX_FRAMES frames}, min_track_len=$MIN_TRACK_LEN)"
# The "=" form: Python 3.12 argparse reads a negative value such as -1e-3 as an option
ARGS=("${INPUT_ARGS[@]}" --config "$CFG" --checkpoint "$CKPT" --out "$OUT" --provenance $WORK/provenance.json
      --score-thresh "$SCORE_THRESH" --frame-step "$FRAME_STEP" --min-track-len "$MIN_TRACK_LEN"
      --intensity-scale="$INTENSITY_SCALE" --input-z-offset="$INPUT_Z_OFFSET")
[ -n "$MAX_FRAMES" ] && ARGS+=(--max-frames "$MAX_FRAMES")
[ -n "$CLASS_MAP" ] && ARGS+=(--class-map "$CLASS_MAP")
[ "$ALLOW_PICKLE" = 1 ] && ARGS+=(--allow-pickle)
(cd "$PCD" && SPCONV_DIST="$SPCONV_DIST" PYTHONPATH="$PCD" "$PY" "$CODE/autolabel_infer.py" "${ARGS[@]}" 2>&1 | tee $WORK/infer.log; exit "${PIPESTATUS[0]}")
RC=$?
aws s3 cp $WORK/infer.log "$S3/infer.log" --quiet || true

phase "collect results"
aws s3 sync "$OUT/" "$S3/" --only-show-errors || fail "upload results to $S3/"

# Top-down views (NCore only: point files have no ego pose) after the labels are in S3, so that a slow view cannot
# keep them out of S3 before the billing guard
if [ "$RC" -eq 0 ] && [ "${INPUT_ARGS[0]}" = --ncore-meta ] && [ -s "$OUT/detections.jsonl" ] && [ -s "$OUT/tracks.json" ]; then
  phase "top-down views"
  timeout 20m "$PY" -I "$CODE/topdown_views.py" --ncore-meta "${INPUT_ARGS[1]}" --lidar-id "$LIDAR_ID" --run-dir "$OUT" \
    2>&1 | tail -n 20 || echo "top-down views not written (the labels are)"
  aws s3 sync "$OUT/" "$S3/" --only-show-errors || echo "top-down views not uploaded (the labels are)"
fi
if [ "$RC" -eq 0 ] && [ -s "$OUT/manifest.json" ] && [ -s "$OUT/cuboids.json" ]; then
  SUMMARY=$("$PY" -c 'import json,sys; c=json.load(open(sys.argv[1]))["counts"]; print("%d frames, %d cuboid observations in %d tracks" % (c["frames"], c["observations"], c["tracks"]))' "$OUT/manifest.json")
  phase "SUCCESS: $SUMMARY -> $S3/"
else
  phase "INCOMPLETE: rc=$RC (see infer.log)"
  exit 1
fi
# The trap does the last log sync and the shutdown.
