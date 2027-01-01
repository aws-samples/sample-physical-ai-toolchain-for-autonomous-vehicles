#!/bin/bash
# =============================================================================
# run_annotation.sh: makes review videos with the 3D cuboids and raw detections of an auto-label run (launch
# autolabel) projected onto the camera images
#
# What it does: from cuboids.json / detections.jsonl in runs/autolabel/<AUTOLABEL_RUN>/ and the camera images of the
#       NCore (V4) clip that the run read (the input in manifest.json; for a PhysicalAI-AV clip, the same HF commit),
#       it makes one mp4 per camera with the 2D boxes drawn, and bev.mp4: the lidar points of the same frames from
#       above with the same boxes. If the clip has ground-truth cuboids, it draws them too (in another colour).
#       One runner reads the clip once, draws all cameras and terminates itself.
# Input: AUTOLABEL_RUN=<run-id> (required). By default the clip comes from the run's manifest.json. Overrides:
#       CLIP_ID=<uuid> / DATASET_S3=s3://<bucket>/datasets/... (an NCore sequence). A POINTS_S3 run (no cameras)
#       cannot be drawn.
# Optional: CAMERAS=all|cam1,cam2 (default: the clip's front camera, camera_front_wide_120fov in a PhysicalAI-AV clip;
#       scripts/annotation/overlay.py default_cameras) / SOURCE=cuboids|detections|both (default
#       cuboids) / MIN_SCORE / FRAME_STEP / MAX_FRAMES / FPS=10 / HF_REVISION (default = the commit of the
#       autolabel run) / ALLOW_UNPINNED=1 (accepts a branch or tag in HF_REVISION)
# Output: s3://$BUCKET/runs/stage=annotation/dt=<dt>/run_id=<RUN_ID>/{<camera>.mp4, bev.mp4, overlays.json, render.json,
#       run.json, annotation.log}
# Note: videos made from PhysicalAI-AV clips fall under the NVIDIA AV Dataset License. They must not leave the
#    private artifacts bucket and the desktop. Do not publish or share them.
# It writes only to runs/stage=annotation/ (AnnotationInstanceRole, stacks/annotation_stack.py).
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
AUTOLABEL_RUN="${AUTOLABEL_RUN:-}"
CLIP_ID="${CLIP_ID:-}"
DATASET_S3="${DATASET_S3:-}"
CAMERAS="${CAMERAS:-default}"  # default: extract_frames.py takes the clip's front camera (overlay.default_cameras)
# The camera files of a PhysicalAI-AV clip download: its front camera by default (overlay.DEFAULT_CAMERA)
HF_CAMERAS=$([ "$CAMERAS" = default ] && echo camera_front_wide_120fov || echo "$CAMERAS")
SOURCE="${SOURCE:-cuboids}"
MIN_SCORE="${MIN_SCORE:-0}"
FRAME_STEP="${FRAME_STEP:-1}"
MAX_FRAMES="${MAX_FRAMES:-}"
FPS="${FPS:-10}"
HF_REVISION="${HF_REVISION:-}"
ALLOW_UNPINNED="${ALLOW_UNPINNED:-0}"      # 1 = a branch or tag in HF_REVISION (run.json records the resolved commit)
# --- Pins (nvidia-ncore, torch, numpy, pillow, huggingface_hub come from pins.env, read after the billing guard) ---
PYTHON_VERSION=3.12   # not 3.14: the torch of PIN_NCORE_TORCH_PIP has no cp314 wheel
HF_DATASET=nvidia/PhysicalAI-Autonomous-Vehicles-NCore

# RUN_ID comes only from the starter of the run; without it, the runner stops after its billing guard
RUN_ID="${RUN_ID:-}"
# PAI_SCRATCH = the NVMe instance store (stacks/sfn_runner/instance_store.sh in UserData). Instance types without
# one, Batch and HyperPod use /opt.
WORK="${PAI_SCRATCH:-/opt}/annotation"
CODE=$WORK/code IN=$WORK/input RUN=$WORK/autolabel FR=$WORK/frames OUT=$WORK/output
mkdir -p "$CODE" "$IN" "$RUN" "$FR" "$OUT"
LOG=$WORK/annotation.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard (minutes), the same as the user data's: UD_GUARD_MIN is the user data's shutdown -h +N, from the
# starter of the run (the stage's guard: stacks/sfn_runner/stages.py, or [stages.annotation] guard_min of pai.toml).
# Without it, the runner stops at once.
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch annotation)"; sudo shutdown -h +2; exit 1; }
sudo shutdown -h +"$UD_GUARD_MIN" 2>/dev/null || true   # billing guard (the trap below handles a normal end)
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch annotation)"; sudo shutdown -h +2; exit 1; }
# The run's folder, runs/stage=annotation/dt=<dt>/run_id=<RUN_ID>/: the only one its role writes (scripts/run_paths.sh
# with layout.py next to it)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts annotation "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin annotation "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/annotation.log" --quiet || true; }
( while sleep 60; do aws s3 cp "$LOG" "$S3/annotation.log" --quiet; done ) &
LOOP_PID=$!
trap 'RC_EXIT=$?; kill $LOOP_PID 2>/dev/null; phase "EXIT trap: syncing logs"; run_manifest_finish "$RC_EXIT"; sudo shutdown -h +2' EXIT
fail() { phase "FAIL: $*"; exit 1; }
# The pins (generated from pins/; PhysicalAiAutoBase puts them at s3://$BUCKET/code/scripts/pins.env;
# docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
# The venv of the NCore SDK (nvidia-ncore, numpy, pillow) and its dependency torch (the projection is only CPU math
# of the camera model, so the CPU wheel)
read -ra NCORE_PINS <<< "$PIN_NCORE_VENV_PIP"
read -ra TORCH_PINS <<< "$PIN_NCORE_TORCH_PIP"
NCORE_VERSION=$(printf '%s\n' "${NCORE_PINS[@]}" | sed -n 's/^nvidia-ncore==//p')   # recorded in run.json
HF_HUB_VERSION="$PIN_HF_HUB_VERSION"

# --- 0. Check the inputs (fail before the heavy set-up) ---
aws s3 cp "s3://$BUCKET/code/scripts/annotation/" "$CODE/" --recursive --quiet || fail "cannot download scripts/annotation/"
env AUTOLABEL_RUN="$AUTOLABEL_RUN" CLIP_ID="$CLIP_ID" DATASET_S3="$DATASET_S3" CAMERAS="$CAMERAS" SOURCE="$SOURCE" \
  MIN_SCORE="$MIN_SCORE" FRAME_STEP="$FRAME_STEP" MAX_FRAMES="$MAX_FRAMES" FPS="$FPS" HF_REVISION="$HF_REVISION" \
  ALLOW_UNPINNED="$ALLOW_UNPINNED" python3 -I "$CODE/params.py" || fail "invalid parameters (see above)"
[ -z "$DATASET_S3" ] || [[ "$DATASET_S3" == "s3://$BUCKET/datasets/"* || "$DATASET_S3" == "s3://$BUCKET/ncore/"* ]] || fail "DATASET_S3 must be under s3://$BUCKET/datasets/ or ncore/"
# The folder of the autolabel run (scripts/run_paths.sh, loaded above)
AL_DIR=$(pai_find_run artifacts autolabel "$AUTOLABEL_RUN" "$BUCKET") \
  || fail "AUTOLABEL_RUN=$AUTOLABEL_RUN: no folder of that autolabel run in s3://$BUCKET/"
AL="s3://$BUCKET/${AL_DIR%/}"
for f in manifest.json cuboids.json detections.jsonl; do
  aws s3 cp "$AL/$f" "$RUN/$f" --quiet || fail "$AL/$f not found (is AUTOLABEL_RUN a finished autolabel run?)"
done
run_record input "$AL/" autolabel
# The input clip (input in manifest.json; without an override, the same clip and the same commit). The autolabel
# run's role can also write manifest.json: params.py manifest gives its values only in the form of the operator's
# input (one word each, a clip UUID, a 40-hex commit, a sequence under datasets/ or ncore/, a sensor ID)
IFS=$'\t' read -r M_TYPE M_CLIP M_URI M_COMMIT M_LIDAR M_REF \
  < <(python3 -I "$CODE/params.py" manifest "$RUN/manifest.json" "$BUCKET") && [ -n "$M_REF" ] \
  || fail "the input in $AL/manifest.json (above)"
[ "$M_TYPE" = points ] && [ -z "$CLIP_ID$DATASET_S3" ] \
  && fail "autolabel run $AUTOLABEL_RUN used POINTS_S3 (point clouds only, no cameras): set CLIP_ID= or DATASET_S3= for the camera frames"
if [ -z "$CLIP_ID$DATASET_S3" ]; then
  [ "$M_CLIP" != - ] && CLIP_ID=$M_CLIP
  [ "$M_URI" != - ] && [ -z "$CLIP_ID" ] && DATASET_S3=$M_URI
fi
[ -n "$CLIP_ID$DATASET_S3" ] || fail "no clip in $AL/manifest.json: set CLIP_ID= or DATASET_S3="
[ -z "$HF_REVISION" ] && [ "$M_COMMIT" != - ] && [ "$CLIP_ID" = "$M_CLIP" ] && HF_REVISION=$M_COMMIT
HF_REVISION="${HF_REVISION:-$PIN_HF_DATASET_REV}"   # else the dataset commit from pins.env
# As for HF_DATASET_REV, only a 40-hex commit, also for the manifest value (except with ALLOW_UNPINNED=1)
[[ "$HF_REVISION" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || fail "HF_REVISION must be a 40-hex commit of $HF_DATASET (ALLOW_UNPINNED=1 to override)"
LIDAR_ID=$([ "$M_LIDAR" != - ] && echo "$M_LIDAR" || echo lidar_top_360fov)
echo "run_id=$RUN_ID output=$S3/ autolabel=$AL/ clip=${CLIP_ID:-$DATASET_S3} cameras=$CAMERAS source=$SOURCE ref=$M_REF"

export HOME="${HOME:-/root}"
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh && install_uv \
  || fail "uv install (scripts/fetch_verified.sh)"
export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"

# --- 1. The clip (the camera stores of the selected cameras and the store of LIDAR_ID, whose points bev.mp4 draws) ---
HF_COMMIT=""
if [ -n "$DATASET_S3" ]; then
  phase "input: NCore sequence $DATASET_S3"
  aws s3 sync "${DATASET_S3%/}/" "$IN/" --only-show-errors || fail "cannot download $DATASET_S3"
  META=$(cd "$IN" && ls -1 *.json 2>/dev/null)
  [ "$(echo "$META" | grep -c .)" = 1 ] || fail "expected exactly one sequence .json in $DATASET_S3, found: ${META:-none}"
  run_record input "${DATASET_S3%/}/" ncore
else
  phase "input: PhysicalAI-AV clip $CLIP_ID ($HF_DATASET@$HF_REVISION, cameras $HF_CAMERAS)"
  # The HF token (Secrets Manager; scripts/hf_token.sh) and the acceptance of the gated dataset (stop before the
  # download)
  aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" /opt/hf_token.sh --quiet && . /opt/hf_token.sh && hf_token_export \
    && hf_token_check "$HF_DATASET" || fail "Hugging Face token or licence for $HF_DATASET (the hf lines above)"
  # run.json: the HF account whose acceptance the download used (name only, never the token)
  run_record hf_account "$HF_ACCOUNT"
  SNAP=$(timeout 45m uvx --with "huggingface_hub[hf_xet]==$HF_HUB_VERSION" python -c '
import sys
from huggingface_hub import snapshot_download
repo, cid, cams, rev, lid = sys.argv[1:6]
pats = [f"clips/{cid}/pai_{cid}.json", f"clips/{cid}/pai_{cid}.ncore4.zarr.itar",
        f"clips/{cid}/pai_{cid}.ncore4-{lid}.zarr.itar"]
pats += ([f"clips/{cid}/pai_{cid}.ncore4-camera_*.zarr.itar"] if cams == "all"
         else [f"clips/{cid}/pai_{cid}.ncore4-{c}.zarr.itar" for c in cams.split(",")])
print(snapshot_download(repo_id=repo, repo_type="dataset", revision=rev, allow_patterns=pats))
' "$HF_DATASET" "$CLIP_ID" "$HF_CAMERAS" "$HF_REVISION" "$LIDAR_ID" | tail -1)
  [ -d "$SNAP/clips/$CLIP_ID" ] \
    || fail "clip download, snapshot='$SNAP' (a 403 above = accept the NVIDIA AV Dataset License on huggingface.co/datasets/$HF_DATASET)"
  HF_COMMIT=$(basename "$SNAP")
  cp -L "$SNAP/clips/$CLIP_ID/"* "$IN/" || fail "copy clip files"
  META="pai_$CLIP_ID.json"
  [ -f "$IN/$META" ] || fail "$META missing in the clip"
  run_record input "hf://datasets/$HF_DATASET/clips/$CLIP_ID/" "clip:$CLIP_ID" "${HF_COMMIT:-$HF_REVISION}"
fi
ls -la "$IN" | head -20

# --- 2. Environment (pinned; the static FFmpeg of the pinned imageio-ffmpeg wheel) ---
# fetch_verified.sh install_ffmpeg takes seconds. apt-get install ffmpeg on a new DLAMI can take many minutes (the
# package lock just after the boot): it is only the fallback.
phase "env: ffmpeg (the static FFmpeg of imageio-ffmpeg $PIN_IMAGEIO_FFMPEG_VERSION)"
FFMPEG=$WORK/bin/ffmpeg
install_ffmpeg "$WORK/bin" || {
  phase "WARNING: no static FFmpeg (the lines above): apt-get install ffmpeg (many minutes on a new DLAMI)"
  command -v ffmpeg >/dev/null || { sudo apt-get -o DPkg::Lock::Timeout=600 update -q >/dev/null; \
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q ffmpeg >/dev/null; }
  FFMPEG=$(command -v ffmpeg) || fail "apt-get install ffmpeg"
}
phase "env: ${NCORE_PINS[*]}, ${TORCH_PINS[*]} (cpu)"
VENV=$WORK/venv
uv venv --seed --python-preference only-managed --python "$PYTHON_VERSION" "$VENV" >/dev/null || fail "uv venv"
PY="$VENV/bin/python"
"$PY" -m pip install -q "${TORCH_PINS[@]}" --index-url "$PIN_TORCH_CPU_INDEX_URL" || fail "pip install torch"
printf '%s\n' "${TORCH_PINS[@]}" "${NCORE_PINS[@]}" > $WORK/constraints.txt
"$PY" -m pip install -q -c $WORK/constraints.txt "${NCORE_PINS[@]}" || fail "pip install deps"
run_record code nvidia-ncore "pypi:nvidia-ncore" "$NCORE_VERSION"
for v in CAMERAS SOURCE MIN_SCORE FRAME_STEP MAX_FRAMES FPS; do [ -n "${!v:-}" ] && run_record param "${v,,}" "${!v}"; done

# --- 3. Frames -> projection -> drawing -> video ---
case "$SOURCE" in
  cuboids) SRC=autolabel ;; detections) SRC=autolabel_raw ;; both) SRC=autolabel,autolabel_raw ;;
esac
phase "extract frames + project boxes (cameras=$CAMERAS step=$FRAME_STEP${MAX_FRAMES:+ max=$MAX_FRAMES})"
# with the point clouds (lidar/<n>.pcd): render_overlays.py draws them from above (bev.mp4)
XARGS=(--run-dir "$RUN" --meta "$IN/$META" --out "$FR" --cameras "$CAMERAS" --lidar-id "$LIDAR_ID"
       --frame-step "$FRAME_STEP" --min-score "$MIN_SCORE")
[ -n "$MAX_FRAMES" ] && XARGS+=(--max-frames "$MAX_FRAMES")
"$PY" "$CODE/extract_frames.py" "${XARGS[@]}" || fail "extract_frames.py"
phase "render overlays ($SRC + ground truth if the clip has it, ${FPS} fps)"
"$PY" "$CODE/render_overlays.py" --frames "$FR/frames.json" --out "$OUT" --sources "$SRC,ground_truth" --fps "$FPS" \
  --ffmpeg "$FFMPEG" || fail "render_overlays.py"

phase "collect results"
aws s3 sync "$OUT/" "$S3/" --only-show-errors || fail "upload results to $S3/"
if ls "$OUT"/*.mp4 >/dev/null 2>&1 && [ -s "$OUT/render.json" ]; then
  SUMMARY=$("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print("%d frames, %d videos (%s)" % (r["frames"], len(r["videos"]), ", ".join([v["camera"] for v in r["videos"]] + (["bev"] if r.get("bev") else []))))' "$OUT/render.json")
  phase "SUCCESS: $SUMMARY -> $S3/"
else
  phase "INCOMPLETE: no videos (see annotation.log)"
  exit 1
fi
# the trap does the last log sync and the shutdown
