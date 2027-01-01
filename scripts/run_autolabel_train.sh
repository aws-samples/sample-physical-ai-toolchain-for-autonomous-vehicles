#!/bin/bash
# =============================================================================
# run_autolabel_train.sh: Stage 3, fine-tune of the lidar 3D cuboid auto-labeller (CenterPoint V3, OpenPCDet)
#
# Fine-tunes a checkpoint on NCore (V4) clips, evaluates it before and after, and writes a checkpoint that
# `launch autolabel --checkpoint-s3` reads as is. No SSH or public IP.
# Input (one of):
#   TRAIN_CLIPS="<uuid> ..." EVAL_CLIPS="<uuid> ..."  HF nvidia/PhysicalAI-Autonomous-Vehicles-NCore (gated: NVIDIA AV
#                                                    Dataset License). Neither = the default lists
#   DATASET_S3=s3://<bucket>/datasets/<dir>/        <dir>/{train,eval}/<seq>/: NCore .json + .zarr.itar with cuboids
#   LABELS_S3=s3://<bucket>/datasets/labels/<set>/  a CVAT-reviewed label set, reviewed frames only. HF_REVISION must
#                                                    match its hf_commit.
# Initial weights: CHECKPOINT_S3, pinned by sha256 (CHECKPOINT_SHA256= or <ckpt>.sha256). No weights are shipped.
# Output: runs/stage=autolabel-train/dt=<dt>/run_id=<RUN_ID>/: checkpoint.pth (+ .sha256), metrics.json, run.json,
#   the training config, the preparation stats and the logs.
#   Outputs made from PhysicalAI-AV are confidential under the gated terms: keep them in the private artifacts
#   bucket and on the desktop, and do not publish them (docs/autolabel.md).
# A Spot restart keeps the RUN_ID and resumes from the saved epoch (scripts/resume.sh). RESUME=0 turns it off.
# RESUME_FROM=<run-id> continues another run that used up its attempts.
# Instance: one CUDA GPU (default g6e.8xlarge = L40S 48 GB; p5.4xlarge = H100 80 GB also works).
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
TRAIN_CLIPS="${TRAIN_CLIPS:-}"
EVAL_CLIPS="${EVAL_CLIPS:-}"
DATASET_S3="${DATASET_S3:-}"
LABELS_S3="${LABELS_S3:-}"
CHECKPOINT_S3="${CHECKPOINT_S3:-s3://$BUCKET/datasets/autolabel/model/centerpoint_v3.pth}"
CHECKPOINT_SHA256="${CHECKPOINT_SHA256:-}"
MODEL_CONFIG_S3="${MODEL_CONFIG_S3:-}"     # empty = the bundled config
LIDAR_ID="${LIDAR_ID:-lidar_top_360fov}"
# EPOCHS, BATCH_SIZE, LR: empty = the value of the config
EPOCHS="${EPOCHS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
LR="${LR:-}"
FRAME_STEP="${FRAME_STEP:-1}"              # every Nth lidar frame of a clip
MAX_FRAMES="${MAX_FRAMES:-}"               # per clip
EVAL_MAX_FRAMES="${EVAL_MAX_FRAMES:-}"     # empty = all
TRAIN_CLASS_MAP="${TRAIN_CLASS_MAP:-}"     # JSON {"<NCore class_id>": "<model class>" | null}, over the defaults
POINTS_MODE="${POINTS_MODE:-motion-compensated}"   # rays = the ray-bundle conversion (no motion compensation)
INTENSITY_SCALE="${INTENSITY_SCALE:-1.0}"
WORKERS="${WORKERS:-8}"                    # DataLoader / create_infos workers
ALLOW_PICKLE="${ALLOW_PICKLE:-0}"          # 1 = load the initial checkpoint with weights_only=False (trusted ckpt only)
ALLOW_UNPINNED="${ALLOW_UNPINNED:-0}"      # 1 = run without a sha256 (run.json records unpinned)
OPENPCDET_BUILD_CACHE="${OPENPCDET_BUILD_CACHE:-0}"   # the reason for 0: run_autolabel.sh
RESUME="${RESUME:-1}"                      # 0 = no resume and no saves
RESUME_FROM="${RESUME_FROM:-}"             # another autolabel-train run out of attempts (same identity only)
# Only the variables that change the training. A test compares them with stages.py RESUME_IDENTITY_ENV.
RESUME_REQUEST=(TRAIN_CLIPS EVAL_CLIPS DATASET_S3 LABELS_S3 CHECKPOINT_S3 CHECKPOINT_SHA256 MODEL_CONFIG_S3 LIDAR_ID EPOCHS
  BATCH_SIZE LR FRAME_STEP MAX_FRAMES TRAIN_CLASS_MAP POINTS_MODE INTENSITY_SCALE WORKERS HF_REVISION)
HF_DATASET=nvidia/PhysicalAI-Autonomous-Vehicles-NCore
# PhysicalAI-AV NCore clip UUIDs
DEFAULT_TRAIN_CLIPS="000da9de-0ee5-465a-9a2d-e7e91d3016bb 12fe4acd-5446-48d3-8dc9-1dac3ff53f34
24f8801c-803b-4e97-a3dd-e6f847f630b5 3764254a-8653-437b-9ad7-667778d0524a 47d0bd9f-109e-4e66-a02c-454f1e4d90cb
5ddcbf67-ce69-44a2-984b-16f73511ab0b 7073ffc7-2602-409b-ac69-fbac0dfed3f1 86a4633d-31f3-4920-9e6a-8227c98293bb
9856961c-c19f-4089-823f-640f7365b6b2 ac73935a-548f-402f-8a6b-16688261b219"
DEFAULT_EVAL_CLIPS="c09d422d-19c3-43dc-9c84-107722901493 d078258b-9339-425d-a040-68346ef0d5bc
e59e7852-4176-4ec6-9c09-c875384ca617"

# Only the run's starter sets RUN_ID (checked after the billing guard).
RUN_ID="${RUN_ID:-}"
# PAI_SCRATCH: the NVMe instance store (stacks/sfn_runner/instance_store.sh), else /opt.
WORK="${PAI_SCRATCH:-/opt}/autolabel-train"
CODE=$WORK/code MODEL=$WORK/model IN=$WORK/input DATA=$WORK/data OUT=$WORK/output CFGDIR=$WORK/cfg
mkdir -p "$CODE" "$MODEL" "$IN" "$DATA" "$OUT" "$CFGDIR"
LOG=$WORK/autolabel-train.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard ends 10 minutes before the user data's shutdown -h +UD_GUARD_MIN
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch autolabel-train)"; sudo shutdown -h +2; exit 1; }
GUARD_MIN=$(( UD_GUARD_MIN - 10 ))
sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true   # the EXIT trap handles a normal end
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch autolabel-train)"; sudo shutdown -h +2; exit 1; }
# The run folder: the only one its role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts autolabel-train "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin autolabel-train "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/autolabel-train.log" --quiet || true; }
( while sleep 60; do aws s3 cp "$LOG" "$S3/autolabel-train.log" --quiet; done ) &
LOOP_PID=$!
# No-op resume functions: scripts/resume.sh replaces them when it loads.
resume_off() {
  resume_identity() { :; }; resume_fingerprint() { :; }; resume_check() { RESUME_SOURCE=none RESUME_FRESH=""; }
  resume_restore() { return 1; }; resume_saver_start() { :; }; resume_stop() { :; }; resume_release() { :; }
}
resume_off
# Only a successful run empties its resume state: the next attempt and RESUME_FROM need an interrupted run's state.
trap 'RC_EXIT=$?; kill $LOOP_PID 2>/dev/null; phase "EXIT trap: syncing logs"; resume_stop; run_manifest_finish "$RC_EXIT"; [ "$RC_EXIT" = 0 ] && resume_release; sudo shutdown -h +2' EXIT
fail() { phase "FAIL: $*"; exit 1; }
# Pins from pins/, deployed by PhysicalAiAutoBase (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
HF_REVISION="${HF_REVISION:-$PIN_HF_DATASET_REV}"
# pinned: hf_clips relies on the snapshot_download return value (snapshots/<commit>)
HF_HUB_VERSION="$PIN_HF_HUB_VERSION"

# --- 0. Check the inputs before the heavy set-up ---
[ -z "$DATASET_S3" ] || [[ "$DATASET_S3" == "s3://$BUCKET/datasets/"* && "$DATASET_S3" != *..* ]] \
  || fail "$DATASET_S3 must be under s3://$BUCKET/datasets/"
[ -z "$LABELS_S3" ] || [[ "$LABELS_S3" == "s3://$BUCKET/datasets/labels/"* && "$LABELS_S3" != *..* ]] \
  || fail "$LABELS_S3 must be under s3://$BUCKET/datasets/labels/"
# Weights and config only from prefixes that other GPU jobs cannot write.
for v in "$CHECKPOINT_S3" "$MODEL_CONFIG_S3"; do
  [ -z "$v" ] || [[ "$v" == "s3://$BUCKET/datasets/"* || "$v" == "s3://$BUCKET/runs/stage=autolabel-train/"* ]] && [[ "$v" != *..* ]] \
    || fail "$v must be under s3://$BUCKET/datasets/ or an autolabel-train run folder (not writable by other GPU jobs)"
done
aws s3 cp "s3://$BUCKET/code/scripts/autolabel/" "$CODE/" --recursive --quiet || fail "cannot download scripts/autolabel/"
. "$CODE/pcdet_env.sh" || fail "cannot load scripts/autolabel/pcdet_env.sh (redeploy PhysicalAiAutoBase)"
# The parameter check of run-gpu.sh and Step Functions, before the env build. Nothing may set HF_REVISION after it.
env TRAIN_CLIPS="$TRAIN_CLIPS" EVAL_CLIPS="$EVAL_CLIPS" DATASET_S3="$DATASET_S3" LABELS_S3="$LABELS_S3" \
  CHECKPOINT_SHA256="$CHECKPOINT_SHA256" \
  LIDAR_ID="$LIDAR_ID" EPOCHS="$EPOCHS" BATCH_SIZE="$BATCH_SIZE" LR="$LR" FRAME_STEP="$FRAME_STEP" MAX_FRAMES="$MAX_FRAMES" \
  EVAL_MAX_FRAMES="$EVAL_MAX_FRAMES" TRAIN_CLASS_MAP="$TRAIN_CLASS_MAP" POINTS_MODE="$POINTS_MODE" \
  INTENSITY_SCALE="$INTENSITY_SCALE" WORKERS="$WORKERS" ALLOW_PICKLE="$ALLOW_PICKLE" ALLOW_UNPINNED="$ALLOW_UNPINNED" \
  HF_REVISION="$HF_REVISION" OPENPCDET_BUILD_CACHE="$OPENPCDET_BUILD_CACHE" \
  python3 -I "$CODE/params.py" train || fail "invalid parameters (see above)"
case "$RESUME" in 0|1) ;; *) fail "RESUME must be 0 or 1 (got '$RESUME')" ;; esac
if [ -n "$RESUME_FROM" ] && { [ "$RESUME" = 0 ] || ! [[ "$RESUME_FROM" =~ ^[A-Za-z0-9_-]{1,80}$ ]] || [ "$RESUME_FROM" = "$RUN_ID" ]; }; then
  fail "RESUME_FROM='$RESUME_FROM' must be the run ID of another autolabel-train run (not with RESUME=0)"
fi
# request holds the values before the default clips go in: Validate compares them with the RESUME_FROM request.
# The saved state is read later, when all identity parts exist.
RESUME_DIR=$WORK/resume
if [ "$RESUME" = 1 ] && aws s3 cp "s3://$BUCKET/code/scripts/resume.sh" /opt/resume.sh --quiet && . /opt/resume.sh \
     && resume_begin autolabel-train "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts"; then
  for k in "${RESUME_REQUEST[@]}"; do resume_identity request "$k=${!k}"; done
  resume_identity code "$(sha256sum "$0" "$CODE"/*.py "$CODE"/*.sh "$CODE"/*.yaml | sha256sum | cut -d' ' -f1)"
  resume_identity code "$OPENPCDET_COMMIT ${TORCH_PINS[*]} $TORCH_INDEX ${PY_PINS[*]}"
else
  [ -z "$RESUME_FROM" ] || fail "RESUME_FROM needs s3://$BUCKET/code/scripts/resume.sh and resume.py (pai infra deploy PhysicalAiAutoBase)"
  [ "$RESUME" = 0 ] || phase "WARNING: scripts/resume.sh / resume.py not found — this run neither resumes nor saves (pai infra deploy PhysicalAiAutoBase)"
  RESUME=0
  resume_off
fi
# SEQS, one line per sequence: <split> <sequence_id> pai <clip> <hf_commit> | <split> <sequence_id> s3 <uri>
SEQS="" LABELS_SHA=""
if [ -n "$LABELS_S3" ]; then
  aws s3 cp "${LABELS_S3%/}/" "$IN/_labels/" --recursive --quiet || fail "cannot download $LABELS_S3"
  SEQS=$(python3 -I "$CODE/reviewed_labels.py" check --dir "$IN/_labels" --bucket "$BUCKET" --lidar-id "$LIDAR_ID") \
    || fail "the label set $LABELS_S3 is not usable (above)"
  LABELS_SHA=$(sha256sum "$IN/_labels/labels.json" | cut -d' ' -f1)
fi
if [ -z "$DATASET_S3$LABELS_S3" ] && [ -z "$TRAIN_CLIPS$EVAL_CLIPS" ]; then
  TRAIN_CLIPS=$DEFAULT_TRAIN_CLIPS EVAL_CLIPS=$DEFAULT_EVAL_CLIPS
fi
TRAIN_CLIPS=$(echo "$TRAIN_CLIPS" | tr ',\n' '  ' | xargs) EVAL_CLIPS=$(echo "$EVAL_CLIPS" | tr ',\n' '  ' | xargs)
echo "run_id=$RUN_ID output=$S3/ input=${LABELS_S3:-${DATASET_S3:-PhysicalAI-AV $(wc -w <<< "$TRAIN_CLIPS") train / $(wc -w <<< "$EVAL_CLIPS") eval clips}} checkpoint=$CHECKPOINT_S3"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || fail "no NVIDIA GPU"

# --- 1. Initial weights (pinned by sha256) and the model config ---
phase "initial checkpoint: $CHECKPOINT_S3"
pcdet_checkpoint "$CHECKPOINT_S3" "$MODEL"   # sets CKPT, CHECKPOINT_SHA256, CKPT_PIN_SRC
resume_identity models "$CHECKPOINT_SHA256"   # empty when unpinned: no resume, no saves
if [ -n "$MODEL_CONFIG_S3" ]; then
  CFG="$MODEL/$(basename "$MODEL_CONFIG_S3")"
  aws s3 cp "$MODEL_CONFIG_S3" "$CFG" --quiet || fail "config not found: $MODEL_CONFIG_S3"
else
  CFG="$CODE/centerpoint_pai_finetune_v3.yaml"
fi

export HOME="${HOME:-/root}"   # cloud-init (UserData) starts the script without HOME
# Optional shared cache: scripts/cache.sh sets HF_HOME and PIP_CACHE_DIR.
aws s3 cp "s3://$BUCKET/code/scripts/cache.sh" /opt/cache.sh --quiet && source /opt/cache.sh
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh && install_uv \
  || fail "uv install (scripts/fetch_verified.sh)"
export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"

# --- 2. Inputs (<IN>/{train,eval}/<seq>/) ---
# PhysicalAI-AV (gated): check the token and the terms before the download. Get only the meta JSON, the main store
# and the selected lidar's store (no cameras).
hf_login() {
  aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" /opt/hf_token.sh --quiet && . /opt/hf_token.sh && hf_token_export \
    && hf_token_check "$HF_DATASET" || fail "Hugging Face token or licence for $HF_DATASET (the hf lines above)"
  run_record hf_account "$HF_ACCOUNT"   # the name only, never the token
}
hf_resolve() {   # the commit of HF_REVISION, no download
  timeout 5m uvx --with "huggingface_hub[hf_xet]==$HF_HUB_VERSION" python -c 'import sys
from huggingface_hub import HfApi
print(HfApi().dataset_info(sys.argv[1], revision=sys.argv[2]).sha)' "$HF_DATASET" "$HF_REVISION" | tail -1
}
hf_clips() {   # <revision> <clip>...
  local rev="$1"
  shift
  SNAP=$(timeout 90m uvx --with "huggingface_hub[hf_xet]==$HF_HUB_VERSION" python -c '
import sys
from huggingface_hub import snapshot_download
lid, rev = sys.argv[2], sys.argv[3]
pats = [p for cid in sys.argv[4:] for p in (f"clips/{cid}/pai_{cid}.json", f"clips/{cid}/pai_{cid}.ncore4.zarr.itar",
                                            f"clips/{cid}/pai_{cid}.ncore4-{lid}.zarr.itar")]
print(snapshot_download(repo_id=sys.argv[1], repo_type="dataset", revision=rev, allow_patterns=pats))
' "$HF_DATASET" "$LIDAR_ID" "$rev" "$@" | tail -1)
  [ -d "$SNAP/clips" ] \
    || fail "clip download, snapshot='$SNAP' (a 403 above = accept the NVIDIA AV Dataset License on huggingface.co/datasets/$HF_DATASET)"
  HF_COMMIT=$(basename "$SNAP")
}
hf_clip_to() {   # <clip> <dir>
  [ -f "$SNAP/clips/$1/pai_$1.json" ] || fail "clip $1: pai_$1.json missing at $HF_DATASET@$HF_REVISION"
  ls "$SNAP/clips/$1/"*"-$LIDAR_ID.zarr.itar" >/dev/null 2>&1 || fail "clip $1 has no $LIDAR_ID store (set LIDAR_ID)"
  mkdir -p "$2" && cp -L "$SNAP/clips/$1/"* "$2/" || fail "copy clip $1"
}
HF_COMMIT=""
if [ -n "$LABELS_S3" ]; then
  phase "input: reviewed label set $LABELS_S3 ($(grep -c . <<< "$SEQS") sequences)"
  PAI_CLIPS=$(awk -F'\t' '$3 == "pai" {print $4}' <<< "$SEQS" | xargs)
  if [ -n "$PAI_CLIPS" ]; then
    # Labels must not go onto frames of another revision: download at the set's commit.
    hf_login
    HF_COMMIT=$(hf_resolve) && [[ "$HF_COMMIT" =~ ^[0-9a-f]{40}$ ]] || fail "cannot resolve $HF_DATASET@$HF_REVISION"
    while IFS=$'\t' read -r -u 3 split seq kind src rev; do
      [ "$kind" != pai ] || [ "$rev" = "$HF_COMMIT" ] \
        || fail "label set: $seq was reviewed on $HF_DATASET@$rev, but HF_REVISION=$HF_REVISION resolves to $HF_COMMIT (run with HF_REVISION=$rev)"
    done 3<<< "$SEQS"
    # shellcheck disable=SC2086
    hf_clips "$HF_COMMIT" $PAI_CLIPS
  fi
  FP="labels:$LABELS_SHA rev:${HF_COMMIT:-none}"
  while IFS=$'\t' read -r -u 3 split seq kind src rev; do
    if [ "$kind" = pai ]; then
      hf_clip_to "$src" "$IN/$split/$seq"
    else
      aws s3 sync "${src%/}/" "$IN/$split/$seq/" --only-show-errors || fail "cannot download $src"
      FP="$FP $(resume_fingerprint "${src%/}/")"
    fi
  done 3<<< "$SEQS"
  resume_identity inputs "$FP"
elif [ -n "$DATASET_S3" ]; then
  phase "input: NCore sequences $DATASET_S3"
  aws s3 sync "${DATASET_S3%/}/" "$IN/" --only-show-errors || fail "cannot download $DATASET_S3"
  [ -d "$IN/train" ] && [ -d "$IN/eval" ] || fail "$DATASET_S3 needs train/<seq>/ and eval/<seq>/ sub-directories"
  resume_identity inputs "$(resume_fingerprint "${DATASET_S3%/}/")"
else
  phase "input: PhysicalAI-AV clips ($HF_DATASET@$HF_REVISION, lidar + poses + cuboids only)"
  hf_login
  # shellcheck disable=SC2086
  hf_clips "$HF_REVISION" $TRAIN_CLIPS $EVAL_CLIPS
  resume_identity inputs "rev:$HF_COMMIT train:$TRAIN_CLIPS eval:$EVAL_CLIPS"
  for split in train eval; do
    [ "$split" = train ] && LIST=$TRAIN_CLIPS || LIST=$EVAL_CLIPS
    for c in $LIST; do hf_clip_to "$c" "$IN/$split/pai_$c"; done
  done
fi
du -sh "$IN" 2>/dev/null

# --- 3. Python environment and OpenPCDet (pinned, no patches; pcdet_env.sh) ---
pcdet_python_env "$WORK/venv"   # sets PY
PCD=$WORK/OpenPCDet
pcdet_build "$PCD"              # sets CUDA_HOME
pyrun() { (cd "$PCD" && PYTHONPATH="$PCD" "$PY" "$@"); }

# --- 4. NCore -> OpenPCDet CustomDataset ---
phase "convert NCore -> OpenPCDet ($POINTS_MODE, step=$FRAME_STEP${MAX_FRAMES:+, max $MAX_FRAMES frames per clip})"
PARGS=(--input "$IN" --output "$DATA" --config "$CFG" --lidar-id "$LIDAR_ID" --frame-step "$FRAME_STEP"
       --points-mode "$POINTS_MODE" --intensity-scale "$INTENSITY_SCALE")
[ -n "$MAX_FRAMES" ] && PARGS+=(--max-frames "$MAX_FRAMES")
[ -n "$TRAIN_CLASS_MAP" ] && PARGS+=(--class-map "$TRAIN_CLASS_MAP")
[ -n "$LABELS_S3" ] && PARGS+=(--labels "$IN/_labels")   # ground truth = the set's observations, reviewed frames only
pyrun "$CODE/prepare_training_data.py" "${PARGS[@]}" 2>&1 | tee "$WORK/prepare.log"
[ "${PIPESTATUS[0]}" = 0 ] || fail "prepare_training_data.py (see prepare.log)"
phase "OpenPCDet infos + GT database (create_infos.py)"
pyrun "$CODE/create_infos.py" --config "$CFG" --data "$DATA" --workers "$WORKERS" > "$WORK/infos.log" 2>&1 \
  || { tail -30 "$WORK/infos.log"; fail "create_infos.py (see infos.log)"; }
tail -1 "$WORK/infos.log"

# --- 5. Fine-tune (tools/train.py unmodified) ---
TCFG=$CFGDIR/autolabel_train.yaml
CARGS=(--base "$CFG" --data "$DATA" --out "$TCFG" --db-counts "$DATA/dbinfos_counts.json")
[ -n "$EPOCHS" ] && CARGS+=(--epochs "$EPOCHS")
[ -n "$BATCH_SIZE" ] && CARGS+=(--batch-size "$BATCH_SIZE")
[ -n "$LR" ] && CARGS+=(--lr "$LR")
pyrun "$CODE/train_finetune.py" config "${CARGS[@]}" || fail "write the training config"
resume_identity config "$(sha256sum < "$TCFG" | cut -d' ' -f1)"   # includes epochs, batch, LR, GT sampling
IARGS=(--checkpoint "$CKPT" --out "$MODEL/init.pth"); [ "$ALLOW_PICKLE" = 1 ] && IARGS+=(--allow-pickle)
pyrun "$CODE/train_finetune.py" init "${IARGS[@]}" || fail "initial checkpoint is not loadable (ALLOW_PICKLE=1 for a trusted full checkpoint)"
# Stop on an unreadable state or an unusable RESUME_FROM: a fresh start would overwrite the state that is still there.
resume_check "$RESUME_FROM" || fail "$RESUME_ERROR${RESUME_FROM:+ (without RESUME_FROM the run starts fresh)}"
[ "$RESUME_SOURCE" = from ] && run_record parent autolabel-train "$RESUME_FROM" "$RESUME_FROM_URI"
case "$RESUME_FRESH" in ""|"no saved state") ;; *) phase "WARNING: resume: the saved state is not used ($RESUME_FRESH) — starting fresh" ;; esac
# Use a saved epoch only if it loads with weights_only=True (never pickle): train.py --ckpt stops on a load failure.
RCK="" RESUME_ARGS=()
if resume_restore set "$WORK/restored"; then
  if AT=$(pyrun "$CODE/train_finetune.py" check --checkpoint "$WORK/restored/$RESUME_SET_FILE"); then
    RCK="$WORK/restored/$RESUME_SET_FILE" RESUME_ARGS=(--ckpt "$WORK/restored/$RESUME_SET_FILE")
    EP=$(sed -n 's/.*"epoch": \([0-9]*\).*/\1/p' <<< "$AT")
    run_record param resume_from_epoch "$EP"
    phase "resume: training continues after epoch $EP (saved by an earlier attempt)"
  else
    run_record resume fresh_reason "set: not loadable with weights_only=True"
    phase "WARNING: resume: the saved checkpoint is not loadable with weights_only=True — training from the start"
  fi
fi
# The saver runs until the EXIT trap, so an interruption during the evaluation does not repeat the training. OpenPCDet
# takes the output path from the config path: match this run ID's ckpt/ at any depth.
resume_saver_start "$PCD/output" "**/$RUN_ID/ckpt/checkpoint_epoch_*.pth" ""
phase "fine-tune (epochs=${EPOCHS:-config}, batch=${BATCH_SIZE:-config}, lr=${LR:-config})"
pyrun "$CODE/train_finetune.py" train --openpcdet "$PCD" -- --cfg_file "$TCFG" --extra_tag "$RUN_ID" \
  --pretrained_model "$MODEL/init.pth" --workers "$WORKERS" --fix_random_seed --wo_gpu_stat --max_ckpt_save_num 3 \
  ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} 2>&1 | tee "$WORK/train.log"
[ "${PIPESTATUS[0]}" = 0 ] || fail "training failed (see train.log)"
CKPT_DIR=$(find "$PCD/output" -type d -path "*/$RUN_ID/ckpt" 2>/dev/null | head -1)
[ -n "$CKPT_DIR" ] || fail "no checkpoint directory for $RUN_ID under $PCD/output"
# A restored last epoch makes train.py run no epoch: export it (-p keeps the time, so no second save).
if [ -n "$RCK" ] && [ ! -e "$CKPT_DIR/${RCK##*/}" ]; then
  cp -p "$RCK" "$CKPT_DIR/" || fail "copy the restored checkpoint into $CKPT_DIR"
fi
phase "export the checkpoint (model_state only + sha256)"
pyrun "$CODE/train_finetune.py" export --checkpoint "$CKPT_DIR" --out "$OUT/checkpoint.pth" | tee "$WORK/export.json"
[ "${PIPESTATUS[0]}" = 0 ] && [ -s "$OUT/checkpoint.pth.sha256" ] || fail "export"
OUT_SHA=$(awk '{print $1; exit}' "$OUT/checkpoint.pth.sha256")

# --- 6. Evaluation before and after training (the inference path) ---
RUN_ID="$RUN_ID" S3="$S3" DATASET_S3="$DATASET_S3" HF_DATASET="$HF_DATASET" HF_REVISION="$HF_REVISION" HF_COMMIT="$HF_COMMIT" \
LABELS_S3="$LABELS_S3" LABELS_SHA="$LABELS_SHA" PAI_SEQS="$(awk -F'\t' '$3 == "pai"' <<< "$SEQS" | grep -c .)" \
TRAIN_CLIPS="$TRAIN_CLIPS" EVAL_CLIPS="$EVAL_CLIPS" CHECKPOINT_S3="$CHECKPOINT_S3" CHECKPOINT_SHA256="$CHECKPOINT_SHA256" \
CKPT_PIN_SRC="$CKPT_PIN_SRC" OUT_SHA="$OUT_SHA" MODEL_CONFIG_S3="$MODEL_CONFIG_S3" OPENPCDET_COMMIT="$OPENPCDET_COMMIT" \
OPENPCDET_REPO="$OPENPCDET_REPO" CUDA_TOOLKIT="${CUDA_HOME##*/}" \
"$PY" - > "$WORK/provenance.json" <<'EOF' || fail "write provenance"
import json, os
e = os.environ.get
pai = not e("DATASET_S3") and (not e("LABELS_S3") or e("PAI_SEQS") != "0")   # does it contain PhysicalAI-AV frames?
if e("LABELS_S3"):
    inp = {"source": "reviewed-labels", "labels_s3": e("LABELS_S3"), "labels_sha256": e("LABELS_SHA"),
           **({"dataset": e("HF_DATASET"), "revision": e("HF_REVISION"), "resolved_commit": e("HF_COMMIT")} if pai else {})}
elif e("DATASET_S3"):
    inp = {"source": "s3", "uri": e("DATASET_S3")}
else:
    inp = {"source": "huggingface", "dataset": e("HF_DATASET"), "revision": e("HF_REVISION"), "resolved_commit": e("HF_COMMIT"),
           "train_clips": e("TRAIN_CLIPS").split(), "eval_clips": e("EVAL_CLIPS").split()}
print(json.dumps({
    "run_id": e("RUN_ID"), "output_uri": e("S3") + "/", "cuda_toolkit": e("CUDA_TOOLKIT"), "input": inp,
    "initial_model": {"checkpoint_s3": e("CHECKPOINT_S3"), "checkpoint_sha256": e("CHECKPOINT_SHA256") or None,
                      "checkpoint_pin": e("CKPT_PIN_SRC"),
                      "config_s3": e("MODEL_CONFIG_S3") or "bundled:scripts/autolabel/centerpoint_pai_finetune_v3.yaml",
                      "licence": "customer-supplied, unverified (the bundled V3 lineage is NuScenes CC-BY-NC-SA-4.0)"},
    "output_model": {"checkpoint_s3": e("S3") + "/checkpoint.pth", "checkpoint_sha256": e("OUT_SHA"),
                     "inference": "launch autolabel --checkpoint-s3 " + e("S3") + "/checkpoint.pth"},
    "code": {"openpcdet_repo": e("OPENPCDET_REPO"), "openpcdet_commit": e("OPENPCDET_COMMIT"), "openpcdet_patched": False},
    "data_terms": ("Derived from NVIDIA PhysicalAI-AV under the gated NVIDIA AV Dataset License: confidential. "
                   "Keep in this account's private artifacts bucket and the desktop; do not publish."
                   if pai else "Derived from your own NCore sequences: follow their terms."),
}))
EOF
phase "evaluate initial vs fine-tuned checkpoint (run_eval.py)"
EARGS=(--config "$CFG" --data "$DATA" --baseline "$MODEL/init.pth" --finetuned "$OUT/checkpoint.pth"
       --out "$OUT/metrics.json" --provenance "$WORK/provenance.json")
[ -n "$EVAL_MAX_FRAMES" ] && EARGS+=(--max-frames "$EVAL_MAX_FRAMES")
pyrun "$CODE/run_eval.py" "${EARGS[@]}" 2>&1 | tee "$WORK/eval.log"
[ "${PIPESTATUS[0]}" = 0 ] && [ -s "$OUT/metrics.json" ] || fail "evaluation (see eval.log)"

# --- 7. Outputs ---
phase "collect results"
cp "$TCFG" "$OUT/train_config.yaml"
cp "$DATA/preparation_stats.json" "$DATA/dbinfos_counts.json" "$OUT/" 2>/dev/null
for f in prepare.log infos.log train.log eval.log; do [ -f "$WORK/$f" ] && cp "$WORK/$f" "$OUT/$f"; done
aws s3 sync "$OUT/" "$S3/" --only-show-errors || fail "upload results to $S3/"
if [ -n "$LABELS_S3" ]; then
  run_record input "${LABELS_S3%/}/labels.json" reviewed-labels "sha256:$LABELS_SHA"
  while IFS=$'\t' read -r -u 3 split seq kind src rev; do
    if [ "$kind" = pai ]; then run_record input "hf://datasets/$HF_DATASET/clips/$src/" "$split:$src" "$rev"
    else run_record input "${src%/}/" "$split:$seq"; fi
  done 3<<< "$SEQS"
elif [ -n "$DATASET_S3" ]; then
  run_record input "${DATASET_S3%/}/" ncore
else
  for c in $TRAIN_CLIPS; do run_record input "hf://datasets/$HF_DATASET/clips/$c/" "train:$c" "${HF_COMMIT:-$HF_REVISION}"; done
  for c in $EVAL_CLIPS; do run_record input "hf://datasets/$HF_DATASET/clips/$c/" "eval:$c" "${HF_COMMIT:-$HF_REVISION}"; done
fi
run_record input "$CHECKPOINT_S3" initial_checkpoint
[ -n "$MODEL_CONFIG_S3" ] && run_record input "$MODEL_CONFIG_S3" model_config
run_record model "centerpoint:$(basename "$CHECKPOINT_S3")" "${CHECKPOINT_SHA256:+sha256:$CHECKPOINT_SHA256}" s3
run_record code openpcdet "$OPENPCDET_REPO" "$OPENPCDET_COMMIT"
run_record output "$S3/checkpoint.pth" checkpoint
run_record output "$S3/metrics.json" metrics
for v in EPOCHS BATCH_SIZE LR FRAME_STEP MAX_FRAMES LIDAR_ID POINTS_MODE; do [ -n "${!v:-}" ] && run_record param "${v,,}" "${!v}"; done
run_record param checkpoint_sha256 "$OUT_SHA"
SUMMARY=$("$PY" -c 'import json,sys; m=json.load(open(sys.argv[1])); b=m["baseline"]["per_iou"]["0.5"]["mAP"]; f=m["finetuned"]["per_iou"]["0.5"]["mAP"]; print("%d eval frames, mAP@0.5 %s -> %s" % (m["eval_frames"], b, f))' "$OUT/metrics.json")
phase "SUCCESS: $SUMMARY -> $S3/ (\`launch autolabel --checkpoint-s3 $S3/checkpoint.pth\`)"
# the EXIT trap syncs the log and shuts down
