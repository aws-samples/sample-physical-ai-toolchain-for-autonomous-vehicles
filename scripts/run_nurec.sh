#!/bin/bash
# =============================================================================
# run_nurec.sh — Stage 6: NuRec AV scene reconstruction (the NVIDIA AV path)
#
# What: an NCore (V4) clip -> aux data (NuRec tools image) -> training (NuRec run image) -> artifacts/last.usdz.
#       Both images are NuRec at NUREC_SRC_REF in this account's private ECR (`pai cache fill --fill nurec`).
#       A single-camera video comes from scripts/colmap_to_ncore.sh (DATASET_S3, LIDAR=none).
# Data: HF nvidia/PhysicalAI-Autonomous-Vehicles-NCore (gated: accept the NVIDIA AV Dataset License)
# Instance: a GPU with RT cores (g6e = L40S / g7e = RTX PRO 6000), and 128 GB RAM or more for --shm-size=64g
# Output: s3://$BUCKET/runs/stage=nurec/dt=<dt>/run_id=<RUN_ID>/ (options: docs/nurec-alpasim-extras.md)
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
# The NuRec docs' sample clip (about 2 GB)
CLIP_ID="${CLIP_ID:-100ae358-f548-49b8-af4d-c0afdbcfe9ed}"
# 6 at most, no spaces (car2sim_6cam). The Alpamayo driver needs the 4 front and cross cameras, the Alpamayo 2 Edge
# driver also the 2 rear ones.
CAMERAS_GIVEN="${CAMERAS:-}"
CAMERAS="${CAMERAS:-camera_front_wide_120fov,camera_front_tele_30fov,camera_cross_left_120fov,camera_cross_right_120fov,camera_rear_left_70fov,camera_rear_right_70fov}"
# One lidar ID, or none (cameras only)
LIDAR_GIVEN="${LIDAR:-}"
LIDAR="${LIDAR:-lidar_top_360fov}"; [ "$LIDAR" = none ] && LIDAR=""
# Empty = the recipe's default (30,000 steps at the pinned commit)
EPOCHS="${EPOCHS:-}"
# The *_REF, *_HF_REV and AH_IMAGE defaults come from pins.env (below).
# NRE_CONFIG: a comma list, the first that the image has. NRE_OVERRIDES: Hydra, ';'-separated. Given values win.
# Cameras only: alpasim_3dgut (car2sim_6cam needs the lidar ground mesh, car2sim_lidarfree fusion/fused_004.ply). Its
# logger is dummy (W&B needs an API key). No mesh: the AlpaSim preparation adds the ground.
NRE_CONFIG_GIVEN="${NRE_CONFIG:-}" NRE_OVERRIDES_GIVEN="${NRE_OVERRIDES:-}" AUX_ARGS_GIVEN="${AUX_ARGS:-}"
NRE_INIT_KEY="model/gaussians/initialization@model.layers.background.initialization"
nurec_recipe() {
if [ -n "$LIDAR" ]; then
  NRE_CONFIG_DEFAULT="configs/apps/prod/Hyperion-8.1/car2sim_6cam.yaml"; NRE_OVERRIDES_DEFAULT=""
  [ "${INSTANT_NUREC:-0}" = 1 ] || NRE_OVERRIDES_DEFAULT="$NRE_INIT_KEY=lidar_rig_trajectory"
  AUX_DEFAULT="--store-meta --no-seg-logits --lidar-seg-camvis"
else
  NRE_CONFIG_DEFAULT="configs/apps/Alpasim/alpasim_3dgut.yaml"
  NRE_OVERRIDES_DEFAULT="logger=dummy;model/gaussians/initialization@model.layers.background.initialization=random"
  NRE_OVERRIDES_DEFAULT+=";dataset.n_train_sample_lidar_rays=0;loss.lidar.lambda_=0.0;checkpoint.artifact.enabled=true"
  NRE_OVERRIDES_DEFAULT+=";checkpoint.artifact.rig_trajectories.enabled=true;checkpoint.artifact.sequence_tracks.enabled=true"
  NRE_OVERRIDES_DEFAULT+=";checkpoint.artifact.mesh.generic.enabled=false;checkpoint.artifact.mesh.ground.enabled=false"
  AUX_DEFAULT="--store-meta --no-lidar-seg-camvis --no-ego-mask"
fi
NRE_CONFIG="${NRE_CONFIG_GIVEN:-$NRE_CONFIG_DEFAULT}"
NRE_OVERRIDES="${NRE_OVERRIDES_GIVEN:-$NRE_OVERRIDES_DEFAULT}"
# car2sim_6cam's own initialization (instant_nurec_ply) needs the seed's PLY, so given overrides go after the lidar
# start unless they set or delete the initialization.
if [ -n "$LIDAR" ] && [ -z "$NRE_CONFIG_GIVEN" ] && [ -n "$NRE_OVERRIDES_DEFAULT" ] && [ -n "$NRE_OVERRIDES_GIVEN" ] \
    && [[ "$NRE_OVERRIDES_GIVEN" != *"initialization@model.layers.background.initialization"* ]]; then
  NRE_OVERRIDES="$NRE_OVERRIDES_DEFAULT;$NRE_OVERRIDES_GIVEN"
fi
AUX_ARGS="${AUX_ARGS_GIVEN:-$AUX_DEFAULT}"
}
nurec_recipe
# An NCore (V4) sequence in S3, used in place of CLIP_ID
DATASET_S3="${DATASET_S3:-}"
# <run folder>/aux/ of an earlier run: no aux step (about 30 min for 3000 single-camera images)
AUX_S3="${AUX_S3:-}"
# 1: reuse the aux/ of a run with the same aux identity (aux_identity_parts). 0 = no reuse and no index.
AUX_REUSE="${AUX_REUSE:-1}"
# With DATASET_S3: train with the tracks of this autolabel run of the sequence (empty: its own cuboids)
AUTOLABEL_RUN="${AUTOLABEL_RUN:-}"
HF_DATASET=nvidia/PhysicalAI-Autonomous-Vehicles-NCore
# HF_DATASET_REV: raise it for a clip added after the pinned dataset commit (docs/pinned-dependencies.md).
# --- InstantNuRec seed (INSTANT_NUREC=1) ---------------------------------------------
# github.com/NVIDIA/instant-nurec (code Apache-2.0 / weights nvidia/instant-nurec = NVIDIA Open Model License).
# A feed-forward 3DGS seed of the background, so training needs fewer iterations. It needs 30 GB GPU memory or more.
INSTANT_NUREC="${INSTANT_NUREC:-0}"
INSTANT_NUREC_MODEL="${INSTANT_NUREC_MODEL:-pa-front}"   # pa-front: 1 front camera
# --- Asset Harvester + USDZ repackaging (HARVEST=1) -----------------------------------
# github.com/NVIDIA/asset-harvester (code Apache-2.0 / weights nvidia/asset-harvester = NVIDIA Open Model License).
# A 3DGS PLY per object, put into the USDZ, in AH_IMAGE. C-RADIO and DC-AE run offline at pinned commits. C-RADIO uses
# trust_remote_code (it runs code from its repository): NVIDIA Open Model License. DC-AE is a VAE; its licence:
# THIRD_PARTY_LICENSES.md.
HARVEST="${HARVEST:-0}"
HARVEST_MAX_SAMPLES="${HARVEST_MAX_SAMPLES:-0}"       # 0 = all objects (the time grows with them)
HARVEST_TIMEOUT="${HARVEST_TIMEOUT:-150m}"
# Empty = the 5 default cameras of the ncore parser (no front_tele)
HARVEST_CAMERAS="${HARVEST_CAMERAS:-}"
# Track IDs of sequence_tracks.json (pai runs tracks; Asset Harvester drops an "@…" suffix). Empty = every track.
HARVEST_TRACKS="${HARVEST_TRACKS:-}"
# With HARVEST=1: harvest the scene of this finished nurec run (no aux data, seed, training or quality phase)
NUREC_RUN="${NUREC_RUN:-}"
# --- Reconstruction quality (always, advisory) ----------------------------------------------------------------------
# Minutes. The billing guard and the wait include it (stacks/sfn_runner/stages.py NUREC_QUALITY_MIN, bin/run-gpu.sh).
QUALITY_MIN=30
# --- Resume after a Spot interruption (docs/design/spot-resume.md) -------------------------------------------
RESUME="${RESUME:-1}"           # 0 = no resume and no save of the aux data, the seed and output/
RESUME_CKPT="${RESUME_CKPT:-0}"   # 1 = also save training checkpoints and continue from them
RESUME_FROM="${RESUME_FROM:-}"    # another nurec run (same identity) that used all its attempts
# NuRec's checkpoint.every_n_train_steps (NRE_OVERRIDES can override it)
RESUME_CKPT_STEPS=5000
# = stacks/sfn_runner/stages.py RESUME_IDENTITY_ENV (a test compares them). RESUME* and HARVEST* do not change the
# training result. AUTOLABEL_RUN goes in as an input (the tracks block).
RESUME_REQUEST=(CLIP_ID DATASET_S3 CAMERAS LIDAR EPOCHS NRE_CONFIG NRE_OVERRIDES AUX_ARGS AUX_S3 INSTANT_NUREC
  INSTANT_NUREC_MODEL)
RUN_ID="${RUN_ID:-}"
# PAI_SCRATCH: the NVMe instance store. /opt without one, and on Batch and HyperPod.
WORK="${PAI_SCRATCH:-/opt}/nurec"
DS=$WORK/dataset AUX=$WORK/aux OUT=$WORK/output
# Batch shares /opt/nurec with the host, which runs jobs in turn: no earlier job's files may mix in.
[ -n "${AWS_BATCH_JOB_ID:-}" ] && sudo rm -rf "$DS" "$AUX" "$OUT" "$WORK/nurec.log" "$WORK/resume" "$WORK/aux-reuse"
mkdir -p "$DS" "$AUX" "$OUT"
LOG=$WORK/nurec.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard ([stages.nurec] guard_min of pai.toml), extended below
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch nurec)"; sudo shutdown -h +2; exit 1; }
GUARD_BASE_MIN=$UD_GUARD_MIN
sudo shutdown -h +$GUARD_BASE_MIN 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch nurec)"; sudo shutdown -h +2; exit 1; }
# The only folder its role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts nurec "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
# Harvest only: the input and the scene's sha256 come from NUREC_RUN's run.json (scene_tracks.py source). An error
# waits in NRN_ERR for the EXIT trap, so that run.json has it.
NRN_ERR="" NR_DIR="" USDZ_S3="" USDZ_SHA256="" USDZ_REL=""
if [ -n "$NUREC_RUN" ]; then
  RESUME=0 AUX_REUSE=0
  NRT=$(mktemp -d)
  if ! [[ "$NUREC_RUN" =~ ^[0-9a-z]{26}$ ]] || [ "$NUREC_RUN" = "$RUN_ID" ]; then
    NRN_ERR="NUREC_RUN='$NUREC_RUN' must be the run ID of another nurec run"
  elif ! NR_DIR=$(pai_find_run artifacts nurec "$NUREC_RUN" "$BUCKET"); then
    NRN_ERR="NUREC_RUN=$NUREC_RUN: no folder of that nurec run in s3://$BUCKET/"
  elif ! aws s3 cp "s3://$BUCKET/code/scripts/scene_tracks.py" "$NRT/scene_tracks.py" --quiet; then
    NRN_ERR="NUREC_RUN needs code/scripts/scene_tracks.py (pai infra deploy PhysicalAiAutoBase)"
  elif ! aws s3 cp "s3://$BUCKET/${NR_DIR%/}/run.json" "$NRT/run.json" --quiet; then
    NRN_ERR="NUREC_RUN=$NUREC_RUN: no run.json in its folder (a finished run?)"
  elif ! NRN_VARS=$(python3 -I "$NRT/scene_tracks.py" source "$NRT/run.json" 2>&1); then
    NRN_ERR="NUREC_RUN=$NUREC_RUN: $(tail -n 1 <<< "$NRN_VARS")"
  else
    while IFS='=' read -r k v; do
      case "$k" in
        CLIP_ID) [[ "$v" =~ ^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$ ]] && CLIP_ID=$v ;;
        HF_DATASET_REV) [[ "$v" =~ ^[0-9a-f]{40}$ ]] && HF_DATASET_REV=$v ;;
        DATASET_S3) [[ "$v" =~ ^s3://[a-z0-9][a-z0-9.-]+/[A-Za-z0-9._/=-]+$ ]] && DATASET_S3=$v ;;
        AUTOLABEL_RUN) [[ "$v" =~ ^[0-9a-z]{26}$ ]] && AUTOLABEL_RUN=$v ;;
        USDZ_S3) USDZ_S3=$v ;;
        USDZ_SHA256) [[ "$v" =~ ^[0-9a-f]{64}$ ]] && USDZ_SHA256=$v ;;
      esac
    done <<< "$NRN_VARS"
    # The scene's path under output/, the same in both runs
    USDZ_REL="${USDZ_S3#"s3://$BUCKET/${NR_DIR%/}/output/"}"
    if [ -z "$USDZ_SHA256" ] || [ "$USDZ_REL" = "$USDZ_S3" ] \
        || ! [[ "$USDZ_REL" =~ ^([A-Za-z0-9_-][A-Za-z0-9._-]*/)*(artifacts|usd-out)/last\.usdz$ ]]; then
      NRN_ERR="NUREC_RUN=$NUREC_RUN: its run.json names no scene output/…/last.usdz in its folder with its sha256"
    fi
  fi
  rm -rf "$NRT"
fi
# LIDAR unset: the meta JSON's first lidar (data ncore-export order), or none: the camera-only recipe
if [ -n "$DATASET_S3" ] && [ -z "$LIDAR_GIVEN" ]; then
  SEQ_LIDARS=$(aws s3 ls "${DATASET_S3%/}/" | awk '$4 ~ /\.json$/ {print $4}' \
    | { read -r m && ! read -r _ && aws s3 cp "${DATASET_S3%/}/$m" - --quiet; } \
    | python3 -c 'import json, sys; m = json.load(sys.stdin); print(",".join(sorted({l for s in m.get("component_stores") or [] for l in (s.get("components") or {}).get("lidars") or {}})))') \
    || { echo "FAIL: cannot read the lidars of the one meta .json in $DATASET_S3"; sudo shutdown -h +2; exit 1; }
  LIDAR="${SEQ_LIDARS%%,*}"; nurec_recipe
  echo "lidar of the sequence: ${LIDAR:-none, so the camera-only recipe}"
fi
echo "run_id=$RUN_ID output=$S3/ ${DATASET_S3:+dataset=$DATASET_S3 }${DATASET_S3:-clip=$CLIP_ID} cameras=$CAMERAS lidar=${LIDAR:-none} epochs=${EPOCHS:-default} instant_nurec=$INSTANT_NUREC harvest=$HARVEST"
# run.json (scripts/lineage/run_manifest.sh). A missing helper does not stop the run.
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin nurec "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
run_record param cameras "$CAMERAS"; run_record param lidar "${LIDAR:-none}"; run_record param epochs "${EPOCHS:-default}"
run_record param instant_nurec "$INSTANT_NUREC"; run_record param harvest "$HARVEST"; run_record param resume_ckpt "$RESUME_CKPT"
# The recipe in run.json (pai ui shows it), so that two runs of one sequence with another start differ.
# One override: ";", Hydra's ~ (a delete restores the config's own initialization), + or ++, then the config group
NRE_INIT_RE=';(~?)\+{0,2}[A-Za-z0-9_/]*initialization@model\.layers\.background\.initialization(=([A-Za-z0-9_.-]+))?'
nurec_init_override() {   # the last background initialization that NRE_OVERRIDES sets, or nothing
  local rest=";$NRE_OVERRIDES" v=""
  while [[ "$rest" =~ $NRE_INIT_RE ]]; do
    if [ -n "${BASH_REMATCH[1]}" ]; then v=""; else v="${BASH_REMATCH[3]}"; fi
    rest="${rest#*"${BASH_REMATCH[0]}"}"
  done
  printf '%s' "$v"
}
nurec_recipe_params() {
  local depth=none init given=false re=' --depth-backend[ =]([^ ]+)'
  [[ " $AUX_ARGS " =~ $re ]] && depth="${BASH_REMATCH[1]}"
  [ -z "$AUX_S3" ] || depth=supplied
  [ -z "$NRE_OVERRIDES_GIVEN" ] || given=true
  init=$(nurec_init_override)
  run_record param depth "$depth"
  run_record param init "${init:-default}"
  [ -z "$NRE_OVERRIDES" ] || run_record param nre_overrides "$NRE_OVERRIDES"
  run_record param nre_overrides_given "$given"
}
# The seed's initialization (the lidar start if the seed failed), unless NRE_OVERRIDES sets or deletes one: they come
# last and win. run.json keeps the last value.
nurec_seed_init() {
  [[ ";$NRE_OVERRIDES" =~ $NRE_INIT_RE ]] && return 0
  if [ -n "$SEED" ]; then run_record param init instant-nurec
  elif [ "$INSTANT_NUREC" = 1 ]; then run_record param init lidar_rig_trajectory
  fi
  return 0
}
nurec_recipe_params
[ -n "$AUX_S3" ] && run_record input "${AUX_S3%/}/" aux
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/nurec.log" --quiet || true; }
# Training prints no phase for long: copy the log and the GPU use (to size the instance) to S3 each minute.
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 30 > $WORK/gpu.csv 2>/dev/null &
( while sleep 60; do aws s3 cp "$LOG" "$S3/nurec.log" --quiet; aws s3 cp $WORK/gpu.csv "$S3/gpu.csv" --quiet; done ) &
LOOP_PID=$!
# No-ops until scripts/resume.sh replaces them (RESUME=0 or no helper: nothing resumes or saves)
resume_off() {
  resume_identity() { :; }; resume_fingerprint() { :; }; resume_check() { RESUME_SOURCE=none RESUME_FRESH=""; }
  resume_has() { return 1; }; resume_restore() { return 1; }; resume_phase() { :; }; resume_saver_start() { :; }
  resume_saver_stop() { :; }; resume_stop() { :; }; resume_release() { :; }
}
resume_off
# Release the resume state only on success: the next attempt and RESUME_FROM need it.
trap 'RC_EXIT=$?; kill $LOOP_PID 2>/dev/null; phase "EXIT trap: syncing logs"; resume_stop; run_manifest_finish "$RC_EXIT"; [ "$RC_EXIT" = 0 ] && resume_release; aws s3 cp $WORK/gpu.csv "$S3/gpu.csv" --quiet; sudo shutdown -h +2' EXIT
# Pinned values from pins/, deployed by PhysicalAiAutoBase (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
# A caller can override these (40 hex, checked below). NUREC_SRC_REF: the NuRec commit of both images (ECR tag: its
# first 12 characters).
NUREC_SRC_REF="${NUREC_SRC_REF:-$PIN_NUREC_SRC_REF}"
HF_DATASET_REV="${HF_DATASET_REV:-$PIN_HF_DATASET_REV}"
INSTANT_NUREC_REF="${INSTANT_NUREC_REF:-$PIN_INSTANT_NUREC_REF}"
INSTANT_NUREC_HF_REV="${INSTANT_NUREC_HF_REV:-$PIN_INSTANT_NUREC_HF_REV}"
AH_REF="${AH_REF:-$PIN_AH_REF}"
AH_HF_REV="${AH_HF_REV:-$PIN_AH_HF_REV}"
CRADIO_HF_REV="${CRADIO_HF_REV:-$PIN_CRADIO_HF_REV}"
DCAE_HF_REV="${DCAE_HF_REV:-$PIN_DCAE_HF_REV}"
AH_IMAGE="${AH_IMAGE:-$PIN_AH_IMAGE}"
GSPLAT_REF="$PIN_GSPLAT_REF"   # the same as setup.sh of asset-harvester
# After the trap, so that an exit on a bad value still shuts down
for v in INSTANT_NUREC HARVEST RESUME RESUME_CKPT AUX_REUSE; do
  case "${!v}" in 0|1) ;; *) phase "FAIL: $v must be 0 or 1 (got '${!v}')"; exit 1 ;; esac
done
case "$INSTANT_NUREC_MODEL" in pa-front|pa-multiview|pq-front) ;; *) phase "FAIL: INSTANT_NUREC_MODEL must be pa-front|pa-multiview|pq-front"; exit 1 ;; esac
# The camera-only recipe would replace the seed: stop before the seed is paid for (stages.py refuses LIDAR=none).
[ -n "$LIDAR" ] || [ "$INSTANT_NUREC" != 1 ] || {
  phase "FAIL: INSTANT_NUREC=1 needs a lidar: the sequence has none, so the camera-only recipe would replace the seed (drop --instant-nurec)"
  exit 1
}
[[ "$HARVEST_MAX_SAMPLES" =~ ^[0-9]+$ ]] || { phase "FAIL: HARVEST_MAX_SAMPLES must be a number"; exit 1; }
[[ "$HARVEST_TIMEOUT" =~ ^[1-9][0-9]*m$ ]] || { phase "FAIL: HARVEST_TIMEOUT must be minutes, e.g. 150m"; exit 1; }
for v in HF_DATASET_REV INSTANT_NUREC_REF INSTANT_NUREC_HF_REV AH_REF AH_HF_REV CRADIO_HF_REV DCAE_HF_REV; do
  [[ "${!v}" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
    || { phase "FAIL: $v='${!v}' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }
done
# The images are tagged by commit: no ALLOW_UNPINNED here
[[ "$NUREC_SRC_REF" =~ ^[0-9a-f]{40}$ ]] || { phase "FAIL: NUREC_SRC_REF='$NUREC_SRC_REF' must be a 40-hex NuRec commit"; exit 1; }
case "$LIDAR" in *,*) phase "FAIL: LIDAR=$LIDAR names more than one lidar: NuRec trains on exactly one (--lidar <id>) or none (--lidar none)"; exit 1 ;; esac
if [ "$RESUME" = 0 ] && { [ -n "$RESUME_FROM" ] || [ "$RESUME_CKPT" = 1 ]; }; then
  phase "FAIL: RESUME=0 turns resume off; it does not combine with RESUME_FROM or RESUME_CKPT=1"; exit 1
fi
if [ -n "$RESUME_FROM" ] && { ! [[ "$RESUME_FROM" =~ ^[A-Za-z0-9_-]{1,80}$ ]] || [ "$RESUME_FROM" = "$RUN_ID" ]; }; then
  phase "FAIL: RESUME_FROM='$RESUME_FROM' must be the run ID of another nurec run"; exit 1
fi
# The same form as stacks/sfn_runner/stages.py FORMATS HARVEST_TRACKS (scripts/scene_tracks.py TRACK_ID)
[ -z "$HARVEST_TRACKS" ] || [[ "$HARVEST_TRACKS" =~ ^[A-Za-z0-9_.:-]{1,128}(,[A-Za-z0-9_.:-]{1,128}){0,49}$ ]] \
  || { phase "FAIL: HARVEST_TRACKS must be 1 to 50 track IDs, comma-separated (pai runs tracks lists them)"; exit 1; }
[ -z "$HARVEST_TRACKS" ] || [ "$HARVEST" = 1 ] || { phase "FAIL: HARVEST_TRACKS needs HARVEST=1"; exit 1; }
if [ -n "$NUREC_RUN" ]; then
  [ -z "$NRN_ERR" ] || { phase "FAIL: $NRN_ERR"; exit 1; }
  [ "$HARVEST" = 1 ] || { phase "FAIL: NUREC_RUN (the scene of a finished nurec run) needs HARVEST=1: this run only harvests"; exit 1; }
  run_record parent nurec "$NUREC_RUN" "s3://$BUCKET/$NR_DIR"
  run_record input "$USDZ_S3" scene "sha256:$USDZ_SHA256"
  run_record param harvest_only 1
fi
[ -z "$HARVEST_TRACKS" ] || run_record param harvest_tracks "$HARVEST_TRACKS"
# The saved state is read later (resume_check), when the dataset, images and recipe complete the identity.
RESUME_DIR=$WORK/resume
if [ "$RESUME" = 1 ] && aws s3 cp "s3://$BUCKET/code/scripts/resume.sh" /opt/resume.sh --quiet && . /opt/resume.sh \
     && resume_begin nurec "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts"; then
  for k in "${RESUME_REQUEST[@]}"; do
    case "$k" in
      CLIP_ID) v="$CLIP_ID"; [ -n "$DATASET_S3" ] && v="" ;;   # with DATASET_S3, the clip is not used
      LIDAR) v="${LIDAR:-none}" ;;
      *) v="${!k}" ;;
    esac
    resume_identity request "$k=$v"
  done
  resume_identity code "$(sha256sum < "$0" | cut -d' ' -f1)"   # this runner (it builds the training arguments)
  if [ "$INSTANT_NUREC" = 1 ]; then   # an unpinned version (ALLOW_UNPINNED=1) is unresolved: no resume
    [[ "$INSTANT_NUREC_REF$INSTANT_NUREC_HF_REV" =~ ^[0-9a-f]{80}$ ]] && v="$INSTANT_NUREC_REF $INSTANT_NUREC_HF_REV" || v=""
    resume_identity models "$v"
  fi
  [ -z "$AUX_S3" ] || resume_identity inputs "$(resume_fingerprint "${AUX_S3%/}/")"
else
  [ -z "$RESUME_FROM" ] || { phase "FAIL: RESUME_FROM needs s3://$BUCKET/code/scripts/resume.sh and resume.py (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  [ "$RESUME" = 0 ] || phase "WARNING: scripts/resume.sh / resume.py not found — this run neither resumes nor saves (pai infra deploy PhysicalAiAutoBase)"
  RESUME=0
  resume_off
fi
# resume.py comes apart from the resume helper, so that aux reuse works with RESUME=0.
AUX_RU=$WORK/aux-reuse AUX_INPUT="" AUX_IDENTITY=""
aux_py() { python3 -I "$AUX_RU/resume.py" "$@"; }
if [ -n "$AUX_S3" ]; then
  AUX_REUSE=0
elif [ "$AUX_REUSE" = 1 ]; then
  # layout.py finds the folder of the run that made the aux data
  mkdir -p "$AUX_RU" && aws s3 cp "s3://$BUCKET/code/scripts/resume.py" "$AUX_RU/resume.py" --quiet \
    && aws s3 cp "s3://$BUCKET/code/scripts/layout.py" "$AUX_RU/layout.py" --quiet \
    || { phase "WARNING: scripts/resume.py or layout.py not found — aux data is neither reused nor indexed (pai infra deploy PhysicalAiAutoBase)"
         AUX_REUSE=0; }
fi
# The same formula as the follow time of run-gpu.sh. Cancel the old shutdown first: do not rely on a replacement.
GUARD_MIN=$(( GUARD_BASE_MIN + INSTANT_NUREC * 30 + HARVEST * ${HARVEST_TIMEOUT%m} + QUALITY_MIN ))
[ "$GUARD_MIN" -gt "$GUARD_BASE_MIN" ] && { sudo shutdown -c 2>/dev/null; sudo shutdown -h +$GUARD_MIN 2>/dev/null || true; }

export HOME="${HOME:-/root}"   # cloud-init (user data) starts the runner without HOME
# The HF token (Secrets Manager, scripts/hf_token.sh) and the licence acceptance of the clip from HF (stop before the
# image pull). The instant-nurec and asset-harvester weights are not gated.
HF_REPOS=(); [ -n "$DATASET_S3" ] || HF_REPOS=("$HF_DATASET")
aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" /opt/hf_token.sh --quiet && . /opt/hf_token.sh && hf_token_export \
  && hf_token_check ${HF_REPOS[@]+"${HF_REPOS[@]}"} || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; exit 1; }
run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account of the licence acceptance (name only, no token)
# The S3 Files shared HF cache (HF_HOME): a rerun of the same clip needs no download.
aws s3 cp "s3://$BUCKET/code/scripts/cache.sh" /opt/cache.sh --quiet && source /opt/cache.sh

# NUREC_PREPULLED=1 (Batch): the ECS agent pulls the images (tens of GB) as the job starts: wait for them.
aws s3 cp "s3://$BUCKET/code/scripts/nurec_images.sh" /opt/nurec_images.sh --quiet && . /opt/nurec_images.sh \
  || { phase "FAIL: no code/scripts/nurec_images.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
nurec_images_refs run tools || { phase "FAIL: $NUREC_IMAGES_ERR"; exit 1; }
nurec_missing() { sudo docker image inspect "$NUREC_RUN_IMAGE" "$NUREC_TOOLS_IMAGE" >/dev/null 2>&1 && return 1; return 0; }
if [ "${NUREC_PREPULLED:-0}" = 1 ]; then
  W=0; while nurec_missing && [ "$W" -lt "${NUREC_PREPULL_WAIT_MIN:-20}" ]; do sleep 60; W=$((W + 1)); done
  nurec_missing && phase "WARNING: the NuRec images are not pre-pulled after ${W} min (execution role, agent config?): the runner pulls them"
fi

aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh && install_uv \
  || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; exit 1; }
export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"
# <dir> -> the sha256 of <dir>/sequence.sha256 if the folder holds exactly its files with their sha256, else what
# differs (exit 1). Format: containers/recording/ncore_convert.py sequence_sha256.
nurec_sequence_sha256() {
  python3 -I - "$1" <<'PY2'
import hashlib, os, sys
d = sys.argv[1]
body = open(os.path.join(d, "sequence.sha256"), "rb").read()
want = dict(line.split("\t", 1) for line in body.decode().splitlines() if "\t" in line)
have = sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs)
have.remove("sequence.sha256")
if sorted(want) != have:
    print(f"the files differ from sequence.sha256 ({len(have)} files, {len(want)} lines)")
    sys.exit(1)
for rel in have:
    h = hashlib.sha256()
    with open(os.path.join(d, rel), "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != want[rel]:
        print(f"{rel[:120]}: sha256 {h.hexdigest()[:12]} is not that of sequence.sha256 ({want[rel][:12]})")
        sys.exit(1)
print(hashlib.sha256(body).hexdigest())
PY2
}
# The HF download reads the path from huggingface_hub: the CLI output changes with the terminal and the version.
if [ -n "$DATASET_S3" ]; then
  phase "dataset: $DATASET_S3"
  aws s3 sync "${DATASET_S3%/}/" "$DS/" --only-show-errors || { phase "FAIL: cannot download $DATASET_S3"; exit 1; }
  # The one meta JSON is dataset.path / --dataset-path
  MANIFEST=$(cd "$DS" && ls -1 *.json 2>/dev/null)
  [ "$(echo "$MANIFEST" | grep -c .)" = 1 ] || { phase "FAIL: expected exactly one .json in $DATASET_S3, found: ${MANIFEST:-none}"; exit 1; }
  [[ "$MANIFEST" =~ ^[A-Za-z0-9._-]+\.json$ ]] || { phase "FAIL: the meta JSON name '$MANIFEST' is not [A-Za-z0-9._-]+.json"; exit 1; }
  # Cameras of the sequence only: an unset CAMERAS comes from its meta JSON, a given one must be a subset.
  SEQ_CAMERAS=$(python3 - "$DS/$MANIFEST" <<'PY2'
import json, re, sys
ids = []
for store in json.load(open(sys.argv[1])).get("component_stores") or []:
    for cam in ((store.get("components") or {}).get("cameras") or {}):
        # The IDs go into the Hydra overrides of NuRec: sensor ID characters only
        if not re.fullmatch(r"[A-Za-z0-9_]{1,96}", cam):
            sys.exit(f"camera ID {cam[:100]!r} is not [A-Za-z0-9_]{{1,96}}")
        if cam not in ids:
            ids.append(cam)
print(",".join(ids))
PY2
) || { phase "FAIL: cannot read the cameras from $MANIFEST"; exit 1; }
  [ -n "$SEQ_CAMERAS" ] || { phase "FAIL: $MANIFEST lists no cameras (component_stores[].components.cameras)"; exit 1; }
  if [ -z "$CAMERAS_GIVEN" ]; then
    # 6 at most: the Alpamayo drivers' cameras (above) first, so that a longer list does not drop them
    CAMERAS=""
    for c in camera_front_wide_120fov camera_front_tele_30fov camera_cross_left_120fov camera_cross_right_120fov \
        camera_rear_left_70fov camera_rear_right_70fov ${SEQ_CAMERAS//,/ }; do
      [[ ",$SEQ_CAMERAS," == *",$c,"* && ",$CAMERAS," != *",$c,"* ]] && CAMERAS="${CAMERAS:+$CAMERAS,}$c"
    done
    CAMERAS=$(echo "$CAMERAS" | cut -d, -f1-6)
    phase "cameras of the sequence: $CAMERAS"
  else
    for c in ${CAMERAS//,/ }; do
      [[ ",$SEQ_CAMERAS," == *",$c,"* ]] \
        || { phase "FAIL: CAMERAS has $c, which the sequence does not have (its cameras: $SEQ_CAMERAS)"; exit 1; }
    done
  fi
  run_record param cameras "$CAMERAS"
  # A given LIDAR must be a lidar of the sequence: the runner checks it before the aux step
  SEQ_LIDARS=$(python3 -c 'import json, re, sys; m = json.load(open(sys.argv[1])); ids = sorted({l for s in m.get("component_stores") or [] for l in (s.get("components") or {}).get("lidars") or {}}); [sys.exit(f"lidar ID {l[:100]!r} is not [A-Za-z0-9_]{{1,96}}") for l in ids if not re.fullmatch(r"[A-Za-z0-9_]{1,96}", l)]; print(",".join(ids))' "$DS/$MANIFEST") \
    || { phase "FAIL: cannot read the lidars from $MANIFEST"; exit 1; }
  [ -z "$LIDAR" ] || [[ ",$SEQ_LIDARS," == *",$LIDAR,"* ]] \
    || { phase "FAIL: LIDAR=$LIDAR is not a lidar of the sequence (its lidars: ${SEQ_LIDARS:-none}; LIDAR=none trains on the cameras only)"; exit 1; }
  # A `data ncore` sequence carries sequence.sha256: the files must match it, and its sha256 is the dataset's identity.
  SEQ_SHA256=""
  if [ -f "$DS/sequence.sha256" ]; then
    SEQ_SHA256=$(nurec_sequence_sha256 "$DS") || { phase "FAIL: $DATASET_S3: $SEQ_SHA256"; exit 1; }
    phase "dataset: sequence.sha256 ${SEQ_SHA256:0:12}: every file matches"
  fi
  run_record input "${DATASET_S3%/}/" dataset ${SEQ_SHA256:+"sha256:$SEQ_SHA256"}
  resume_identity inputs "$(resume_fingerprint "${DATASET_S3%/}/")"
  [ "$AUX_REUSE" = 0 ] || AUX_INPUT=$(aux_py fingerprint "${DATASET_S3%/}/" 2>/dev/null)
else
  phase "download clip $CLIP_ID ($HF_DATASET)"
  SNAP=$(timeout 30m uvx --with "huggingface_hub[hf_xet]==$PIN_HF_HUB_VERSION" python -c '
import os, sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
repo, clip, rev = sys.argv[1:4]
try:  # only the folder of the clip: snapshot_download lists every file of the dataset first, and that can time out
    files = [f.path for f in HfApi().list_repo_tree(repo, f"clips/{clip}", repo_type="dataset", revision=rev) if hasattr(f, "size")]
except EntryNotFoundError:
    sys.exit(print("absent"))
with ThreadPoolExecutor(8) as pool:
    got = list(pool.map(lambda f: hf_hub_download(repo, f, repo_type="dataset", revision=rev), files))
print(os.path.dirname(os.path.dirname(os.path.dirname(got[0]))) if got else "absent")
' "$HF_DATASET" "$CLIP_ID" "$HF_DATASET_REV" | tail -1)
  # A path without the clip, or "absent": a clip newer than the pinned commit, or a wrong CLIP_ID.
  # No path = a failed download (403 = licence not accepted).
  if [ -n "$SNAP" ] && [ ! -d "$SNAP/clips/$CLIP_ID" ]; then
    phase "FAIL: clip $CLIP_ID is not in the pinned dataset revision HF_DATASET_REV=$HF_DATASET_REV (newer clip: set HF_DATASET_REV=<newer commit sha>, see docs/pinned-dependencies.md; otherwise check CLIP_ID)"
    exit 1
  fi
  [ -d "$SNAP/clips/$CLIP_ID" ] \
    || { phase "FAIL: clip download, snapshot='$SNAP' (a 403 above = accept the NVIDIA AV Dataset License on huggingface.co/datasets/$HF_DATASET)"; exit 1; }
  # The HF cache holds symlinks to blobs: copy the files, so that the container can read them.
  cp -L "$SNAP/clips/$CLIP_ID/"* "$DS/" || { phase "FAIL: copy clip files"; exit 1; }
  MANIFEST="pai_$CLIP_ID.json"
  [ -f "$DS/$MANIFEST" ] || { phase "FAIL: $MANIFEST missing in the clip"; exit 1; }
  # The snapshot directory name = the downloaded dataset commit.
  run_record input "hf://datasets/$HF_DATASET/clips/$CLIP_ID/" "clip:$CLIP_ID" "$(basename "$SNAP")"
  resume_identity inputs "rev:$(basename "$SNAP")"
  AUX_INPUT="rev:$(basename "$SNAP")"
fi

# --- Other road users (docs/nurec-alpasim-extras.md) -----------------------------------------------------------------
# NuRec models a moving track only if a layer lists its class by the exact, case-sensitive string
# (scripts/nurec_classes.json). AUTOLABEL_RUN's tracks go into the default cuboid group of the copy in $DS before the
# aux step. run.json gets counts only.
TRK=$WORK/tracks
# NuRec's presets take AUTOLABEL tracks only (options/cuboid_track_label_sources) and drop all others without a word.
# A sequence with labels of other sources only (EXTERNAL of an imported dataset, GT_ANNOTATION of a review) names them
# here, as NuRec's run-nurec skill says. With AUTOLABEL in the sequence, the preset decides.
TRK_ARGS=()
TRACKS_IN=""        # the tracks of the sequence on a NuRec layer
TRACKS_RENAMED=""   # 1: the working copy has NuRec's class strings (the aux identity names it)
nurec_tracks_record() {   # <the key=value line of nurec_tracks.py count|merge>; 1 = no counts in it
  local w k v obs="" n="" by="" un="" unc="" src="" words=()
  read -ra words <<< "$1"
  for w in ${words[@]+"${words[@]}"}; do
    k=${w%%=*} v=${w#*=}
    case "$k" in
      observations) [[ "$v" =~ ^[0-9]+$ ]] && obs=$v ;;
      tracks) [[ "$v" =~ ^[0-9]+$ ]] && n=$v ;;
      by_class) [[ "$v" =~ ^[A-Za-z0-9_.:,-]+$ ]] && by=$v ;;
      unmatched) [[ "$v" =~ ^[0-9]+$ ]] && un=$v ;;
      unmatched_classes) [[ "$v" =~ ^[A-Za-z0-9_.:,-]+$ ]] && unc=$v ;;
      sources) [[ "$v" =~ ^[A-Z_]+(,[A-Z_]+)*$ ]] && src=$v ;;
    esac
  done
  [ -n "$n" ] && [ -n "$un" ] || return 1
  [ -z "$by" ] || { run_record param tracks_by_class "$by"; TRACKS_IN=$by; }
  run_record param tracks_unmatched "$un"
  echo "tracks of the sequence: ${obs:-?} observations, $n tracks (${by:-none on a NuRec layer})"
  [ "$un" = 0 ] || phase "WARNING: $un track(s) of a class that no NuRec layer lists (${unc:-?}): map the class in scripts/nurec_classes.json"
  if [ -n "$src" ]; then
    run_record param tracks_label_sources "$src"
    [[ ",$src," == *,AUTOLABEL,* ]] || TRK_ARGS=("dataset.cuboid_tracks_params.track_label_sources=[$src]")
  fi
  return 0
}
rm -rf "$TRK" && mkdir -p "$TRK" \
  && aws s3 cp "s3://$BUCKET/code/scripts/nurec_tracks.py" "$TRK/nurec_tracks.py" --quiet \
  && aws s3 cp "s3://$BUCKET/code/scripts/nurec_classes.json" "$TRK/nurec_classes.json" --quiet || : > "$TRK/missing"
if [ -n "$AUTOLABEL_RUN" ]; then
  [ -n "$DATASET_S3" ] || { phase "FAIL: AUTOLABEL_RUN needs DATASET_S3 (the NCore sequence that the auto-label run read)"; exit 1; }
  [ ! -f "$TRK/missing" ] || { phase "FAIL: AUTOLABEL_RUN needs code/scripts/nurec_tracks.py and nurec_classes.json (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  AL_DIR=$(pai_find_run artifacts autolabel "$AUTOLABEL_RUN" "$BUCKET") \
    || { phase "FAIL: AUTOLABEL_RUN=$AUTOLABEL_RUN: no folder of that autolabel run in s3://$BUCKET/"; exit 1; }
  AL="s3://$BUCKET/${AL_DIR%/}"
  aws s3 cp "$AL/run.json" "$TRK/run.json" --quiet && aws s3 cp "$AL/cuboids.json" "$TRK/cuboids.json" --quiet \
    || { phase "FAIL: AUTOLABEL_RUN=$AUTOLABEL_RUN: no run.json and cuboids.json in $AL/ (a finished autolabel run?)"; exit 1; }
  # The autolabel run must have read this sequence: the same sequence.sha256 if both record one, else the same URI
  WHY=$(python3 -I "$TRK/nurec_tracks.py" check --run-json "$TRK/run.json" --dataset "$DATASET_S3" \
          ${SEQ_SHA256:+--sha256 "$SEQ_SHA256"}) \
    || { phase "FAIL: AUTOLABEL_RUN=$AUTOLABEL_RUN: $(tail -n 1 <<< "${WHY:-the check did not run}")"; exit 1; }
  aws s3 cp "s3://$BUCKET/code/scripts/ncore_clip.sh" "$TRK/ncore_clip.sh" --quiet && . "$TRK/ncore_clip.sh" \
    && ncore_venv "$WORK/ncore-venv" \
    || { phase "FAIL: tracks: no NCore SDK (code/scripts/ncore_clip.sh ncore_venv: the lines above)"; exit 1; }
  phase "tracks: autolabel/$AUTOLABEL_RUN into the default cuboid group of $MANIFEST"
  OUT_TRK=$("$NCORE_PY" -I "$TRK/nurec_tracks.py" merge --sequence "$DS/$MANIFEST" --observations "$TRK/cuboids.json" \
              --run-id "$AUTOLABEL_RUN") \
    || { phase "FAIL: tracks: $(tail -n 1 <<< "${OUT_TRK:-the merge did not run}")"; exit 1; }
  run_record input "$AL/cuboids.json" tracks
  resume_identity inputs "autolabel:$AUTOLABEL_RUN"   # the tracks change the training result
  nurec_tracks_record "$(tail -n 1 <<< "$OUT_TRK")" || { phase "FAIL: tracks: no counts from nurec_tracks.py merge"; exit 1; }
elif [ -f "$TRK/missing" ]; then
  phase "WARNING: no code/scripts/nurec_tracks.py: the tracks of the sequence are not counted (pai infra deploy PhysicalAiAutoBase)"
elif OUT_TRK=$(python3 -I "$TRK/nurec_tracks.py" count --sequence "$DS/$MANIFEST"); then
  # Classes such as car and truck (NCore's converters): no NuRec layer lists them, so the working copy gets NuRec's
  # strings, and the count is made again from what NuRec reads. Without this the scene has no such road user
  if [ -n "$DATASET_S3" ] && [[ "$(tail -n 1 <<< "$OUT_TRK")" =~ \ renamed=[1-9] ]]; then
    aws s3 cp "s3://$BUCKET/code/scripts/ncore_clip.sh" "$TRK/ncore_clip.sh" --quiet && . "$TRK/ncore_clip.sh" \
      && ncore_venv "$WORK/ncore-venv" \
      || { phase "FAIL: tracks: no NCore SDK (code/scripts/ncore_clip.sh ncore_venv: the lines above)"; exit 1; }
    phase "tracks: NuRec's class names for the tracks of $MANIFEST (the working copy only)"
    OUT_TRK=$("$NCORE_PY" -I "$TRK/nurec_tracks.py" classes --sequence "$DS/$MANIFEST") \
      || { phase "FAIL: tracks: $(tail -n 1 <<< "${OUT_TRK:-the class names were not written}")"; exit 1; }
    TRACKS_RENAMED=1
  fi
  nurec_tracks_record "$(tail -n 1 <<< "$OUT_TRK")" || phase "WARNING: no track counts from nurec_tracks.py count"
else
  phase "WARNING: cannot count the cuboid tracks of $MANIFEST ($(tail -n 1 <<< "$OUT_TRK")): run.json records no tracks_by_class"
fi
ls -la "$DS"

# A harvest only makes no aux data: it needs the run image alone
NR_IMAGES=(run tools); [ -z "$NUREC_RUN" ] || NR_IMAGES=(run)
phase "pull the NuRec ${NR_IMAGES[*]} image(s) ${NUREC_SRC_REF:0:12} (private ECR, built from NuRec's source)"
nurec_images_pull "${NR_IMAGES[@]}" || { phase "FAIL: $NUREC_IMAGES_ERR"; exit 1; }
# The local image ID is the identity of what runs: the fill can build a tag again
nurec_image_id() { sudo docker image inspect --format '{{.Id}}' "$1" 2>/dev/null | grep -E '^sha256:[0-9a-f]{64}$'; }
NUREC_TOOLS_ID=$(nurec_image_id "$NUREC_TOOLS_IMAGE") NUREC_RUN_ID=$(nurec_image_id "$NUREC_RUN_IMAGE")
resume_identity images "$NUREC_TOOLS_ID"; resume_identity images "$NUREC_RUN_ID"
[ -n "$NUREC_RUN" ] || run_record image "$NUREC_TOOLS_IMAGE"
run_record image "$NUREC_RUN_IMAGE"   # their digests (run_manifest.sh)
run_record param nurec_ref "$NUREC_SRC_REF"

# The first NRE_CONFIG that the image has: a wrong name fails before the training
sudo docker run --rm --entrypoint sh "$NUREC_RUN_IMAGE" -c \
  "find / -path '*/configs/apps/*' -name '*.yaml' 2>/dev/null" > $WORK/configs.txt
aws s3 cp $WORK/configs.txt "$S3/configs.txt" --quiet
RESOLVED=""
for c in ${NRE_CONFIG//,/ }; do
  rel="${c#configs/}"; rel="${rel%.yaml}"
  grep -q "/configs/$rel.yaml$" $WORK/configs.txt && { RESOLVED="configs/$rel.yaml"; break; }
done
[ -n "$RESOLVED" ] || { sed 's|.*/configs/|  configs/|' $WORK/configs.txt | sort | head -60; phase "FAIL: none of NRE_CONFIG=$NRE_CONFIG exists in the NuRec run image ${NUREC_SRC_REF:0:12} (list above, also configs.txt)"; exit 1; }
NRE_CONFIG="$RESOLVED"
resume_identity config "$NRE_CONFIG"
# An unreadable saved state or a bad RESUME_FROM stops the run: a fresh start would overwrite that state.
resume_check "$RESUME_FROM" || { phase "FAIL: $RESUME_ERROR${RESUME_FROM:+ (without RESUME_FROM the run starts fresh)}"; exit 1; }
[ "$RESUME_SOURCE" = from ] && run_record parent nurec "$RESUME_FROM" "$RESUME_FROM_URI"
case "$RESUME_FRESH" in ""|"no saved state") ;; *) phase "WARNING: resume: the saved state is not used ($RESUME_FRESH) — starting fresh" ;; esac

CAM_ARGS=(); for c in ${CAMERAS//,/ }; do CAM_ARGS+=("--camera-id=$c"); done
read -ra AUXA <<< "$AUX_ARGS"
aux() {   # $1 = --dataset-path (the docs table names the manifest .json, the docs sample the .zarr.itar), $2 = the log
  # --lidar-id: else NuRec takes every lidar of the sequence
  sudo docker run --rm --gpus all --shm-size=2g \
    -v "$DS":/workdir/dataset -v "$AUX":/workdir/output "$NUREC_TOOLS_IMAGE" ncore-aux-data \
    --dataset-path="/workdir/dataset/$1" --output-dir=/workdir/output "${CAM_ARGS[@]}" ${LIDAR:+"--lidar-id=$LIDAR"} \
    "${AUXA[@]}" 2>&1 | tee "$2"
  return "${PIPESTATUS[0]}"
}
aux_gen() {   # the manifest .json (aux.log), else the .zarr.itar (aux2.log)
  # The retry is for a path that the tool refuses. A camera or GPU memory error is not, and a retry would hide it.
  # Match these strings only: the normal output names cameras and CUDA too.
  rm -f "$WORK/aux2.log"
  aux "$MANIFEST" "$WORK/aux.log" || {
    if grep -qE "Camera sensor .+ not available|CUDA out of memory|OutOfMemoryError" "$WORK/aux.log"; then
      phase "FAIL: aux: a camera or GPU memory error (aux.log); no retry with the .zarr.itar path"; return 1
    fi
    phase "aux: the manifest path failed (its error is in aux.log); retrying with the .zarr.itar path (aux2.log)"
    aux "${MANIFEST%.json}.ncore4.zarr.itar" "$WORK/aux2.log"
  }
}
aux_logs() {
  local f
  for f in aux.log aux2.log; do [ ! -f "$WORK/$f" ] || aws s3 cp "$WORK/$f" "$S3/$f" --quiet; done
}
# part<TAB>value lines (the form of resume.py identity). An empty value = no reuse and no index. Only what sets the
# aux content counts.
aux_identity_parts() {
  local ref="${NUREC_TOOLS_ID:-}" v
  {
    for v in "CLIP_ID=$([ -n "$DATASET_S3" ] || echo "$CLIP_ID")" "DATASET_S3=${DATASET_S3%/}" "CAMERAS=$CAMERAS" \
        "LIDAR=${LIDAR:-none}" "AUX_ARGS=$AUX_ARGS"; do
      v="${v//$'\t'/ }"; printf 'request\t%s\n' "${v//$'\n'/ }"
    done
    # The tracks change what the aux step reads. A line only with them, so the other identities stay.
    [ -z "${AUTOLABEL_RUN:-}" ] || printf 'request\tAUTOLABEL_RUN=%s\n' "$AUTOLABEL_RUN"
    [ -z "${TRACKS_RENAMED:-}" ] || printf 'request\tTRACK_CLASSES=nurec\n'
    printf 'inputs\t%s\nimages\t%s\n' "$AUX_INPUT" "$ref"
    printf 'code\t%s\n' "$(declare -f aux aux_gen | sha256sum | cut -d' ' -f1)"
  } > "$AUX_RU/identity.tsv"
}
aux_reuse_find() {   # 0 = copied the aux of a run with the same identity to $AUX
  [ "$AUX_REUSE" = 1 ] || return 1
  local out rc k v src="" folder="" n="" why=""
  aux_identity_parts
  out=$(aux_py reuse-find --parts "$AUX_RU/identity.tsv" --bucket "$BUCKET" --stage nurec --name aux --dest "$AUX" 2>&1)
  rc=$?
  while IFS='=' read -r k v; do
    case "$k" in
      identity) AUX_IDENTITY="${v%% *}" ;; source) src="$v" ;; folder) folder="$v" ;; files) n="$v" ;; reason) why="$v" ;;
    esac
  done <<< "$out"
  [ -z "$AUX_IDENTITY" ] || run_record param aux_identity "$AUX_IDENTITY"
  if [ "$rc" = 0 ] && [ -n "$src" ]; then
    run_record input "s3://$BUCKET/${folder}aux/" aux
    run_record param aux_reused_from "$src"
    phase "aux: reusing $n file(s) of run $src (the same aux identity ${AUX_IDENTITY:0:12}; AUX_REUSE=0 generates them)"
    return 0
  fi
  echo "[aux-reuse] not reused: ${why:-$(tail -n 1 <<< "$out")}"
  return 1
}
aux_reuse_index() {   # a failure does not stop the run
  [ "$AUX_REUSE" = 1 ] || return 0
  local out
  if out=$(aux_py reuse-index --parts "$AUX_RU/identity.tsv" --bucket "$BUCKET" --stage nurec --name aux \
             --run-id "$RUN_ID" --prefix aux/ --root "$AUX" 2>&1); then
    echo "[aux-reuse] $S3/aux/ indexed for later runs with the aux identity ${AUX_IDENTITY:0:12}"
  else
    echo "[aux-reuse] WARNING: $S3/aux/ is not indexed (${out##*reason=}): later runs generate their own aux data"
  fi
  return 0
}

# --- InstantNuRec seed (INSTANT_NUREC=1) -----------------------------------------------
# As in the docs (Reconstruct an AV Scene -> InstantNuRec). Its <seq>.ply becomes merged.ply, the name that the docs'
# training command uses. On failure, training continues without the seed.
INR_DIR=$WORK/instant_nurec
INR_VOL=(); INR_ARGS=()
instant_nurec() {
  local src=$WORK/instant-nurec ply ckpt
  rm -rf "$INR_DIR"; mkdir -p "$INR_DIR"
  { [ -d "$src/.git" ] || git clone -q https://github.com/NVIDIA/instant-nurec.git "$src"; } \
    && git -C "$src" checkout -q "$INSTANT_NUREC_REF" || { echo "instant-nurec: checkout $INSTANT_NUREC_REF failed"; return 1; }
  ( cd "$src" && timeout 30m uv sync --frozen ) || { echo "instant-nurec: uv sync failed"; return 1; }
  # The weights at the pinned revision first: the automatic download does not pin one.
  ckpt=$(cd "$src" && timeout 20m .venv/bin/python - "$INSTANT_NUREC_MODEL" "$INSTANT_NUREC_HF_REV" <<'PYINR' | tail -1
import sys
from huggingface_hub import hf_hub_download
from instant_nurec.pretrained import MODEL_PROFILES
print(hf_hub_download("nvidia/instant-nurec", MODEL_PROFILES[sys.argv[1]].filename, revision=sys.argv[2]))
PYINR
)
  [ -f "$ckpt" ] || { echo "instant-nurec: checkpoint download failed (model=$INSTANT_NUREC_MODEL)"; return 1; }
  ( cd "$src" && INSTANT_NUREC_FULL_PT="$ckpt" timeout 30m .venv/bin/python run_inference.py \
      --model "$INSTANT_NUREC_MODEL" --ncore-path "$DS/$MANIFEST" --output-dir "$INR_DIR/raw" --merge ) \
    || { echo "instant-nurec: inference failed"; return 1; }
  ply=$(find "$INR_DIR/raw" -path '*/ply/*' -name '*.ply' | head -1)
  [ -n "$ply" ] || { echo "instant-nurec: no PLY under $INR_DIR/raw"; return 1; }
  mv "$ply" "$INR_DIR/merged.ply"
}
EXTRA=(); [ -n "$NRE_OVERRIDES" ] && IFS=';' read -ra EXTRA <<< "$NRE_OVERRIDES"

# NRE_OVERRIDES come last, so the user's win.
nurec_train() {
  sudo docker run --rm --gpus all --shm-size=64g -e HYDRA_FULL_ERROR=1 \
    -v "$DS":/workdir/dataset -v "$OUT":/workdir/output ${INR_VOL[@]+"${INR_VOL[@]}"} "$NUREC_RUN_IMAGE" \
    main "--config-name=$NRE_CONFIG" mode=train out_dir=/workdir/output \
    "dataset.path=/workdir/dataset/$MANIFEST" "dataset.camera_ids=[$CAMERAS]" "dataset.lidar_ids=[$LIDAR]" \
    dataset.aux_data=True ${EPOCHS:+"trainer.max_epochs=$EPOCHS"} ${INR_ARGS[@]+"${INR_ARGS[@]}"} \
    ${CKPT_ARGS[@]+"${CKPT_ARGS[@]}"} ${TRK_ARGS[@]+"${TRK_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee $WORK/train.log
  return "${PIPESTATUS[0]}"
}
# A training that continued from a checkpoint failed: train once more from the start, in an empty output folder
nurec_train_again() {
  local a rc args=()
  phase "WARNING: the training that continued from $TRAIN_RESUMED_FROM failed — training from the start (its log: train-resumed.log)"
  aws s3 cp $WORK/train.log "$S3/train-resumed.log" --quiet || true
  run_record param train_restarted 1
  sudo rm -rf -- "${OUT:?}/${RUN_ID:?}"
  for a in "${CKPT_ARGS[@]}"; do [ "$a" = resume=auto ] || args+=("$a"); done
  CKPT_ARGS=("${args[@]}") TRAIN_RESUMED_FROM=""
  resume_saver_start "$OUT/$RUN_ID"
  nurec_train
  rc=$?
  resume_saver_stop
  return "$rc"
}

# A restored output/ has the current file times, so collect results uploads it as this attempt's output.
TRAIN_RESUMED_FROM=""   # the checkpoint that this attempt continued from
TRAINED_HERE=0          # 1 = this attempt trained (only then does the quality phase load its checkpoint)
if [ -n "$NUREC_RUN" ]; then
  phase "harvest only: the scene of nurec/$NUREC_RUN ($USDZ_REL); no aux data, seed or training"
  mkdir -p "$(dirname "$OUT/$USDZ_REL")" \
    && aws s3 cp "$USDZ_S3" "$OUT/$USDZ_REL" --only-show-errors \
    || { phase "FAIL: cannot download $USDZ_S3"; exit 1; }
  [ "$(sha256sum "$OUT/$USDZ_REL" | cut -c1-64)" = "$USDZ_SHA256" ] \
    || { phase "FAIL: $USDZ_S3 is not the scene that nurec/$NUREC_RUN recorded (sha256 ${USDZ_SHA256:0:12})"; exit 1; }
  RC=0
elif resume_restore trained "$OUT"; then
  RC=0
  phase "resume: training finished in an earlier attempt — its output/ is restored; skipping aux data, seed and training"
  # For this attempt's run.json: a saved seed means that the restored training was seeded
  SEED=""; [ "$INSTANT_NUREC" = 1 ] && resume_has seed && SEED=saved
  nurec_seed_init
else
  phase "aux data (the NuRec tools image: $AUX_ARGS)"
  if resume_restore aux "$AUX"; then
    phase "aux: $(ls "$AUX" | grep -c '\.aux') file(s) saved by an earlier attempt"
  elif [ -n "$AUX_S3" ]; then
    aws s3 sync "${AUX_S3%/}/" "$AUX/" --only-show-errors && ls "$AUX"/*.aux* >/dev/null 2>&1 \
      || { phase "FAIL: no *.aux.* files under $AUX_S3"; exit 1; }
    phase "aux: reusing $(ls "$AUX" | grep -c '\.aux') file(s) from $AUX_S3"
  elif aux_reuse_find; then
    :
  else
    aux_gen || { aux_logs; phase "FAIL: aux data generation (the first error: aux.log; a retry: aux2.log)"; exit 1; }
    aux_logs
    # For later runs and the next attempt
    aws s3 sync "$AUX/" "$S3/aux/" --only-show-errors && phase "aux saved: $S3/aux/ (reuse with AUX_S3=…)" \
      && resume_phase aux aux/ "$AUX" && aux_reuse_index
  fi
  # Next to the manifest: training needs <seq>.aux.*.zarr.itar and <seq>.aux-meta.json (from --store-meta)
  sudo cp -r "$AUX"/*.aux* "$DS/" 2>/dev/null || { phase "FAIL: no aux files produced"; exit 1; }
  ls "$DS"/*.aux-meta.json >/dev/null 2>&1 || phase "WARNING: no *.aux-meta.json among the aux outputs"
  ls -la "$DS"

  SEED=""   # saved = the seed of an earlier attempt, new = made by this attempt
  if [ "$INSTANT_NUREC" = 1 ]; then
    phase "instant-nurec: feed-forward seed (model=$INSTANT_NUREC_MODEL, instant-nurec@${INSTANT_NUREC_REF:0:7})"
    run_record code instant-nurec https://github.com/NVIDIA/instant-nurec "$INSTANT_NUREC_REF"
    run_record model "nvidia/instant-nurec:$INSTANT_NUREC_MODEL" "$INSTANT_NUREC_HF_REV" hf
    if resume_restore seed "$INR_DIR"; then
      SEED=saved
    elif instant_nurec > $WORK/instant_nurec.log 2>&1; then
      SEED=new
      aws s3 cp "$INR_DIR/merged.ply" "$S3/instant_nurec/merged.ply" --quiet \
        && resume_phase seed instant_nurec/ "$INR_DIR" merged.ply
    else
      tail -20 $WORK/instant_nurec.log
      phase "WARNING: instant-nurec failed — training continues with the lidar along the rig trajectory (see instant_nurec.log)"
      # The recipe's own instant_nurec_ply looks for a PLY that is not there
      INR_ARGS=("$NRE_INIT_KEY=lidar_rig_trajectory")
    fi
    if [ -n "$SEED" ]; then
      INR_VOL=(-v "$INR_DIR":/workdir/instant_nurec)
      # The path key is optional, thus ++. car2sim_6cam sets the epoch size and learning rates of a seeded training.
      INR_ARGS=("$NRE_INIT_KEY=instant_nurec_ply"
        "++model.layers.background.initialization.path=/workdir/instant_nurec/merged.ply")
      how=""; [ "$SEED" = saved ] && how=", saved by an earlier attempt"
      phase "instant-nurec: seed ready ($(du -h "$INR_DIR/merged.ply" | cut -f1)$how) — training is seeded"
    fi
    nurec_seed_init
    aws s3 cp $WORK/instant_nurec.log "$S3/instant_nurec.log" --quiet || true
  fi

  CKPT_ARGS=()
  if [ "$RESUME_CKPT" = 1 ]; then
    # One output folder <OUT>/<RUN_ID>/ for every attempt, and only last.ckpt: resume=auto reads
    # <out_dir>/<logger.run_id>/checkpoints/last.ckpt.
    CKPT_ARGS=("logger.run_id=$RUN_ID" "checkpoint.every_n_train_steps=$RESUME_CKPT_STEPS"
               checkpoint.monitor=null checkpoint.save_top_k=0)
    # A seeded checkpoint only with its restored seed: one run never mixes initializations
    if [ "$INSTANT_NUREC" = 1 ] && [ "$SEED" != saved ]; then
      resume_has set && phase "resume: the saved checkpoint is not used (its seed was not saved) — training from the start"
    elif resume_restore set "$OUT/$RUN_ID"; then
      # A copy, not a hard link: a save that writes last.ckpt in place would change the restored file too
      [ "$RESUME_SET_FILE" = checkpoints/last.ckpt ] \
        || sudo cp --reflink=auto -f "$OUT/$RUN_ID/$RESUME_SET_FILE" "$OUT/$RUN_ID/checkpoints/last.ckpt" \
        || { phase "FAIL: resume: cannot copy $RESUME_SET_FILE to checkpoints/last.ckpt"; exit 1; }
      CKPT_ARGS+=("resume=auto")
      TRAIN_RESUMED_FROM=$RESUME_SET_FILE
      phase "resume: training continues from $RESUME_SET_FILE (saved by an earlier attempt)"
    fi
    resume_saver_start "$OUT/$RUN_ID"
  fi
  phase "train ($NRE_CONFIG, epochs=${EPOCHS:-default}, cameras=$CAMERAS, lidar=${LIDAR:-none}${INR_VOL[0]:+, seeded by instant-nurec}${NRE_OVERRIDES:+, overrides: $NRE_OVERRIDES})"
  nurec_train
  RC=$?
  TRAINED_HERE=1
  resume_saver_stop
  if [ "$RC" != 0 ] && [ -n "$TRAIN_RESUMED_FROM" ] && [ ! -e "$RESUME_DIR/notice.json" ]; then
    nurec_train_again
    RC=$?
  fi
  aws s3 cp $WORK/train.log "$S3/train.log" --quiet
  phase "train done rc=$RC"
fi

# The step count of config/parsed.yaml against the steps in the numbered USDZ file names, else the checkpoints. Its
# folder is under $WORK, which a Batch job shares with the host's Docker. It runs with the python3 of the NuRec run
# image (the helper needs no PyYAML) and opens no USDZ or checkpoint. Only the newest numbered USDZ goes to S3.
# "short" ends the run INCOMPLETE. "unknown" (also a resume that stopped before its next checkpoint) only warns.
STEPS_STATE=unknown STEPS_EXPECTED="" STEPS_REACHED=""
nurec_steps() {   # <OUT>/<NRE-RUN>
  local qd=$WORK/steps out="" k v n="" why="" drop=()
  rm -rf "$qd" && mkdir -p "$qd" && aws s3 cp "s3://$BUCKET/code/scripts/nurec_quality.py" "$qd/nurec_quality.py" --quiet \
    && out=$(timeout 5m sudo docker run --rm --network none --entrypoint python3 -v "$qd":/opt/pai:ro \
               -v "$1":/workdir/run:ro "$NUREC_RUN_IMAGE" -I /opt/pai/nurec_quality.py steps --run /workdir/run)
  while IFS='=' read -r k v; do
    case "$k" in
      expected) [[ "$v" =~ ^[0-9]+$ ]] && STEPS_EXPECTED=$v ;;
      reached) [[ "$v" =~ ^[0-9]+$ ]] && STEPS_REACHED=$v ;;
      state) [[ "$v" =~ ^(complete|short|unknown)$ ]] && STEPS_STATE=$v ;;
      why) [[ "$v" =~ ^[[:alnum:]\ ./_,-]+$ ]] && why=$v ;;
      interval) [[ "$v" =~ ^[0-9]+$ ]] && run_record param ckpt_interval_steps "$v" ;;
      numbered) [[ "$v" =~ ^[0-9]+$ ]] && n=$v ;;
      drop) [[ "$v" =~ ^(artifacts|usd-out)/[0-9]+\.usdz$ ]] && drop+=("$1/$v") ;;
    esac
  done <<< "$out"
  [ -n "$out" ] || why="the check did not run (code/scripts/nurec_quality.py, docker or the python3 of the NuRec run image: the lines above)"
  [ "${#drop[@]}" -eq 0 ] || sudo rm -f -- "${drop[@]}"
  run_record param train_steps_state "$STEPS_STATE"
  [ -z "$STEPS_EXPECTED" ] || run_record param train_steps_expected "$STEPS_EXPECTED"
  [ -z "$STEPS_REACHED" ] || run_record param train_steps_reached "$STEPS_REACHED"
  [ -z "$n" ] || run_record param artifacts_numbered "$n"
  if [ "$STEPS_STATE" = unknown ]; then
    phase "WARNING: training steps unknown (reached ${STEPS_REACHED:-?} of ${STEPS_EXPECTED:-?}): ${why:-no reason given}${TRAIN_RESUMED_FROM:+; this attempt resumed from $TRAIN_RESUMED_FROM, and a training that stopped before its next checkpoint step looks the same: read its last step in train.log}"
  else
    echo "training steps: reached $STEPS_REACHED of $STEPS_EXPECTED ($STEPS_STATE; ${n:-0} numbered USDZ file(s), only the newest uploaded)"
  fi
  rm -rf "$qd"
}

nurec_usdz_record() {   # <local file> <s3 URI> <name>
  local sha
  sha=$(sha256sum "$1" 2>/dev/null | cut -c1-64)
  [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || { phase "WARNING: cannot hash $1: run.json records $3 without its sha256"; return 0; }
  run_record output "$2" "$3" "sha256:$sha"
  phase "scene: $3 sha256 ${sha:0:12}"
}

# Other road users: tracks with poses for 3 s or more between the first and last rig pose (own_scene.sh). A library
# plan names the scenes with 0 (their collision and obstacle gates are NO_ACTORS). An unreadable scene only warns.
nurec_scene_tracks() {   # <last.usdz>
  local f=$WORK/own_scene.sh out="" n by
  aws s3 cp "s3://$BUCKET/code/scripts/own_scene.sh" "$f" --quiet && out=$( . "$f" && own_scene_track_counts "$1" 0 )
  read -r n by <<< "$out"
  [[ "${n:-}" =~ ^[0-9]+$ ]] \
    || { phase "WARNING: cannot count the tracks of the scene (sequence_tracks.json of $(basename "$1")): run.json records no scene_tracks"; return 0; }
  run_record param scene_tracks "$n"
  [ -z "${by:-}" ] || run_record param scene_tracks_by_class "$by"
  if [ "$n" = 0 ]; then
    phase "WARNING: the scene has no track of 3 s or more (sequence_tracks.json): no other road user, so the collision and obstacle gates of a library on it will be NO_ACTORS"
    [ -z "${TRACKS_IN:-}" ] || phase "WARNING: the sequence has tracks ($TRACKS_IN), and the scene has none of 3 s or more: NuRec did not take them, or each is shorter or stands still (the label sources: dataset.cuboid_tracks_params in config/parsed.yaml of the run's output)"
  else
    echo "tracks of 3 s or more: $n (${by:-})"
  fi
}

# --- Reconstruction quality (advisory) -------------------------------------------------------------------------
# NuRec validation: PSNR, and SSIM and LPIPS if the settings have their keys, on the logged views (not novel views).
# It runs last, so nothing after it reads output/. A failure only warns.
# - Only in the attempt that trained: validation unpickles last.ckpt, and a restored one is not this attempt's.
# - parsed.yaml has no defaults list, so no config-group override (logger=…). Other overrides go in only for keys that
#   the settings have (nurec_quality.py). WANDB_MODE=disabled stops a login prompt.
# - Its output goes to quality.log, not nurec.log (pai runs logs prints that). run.json gets the state and counts only.
nurec_quality() {   # <OUT>/<NRE-RUN>
  local qd=$WORK/quality rel="${1#"$OUT"/}" out="" k v rc mets="" state=failed frames="" measures="" why="" args=() \
    cams=()
  if [ "$TRAINED_HERE" != 1 ]; then
    run_record param recon_quality skipped_restored
    phase "quality: skipped (recon_quality=skipped_restored): this attempt restored an earlier training, and validation would load its checkpoint"
    return 0
  fi
  local py=(timeout 5m sudo docker run --rm --network none --entrypoint python3 -v "$qd/code":/opt/pai:ro)
  sudo rm -rf "$qd" && mkdir -p "$qd/code" "$qd/out" && : > "$qd/mark" \
    && aws s3 cp "s3://$BUCKET/code/scripts/nurec_quality.py" "$qd/code/nurec_quality.py" --quiet \
    || why="no code/scripts/nurec_quality.py"
  if [ -z "$why" ]; then
    out=$("${py[@]}" -v "$1/config":/workdir/config:ro "$NUREC_RUN_IMAGE" -I /opt/pai/nurec_quality.py has \
            --config /workdir/config/parsed.yaml dataset.val_camera_ids system.test.metrics.ssim.enabled \
            system.test.metrics.lpips.enabled)
    while IFS='=' read -r k v; do
      [ "$k" = has ] || continue
      case "$v" in
        # quality.json names these cameras only when the validation took them
        dataset.val_camera_ids) args+=("dataset.val_camera_ids=[$CAMERAS]") cams=(--cameras "$CAMERAS") ;;
        system.test.metrics.ssim.enabled|system.test.metrics.lpips.enabled) args+=("$v=true") ;;
      esac
    done <<< "$out"
    phase "quality: NuRec validation (mode=val${args[0]:+, ${args[*]}}; its output: quality.log)"
    # timeout stops only the client: the name lets a timeout remove the container
    sudo timeout "${QUALITY_MIN}m" docker run --rm --name nurec-quality --gpus all --shm-size=64g \
      -e HYDRA_FULL_ERROR=1 -e WANDB_MODE=disabled -v "$DS":/workdir/dataset -v "$OUT":/workdir/output ${INR_VOL[@]+"${INR_VOL[@]}"} \
      "$NUREC_RUN_IMAGE" main "--config-name=/workdir/output/$rel/config/parsed.yaml" mode=val \
      "resume=/workdir/output/$rel/checkpoints/last.ckpt" out_dir=/workdir/output \
      ${args[@]+"${args[@]}"} > "$WORK/quality.log" 2>&1
    rc=$?
    [ "$rc" = 124 ] && sudo docker rm -f nurec-quality >/dev/null 2>&1
    aws s3 cp "$WORK/quality.log" "$S3/quality.log" --quiet || true
    # The newest metrics.yaml of this validation: a regular file (no link)
    [ "$rc" = 0 ] && mets=$(find "$OUT" -type f -name metrics.yaml -newer "$qd/mark" 2>/dev/null | sort | tail -n 1)
    if [ "$rc" = 124 ]; then
      why="the validation took longer than $QUALITY_MIN min (quality.log)"
    elif [ "$rc" != 0 ]; then
      why="the validation exited $rc (quality.log)"
    elif [ -z "$mets" ]; then
      state=absent why="the validation wrote no metrics.yaml (quality.log)"
    else
      out=$("${py[@]}" -v "$(dirname "$mets")":/workdir/val:ro -v "$qd/out":/workdir/out "$NUREC_RUN_IMAGE" \
              -I /opt/pai/nurec_quality.py quality --metrics /workdir/val/metrics.yaml --out /workdir/out/quality.json \
              ${cams[@]+"${cams[@]}"} --nurec-ref "$NUREC_SRC_REF" --source "output/${mets#"$OUT"/}")
      why="the quality helper did not run (docker or the python3 of the NuRec run image: the lines above)"
      while IFS='=' read -r k v; do
        case "$k" in
          state) [[ "$v" =~ ^(measured|absent|failed)$ ]] && state=$v why="" ;;
          frames) [[ "$v" =~ ^[0-9]+$ ]] && frames=$v ;;
          measures) [[ "$v" =~ ^[a-z_]+(,[a-z_]+)*$ ]] && measures=$v ;;
          why) [[ "$v" =~ ^[[:alnum:]\ ./_,()-]+$ ]] && why=$v ;;
        esac
      done <<< "$out"
    fi
  fi
  if [ "$state" = measured ] && ! aws s3 cp "$qd/out/quality.json" "$S3/quality.json" --quiet; then
    state=failed why="quality.json not uploaded"
  fi
  run_record param recon_quality "$state"
  # The renders and metrics.yaml (confidential, as output/), also if the helper refused the file: its keys show what
  # to change in the helper.
  [ -z "$mets" ] || aws s3 sync "$(dirname "$mets")/" "$S3/quality/val/" --only-show-errors --no-follow-symlinks || true
  if [ "$state" = measured ]; then
    run_record output "$S3/quality.json" quality
    [ -z "$frames" ] || run_record param recon_quality_frames "$frames"
    [ -z "$measures" ] || run_record param recon_quality_measures "$measures"
    phase "quality: measured (${frames:-0} frame(s); ${measures:-no measure}; the values: quality.json)"
  else
    phase "WARNING: quality: $state: ${why:-no reason given} (advisory: the reconstruction stands)"
  fi
  sudo rm -rf "$qd"
}

phase "collect results"
# <OUT>/<NRE-RUN>/{artifacts/last.usdz, config/parsed.yaml, checkpoints/last.ckpt}: novel view synthesis needs the
# config and the ckpt.
USDZ=$(find "$OUT" -path '*artifacts/last.usdz' | head -1)
[ -n "$NUREC_RUN" ] && USDZ="$OUT/$USDZ_REL"
[ -z "$USDZ" ] || [ -n "$NUREC_RUN" ] || nurec_steps "$(dirname "$(dirname "$USDZ")")"
aws s3 sync "$OUT/" "$S3/output/" --quiet || true
run_record output "$S3/output/" output
run_record param nre_config "$NRE_CONFIG"
if [ "$RC" -ne 0 ] || [ -z "$USDZ" ]; then
  phase "INCOMPLETE: rc=$RC usdz=${USDZ:-none} (see train.log / aux.log)"
  exit 1
fi
# An exit 0 below the step count (a resume that ended early, say) is no success
if [ "$STEPS_STATE" = short ]; then
  phase "INCOMPLETE: training reached step $STEPS_REACHED of $STEPS_EXPECTED (train.log)"
  exit 1
fi
# The next stages read the USDZ in S3 (launch alpasim --nurec-run): no upload, no success
if ! aws s3 ls "$S3/output/${USDZ#"$OUT"/}" >/dev/null 2>&1; then
  aws s3 cp "$USDZ" "$S3/output/${USDZ#"$OUT"/}" --only-show-errors \
    || { phase "FAIL: could not upload ${USDZ#"$OUT"/} to $S3/output/"; exit 1; }
fi
# The scene's identity (an S3 ETag is no content hash): an AlpaSim scenario pins it (SCENE_SHA256), and the
# reconstructor gate pairs scenes by it.
nurec_usdz_record "$USDZ" "$S3/output/${USDZ#"$OUT"/}" usdz
nurec_scene_tracks "$USDZ"
# The next attempt (after an interruption during HARVEST=1, say) continues from this output/ with no new training.
resume_phase trained output/ "$OUT"

# --- Phase 3-4: Asset Harvester -> USDZ repackaging (HARVEST=1) --------------------------
# Phase 3: asset-harvester docs/end_to_end_example.md. Phase 4: "Use NuRec with Asset Harvester Output" of
# docs.nvidia.com/nurec. Object sizes are the source clip's cuboid sizes. NuRec's guide inserts into a reconstruction
# without PPISP, and car2sim_6cam selects PPISP (model/post_processing@model.post_processing.b): override that group.
H=$WORK/harvest
harvest_assets() {   # Phase 3. 0 = PLY files / 3 = no objects / anything else = failure
  local src=$WORK/asset-harvester hfh="${HF_HOME:-$WORK/hf}"
  rm -rf "$H"; mkdir -p "$H" "$hfh"
  { [ -d "$src/.git" ] || git clone -q https://github.com/NVIDIA/asset-harvester.git "$src"; } \
    && git -C "$src" checkout -q "$AH_REF" && git -C "$src" submodule update -q --init --recursive \
    || { echo "asset-harvester: checkout $AH_REF failed"; return 1; }
  timeout 30m sudo docker pull -q "$AH_IMAGE" >/dev/null || { echo "asset-harvester: docker pull $AH_IMAGE failed"; return 1; }
  # The container installs packages and runs C-RADIO's remote code: its network cannot reach IMDS (the instance
  # role's credentials), as in run_nurec_render.sh.
  local br rc
  { sudo docker network inspect pai-harvest >/dev/null 2>&1 || sudo docker network create pai-harvest >/dev/null; } \
    && br="br-$(sudo docker network inspect -f '{{.Id}}' pai-harvest | cut -c1-12)" \
    && sudo iptables -I DOCKER-USER -i "$br" -d 169.254.169.254 -j REJECT \
    || { echo "asset-harvester: cannot keep the container off the instance metadata service (docker network, iptables)"; return 1; }
  # Prove the rule from a container on that network. 3 = it reaches IMDS.
  timeout 2m sudo docker run --rm --network pai-harvest "$AH_IMAGE" python -I -S -c 'import socket, sys
s = socket.socket()
s.settimeout(3)
try:
    r = s.connect_ex(("169.254.169.254", 80))
except OSError:
    r = -1
sys.exit(3 if r == 0 else 0)' < /dev/null >/dev/null 2>&1
  rc=$?
  case "$rc" in
    0) ;;
    3) echo "asset-harvester: the container still reaches the instance metadata service (169.254.169.254)"; return 1 ;;
    *) echo "asset-harvester: cannot check that the container is off the instance metadata service (probe rc=$rc)"; return 1 ;;
  esac
  cat > "$H/run_in_container.sh" <<'AHRUN'
set -euo pipefail
# The image's Python is Ubuntu's, with the PEP 668 marker (torch is in /usr/local/lib/python3.12). The container is
# removed after the run, so pip may write into that Python.
export DEBIAN_FRONTEND=noninteractive PIP_ROOT_USER_ACTION=ignore PIP_BREAK_SYSTEM_PACKAGES=1
# libGL and GLib: the parser of the asset harvester imports OpenCV, which loads both
apt-get update -qq && apt-get install -y -qq git libgl1 libglib2.0-0t64 >/dev/null
cd /opt/asset-harvester
# gsplat builds from source (L40S = sm_89 / RTX PRO 6000 = sm_120). torch is the one in the image (AH_IMAGE), which
# meets the torch pin of the extras. The only index is PyPI: with --extra-index-url, a higher version of the same name
# could come from another index.
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="8.9;12.0"
pip install -q --no-cache-dir --no-build-isolation --index-url https://pypi.org/simple \
  "git+https://github.com/nerfstudio-project/gsplat.git@$GSPLAT_REF"
# AH_PIP (pins/pip/asset-harvester): the pinned versions of the harvester's dependencies
read -ra AH_PINS <<< "$AH_PIP"
pip install -q --index-url https://pypi.org/simple -e ".[ncore-parser,multiview_diffusion,tokengs,camera-estimator]" \
  "${AH_PINS[@]}"
# AH_NODEPS_PIP (pins/pip/asset-harvester-nodeps): diffusers 0.38.0, with --no-deps
read -ra AH_NODEPS <<< "$AH_NODEPS_PIP"
pip install -q --no-deps --index-url https://pypi.org/simple "${AH_NODEPS[@]}"
CK=$(python -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download("nvidia/asset-harvester", revision=sys.argv[1]))' "$AH_HF_REV" | tail -1)
bash scripts/run_ncore_parser.sh --component-store "/workdir/dataset/$MANIFEST" --output-path /workdir/harvest/parsed \
  --segmentation-ckpt "$CK/AH_object_seg_jit.pt" ${HARVEST_CAMERAS:+--camera-ids "$HARVEST_CAMERAS"} \
  ${HARVEST_TRACKS:+--track-ids "$HARVEST_TRACKS"}
N=$(python -c 'import json; print(len(json.load(open("/workdir/harvest/parsed/sample_paths.json"))))' 2>/dev/null || echo 0)
echo "ncore parser: $N object sample(s)"
[ "$N" -gt 0 ] || exit 3   # 3 = no objects (2 is easy to confuse with argparse errors)
# The runner downloads C-RADIO and DC-AE at their pinned commits (CRADIO_HF_REV, DCAE_HF_REV), points refs/main of the
# HF cache at them, and runs offline.
python - "$CRADIO_HF_REV" "$DCAE_HF_REV" <<'PYPIN'
import os, sys
from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
for repo, rev in (("nvidia/C-RADIO", sys.argv[1]), ("mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers", sys.argv[2])):
    # The snapshot directory name = the resolved commit. Also with a branch name (ALLOW_UNPINNED=1), refs/main gets
    # the commit.
    commit = os.path.basename(snapshot_download(repo, revision=rev).rstrip("/"))
    refs = os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w") as f:
        f.write(commit)
    print(f"pinned {repo}@{commit}")
PYPIN
export HF_HUB_OFFLINE=1
bash run.sh --data-root /workdir/harvest/parsed --output-dir /workdir/harvest/raw \
  --diffusion-ckpt "$CK/AH_multiview_diffusion.safetensors" --lifting-ckpt "$CK/AH_tokengs_lifting.safetensors" \
  --max-samples "$HARVEST_MAX_SAMPLES"
python -m asset_harvester.utils.orient_gaussians_for_nurec --input-dir /workdir/harvest/raw --output-dir /workdir/harvest/assets
python asset_harvester/utils/generate_external_assets_metadata.py --input-dir /workdir/harvest/assets
AHRUN
  # No HF token: the weights are not gated, and the container runs remote code.
  sudo timeout "$HARVEST_TIMEOUT" docker run --rm --name nurec-harvest --network pai-harvest --gpus all --shm-size=16g \
    -e HF_HOME=/hf -e MANIFEST="$MANIFEST" -e HARVEST_CAMERAS="$HARVEST_CAMERAS" -e HARVEST_TRACKS="$HARVEST_TRACKS" \
    -e AH_HF_REV="$AH_HF_REV" -e AH_PIP="$PIN_ASSET_HARVESTER_PIP" -e AH_NODEPS_PIP="$PIN_ASSET_HARVESTER_NODEPS_PIP" \
    -e GSPLAT_REF="$GSPLAT_REF" -e HARVEST_MAX_SAMPLES="$HARVEST_MAX_SAMPLES" \
    -e CRADIO_HF_REV="$CRADIO_HF_REV" -e DCAE_HF_REV="$DCAE_HF_REV" \
    -v "$src":/opt/asset-harvester -v "$hfh":/hf -v "$DS":/workdir/dataset:ro -v "$H":/workdir/harvest \
    "$AH_IMAGE" bash /workdir/harvest/run_in_container.sh
  rc=$?
  [ "$rc" = 124 ] && { echo "asset-harvester: timed out after $HARVEST_TIMEOUT"; sudo docker rm -f nurec-harvest >/dev/null 2>&1; }
  [ "$rc" = 0 ] || return "$rc"
  [ -f "$H/assets/metadata.yaml" ] && find "$H/assets" -name '*.ply' | grep -q . \
    || { echo "asset-harvester: no metadata.yaml / PLY under $H/assets"; return 1; }
}
repackage_usdz() {   # Phase 4 (nurec/utils/io/export/README.md of NuRec)
  local d; d=$(dirname "$USDZ"); mkdir -p "$H/repackaged"
  sudo docker run --rm --gpus all --shm-size=64g -v "$d":/workdir/usdz:ro -v "$H":/workdir/harvest "$NUREC_RUN_IMAGE" \
    export-external-assets --artifact-path /workdir/usdz/last.usdz --external-assets-dir /workdir/harvest/assets \
    --output-edit-file /workdir/harvest/repackaged/edit_assets.json \
    --output-artifact-path /workdir/harvest/repackaged/repackaged.usdz || return 1
  [ -s "$H/repackaged/repackaged.usdz" ]
}
# The container writes $H as root: a planted link would make the root upload read a host file (root's Docker config
# with the ECR login). 0 = no link. A failed find counts as a link.
harvest_no_links() { local l; l=$(sudo find "$@" -type l -print -quit) && [ -z "$l" ]; }
if [ "$HARVEST" = 1 ]; then
  phase "harvest (phase 3): asset-harvester@${AH_REF:0:7} in ${AH_IMAGE%%@*} (max_samples=$HARVEST_MAX_SAMPLES, timeout $HARVEST_TIMEOUT)"
  run_record code asset-harvester https://github.com/NVIDIA/asset-harvester "$AH_REF"
  run_record model nvidia/asset-harvester "$AH_HF_REV" hf
  run_record model nvidia/C-RADIO "$CRADIO_HF_REV" hf
  run_record model mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers "$DCAE_HF_REV" hf
  run_record image "$AH_IMAGE"
  harvest_assets > $WORK/harvest.log 2>&1; HRC=$?
  tail -5 $WORK/harvest.log
  aws s3 cp $WORK/harvest.log "$S3/harvest.log" --quiet || true
  if [ "$HRC" = 3 ] && { [ -n "$HARVEST_TRACKS" ] || [ -n "$NUREC_RUN" ]; }; then
    # Asked for: a run that harvests nothing is no success
    phase "INCOMPLETE: no object to harvest${HARVEST_TRACKS:+ among HARVEST_TRACKS=$HARVEST_TRACKS} (no view passed the parser's checks: harvest.log; pai runs tracks shows each track's view)"
    exit 1
  elif [ "$HRC" = 3 ]; then
    phase "WARNING: no objects to harvest in this clip (no cuboid tracks?) — USDZ not repackaged"
  elif [ "$HRC" != 0 ]; then
    phase "INCOMPLETE: reconstruction done (${USDZ#$OUT/}) but asset harvesting failed rc=$HRC (see harvest.log)"
    exit 1
  else
    harvest_no_links "$H/assets" \
      || { phase "INCOMPLETE: reconstruction done but harvest/assets holds a symbolic link (not uploaded)"; exit 1; }
    aws s3 sync "$H/assets/" "$S3/harvest/assets/" --only-show-errors --no-follow-symlinks || true
    phase "harvest: $(find "$H/assets" -name '*.ply' | wc -l) asset(s) → $S3/harvest/assets/"
    # A track that the parser left out has no <class>/<track>/ folder
    MISSING=""
    for t in ${HARVEST_TRACKS//,/ }; do
      compgen -G "$H/assets/*/${t%%@*}/*.ply" >/dev/null || MISSING="${MISSING:+$MISSING,}$t"
    done
    [ -z "$MISSING" ] || phase "WARNING: no asset of track(s) $MISSING (no view passed the parser's checks: harvest.log)"
    phase "repackage (phase 4): export-external-assets of the NuRec run image ${NUREC_SRC_REF:0:12}"
    if repackage_usdz > $WORK/repackage.log 2>&1; then
      harvest_no_links "$H/repackaged" \
        || { phase "INCOMPLETE: reconstruction + harvest done but repackaged/ holds a symbolic link (not uploaded)"; exit 1; }
      aws s3 sync "$H/repackaged/" "$S3/repackaged/" --only-show-errors --no-follow-symlinks || true
      aws s3 cp $WORK/repackage.log "$S3/repackage.log" --quiet || true
      nurec_usdz_record "$H/repackaged/repackaged.usdz" "$S3/repackaged/repackaged.usdz" repackaged_usdz
      phase "repackaged: $S3/repackaged/repackaged.usdz (AlpaSim: SCENE_USDZ=$S3/repackaged/repackaged.usdz)"
    else
      tail -20 $WORK/repackage.log
      aws s3 cp $WORK/repackage.log "$S3/repackage.log" --quiet || true
      phase "INCOMPLETE: reconstruction + harvest done but USDZ repackaging failed (see repackage.log)"
      exit 1
    fi
  fi
fi
if [ -n "$NUREC_RUN" ]; then   # the quality phase is in NUREC_RUN's run.json
  phase "SUCCESS: harvest done on the scene of nurec/$NUREC_RUN, ${USDZ#$OUT/}"
  exit 0
fi
nurec_quality "$(dirname "$(dirname "$USDZ")")"
phase "SUCCESS: reconstruction done, ${USDZ#$OUT/} ($(du -h "$USDZ" | cut -f1))"
# The trap does the last log sync and the shutdown.
