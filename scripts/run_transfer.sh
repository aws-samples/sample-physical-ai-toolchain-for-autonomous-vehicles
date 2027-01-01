#!/bin/bash
# =============================================================================
# run_transfer.sh — Stage 5: data augmentation with Cosmos (`nvidia/Cosmos-Transfer2.5-2B`) (Real2Real / Sim2Real;
# Stage 5 of the official AV3.0 blog)
#
# What: video2video on the input clips (CLIPS / CLIP_S3, INPUT=ncore or SCENARIO_RUN) with the prompt and controls of
#   each preset (scripts/transfer_presets/), to runs/stage=transfer/dt=<dt>/run_id=<RUN_ID>/outputs/<preset>/ (the
#   options: docs/deploy-and-run.md). A lake clip becomes a scene of CLIPS_SECONDS around it (scripts/clip_window.py),
#   which stays on the instance: the copies of lake clips carry their PII tag.
# Guardrails: the Cosmos Guardrail is always on. A run that cannot confirm from the upstream debug.log that it ran for
#   every sample fails (transfer_spec.py).
# Quality gate (QUALITY_GATE=0 skips it; docs/design/video-quality-gate.md): view_integrity rejects a sample with a
#   noise, black or frozen view. Evaluator scores, attribute and variant checks (D14) only warn. Without the Reason2
#   licence, the gate is degraded.
# SCENARIO_RUN (docs/scenario-builder.md): the description and look of its scenario.json are the prompt unless
#   PROMPT_TEXT is set. The look is recorded as requested: the preview render does not show it. That
#   prompt is not recorded as prompt_text (prompt_from scenario), and data_licence follows the scenario's map.
#
# Hard requirements:
#   - About 65 GB of VRAM on one GPU -> a GPU with 80 GB or more (stacks/sfn_runner/stages.py STAGES["transfer"])
#   - The HF account must accept these 3 licences (if one is missing, the run stops before the setup;
#     scripts/hf_token.sh):
#     nvidia/Cosmos-Transfer2.5-2B / nvidia/Cosmos-Guardrail1 / nvidia/Cosmos-Predict2.5-2B
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
# Unset: the first mp4 under clips/ of the artifacts bucket. The GPU role reads the lake's clips/ only with
# -c dataLakeRead=true.
CLIP_S3="${CLIP_S3:-}"
CLIP_REGION="${CLIP_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
# Each run's own output folder: in a shared one, a later run would overwrite and count the earlier run's outputs.
RUN_ID="${RUN_ID:-}"
LOG=/home/ubuntu/transfer.log
exec > >(tee -a "$LOG") 2>&1
# No budget from the launcher: guard 10 min before the user data's guard (one sample), and compute the budget once the
# count is known.
BUDGET_GIVEN=1
if ! { [[ "${GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] && [[ "${INFER_MIN:-}" =~ ^[1-9][0-9]*$ ]]; }; then
  BUDGET_GIVEN=0
  [[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch transfer)"; sudo shutdown -h +2; exit 1; }
  GUARD_MIN=$(( UD_GUARD_MIN - 10 ))
fi
# Minutes. The QG_* estimates are copies of scripts/transfer_ncore/ncore_plan.py. UPLOAD_MARGIN: kept for the upload
# before the billing guard.
QG_MIN=15 QG_MIN_PER_VIDEO=2 UPLOAD_MARGIN=10
# The NCORE_OUT=1 write-back (an estimate, = ncore_plan.py)
NCORE_OUT_MIN_PER_VIDEO=5
sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true
GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))   # billing guard time (quality gate steps end UPLOAD_MARGIN before it)
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch transfer)"; sudo shutdown -h +2; exit 1; }
# The run's folder, the only one its role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts transfer "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
# run.json (scripts/lineage/run_manifest.sh). A missing helper does not stop the run.
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin transfer "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/transfer.log" --quiet || true; }
# No-ops until scripts/resume.sh replaces them (no helper: no resume and no saves)
resume_off() {
  resume_identity() { :; }; resume_fingerprint() { :; }; resume_check() { RESUME_SOURCE=none RESUME_FRESH=""; }
  resume_restore() { return 1; }; resume_items_start() { :; }; resume_items_stop() { :; }; resume_stop() { :; }
  resume_release() { :; }
}
resume_off
# Release the resume state only on success: the next attempt needs it.
trap 'RC_EXIT=$?; phase "EXIT trap"; resume_stop; run_manifest_finish "$RC_EXIT"; [ "$RC_EXIT" = 0 ] && resume_release; aws s3 cp "$LOG" "$S3/transfer.log" --quiet; sudo shutdown -h +2' EXIT
# Pinned values from pins/, deployed by PhysicalAiAutoBase (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"

# Checked before 30 minutes of GPU setup, in the formats of stacks/sfn_runner/stages.py
INPUT="${INPUT:-clips}"; MULTIVIEW="${MULTIVIEW:-0}"
NCORE_CONTROL="${NCORE_CONTROL:-preset}"; NCORE_CAMERA="${NCORE_CAMERA:-camera_front_wide_120fov}"
NCORE_SECONDS="${NCORE_SECONDS:-10}"; NCORE_START_S="${NCORE_START_S:-0}"
MV_CHUNKS="${MV_CHUNKS:-3}"; MV_CONTROL="${MV_CONTROL:-lidar}"
# The CLIP_ID dataset revision: the pin of run_nurec.sh
HF_DATASET_REV="${HF_DATASET_REV:-$PIN_HF_DATASET_REV}"
in_fail() { phase "FAIL: $1"; exit 1; }
case "$INPUT" in clips|ncore) ;; *) in_fail "INPUT=$INPUT (clips or ncore)" ;; esac
case "$MULTIVIEW" in 0|1) ;; *) in_fail "MULTIVIEW must be 0 or 1" ;; esac
if [ "$INPUT" = ncore ]; then
  [ -z "${CLIPS:-}${CLIP_S3:-}" ] || in_fail "INPUT=ncore reads CLIP_ID / NCORE_S3, not CLIPS / CLIP_S3"
  if [ -n "${CLIP_ID:-}" ] && [ -n "${NCORE_S3:-}" ]; then in_fail "set only one of CLIP_ID and NCORE_S3"; fi
  [ -n "${CLIP_ID:-}${NCORE_S3:-}" ] || in_fail "INPUT=ncore needs CLIP_ID=<PhysicalAI-AV clip UUID> or NCORE_S3=s3://$BUCKET/datasets/…"
  [ -z "${CLIP_ID:-}" ] || [[ "$CLIP_ID" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] \
    || in_fail "CLIP_ID must be a PhysicalAI-AV clip UUID"
  [ -z "${NCORE_S3:-}" ] || { [[ "$NCORE_S3" == "s3://$BUCKET/datasets/"* || "$NCORE_S3" == "s3://$BUCKET/ncore/"* ]] && [[ "$NCORE_S3" != *..* ]]; } \
    || in_fail "NCORE_S3 must be under s3://$BUCKET/datasets/ or ncore/ (readable by the GPU role)"
  case "$NCORE_CONTROL" in preset|lidar|both) ;; *) in_fail "NCORE_CONTROL=$NCORE_CONTROL (preset, lidar or both)" ;; esac
  [[ "$NCORE_CAMERA" =~ ^[a-z][a-z0-9_]{1,63}$ ]] || in_fail "NCORE_CAMERA must be a camera ID of the NCore sequence ([a-z][a-z0-9_]{1,63})"
  [ -z "${NCORE_LIDAR:-}" ] || [[ "$NCORE_LIDAR" =~ ^[a-z][a-z0-9_]{1,63}$ ]] \
    || in_fail "NCORE_LIDAR must be a LiDAR ID of the NCore sequence ([a-z][a-z0-9_]{1,63})"
  [[ "$NCORE_SECONDS" =~ ^[1-9][0-9]?$ ]] && [ "$NCORE_SECONDS" -le 20 ] || in_fail "NCORE_SECONDS must be 1-20"
  # PhysicalAI-AV clips are 20 s. Operator data can be longer (ncore_to_mp4.py refuses a window past it).
  if [ -n "${CLIP_ID:-}" ]; then
    [[ "$NCORE_START_S" =~ ^[0-9]{1,2}$ ]] && [ "$NCORE_START_S" -lt 20 ] || in_fail "NCORE_START_S must be 0-19 for CLIP_ID (the 20 s clip)"
  else
    [[ "$NCORE_START_S" =~ ^(0|[1-9][0-9]{0,4})$ ]] || in_fail "NCORE_START_S must be whole seconds 0-99999"
  fi
  [[ "$HF_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
    || in_fail "HF_DATASET_REV='$HF_DATASET_REV' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"
elif [ -n "${CLIP_ID:-}${NCORE_S3:-}" ]; then
  in_fail "CLIP_ID / NCORE_S3 need INPUT=ncore"
fi
SCENARIO_RUN="${SCENARIO_RUN:-}"
if [ -n "$SCENARIO_RUN" ]; then
  [ "$INPUT" = clips ] && [ -z "${CLIPS:-}${CLIP_S3:-}" ] && [ "$MULTIVIEW" = 0 ] \
    || in_fail "SCENARIO_RUN is the one input: no CLIPS, CLIP_S3, INPUT=ncore or MULTIVIEW=1"
  [[ "$SCENARIO_RUN" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || in_fail "SCENARIO_RUN must be the run ID of a pai scenario preview run"
  SCENARIO_CONTROL="${SCENARIO_CONTROL:-both}"
  case "$SCENARIO_CONTROL" in preset|preview|both) ;; *) in_fail "SCENARIO_CONTROL=$SCENARIO_CONTROL (preset, preview or both)" ;; esac
elif [ -n "${SCENARIO_CONTROL:-}" ]; then
  in_fail "SCENARIO_CONTROL needs SCENARIO_RUN"
fi
[ -z "${CLIPS_SECONDS:-}" ] || { [ "$INPUT" = clips ] && [ -z "$SCENARIO_RUN" ]; } \
  || in_fail "CLIPS_SECONDS is the scene around each clip of CLIPS: not with INPUT=ncore (NCORE_SECONDS) or SCENARIO_RUN"
CLIPS_SECONDS="${CLIPS_SECONDS:-10}"   # stages.py TRANSFER_SECONDS
[[ "$CLIPS_SECONDS" =~ ^([4-9]|1[0-9]|20)$ ]] || in_fail "CLIPS_SECONDS must be 4-20 (seconds)"
# launch transfer --preset-file: <name>=<sha256> of each presets/<name>.json of the run's folder (stages.py FORMATS)
PRESET_FILES="${PRESET_FILES:-}"
if [ -n "$PRESET_FILES" ]; then
  [ "$MULTIVIEW" = 0 ] || in_fail "PRESET_FILES is single-view only (not MULTIVIEW=1)"
  [[ "$PRESET_FILES" =~ ^[a-z0-9_]{1,64}=[0-9a-f]{64}(,[a-z0-9_]{1,64}=[0-9a-f]{64}){0,3}$ ]] \
    || in_fail "PRESET_FILES must be 1 to 4 <name>=<sha256> (launch transfer --preset-file sets it)"
fi
if [ "$MULTIVIEW" = 1 ]; then
  [ "$INPUT" = ncore ] || in_fail "MULTIVIEW=1 needs INPUT=ncore (CLIP_ID / NCORE_S3)"
  [[ "$MV_CHUNKS" =~ ^[1-4]$ ]] || in_fail "MV_CHUNKS must be 1-4"
  # Do the exact frames of MV_CHUNKS (29 + 28 × (K-1) @10 fps, ncore_plan.mv_seconds) fit the 20 s clip?
  MV_TENTHS=$((29 + 28 * (MV_CHUNKS - 1)))
  [ $((NCORE_START_S * 10 + MV_TENTHS)) -le 200 ] \
    || in_fail "NCORE_START_S=$NCORE_START_S + $((MV_TENTHS / 10)).$((MV_TENTHS % 10)) s (MV_CHUNKS=$MV_CHUNKS) is past the 20 s clip"
  [[ "${MV_VIEWS:-}" =~ ^[a-z_,]*$ ]] || in_fail "MV_VIEWS must be comma-separated view names"
  [ -z "${MV_CONTROL_WEIGHT:-}" ] || [[ "$MV_CONTROL_WEIGHT" =~ ^(0(\.[0-9]{1,3})?|1(\.0{1,3})?)$ ]] \
    || in_fail "MV_CONTROL_WEIGHT must be a number in [0, 1]"
  case "$MV_CONTROL" in
    lidar) [ -z "${MV_CONTROL_S3:-}" ] || in_fail "MV_CONTROL_S3 needs MV_CONTROL=s3" ;;
    s3) # datasets/, or controls/wsm3/ of a cosmos3-wsm --wsm-v3 run (stages.py wsm_control_run also checks its dt)
        WSM_RUN="" WSM_DIR=""
        if [[ "${MV_CONTROL_S3:-}" =~ ^s3://$BUCKET/(runs/stage=cosmos3/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/run_id=([0-7][0-9a-hjkmnp-tv-z]{25})/)controls/wsm3/?$ ]]; then
          WSM_DIR="${BASH_REMATCH[1]}" WSM_RUN="${BASH_REMATCH[2]}"
        fi
        { [[ "${MV_CONTROL_S3:-}" == "s3://$BUCKET/datasets/"* ]] || [ -n "$WSM_RUN" ]; } && [[ "$MV_CONTROL_S3" != *..* ]] \
          || in_fail "MV_CONTROL=s3 needs MV_CONTROL_S3=s3://$BUCKET/datasets/<control videos>/ or s3://$BUCKET/<the run folder of a cosmos3-wsm run with WSM_V3=1>controls/wsm3/" ;;
    *) in_fail "MV_CONTROL=$MV_CONTROL (lidar or s3)" ;;
  esac
  [ "$NCORE_CONTROL" = preset ] || in_fail "NCORE_CONTROL is single-view only (MULTIVIEW=1 uses MV_CONTROL)"
  NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')
  NV_REQ=7; [ -z "${MV_VIEWS:-}" ] || NV_REQ=$(printf '%s\n' ${MV_VIEWS//,/ } | sort -u | grep -c .)
  echo "multiview: gpus=$NGPU views=${MV_VIEWS:-all 7} chunks=$MV_CHUNKS control=$MV_CONTROL"
  # Upstream constraint: the context parallel process count (= GPU count) >= the count of views with a control
  [ "$NGPU" -ge "$NV_REQ" ] || in_fail "MULTIVIEW=1 with $NV_REQ view(s) needs at least $NV_REQ GPUs, this instance has $NGPU (PhysicalAiAutoTransferMultiview types, or fewer MV_VIEWS)"
fi
# Outputs derived from PhysicalAI-AV must not become a sequence that can be copied to datasets/
NCORE_OUT="${NCORE_OUT:-0}"
case "$NCORE_OUT" in 0|1) ;; *) in_fail "NCORE_OUT must be 0 or 1" ;; esac
if [ "$NCORE_OUT" = 1 ]; then
  [ "$INPUT" = ncore ] && [ -n "${NCORE_S3:-}" ] \
    || in_fail "NCORE_OUT=1 needs INPUT=ncore NCORE_S3=… (an NCORE_S3 sequence of your own data; outputs derived from a PhysicalAI-AV CLIP_ID stay in runs/)"
  [ "$MULTIVIEW" = 0 ] || in_fail "NCORE_OUT=1 is single-view only (not MULTIVIEW=1)"
fi
# Upstream takes an integer: a fraction would fail only after the setup
[ -z "${GUIDANCE:-}" ] || [[ "$GUIDANCE" =~ ^[0-7]$ ]] || in_fail "GUIDANCE must be an integer 0-7"
QUALITY_GATE="${QUALITY_GATE:-1}"
case "$QUALITY_GATE" in 0|1) ;; *) in_fail "QUALITY_GATE must be 0 or 1" ;; esac
# One yes/no question per kept class: a class answered no marks lost_object
KEEP_CLASSES="${KEEP_CLASSES:-}"
[ -z "$KEEP_CLASSES" ] || { [ "$QUALITY_GATE" = 1 ] && [ "$MULTIVIEW" = 0 ]; } \
  || in_fail "KEEP_CLASSES is a check of the single-view quality gate (QUALITY_GATE=1, not MULTIVIEW=1)"
EVALUATOR_REF="${EVALUATOR_REF:-$PIN_EVALUATOR_REF}"   # docs/pinned-dependencies.md
[[ "$EVALUATOR_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || in_fail "EVALUATOR_REF='$EVALUATOR_REF' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"
# It also watches for the Spot notice. The earlier marks are read later (resume_check), when the identity is complete.
RESUME_DIR=/home/ubuntu/resume
aws s3 cp "s3://$BUCKET/code/scripts/resume.sh" /opt/resume.sh --quiet && . /opt/resume.sh \
  && resume_begin transfer "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts" items \
  || { phase "WARNING: scripts/resume.sh / resume.py not found — this run neither resumes nor saves (pai infra deploy PhysicalAiAutoBase)"; resume_off; }

export HOME=/home/ubuntu
cd "$HOME"
# The HF token (Secrets Manager, scripts/hf_token.sh) and the licences of the gated repositories that this run reads.
# Check them before the clone and uv sync.
HF_REPOS=(nvidia/Cosmos-Transfer2.5-2B nvidia/Cosmos-Guardrail1 nvidia/Cosmos-Predict2.5-2B)
[ -z "${CLIP_ID:-}" ] || HF_REPOS+=(nvidia/PhysicalAI-Autonomous-Vehicles-NCore)
aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" /opt/hf_token.sh --quiet && . /opt/hf_token.sh && hf_token_export \
  && hf_token_check "${HF_REPOS[@]}" || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; exit 1; }
run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account whose licences the download used (name only, no token)
# The video guardrail's SigLIP: stop now if main on the Hub is not PIN_SIGLIP_REV or cannot be read. After the
# inference, hf_loaded_pinned checks the loaded commit before the upload.
SIGLIP=google/siglip-so400m-patch14-384
SIGLIP_CHECK=$(mktemp) && hf_main_pinned "$SIGLIP" "${PIN_SIGLIP_REV:-}" SIGLIP_REV > "$SIGLIP_CHECK"; rc=$?
[ ! -s "$SIGLIP_CHECK" ] || phase "$(cat "$SIGLIP_CHECK")"
rm -f "$SIGLIP_CHECK"
[ "$rc" = 0 ] || exit 1
run_record model "$SIGLIP" "$HF_MAIN" "$HF_MAIN_SOURCE"
# Optional S3 Files shared cache (HF_HOME, PIP_CACHE_DIR; not uv, which needs hard links)
aws s3 cp "s3://$BUCKET/code/scripts/cache.sh" /opt/cache.sh --quiet && source /opt/cache.sh

# --- The presets, before the setup (no venv needed): the checks below read them
PRESETS="${PRESET:-${VARIANT:-real2real_snow}}"
SPEC_PY=/opt/transfer_spec.py
aws s3 cp "s3://$BUCKET/code/scripts/transfer_spec.py" "$SPEC_PY" --quiet \
  || { phase "FAIL: s3://$BUCKET/code/scripts/transfer_spec.py missing (redeploy PhysicalAiAutoBase)"; exit 1; }
PRESETS=$(python3 "$SPEC_PY" presets "$PRESETS") || { phase "FAIL: invalid PRESET"; exit 1; }   # 'a, b,a' -> 'a,b'
SPEC_DIR=/home/ubuntu/spec; IN_DIR=/home/ubuntu/inputs; OUT_DIR=/home/ubuntu/outputs
mkdir -p "$SPEC_DIR/presets" "$IN_DIR" "$OUT_DIR"
phase "fetch presets: $PRESETS"
# Other runners that share the GPU role can write the run's presets/ too, so a preset file must have the request's
# sha256.
preset_file_sha() { local e; for e in ${PRESET_FILES//,/ }; do [ "${e%%=*}" != "$1" ] || echo "${e#*=}"; done; }
for e in ${PRESET_FILES//,/ }; do
  [[ ",$PRESETS," == *",${e%%=*},"* ]] || { phase "FAIL: preset file ${e%%=*} is not in PRESET ($PRESETS)"; exit 1; }
done
PRESET_SOURCE="" PRESET_SHA256=""
for P in ${PRESETS//,/ }; do   # transfer_spec.py presets checked the names
  # validate also compares the file name with the preset name, so keep the original name
  want=$(preset_file_sha "$P")
  if [ -n "$want" ]; then
    aws s3 cp "$S3/presets/$P.json" "$SPEC_DIR/presets/$P.json" --quiet \
      || { phase "FAIL: preset file $P not found in $S3/presets/ (launch transfer --preset-file puts it there)"; exit 1; }
    sha=$(python3 "$SPEC_PY" preset-files "$SPEC_DIR/presets/$P.json" | cut -f2) \
      || { phase "FAIL: invalid preset file $P"; exit 1; }
    [ "$sha" = "$want" ] \
      || { phase "FAIL: preset file $P: $S3/presets/$P.json is not the file of this launch (sha256 $sha, not $want)"; exit 1; }
    run_record input "$S3/presets/$P.json" "preset:$P" "sha256:$sha"
    PRESET_SOURCE+="${PRESET_SOURCE:+,}$P=preset-file"
  else
    aws s3 cp "s3://$BUCKET/code/scripts/transfer_presets/$P.json" "$SPEC_DIR/presets/$P.json" --quiet \
      || { phase "FAIL: preset $P not found in s3://$BUCKET/code/scripts/transfer_presets/ (redeploy PhysicalAiAutoBase)"; exit 1; }
    python3 "$SPEC_PY" validate "$SPEC_DIR/presets/$P.json" || { phase "FAIL: invalid preset $P"; exit 1; }
    sha=$(sha256sum "$SPEC_DIR/presets/$P.json" | cut -d' ' -f1)
    PRESET_SOURCE+="${PRESET_SOURCE:+,}$P=deployed"
  fi
  PRESET_SHA256+="${PRESET_SHA256:+,}$P=$sha"
done
run_record param preset_source "$PRESET_SOURCE"; run_record param preset_sha256 "$PRESET_SHA256"
if [ -n "$KEEP_CLASSES" ]; then   # 'a, b,a' -> 'a,b', words of the closed list only
  KEEP_CLASSES=$(python3 "$SPEC_PY" keep-classes "$KEEP_CLASSES") || { phase "FAIL: invalid KEEP_CLASSES"; exit 1; }
  run_record param keep_classes "$KEEP_CLASSES"
fi

# --- Input clips, before the setup: CLIPS > CLIP_S3 > the first of clips/ (INPUT=ncore builds them below)
LIST="${CLIPS:-$CLIP_S3}"
if [ -z "$LIST" ] && [ "$INPUT" = clips ] && [ -z "$SCENARIO_RUN" ]; then
  K=$(aws s3 ls "s3://$BUCKET/clips/" --recursive 2>/dev/null | awk '/\.mp4$/ {print $4; exit}')
  [ -n "$K" ] || { phase "FAIL: no CLIP_S3 and no clips in s3://$BUCKET/clips/"; exit 1; }
  LIST="s3://$BUCKET/$K"
fi
# Plan each lake clip's scene from the sidecars before the setup, and build it after (ffmpeg). No plan = the clip as it
# is.
CW=/opt/clip_window.py SCN_DIR=/home/ubuntu/scenes CLIPS_WINDOW=""
if [ "$INPUT" = clips ] && [ -z "$SCENARIO_RUN" ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/clip_window.py" "$CW" --quiet \
    || { phase "FAIL: s3://$BUCKET/code/scripts/clip_window.py missing (redeploy PhysicalAiAutoBase)"; exit 1; }
  while IFS=$'\t' read -r C CID; do
    NEAR=$(python3 -I "$CW" near --seconds "$CLIPS_SECONDS" "$C") || { phase "FAIL: $C: no scene (above)"; exit 1; }
    if [ -z "$NEAR" ]; then   # the clip as it is (a window of CLIPS_SECONDS or longer, or another key)
      W=$(python3 -I "$CW" as-is --seconds "$CLIPS_SECONDS" "$C") || { phase "FAIL: $C: no scene (above)"; exit 1; }
      CLIPS_WINDOW+="${CLIPS_WINDOW:+; }$CID: $W"
      continue
    fi
    D="$SCN_DIR/$CID"; mkdir -p "$D"
    # A missing sidecar ends the drive's clips (404, or a 403 without a list grant: the listing tells). The plan needs
    # the clip's own. Any other failed read stops the run: the scene would be shorter without a word.
    while IFS=$'\t' read -r k side _; do
      err=$(aws s3 cp "$side" "$D/$k.json" --region "$CLIP_REGION" --quiet < /dev/null 2>&1 >/dev/null) && continue
      rm -f "$D/$k.json"
      case "$err" in *"(404)"*|*NoSuchKey*|*"Not Found"*) continue ;; esac
      b="${side#s3://}"
      got=$(aws s3api list-objects-v2 --bucket "${b%%/*}" --prefix "${b#*/}" --region "$CLIP_REGION" \
        --query 'Contents[].Key' --output text < /dev/null 2>/dev/null) && [ "$got" = None ] && continue
      phase "FAIL: cannot read $side, a clip of the scene of $C (${err//$'\n'/ })"; exit 1
    done <<< "$NEAR"
    python3 -I "$CW" plan --seconds "$CLIPS_SECONDS" --sidecars "$D" "$C" > "$D/plan.json" \
      || { phase "FAIL: $C: no scene of ${CLIPS_SECONDS} s (above; CLIPS_SECONDS=4 runs a 4 s clip as it is)"; exit 1; }
    W=$(python3 -I "$CW" describe --plan "$D/plan.json") || { phase "FAIL: $C: no scene (above)"; exit 1; }
    phase "scene $CID: $W"
    CLIPS_WINDOW+="${CLIPS_WINDOW:+; }$CID: $W"
  done < <(printf '%s\n' "$LIST" | python3 "$SPEC_PY" clip-ids)
  run_record param clips_seconds "$CLIPS_SECONDS"; run_record param clips_window "$CLIPS_WINDOW"
fi

# --- The models that compute a depth or seg control without a control video (single view only). "-" stands for each
# video: only which controls get one counts. As for the SigLIP: stop now if main on the Hub is not the pin, and check
# the loaded commit before the upload. The control checkpoints block stops the run if its inputs compute others.
T25_EARLY="" T25_COMPUTED=() T25_COMPUTED_LOADED=()
if [ "$MULTIVIEW" = 0 ]; then
  EARLY_ARGS=()
  if [ -n "$SCENARIO_RUN" ] && [ "$SCENARIO_CONTROL" != preset ]; then
    ctl_mode=both; [ "$SCENARIO_CONTROL" != preview ] || ctl_mode=only
    EARLY_ARGS=(--control depth=- --control seg=- --control-mode "$ctl_mode")
  elif [ "$INPUT" = ncore ] && [ "$NCORE_CONTROL" != preset ]; then
    ctl_mode=both; [ "$NCORE_CONTROL" != lidar ] || ctl_mode=only
    EARLY_ARGS=(--control depth=- --control-mode "$ctl_mode")
  fi
  T25_EARLY=$(python3 -I "$SPEC_PY" controls --presets "$SPEC_DIR/presets" "$PRESETS" \
    ${EARLY_ARGS[@]+"${EARLY_ARGS[@]}"} | sed -n 's/^computed *//p') \
    || { phase "FAIL: cannot read the controls of the presets $PRESETS (above)"; exit 1; }
  # <control> <repo> <pin> <run.json param of the loaded commit>
  [[ " $T25_EARLY " != *" depth "* ]] || T25_COMPUTED+=(
    "depth depth-anything/Video-Depth-Anything-Small PIN_VIDEO_DEPTH_ANYTHING_REV video_depth_anything_loaded")
  [[ " $T25_EARLY " != *" seg "* ]] || T25_COMPUTED+=("seg facebook/sam2-hiera-large PIN_SAM2_REV sam2_loaded"
    "seg IDEA-Research/grounding-dino-base PIN_GROUNDING_DINO_REV grounding_dino_loaded")
fi
# Video-Depth-Anything has its own cache (upstream model_utils.py). The run checks only its own download, so a .pth
# file that is already there stops it.
if [ -n "${COSMOS_CACHE_DIR+x}" ]; then T25_DEPTH_HUB="$COSMOS_CACHE_DIR/depth_models"
elif [ -n "${HF_HOME+x}" ]; then T25_DEPTH_HUB="$HF_HOME/cosmos_depth_models"
else T25_DEPTH_HUB="$HOME/.cache/cosmos_transfer2/depth_models"; fi
T25_DEPTH_HUB+=/video_depth_anything_vits
for m in ${T25_COMPUTED[@]+"${T25_COMPUTED[@]}"}; do
  read -r k repo pin _ <<< "$m"
  if [ "$k" = depth ] && [ -e "$T25_DEPTH_HUB/video_depth_anything_vits.pth" ]; then
    phase "FAIL: a Video-Depth-Anything weights file is in $T25_DEPTH_HUB, not a download of this run: remove it"
    exit 1
  fi
  CHECK=$(mktemp) && hf_main_pinned "$repo" "${!pin:-}" "${pin#PIN_}" > "$CHECK"; rc=$?
  [ ! -s "$CHECK" ] || phase "$(cat "$CHECK")"
  rm -f "$CHECK"
  [ "$rc" = 0 ] || exit 1
  run_record model "$repo" "$HF_MAIN" "$HF_MAIN_SOURCE"
  T25_COMPUTED_LOADED+=("$repo${HF_MAIN:+=$HF_MAIN}")
done

phase "setup: apt deps + uv + clone"
# python3.10-dev: Triton compiles its CUDA helper against Python.h, which the GPU Batch container lacks.
sudo apt-get update -q > /dev/null 2>&1; sudo apt-get install -y -q git-lfs ffmpeg libx11-dev python3.10-dev > /dev/null 2>&1
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh && install_uv \
  || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; exit 1; }
[ -d cosmos-transfer2.5 ] || git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git
cd cosmos-transfer2.5
TRANSFER_REF="${TRANSFER_REF:-$PIN_TRANSFER_REF}"
[[ "$TRANSFER_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || { phase "FAIL: TRANSFER_REF='$TRANSFER_REF' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }
git fetch -q origin "$TRANSFER_REF" 2>/dev/null || git fetch -q origin 2>/dev/null || true
git checkout -q "$TRANSFER_REF" || { phase "FAIL: cannot check out cosmos-transfer2.5 $TRANSFER_REF"; exit 1; }
git lfs pull 2>&1 | tail -1 || true

phase "uv sync (cu128)"
# Python 3.10: the flash-attn wheel exists only for cp310. --locked: nothing resolves again. The sync runs build
# backends (a git dependency, sdists), so it runs without the HF token.
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 30m uv sync --locked --extra=cu128 --python 3.10 \
  || { phase "FAIL: uv sync --locked (the uv.lock of TRANSFER_REF)"; exit 1; }
source .venv/bin/activate
# Without the CUDA toolkit (the GPU Batch container), ldconfig has no CUDA library. The venv's CUDA wheels hold only
# versioned files (libcudart.so.12), so a load by the unversioned name fails (transformer-engine's libnvrtc, a JIT's
# libcudart.so): give ldconfig the venv's nvidia/*/lib folders and unversioned links (also LIBRARY_PATH, for -l).
cuda_libs_from_venv() {   # <venv>
  local d f n v links k=0 s="" dirs=()
  ldconfig -p 2>/dev/null | grep libnvrtc >/dev/null && return 0   # not -q: pipefail fails ldconfig on its early exit
  compgen -G "${CUDA_HOME:-/usr/local/cuda}/lib64/libnvrtc.so*" >/dev/null && return 0
  v=$(cd "$1" && pwd) || { phase "FAIL: no venv at $1"; return 1; }
  for d in "$v"/lib/python3*/site-packages/nvidia/*/lib; do [ -d "$d" ] && dirs+=("$d"); done
  [ "${#dirs[@]}" -gt 0 ] || { phase "FAIL: no CUDA libraries: no CUDA toolkit on this host and no nvidia/*/lib in the venv"; return 1; }
  links="$v/pai-cuda-links"; rm -rf "$links"; mkdir -p "$links" || { phase "FAIL: cannot make $links"; return 1; }
  for d in "${dirs[@]}"; do
    for f in "$d"/lib*.so.*; do
      n="$(basename "$f")"; n="${n%%.so.*}.so"   # libcudart.so.12 -> libcudart.so
      [ -f "$f" ] && [ ! -e "$d/$n" ] && [ ! -e "$links/$n" ] && ln -s "$f" "$links/$n" && k=$((k + 1))
    done
  done
  [ "$(id -u)" = 0 ] || s=sudo
  printf '%s\n' "${dirs[@]}" "$links" | $s tee /etc/ld.so.conf.d/pai-cuda-venv.conf >/dev/null && $s ldconfig \
    || { phase "FAIL: could not give ldconfig the venv's CUDA libraries"; return 1; }
  export LIBRARY_PATH="$links${LIBRARY_PATH:+:$LIBRARY_PATH}"
  phase "CUDA libraries: ${#dirs[@]} nvidia/*/lib folder(s) of the venv, $k unversioned link(s) (no CUDA toolkit on this host)"
}
cuda_libs_from_venv .venv || exit 1
# Before the weight downloads (tens of GB), so a missing library stops the run in minutes. Not natten: upstream
# imports it only if it can.
phase "gpu probe: torch, transformer_engine, flash_attn, megatron.core, a CUDA matmul and a Triton kernel"
timeout 15m python - <<'PY' || { phase "FAIL: gpu probe (the venv's torch, transformer_engine, flash_attn, megatron.core or a CUDA op; the traceback above)"; exit 1; }
import torch
import transformer_engine.pytorch  # noqa: F401
import flash_attn  # noqa: F401
import megatron.core  # noqa: F401
x = torch.ones(8, 8, device="cuda")
assert (x @ x).sum().item() == 512
assert torch.compile(lambda t: t * 2 + 1)(x).sum().item() == 192
print(f"gpu probe: torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
PY
run_record code cosmos-transfer2.5 https://github.com/nvidia-cosmos/cosmos-transfer2.5 "$(git rev-parse HEAD 2>/dev/null)"
# The text encoder (named Qwen2.5-VL-7B: nvidia/Cosmos-Reason1-7B) and the VAE (Cosmos-Predict2.5-2B) are Cosmos models
# too. The guardrail also uses Qwen3Guard-Gen-0.6B / SigLIP (see
# THIRD_PARTY_LICENSES.md).
# Record the revisions that PIN_TRANSFER_REF's code pins (cosmos_oss/checkpoints*.py, guardrail/common/core.py), not
# refs/main of the HF cache, which can hold another version. Transfer2.5-2B: the revision of its edge checkpoint.
T25_REVS=("nvidia/Cosmos-Transfer2.5-2B" "nvidia/Cosmos-Guardrail1" "nvidia/Cosmos-Reason1-7B" "nvidia/Cosmos-Predict2.5-2B")
T25_CONTROL_REVS=("nvidia/Cosmos-Transfer2.5-2B/general/blur" "nvidia/Cosmos-Transfer2.5-2B/general/depth"
                  "nvidia/Cosmos-Transfer2.5-2B/general/seg")
if [ "$TRANSFER_REF" = "$PIN_TRANSFER_REF" ]; then
  T25_REVS=("nvidia/Cosmos-Transfer2.5-2B=$PIN_COSMOS_TRANSFER25_REV"
            "nvidia/Cosmos-Guardrail1=$PIN_GUARDRAIL1_REV"
            "nvidia/Cosmos-Reason1-7B=$PIN_T25_REASON1_REV"
            "nvidia/Cosmos-Predict2.5-2B=$PIN_COSMOS_PREDICT25_REV")
  T25_CONTROL_REVS=("nvidia/Cosmos-Transfer2.5-2B/general/blur=$PIN_COSMOS_TRANSFER25_BLUR_REV"
                    "nvidia/Cosmos-Transfer2.5-2B/general/depth=$PIN_COSMOS_TRANSFER25_DEPTH_REV"
                    "nvidia/Cosmos-Transfer2.5-2B/general/seg=$PIN_COSMOS_TRANSFER25_SEG_REV")
fi
for m in "${T25_REVS[@]}"; do
  if [[ "$m" == *=* ]]; then run_record model "${m%%=*}" "${m#*=}" hf-pinned-by-transfer2.5
  else run_record model "$m" "" unknown-for-this-TRANSFER_REF; fi
done
run_record attribution "Built on NVIDIA Cosmos"   # NVIDIA Open Model License 3.2 (NOTICE)
# Upstream code pins the revision of the multiview weights
[ "$MULTIVIEW" = 1 ] && run_record param multiview_checkpoint "nvidia/Cosmos-Transfer2.5-2B/auto/multiview"

# The guardrails are always on. A request to turn them off is refused (under the licence, turning them off without a
# replacement ends the right to use the model).
if [ -n "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ]; then
  phase "FAIL: disabling the Cosmos guardrails is not allowed (NVIDIA Open Model License)"; exit 1
fi
unset COSMOS_SMOKE   # never from the environment: a run keeps the full guardrail set of a normal inference
GR_ARGS=(); [ "${OFFLOAD_GUARDRAIL:-0}" = 1 ] && GR_ARGS=(--offload-guardrail-models)   # to save VRAM

# Without it, generation continues and the gate fails, so the run fails
QGP=/opt/quality_gate.py
aws s3 cp "s3://$BUCKET/code/scripts/quality_gate.py" "$QGP" --quiet || QGP=""

# The input's control videos, as transfer_spec.py build arguments (add_controls: the one control rule)
CONTROL_ARGS=()
# --- SCENARIO_RUN: sets SCN_SRC, CID, CONTROL_ARGS, and PROMPT_TEXT with PROMPT_FROM=scenario when
# PROMPT_TEXT is empty. The data licence note follows the scenario's map: a scene can be PhysicalAI-AV (confidential)
PROMPT_FROM=""
scenario_input() {
  local d f lic
  d=$(pai_find_run artifacts scenario "$SCENARIO_RUN" "$BUCKET") \
    || in_fail "SCENARIO_RUN=$SCENARIO_RUN: no folder of that scenario run in s3://$BUCKET/"
  SCN_SRC="s3://$BUCKET/${d}preview/front.mp4" CID="scenario-$SCENARIO_RUN"
  phase "fetch scenario preview $SCN_SRC -> $CID"
  aws s3 cp "s3://$BUCKET/${d}input/scenario.json" "$SPEC_DIR/scenario.json" --quiet \
    && aws s3 cp "$SCN_SRC" "$IN_DIR/$CID.mp4" --quiet \
    || in_fail "cannot read input/scenario.json and preview/front.mp4 of s3://$BUCKET/$d"
  if [ "$SCENARIO_CONTROL" != preset ]; then
    for f in depth seg; do
      aws s3 cp "s3://$BUCKET/${d}preview/front_$f.mp4" "$IN_DIR/$CID.$f.mp4" --quiet \
        || in_fail "cannot read preview/front_$f.mp4 of s3://$BUCKET/$d (SCENARIO_CONTROL=preset reads neither)"
      CONTROL_ARGS+=(--control "$f=$IN_DIR/$CID.$f.mp4")
    done
    CONTROL_ARGS+=(--control-mode "$([ "$SCENARIO_CONTROL" = preview ] && echo only || echo both)")
  fi
  lic=$(python3 -I "$SPEC_PY" scenario-prompt --licence --scenario "$SPEC_DIR/scenario.json") \
    || in_fail "cannot read input/scenario.json of s3://$BUCKET/$d (above)"
  if [ -z "${PROMPT_TEXT:-}" ]; then
    PROMPT_TEXT=$(python3 -I "$SPEC_PY" scenario-prompt --scenario "$SPEC_DIR/scenario.json") \
      || in_fail "no prompt from input/scenario.json of s3://$BUCKET/$d (above)"
    PROMPT_FROM=scenario; run_record param prompt_from scenario
  fi
  run_record param scenario_run "$SCENARIO_RUN"; run_record param scenario_control "$SCENARIO_CONTROL"
  run_record param scenario_look "$(python3 -I "$SPEC_PY" scenario-prompt --look --scenario "$SPEC_DIR/scenario.json")"
  [ -z "$lic" ] || run_record param data_licence "$lic"   # none for a road that compile makes (transfer_spec.py)
  run_record input "$SCN_SRC" "clip:$CID"
}
[ -z "$SCENARIO_RUN" ] || scenario_input
PROMPT_ARGS=()
if [ -n "${PROMPT_TEXT:-}" ]; then
  printf '%s\n' "$PROMPT_TEXT" > "$SPEC_DIR/prompt.txt"; PROMPT_ARGS=(--prompt-file "$SPEC_DIR/prompt.txt")
fi
OVR_ARGS=()
[ -n "${GUIDANCE:-}" ] && OVR_ARGS+=(--guidance "$GUIDANCE")
[ -n "${SEED:-}" ] && OVR_ARGS+=(--seed "$SEED")
[ -n "${NUM_STEPS:-}" ] && OVR_ARGS+=(--num-steps "$NUM_STEPS")

# --- INPUT=ncore: NCore (V4) clip -> 720p mp4 (+ LiDAR depth control video). scripts/transfer_ncore/ -------------
# Sets NCP, NPY, CID and MV_VIEWS for the later steps.
prepare_ncore_input() {
  NCP=/opt/transfer_ncore; NC_DIR=/home/ubuntu/ncore/clip; NCO=/home/ubuntu/ncore/out
  mkdir -p "$NCP" "$NC_DIR" "$NCO"
  aws s3 cp "s3://$BUCKET/code/scripts/transfer_ncore/" "$NCP/" --recursive --quiet \
    && [ -f "$NCP/ncore_plan.py" ] || { phase "FAIL: s3://$BUCKET/code/scripts/transfer_ncore/ missing (redeploy PhysicalAiAutoBase)"; exit 1; }
  [ "$NCORE_OUT" = 0 ] || { aws s3 cp "s3://$BUCKET/code/scripts/ncore_write.py" "$NCP/ncore_write.py" --quiet \
    && [ -f "$NCP/ncore_from_mp4.py" ]; } || { phase "FAIL: ncore_from_mp4.py / ncore_write.py missing in s3://$BUCKET/code/scripts/ (redeploy PhysicalAiAutoBase)"; exit 1; }
  # Shared with AlpaSim RENDERER=recorded
  aws s3 cp "s3://$BUCKET/code/scripts/ncore_clip.sh" /opt/ncore_clip.sh --quiet && . /opt/ncore_clip.sh \
    || { phase "FAIL: s3://$BUCKET/code/scripts/ncore_clip.sh missing (redeploy PhysicalAiAutoBase)"; exit 1; }
  if [ -n "${NCORE_S3:-}" ]; then
    phase "ncore: $NCORE_S3"
    aws s3 sync "${NCORE_S3%/}/" "$NC_DIR/" --only-show-errors || { phase "FAIL: cannot download $NCORE_S3"; exit 1; }
    NC_SRC="${NCORE_S3%/}/"
    run_record input "$NC_SRC" ncore
    # An NCore sequence of operator data has its owner's licence. A copy of PhysicalAI-AV has the CLIP_ID
    # handling below (keep it in the artifacts bucket).
    run_record param data_licence "source data licence of $NC_SRC (if it is a copy of PhysicalAI-AV: NVIDIA AV dataset licence, derived outputs confidential, keep in the private bucket)"
  else
    ncore_clip_hf "$CLIP_ID" "$HF_DATASET_REV" "$NC_DIR" || exit 1
    NC_SRC="hf://datasets/$NCORE_HF_DATASET/clips/$CLIP_ID/"
    # Outputs derived from PhysicalAI-AV are confidential under the NVIDIA AV dataset licence (gated). Keep them in the
    # artifacts bucket (private).
    run_record param data_licence "NVIDIA AV dataset licence: derived outputs confidential, keep in the private bucket"
  fi
  ls "$NC_DIR"/*.zarr.itar >/dev/null 2>&1 || { phase "FAIL: no .zarr.itar in the NCore clip"; exit 1; }
  ncore_venv /home/ubuntu/ncore-venv || exit 1
  NPY="$NCORE_PY"
  run_record param ncore_start_s "$NCORE_START_S"
  if [ "$MULTIVIEW" = 1 ]; then
    # All views on one time grid at 30 fps
    MV_VIEWS=$(python3 "$NCP/ncore_plan.py" views --views "${MV_VIEWS:-}" | cut -f1 | paste -sd, -) \
      && [ -n "$MV_VIEWS" ] || { phase "FAIL: invalid MV_VIEWS"; exit 1; }
    MV_CAMS=$(python3 "$NCP/ncore_plan.py" views --views "$MV_VIEWS" | cut -f2 | paste -sd, -)
    MV_N=$(python3 "$NCP/ncore_plan.py" mv-frames --chunks "$MV_CHUNKS") || { phase "FAIL: invalid MV_CHUNKS"; exit 1; }
    REF=camera_front_wide_120fov; [[ ",$MV_CAMS," == *",$REF,"* ]] || REF="${MV_CAMS%%,*}"
    CID=$(python3 "$NCP/ncore_plan.py" clip-id --clip-id "${CLIP_ID:-}" --ncore-s3 "${NCORE_S3:-}") || { phase "FAIL: clip id"; exit 1; }
    phase "ncore: $MV_N frame(s) x ${MV_CAMS//,/ } @30 fps"
    "$NPY" "$NCP/ncore_to_mp4.py" --ncore-dir "$NC_DIR" --cameras "$MV_CAMS" --ref-camera "$REF" \
      --out-dir "$IN_DIR/mv" --timeline "$IN_DIR/mv/timeline.json" --fps 30 --start "$NCORE_START_S" \
      --seconds "$(python3 -c "print($MV_N / 30)")" --min-frames "$MV_N" || { phase "FAIL: NCore -> mp4"; exit 1; }
    mkdir -p "$IN_DIR/mv-control"
    if [ "$MV_CONTROL" = lidar ]; then
      ctl_lidar=$("$NPY" "$NCP/ncore_lidar_render.py" --ncore-dir "$NC_DIR" --pick-lidar \
        ${NCORE_LIDAR:+--lidar "$NCORE_LIDAR"}) \
        || { phase "FAIL: no LiDAR to render in the NCore sequence (above)"; exit 1; }
      run_record param ncore_lidar "$ctl_lidar"
      phase "ncore: lidar depth control ($ctl_lidar) x ${MV_CAMS//,/ } (parallel)"
      # Two threads per view: by default each takes one per CPU, and the views block each other
      printf '%s\n' ${MV_CAMS//,/ } | OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        xargs -P "$(nproc)" -I{} "$NPY" "$NCP/ncore_lidar_render.py" --ncore-dir "$NC_DIR" \
        --timeline "$IN_DIR/mv/timeline.json" --camera {} --lidar "$ctl_lidar" --out "$IN_DIR/mv-control/{}.mp4" \
        || { phase "FAIL: lidar render"; exit 1; }
    else
      phase "ncore: control videos $MV_CONTROL_S3"
      aws s3 sync "${MV_CONTROL_S3%/}/" "$IN_DIR/mv-control/" --only-show-errors --exclude '*' --include '*.mp4' \
        || { phase "FAIL: cannot download $MV_CONTROL_S3"; exit 1; }
      # The WSM controls must share this time grid: its origin changes with the set of views (ncore_plan.plan_timeline)
      if [ -n "${WSM_RUN:-}" ]; then
        aws s3 cp "s3://$BUCKET/${WSM_DIR}timeline.json" "$SPEC_DIR/wsm-timeline.json" --quiet \
          && python3 -I -c 'import json, sys
a, b = (json.load(open(p))["times_us"] for p in sys.argv[1:3])
sys.exit(0 if a == b[:len(a)] else 1)' "$IN_DIR/mv/timeline.json" "$SPEC_DIR/wsm-timeline.json" \
          || { phase "FAIL: the WSM controls of cosmos3 run $WSM_RUN are not on this run's time grid (its timeline.json against inputs/mv/timeline.json): render them with the same MV_VIEWS"; exit 1; }
      fi
      run_record input "${MV_CONTROL_S3%/}/" mv-control
    fi
    run_record param mv_views "$MV_VIEWS"; run_record param mv_chunks "$MV_CHUNKS"; run_record param mv_control "$MV_CONTROL"
  else
    CID=$(python3 "$NCP/ncore_plan.py" clip-id --clip-id "${CLIP_ID:-}" --ncore-s3 "${NCORE_S3:-}" --camera "$NCORE_CAMERA") \
      || { phase "FAIL: clip id"; exit 1; }
    # For the NCORE_OUT=1 write-back: the read loop below leaves CID empty
    NCORE_CID="$CID"
    phase "ncore: $NCORE_CAMERA ${NCORE_SECONDS}s @16 fps -> $CID.mp4"
    "$NPY" "$NCP/ncore_to_mp4.py" --ncore-dir "$NC_DIR" --cameras "$NCORE_CAMERA" --out-dir "$NCO" \
      --timeline "$NCO/timeline.json" --fps 16 --start "$NCORE_START_S" --seconds "$NCORE_SECONDS" --min-frames 16 \
      || { phase "FAIL: NCore -> mp4"; exit 1; }
    cp "$NCO/$NCORE_CAMERA.mp4" "$IN_DIR/$CID.mp4"
    if [ "$NCORE_CONTROL" != preset ]; then
      # NCORE_LIDAR, else the sequence's only LiDAR
      ctl_lidar=$("$NPY" "$NCP/ncore_lidar_render.py" --ncore-dir "$NC_DIR" --pick-lidar \
        ${NCORE_LIDAR:+--lidar "$NCORE_LIDAR"}) \
        || { phase "FAIL: no LiDAR to render in the NCore sequence (above)"; exit 1; }
      run_record param ncore_lidar "$ctl_lidar"
      phase "ncore: lidar depth control ($NCORE_CONTROL, $ctl_lidar)"
      "$NPY" "$NCP/ncore_lidar_render.py" --ncore-dir "$NC_DIR" --timeline "$NCO/timeline.json" --camera "$NCORE_CAMERA" \
        --lidar "$ctl_lidar" --out "$IN_DIR/$CID.lidar.mp4" || { phase "FAIL: lidar render"; exit 1; }
      # depth.control_path (lidar: the only control; both: with the preset's)
      CONTROL_ARGS=(--control "depth=$IN_DIR/$CID.lidar.mp4" --control-mode "$([ "$NCORE_CONTROL" = lidar ] && echo only || echo both)")
    fi
    run_record param ncore_camera "$NCORE_CAMERA"; run_record param ncore_seconds "$NCORE_SECONDS"
    run_record param ncore_control "$NCORE_CONTROL"; run_record param ncore_out "$NCORE_OUT"
    [ "$NCORE_OUT" = 0 ] || run_record output "$S3/ncore/" ncore
  fi
  # For review and reruns (confidential: only under the run's inputs/)
  aws s3 sync "$IN_DIR/" "$S3/inputs/" --only-show-errors || true
  run_record output "$S3/inputs/" inputs
  NCLIP=1
  for P in ${PRESETS//,/ }; do printf '%s\t%s\t%s\n' "$NC_SRC" "$CID" "$P" >> "$MANIFEST"; done
}

# Clip download (clip_id = the path relative to clips/)
MANIFEST="$SPEC_DIR/manifest.tsv"; : > "$MANIFEST"
NCLIP=0
if [ -n "$SCENARIO_RUN" ]; then   # scenario_input fetched it
  NCLIP=1
  for P in ${PRESETS//,/ }; do printf '%s\t%s\t%s\n' "$SCN_SRC" "$CID" "$P" >> "$MANIFEST"; done
elif [ "$INPUT" = clips ]; then
  # clip-ids: a duplicate URI counts once, and a short hash parts two URIs with one ID (a/b_c, a_b/c). The fan-out
  # aggregate uses the same IDs.
  SCENE_IN=()   # the other clips of each scene: (uri clip_id) pairs
  while IFS=$'\t' read -r C CID; do
    D="$SCN_DIR/$CID"
    SCENE=""; [ ! -f "$D/plan.json" ] || SCENE=$(python3 -I "$CW" clips --plan "$D/plan.json") \
      || { phase "FAIL: $C: no scene (above)"; exit 1; }
    if [ -z "$SCENE" ]; then   # the clip as it is
      phase "fetch input clip $C -> $CID"
      aws s3 cp "$C" "$IN_DIR/$CID.mp4" --region "$CLIP_REGION" --quiet < /dev/null \
        || { phase "FAIL: cannot read $C"; exit 1; }
      run_record input "$C" "clip:$CID" "" "$CLIP_REGION"
    else   # the scene: its clips joined and cut, as the one input of this clip ID
      phase "fetch input scene of $C -> $CID: $(python3 -I "$CW" describe --plan "$D/plan.json")"
      while IFS=$'\t' read -r k u; do
        aws s3 cp "$u" "$D/$k.mp4" --region "$CLIP_REGION" --quiet < /dev/null \
          || { phase "FAIL: cannot read $u (a clip of the scene of $C)"; exit 1; }
        if [ "$u" = "$C" ]; then run_record input "$u" "clip:$CID" "" "$CLIP_REGION"; else SCENE_IN+=("$u" "$CID"); fi
      done <<< "$SCENE"
      python3 -I "$CW" build --plan "$D/plan.json" --clips "$D" --out "$IN_DIR/$CID.mp4" \
        || { phase "FAIL: cannot build the scene of $C (above)"; exit 1; }
      rm -f "$D"/*.mp4
    fi
    NCLIP=$((NCLIP + 1))
    for P in ${PRESETS//,/ }; do printf '%s\t%s\t%s\n' "$C" "$CID" "$P" >> "$MANIFEST"; done
  done < <(printf '%s\n' "$LIST" | python3 "$SPEC_PY" clip-ids)
  # scene-clip: inputs, apart from CLIPS (the run page and the relaunch use those). Last: the first record of a
  # location names it, so a CLIPS clip keeps its clip: name.
  for ((i = 0; i < ${#SCENE_IN[@]}; i += 2)); do
    run_record input "${SCENE_IN[i]}" "scene-clip:${SCENE_IN[i + 1]}" "" "$CLIP_REGION"
  done
else
  prepare_ncore_input
fi
[ "$NCLIP" -gt 0 ] || { phase "FAIL: no input clips"; exit 1; }
NSAMP=$(( $(wc -l < "$MANIFEST") ))
# The evaluator checks (single view; view_integrity takes seconds and runs before UPLOAD_MARGIN). Same formula as
# stages.py transfer_guard, bin/run-gpu.sh and ncore_plan.py budget.
QG_BUDGET=0; [ "$MULTIVIEW" = 1 ] || QG_BUDGET=$(( QG_MIN + QG_MIN_PER_VIDEO * NSAMP ))
NO_BUDGET=0; [ "$NCORE_OUT" = 0 ] || NO_BUDGET=$(( NCORE_OUT_MIN_PER_VIDEO * NSAMP ))   # write-back of NCORE_OUT=1
echo "clips=$NCLIP presets=$PRESETS samples=$NSAMP"
run_record param presets "$PRESETS"; run_record param offload_guardrail "${OFFLOAD_GUARDRAIL:-0}"
run_record param quality_gate "$QUALITY_GATE"
for v in GUIDANCE SEED NUM_STEPS; do [ -n "${!v:-}" ] && run_record param "${v,,}" "${!v}"; done
# A scenario's prompt is not recorded: the lineage copies the params out of the bucket (as for cosmos3-auto captions)
[ -z "${PROMPT_TEXT:-}" ] || [ "$PROMPT_FROM" = scenario ] || run_record param prompt_text "$PROMPT_TEXT"
run_record output "$S3/outputs/" outputs; run_record output "$S3/summary.json" summary
if [ "$BUDGET_GIVEN" = 0 ]; then
  # The formula of run-gpu.sh, with the minutes of each sample's length past 10 s (ncore_plan.py length-min)
  NPRE=0; for P in ${PRESETS//,/ }; do NPRE=$((NPRE + 1)); done
  LEN_MIN=0
  if [ "$INPUT" = clips ] && [ -z "$SCENARIO_RUN" ]; then
    LP=/opt/ncore_plan_budget.py
    aws s3 cp "s3://$BUCKET/code/scripts/transfer_ncore/ncore_plan.py" "$LP" --quiet \
      && LEN_MIN=$(python3 -I "$LP" length-min --seconds "$CLIPS_SECONDS") || { phase "FAIL: budget"; exit 1; }
  fi
  INFER_MIN=$(( 100 + (NSAMP - 1) * 20 + (NPRE - 1) * 10 + NSAMP * LEN_MIN )); SETUP_MIN=$(( 70 + QG_BUDGET ))
  if [ "$INPUT" = ncore ]; then   # ncore_plan.py budget (stages.py's formula)
    read -r INFER_MIN G < <(python3 "$NCP/ncore_plan.py" budget --mode "$([ "$MULTIVIEW" = 1 ] && echo mv || echo sv)" \
      --presets "$NPRE" --samples "$NSAMP" --chunks "$MV_CHUNKS" --ncore-out "$NCORE_OUT" --seconds "$NCORE_SECONDS") \
      && [ -n "${G:-}" ] || { phase "FAIL: budget"; exit 1; }
    SETUP_MIN=$(( G - INFER_MIN ))
  fi
  # Less the setup time, but at least 10 min more than the inference, quality gate and write-back limits
  GUARD_MIN=$(( INFER_MIN + SETUP_MIN - ( $(date +%s) - T0 ) / 60 ))
  [ "$GUARD_MIN" -ge $(( INFER_MIN + QG_BUDGET + 10 )) ] || GUARD_MIN=$(( INFER_MIN + QG_BUDGET + 10 ))
  [ "$GUARD_MIN" -ge $(( INFER_MIN + QG_BUDGET + NO_BUDGET + 10 )) ] || GUARD_MIN=$(( INFER_MIN + QG_BUDGET + NO_BUDGET + 10 ))
  sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true
  GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))
  echo "budget: inference ${INFER_MIN}m, quality gate ${QG_BUDGET}m, shutdown guard +${GUARD_MIN}m"
fi

# --- The control checkpoints of the single view specs: upstream loads a spec's one control, or all four for more than
# one (transfer_spec.py controls). The computed controls must be those checked before the setup (T25_EARLY).
T25_LOADED=() T25_RAN=""
if [ "$MULTIVIEW" = 0 ]; then
  CTRL=$(python3 -I "$SPEC_PY" controls --presets "$SPEC_DIR/presets" "$PRESETS" ${CONTROL_ARGS[@]+"${CONTROL_ARGS[@]}"}) \
    || { phase "FAIL: cannot read the controls of the presets $PRESETS (above)"; exit 1; }
  CTRL_CKPTS=$(sed -n 's/^checkpoints *//p' <<< "$CTRL"); CTRL_COMPUTED=$(sed -n 's/^computed *//p' <<< "$CTRL")
  for m in "${T25_CONTROL_REVS[@]}"; do
    k="${m%%=*}"; k="${k##*/}"; [ "$k" != blur ] || k=vis   # upstream's key of the blur checkpoint
    [[ " $CTRL_CKPTS " == *" $k "* ]] || continue
    T25_LOADED+=("$m")
    if [[ "$m" == *=* ]]; then run_record model "${m%%=*}" "${m#*=}" hf-pinned-by-transfer2.5
    else run_record model "$m" "" unknown-for-this-TRANSFER_REF; fi
  done
  [ "$CTRL_COMPUTED" = "$T25_EARLY" ] || {
    phase "FAIL: the inputs compute the controls '$CTRL_COMPUTED', not those checked before the setup ('$T25_EARLY')"
    exit 1
  }
fi
T25_LOADED+=(${T25_COMPUTED_LOADED[@]+"${T25_COMPUTED_LOADED[@]}"})

# --- Resume after a Spot interruption: restore the samples that an earlier attempt finished. An unknown weight version
# (another TRANSFER_REF) = no resume and no saves (docs/design/spot-resume.md D4, D6).
RESUME_REQUEST=(PRESETS LIST CLIPS_SECONDS INPUT CLIP_ID NCORE_S3 NCORE_CAMERA NCORE_SECONDS NCORE_START_S NCORE_CONTROL
  NCORE_LIDAR HF_DATASET_REV MULTIVIEW MV_VIEWS MV_CHUNKS MV_CONTROL MV_CONTROL_S3 MV_CONTROL_WEIGHT GUIDANCE SEED
  NUM_STEPS PROMPT_TEXT OFFLOAD_GUARDRAIL SCENARIO_RUN SCENARIO_CONTROL PRESET_FILES)
for k in "${RESUME_REQUEST[@]}"; do resume_identity request "$k=${!k:-}"; done
resume_identity code "$(cat "$0" "$SPEC_PY" "$SPEC_DIR"/presets/*.json ${NCP:+"$NCP"/*.py} \
  "$([ -f "$CW" ] && echo "$CW" || echo /dev/null)" | sha256sum | cut -d' ' -f1)"
resume_identity code "$(git rev-parse HEAD 2>/dev/null)"
T25_MODELS=("${T25_REVS[@]}" ${T25_LOADED[@]+"${T25_LOADED[@]}"})
v="${T25_MODELS[*]}"; for m in "${T25_MODELS[@]}"; do [[ "$m" == *=* ]] || v=""; done
resume_identity models "$v"
if [ "$INPUT" = clips ]; then
  resume_identity inputs "$(cd "$IN_DIR" && sha256sum -- *.mp4 | sha256sum | cut -d' ' -f1)"
else   # an mp4 from NCore is not always byte-identical: fingerprint the source
  [ -z "${NCORE_S3:-}" ] || resume_identity inputs "$(resume_fingerprint "${NCORE_S3%/}/")"
  [ -z "${CLIP_ID:-}" ] || resume_identity inputs "rev:$NCORE_CLIP_REV"   # scripts/ncore_clip.sh ncore_clip_hf
  [ "$MV_CONTROL" != s3 ] || resume_identity inputs "$(resume_fingerprint "${MV_CONTROL_S3%/}/")"
fi
# If state exists but cannot be read (a 403 on the listing, a broken mark), stop: a fresh start would overwrite it
resume_check || { phase "FAIL: $RESUME_ERROR"; exit 1; }
case "$RESUME_FRESH" in ""|"no saved state") ;; *) phase "WARNING: resume: the finished samples of an earlier attempt are not used ($RESUME_FRESH)" ;; esac
RESUMED="$SPEC_DIR/resumed.tsv"; : > "$RESUMED"
if resume_restore items "$OUT_DIR"; then
  # Only the samples whose guardrail evidence passed (that attempt's debug-a<N>.log). The others run again.
  NRES=$(python3 "$SPEC_PY" resumed --restored "$RESUME_DIR/restored.json" --manifest "$MANIFEST" \
    --outputs "$OUT_DIR" --out "$RESUMED")
  run_record resume items_restored "${NRES:-0}"
  phase "resume: ${NRES:-0} of $NSAMP sample(s) restored from an earlier attempt"
fi
restored_sample() { cut -f1 "$RESUMED" | grep -qxF "$1"; }   # <preset>/<clip_id>_<preset>

# --- Quality gate: the evaluator's setup (single view) runs in the background during inference (no GPU) ---
QG=/home/ubuntu/gate QG_LOG=/home/ubuntu/quality-gate.log QG_ON=0 QG_VI=0 QG_NOTE="" QG_STATUS="" QG_ATTR=0 R2_REV=""
mkdir -p "$QG"; : > "$QG/errors.txt"
# status.json when the gate does not run (if it runs, decide writes it)
qg_status() {
  QG_STATUS="$1" QG_NOTE="$1: $2"
  python3 -I -c 'import json, sys; json.dump({"status": sys.argv[1], "reason": sys.argv[2]}, open(sys.argv[3], "w"))' \
    "$1" "$2" "$QG/status.json"
}
# No token (the gate does not use it), 30 min or to UPLOAD_MARGIN before the billing guard at most. A failure: a line
# in errors.txt (decide reports degraded).
qg_step() {
  local step=$1 left; shift
  left=$(( GUARD_END - UPLOAD_MARGIN * 60 - $(date +%s) )); [ "$left" -le 1800 ] || left=1800
  [ "$left" -gt 0 ] || { echo "setup: $step: no time left" >> "$QG/errors.txt"; return 1; }
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u VIRTUAL_ENV nice -n 10 timeout "${left}s" "$@" && return 0
  echo "setup: $step failed (exit $?)" >> "$QG/errors.txt"; return 1
}
# The only setup step with the token (from the environment, never on the command line or in a log): the gated
# Reason2. attributes then loads it offline.
qg_reason2() {
  local left
  left=$(( GUARD_END - UPLOAD_MARGIN * 60 - $(date +%s) )); [ "$left" -le 1800 ] || left=1800
  [ "$left" -gt 0 ] || { echo "setup: reason2: no time left" >> "$QG/errors.txt"; return 1; }
  env -u VIRTUAL_ENV HF_HUB_DISABLE_PROGRESS_BARS=1 nice -n 10 timeout "${left}s" \
    uvx --with "click==$PIN_HF_CLI_CLICK_VERSION" "hf==$PIN_HF_HUB_VERSION" download "$PIN_ATTRIBUTE_MODEL_ID" --revision "$R2_REV" > /dev/null \
    && { touch "$QG/reason2.ok"; return 0; }
  echo "setup: reason2 failed (exit $?; gated repository: \`preflight\` checks the HF account's licence)" >> "$QG/errors.txt"
  return 1
}
# LFS: the bundled FFmpeg and the opencv wheel only. No phase calls: the log and the steps belong to the parent shell.
qg_setup() {
  local ev="$QG/evaluator"
  qg_step clone env GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/NVIDIA/cosmos-evaluator.git "$ev" \
    && qg_step fetch git -C "$ev" fetch -q origin "$EVALUATOR_REF" \
    && qg_step checkout env GIT_LFS_SKIP_SMUDGE=1 git -C "$ev" checkout -q "$EVALUATOR_REF" \
    && qg_step lfs git -C "$ev" lfs pull --include "third_party/ffmpeg/*.tar.gz,third_party/opencv/*.whl" \
    && qg_step venv uv venv -q --seed --python 3.13 "$QG/venv" \
    && qg_step requirements "$QG/venv/bin/python" -m pip install -q --require-hashes -r "$ev/requirements.txt" \
    && qg_step opencv "$QG/venv/bin/python" -m pip install -q --no-deps "$ev"/third_party/opencv/*.whl \
    && mkdir -p "$QG/ffmpeg" && qg_step ffmpeg tar -xzf "$ev"/third_party/ffmpeg/*.tar.gz -C "$QG/ffmpeg" \
    && touch "$QG/setup.ok" && { [ "$QG_ATTR" = 0 ] || qg_reason2; }
}
if [ "$QUALITY_GATE" = 0 ]; then
  qg_status off QUALITY_GATE=0
elif [ -z "$QGP" ]; then
  # view_integrity is enforced, so a gate that cannot run fails the run (design D6)
  echo "quality_gate.py missing" >> "$QG/errors.txt"
  qg_status failed "quality_gate.py missing (redeploy PhysicalAiAutoBase)"
elif [ "$MULTIVIEW" = 1 ]; then
  QG_VI=1   # view_integrity only: hallucination and plausibility are n/a for multiview (design D1)
else
  QG_ON=1 QG_VI=1
  # Only presets with an attribute (a free prompt can ask for something else). KEEP_CLASSES asks the same model, also
  # with a free prompt. No Reason2 revision in the shared cache's manifest: the gate is degraded.
  if [ -n "$KEEP_CLASSES" ] || { [ -z "${PROMPT_TEXT:-}" ] && python3 -I -c 'import json, sys
sys.exit(0 if any("attribute" in json.load(open(p)) for p in sys.argv[1:]) else 1)' "$SPEC_DIR"/presets/*.json; }; then
    if R2_REV=$(pinned_rev "$PIN_ATTRIBUTE_MODEL_ID"); then QG_ATTR=1
    else R2_REV=""; echo "setup: reason2: no pinned revision" >> "$QG/errors.txt"; fi
  fi
  ( qg_setup ) >> "$QG_LOG" 2>&1 &
  QG_PID=$!
fi

RC=0; DEADLINE=$(( $(date +%s) + INFER_MIN * 60 ))
SUM_ARGS=(); [ "$MULTIVIEW" = 1 ] && SUM_ARGS=(--views "$MV_VIEWS")
# Copy the finished samples to resume/ every RESUME_SYNC_S. finished.txt: the presets whose inference ended normally
# (their last video is complete too).
: > "$SPEC_DIR/finished.txt"
resume_items_start "$OUT_DIR" python3 -I "$SPEC_PY" done --manifest "$MANIFEST" --outputs "$OUT_DIR" \
  --finished "$SPEC_DIR/finished.txt" ${SUM_ARGS[@]+"${SUM_ARGS[@]}"}
if [ "$MULTIVIEW" = 1 ]; then
  # Multiview: the specs of all presets in one torchrun, so the model loads once
  SPECS=()
  for P in ${PRESETS//,/ }; do
    mkdir -p "$SPEC_DIR/$P" "$OUT_DIR/$P"
    restored_sample "$P/${CID}_${P}" && continue
    python3 "$NCP/ncore_plan.py" mv-spec --preset "$SPEC_DIR/presets/$P.json" --name "${CID}_${P}" \
      --inputs "$IN_DIR/mv" --controls "$IN_DIR/mv-control" --control-mode "$MV_CONTROL" --views "$MV_VIEWS" \
      --chunks "$MV_CHUNKS" --out "$SPEC_DIR/$P/$CID.json" \
      ${PROMPT_ARGS[@]+"${PROMPT_ARGS[@]}"} ${OVR_ARGS[@]+"${OVR_ARGS[@]}"} \
      ${MV_CONTROL_WEIGHT:+--control-weight "$MV_CONTROL_WEIGHT"} \
      || { phase "FAIL: cannot build the multiview spec ($P)"; exit 1; }
    SPECS+=("$SPEC_DIR/$P/$CID.json")
  done
  LEFT=$(( (DEADLINE - $(date +%s)) / 60 ))
  if [ "${#SPECS[@]}" -eq 0 ]; then
    phase "resume: every preset restored from an earlier attempt; no multiview inference"
  else
    phase "inference multiview presets=$PRESETS views=$MV_VIEWS chunks=$MV_CHUNKS gpus=$NGPU (auto/multiview, guardrails on, budget ${LEFT}m)"
    timeout "${LEFT}m" torchrun --nproc_per_node="$NGPU" --master_port=12341 examples/multiview.py \
      -i "${SPECS[@]}" -o "$OUT_DIR/mv" ${GR_ARGS[@]+"${GR_ARGS[@]}"} > /home/ubuntu/infer-mv.log 2>&1
    RC=$?
    tail -80 /home/ubuntu/infer-mv.log
    aws s3 cp /home/ubuntu/infer-mv.log "$S3/infer-mv.log" --quiet || true
    [ "$RC" -ne 0 ] || printf '%s\n' ${PRESETS//,/ } >> "$SPEC_DIR/finished.txt"
  fi
  resume_items_stop   # last round before the move to outputs/<preset>/ (the marks use the names in outputs/mv/)
  # The exact name per view: ${CID}_${P}_*.mp4 would let real2real take the files of real2real_snow too
  for P in ${PRESETS//,/ }; do
    for v in ${MV_VIEWS//,/ } grid; do
      f="$OUT_DIR/mv/${CID}_${P}_$v.mp4"; [ -e "$f" ] && mv "$f" "$OUT_DIR/$P/"
    done
  done
  phase "inference multiview done rc=$RC"
  # The upstream debug.log of each attempt must show the pinned multiview checkpoint and config. No output: the run
  # fails below with the inference's cause.
  MV_MADE=0
  for P in ${PRESETS//,/ }; do compgen -G "$OUT_DIR/$P/${CID}_${P}_*.mp4" > /dev/null && MV_MADE=1; done
  if [ "$MV_MADE" = 1 ] && ! python3 -I "$SPEC_PY" mv-checkpoint --outputs "$OUT_DIR"; then
    aws s3 cp "$OUT_DIR/mv/" "$S3/outputs/mv/" --recursive --exclude '*' --include 'debug*.log' --quiet || true
    phase "FAIL: the multiview run did not load the pinned checkpoint and config (the lines above; COSMOS_TRANSFER25_MV_* in pins/pins.toml): nothing is uploaded"
    exit 1
  fi
fi
# Run inference.py once per preset (several specs in -i = batch inference; the model loads once)
for P in ${PRESETS//,/ }; do
  [ "$MULTIVIEW" = 1 ] && break
  SPECS=()
  mkdir -p "$SPEC_DIR/$P"
  while IFS=$'\t' read -r C CID PP; do
    [ "$PP" = "$P" ] || continue
    restored_sample "$P/${CID}_${P}" && continue
    python3 "$SPEC_PY" build --preset "$SPEC_DIR/presets/$P.json" --name "${CID}_${P}" \
      --video "$IN_DIR/$CID.mp4" --out "$SPEC_DIR/$P/$CID.json" \
      ${PROMPT_ARGS[@]+"${PROMPT_ARGS[@]}"} ${OVR_ARGS[@]+"${OVR_ARGS[@]}"} ${CONTROL_ARGS[@]+"${CONTROL_ARGS[@]}"} \
      || { phase "FAIL: cannot build spec ($P, $CID)"; exit 1; }
    SPECS+=("$SPEC_DIR/$P/$CID.json")
  done < "$MANIFEST"
  if [ "${#SPECS[@]}" -eq 0 ]; then
    phase "resume: preset=$P every sample restored from an earlier attempt"; continue
  fi
  LEFT=$(( (DEADLINE - $(date +%s)) / 60 ))
  if [ "$LEFT" -lt 5 ]; then
    phase "SKIP preset $P: inference budget INFER_MIN=${INFER_MIN}m exhausted"; RC=124; continue
  fi
  phase "inference preset=$P samples=${#SPECS[@]} (${INPUT}, control ${NCORE_CONTROL}, guardrails on, budget ${LEFT}m)"
  # The first run downloads the checkpoints (tens of GB). If a gated licence is not accepted, this step fails with
  # a 403.
  timeout "${LEFT}m" python examples/inference.py -i "${SPECS[@]}" -o "$OUT_DIR/$P" \
    ${GR_ARGS[@]+"${GR_ARGS[@]}"} > "/home/ubuntu/infer-$P.log" 2>&1
  R=$?
  tail -60 "/home/ubuntu/infer-$P.log"
  aws s3 cp "/home/ubuntu/infer-$P.log" "$S3/infer-$P.log" --quiet || true
  phase "inference preset=$P done rc=$R"
  if [ "$R" -eq 0 ]; then echo "$P" >> "$SPEC_DIR/finished.txt"; T25_RAN+=",$P"; else RC=$R; fi
done
resume_items_stop
# The loaded SigLIP must be the pin (the first check covers main only until the load). Outputs mean that the guardrail
# ran, so a ref must be there.
SIGLIP_RAN=0; compgen -G "$OUT_DIR/*/*.mp4" > /dev/null && SIGLIP_RAN=1
SIGLIP_CHECK=$(mktemp) && hf_loaded_pinned "$SIGLIP" "${PIN_SIGLIP_REV:-}" SIGLIP_REV "$SIGLIP_RAN" > "$SIGLIP_CHECK"; rc=$?
[ ! -s "$SIGLIP_CHECK" ] || phase "$(cat "$SIGLIP_CHECK")"
rm -f "$SIGLIP_CHECK"
[ -z "$HF_LOADED" ] || run_record param siglip_loaded "$HF_LOADED"
[ "$rc" = 0 ] || { phase "FAIL: the guardrail's SigLIP is not the pin (the line above): nothing is uploaded"; exit 1; }
# The same check for the models of computed controls: a preset whose inference exited 0 here computed its controls,
# so their models must have a ref.
T25_RAN_COMPUTED=""
if [ -n "$T25_RAN" ] && [ -n "${T25_COMPUTED[*]:-}" ]; then
  T25_RAN_COMPUTED=$(python3 -I "$SPEC_PY" controls --presets "$SPEC_DIR/presets" "$T25_RAN" \
    ${CONTROL_ARGS[@]+"${CONTROL_ARGS[@]}"} | sed -n 's/^computed *//p') \
    || { phase "FAIL: cannot read the controls of the presets $T25_RAN (above): nothing is uploaded"; exit 1; }
fi
for m in ${T25_COMPUTED[@]+"${T25_COMPUTED[@]}"}; do
  read -r k repo pin param <<< "$m"
  ran=0; [[ " $T25_RAN_COMPUTED " != *" $k "* ]] || ran=1
  hub="${HF_HUB_CACHE:-}"; [ "$k" != depth ] || hub="$T25_DEPTH_HUB"
  CHECK=$(mktemp) && HF_HUB_CACHE="$hub" hf_loaded_pinned "$repo" "${!pin:-}" "${pin#PIN_}" "$ran" > "$CHECK"; rc=$?
  [ ! -s "$CHECK" ] || phase "$(cat "$CHECK")"
  rm -f "$CHECK"
  [ -z "$HF_LOADED" ] || run_record param "$param" "$HF_LOADED"
  [ "$rc" = 0 ] \
    || { phase "FAIL: the $repo of the $k control is not the pin (the line above): nothing is uploaded"; exit 1; }
done

# --- Quality gate: view_integrity first (to UPLOAD_MARGIN before the billing guard), then score and attributes (the
# gate's limit), then decide. decide has no limit, so that its move on the same disk does not stop half-way. The upload
# runs whatever the result.
if [ "$QG_VI" = 1 ]; then
  LEFT=$(( GUARD_END - UPLOAD_MARGIN * 60 - $(date +%s) )); [ "$LEFT" -le 1800 ] || LEFT=1800
  if [ "$LEFT" -gt 60 ]; then
    phase "quality gate: view integrity (budget ${LEFT}s)"
    VI_ARGS=(--inputs "$IN_DIR")
    if [ "$MULTIVIEW" = 1 ]; then
      # each view against its input camera (inputs/mv/<camera>.mp4)
      python3 "$NCP/ncore_plan.py" views --views "$MV_VIEWS" > "$SPEC_DIR/views.tsv"
      VI_ARGS=(--stage transfer-mv --inputs "$IN_DIR/mv" --views "$MV_VIEWS" --view-inputs "$SPEC_DIR/views.tsv"
               --expect "$(python3 "$NCP/ncore_plan.py" mv-expect --chunks "$MV_CHUNKS")")
    fi
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout "${LEFT}s" python3 -I "$QGP" integrity --gate "$QG" \
      --manifest "$MANIFEST" --outputs "$OUT_DIR" "${VI_ARGS[@]}" >> "$QG_LOG" 2>&1
    R=$?
    [ "$R" -eq 0 ] || echo "integrity: exit $R$([ "$R" -eq 124 ] && echo ' (timed out)')" >> "$QG/errors.txt"
  else
    echo "integrity: no time left" >> "$QG/errors.txt"
  fi
fi
if [ "$QG_ON" = 1 ]; then
  phase "quality gate: setup"
  wait "$QG_PID"
  QG_END=$(( $(date +%s) + QG_BUDGET * 60 )); QG_CAP=$(( GUARD_END - UPLOAD_MARGIN * 60 ))
  [ "$QG_END" -le "$QG_CAP" ] || QG_END=$QG_CAP
  LEFT=$(( QG_END - $(date +%s) ))
  if [ -f "$QG/setup.ok" ] && [ "$LEFT" -gt 60 ]; then
    phase "quality gate: score (budget ${LEFT}s)"
    # Only the evaluator sees the bundled FFmpeg. cache.sh points TORCH_HOME to the shared cache.
    mkdir -p "$QG/work"
    ( cd "$QG/work" && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN PATH="$QG/ffmpeg/usr/local/bin:$PATH" \
        LD_LIBRARY_PATH="$QG/ffmpeg/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        timeout "${LEFT}s" "$QG/venv/bin/python" -I "$QGP" score \
        --gate "$QG" --manifest "$MANIFEST" --input "$INPUT" --s3 "$S3" --inputs "$IN_DIR" --outputs "$OUT_DIR" ) \
      >> "$QG_LOG" 2>&1
    R=$?
    [ "$R" -eq 0 ] || echo "score: exit $R$([ "$R" -eq 124 ] && echo ' (timed out)')" >> "$QG/errors.txt"
  elif [ -f "$QG/setup.ok" ]; then
    echo "score: no time left" >> "$QG/errors.txt"
  fi
  # Attribute check: Reason2 on the GPU, offline, with no token, in the gate's time left
  if [ "$QG_ATTR" = 1 ] && [ -f "$QG/reason2.ok" ]; then
    LEFT=$(( QG_END - $(date +%s) ))
    if [ "$LEFT" -gt 60 ]; then
      phase "quality gate: attributes (budget ${LEFT}s)"
      ( cd "$QG/work" && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=1 timeout "${LEFT}s" \
          "$QG/venv/bin/python" -I "$QGP" attributes --gate "$QG" --manifest "$MANIFEST" \
          --presets "$SPEC_DIR/presets" --outputs "$OUT_DIR" --revision "$R2_REV" ${PROMPT_TEXT:+--free-prompt} \
          --keep-classes "$KEEP_CLASSES" ) >> "$QG_LOG" 2>&1
      R=$?
      [ "$R" -eq 0 ] || echo "attributes: exit $R$([ "$R" -eq 124 ] && echo ' (timed out)')" >> "$QG/errors.txt"
    else
      echo "attributes: no time left" >> "$QG/errors.txt"; R2_REV=""
    fi
  else
    R2_REV=""   # no Reason2 in run.json; errors.txt has the reason
  fi
fi
if [ "$QG_VI" = 1 ]; then
  DECIDE=(); [ "$MULTIVIEW" = 1 ] && DECIDE=(--stage transfer-mv --views "$MV_VIEWS")
  QG_NOTE=$(python3 -I "$QGP" decide --presets "$SPEC_DIR/presets" ${PROMPT_TEXT:+--free-prompt} --keep-classes \
      "$KEEP_CLASSES" --gate "$QG" --manifest "$MANIFEST" --outputs "$OUT_DIR" ${DECIDE[@]+"${DECIDE[@]}"}) || qg_status failed "decide failed"
  phase "quality gate: $QG_NOTE"
fi
# An enforced check without a result fails the run. Rejects alone, even all, do not (design D6).
QG_FAILED=0; case "$QG_NOTE" in failed:*) QG_FAILED=1 ;; esac

# The outputs exist only on this instance (it terminates at exit). A failed upload never counts as a success.
retry3() { local i; for i in 1 2 3; do "$@" && return 0; sleep 15; done; return 1; }
UP_OK=1
retry3 aws s3 sync "$OUT_DIR/" "$S3/outputs/" --quiet || { UP_OK=0; phase "WARN: output sync to $S3/outputs/ failed"; }
# No --delete: the role has no delete permission
for d in rejected scores; do
  [ ! -d "$QG/$d" ] || retry3 aws s3 sync "$QG/$d/" "$S3/$d/" --quiet || { UP_OK=0; phase "WARN: $d sync to $S3/$d/ failed"; }
done
[ ! -f "$QG_LOG" ] || aws s3 cp "$QG_LOG" "$S3/quality-gate.log" --quiet || true
read -r OK TOTAL GR < <(python3 "$SPEC_PY" summary --run-id "$RUN_ID" --s3 "$S3" --manifest "$MANIFEST" \
  --outputs "$OUT_DIR" --out /home/ubuntu/summary.json --offload-guardrail "${OFFLOAD_GUARDRAIL:-0}" --upload-ok "$UP_OK" \
  --gate "$QG" --resumed "$RESUMED" --specs "$SPEC_DIR" ${SUM_ARGS[@]+"${SUM_ARGS[@]}"})
run_record param guardrails "${GR:-not_verified}"
# Per-run gate values only: lineage copies the params out of the bucket. readarray -d keeps an empty field (an IFS of
# TAB merges tabs).
if [ -n "$QGP" ]; then
  while IFS= read -r QL; do
    readarray -td $'\t' QR < <(printf '%s' "$QL"); run_record "${QR[@]}"
  done < <(python3 -I "$QGP" records --gate "$QG" --s3 "$S3" \
             --evaluator-commit "$(git -C "$QG/evaluator" rev-parse HEAD 2>/dev/null)" --attribute-revision "$R2_REV")
else
  run_record param quality_gate_status "$QG_STATUS"
fi
retry3 aws s3 cp /home/ubuntu/summary.json "$S3/summary.json" --quiet || { UP_OK=0; phase "WARN: summary upload failed"; }
# A sample that the Cosmos guardrail blocked: the check, what it stopped and the masked prompt (empty when none)
BLOCKED_WHY=$(python3 "$SPEC_PY" blocked --summary /home/ubuntu/summary.json)

# --- NCORE_OUT=1: outputs -> NCore (V4) sequences (ncore_from_mp4.py; the sample checks come from summary.json) -------
# checks.json goes last: data sync-ncore reads it. A timeout or a failed upload leaves a FAIL in it.
NO_OK=1
if [ "$NCORE_OUT" = 1 ]; then
  NOD=/home/ubuntu/ncore-out
  for P in ${PRESETS//,/ }; do
    STEM="${NCORE_CID}_${P}"; D="$NOD/$P/$STEM"; NOLOG="$NOD/$P/$STEM.log"
    mkdir -p "$NOD/$P"
    LEFT=$(( GUARD_END - UPLOAD_MARGIN * 60 - $(date +%s) ))
    if [ "$LEFT" -le 60 ]; then
      mkdir -p "$D"; python3 -I "$NCP/ncore_from_mp4.py" fail --checks "$D/checks.json" --reason "no_time_left"
      R=1
    else
      phase "ncore out: $P/$STEM (budget ${LEFT}s)"
      timeout "${LEFT}s" "$NPY" "$NCP/ncore_from_mp4.py" convert --ncore-dir "$NC_DIR" --timeline "$NCO/timeline.json" \
        --camera "$NCORE_CAMERA" --mp4 "$OUT_DIR/$P/$STEM.mp4" --summary /home/ubuntu/summary.json --preset "$P" \
        --stem "$STEM" --transfer-run "$RUN_ID" --ncore-s3 "$NCORE_S3" --out-dir "$D" > "$NOLOG" 2>&1
      R=$?
      [ -f "$D/checks.json" ] || python3 -I "$NCP/ncore_from_mp4.py" fail --checks "$D/checks.json" --reason "exit_$R"
    fi
    # A PASS sequence only. A failed upload writes FAIL.
    if [ "$R" -eq 0 ] && ! retry3 aws s3 sync "$D/" "$S3/ncore/$P/$STEM/" --quiet --exclude checks.json; then
      python3 -I "$NCP/ncore_from_mp4.py" fail --checks "$D/checks.json" --reason upload; R=1
    fi
    retry3 aws s3 cp "$D/checks.json" "$S3/ncore/$P/$STEM/checks.json" --quiet || R=1
    [ ! -f "$NOLOG" ] || aws s3 cp "$NOLOG" "$S3/ncore/$P/$STEM.log" --quiet || true
    [ "$R" -eq 0 ] || NO_OK=0
    phase "ncore out: $P/$STEM $([ "$R" -eq 0 ] && echo PASS || echo FAIL) ($(tail -n 1 "$NOLOG" 2>/dev/null))"
    # The forced frame rate: Cosmos's fixed timeline against the camera's rate (checks.json frame_rate)
    FR=$(python3 -I "$NCP/ncore_from_mp4.py" frame-rate --checks "$D/checks.json")
    [ -z "$FR" ] || { phase "ncore out: $STEM $FR"; run_record param "ncore_out_frame_rate_$P" "$(python3 -I "$NCP/ncore_from_mp4.py" frame-rate --checks "$D/checks.json" --short)"; }
  done
fi
if [ "$NO_OK" = 1 ] && [ "$QG_FAILED" = 0 ] && [ "$RC" -eq 0 ] && [ "$UP_OK" = 1 ] && [ "${TOTAL:-0}" -gt 0 ] && [ "${OK:-0}" -eq "${TOTAL:-0}" ] && [ "${GR:-}" = on ]; then
  phase "SUCCESS: $OK/$TOTAL augmented video(s) synced; quality gate $QG_NOTE"
else
  [ "${GR:-}" = on ] || phase "FAIL: no evidence that the Cosmos guardrail ran on every sample (outputs/<preset>/debug.log)"
  [ "$NO_OK" = 1 ] || phase "FAIL: NCORE_OUT=1: a sequence did not pass (ncore/<preset>/<stem>/checks.json)"
  [ "$QG_FAILED" = 0 ] || phase "FAIL: the quality gate could not run an enforced check (quality gate $QG_NOTE; quality-gate.log)"
  # The last FAIL: is the run's cause (run_manifest.py): the inference after the write-back (which fails with no
  # video), and a guardrail block last (it names the check and what to change)
  [ "$RC" -eq 0 ] || phase "FAIL: the inference failed or ran out of time (rc=$RC, videos ${OK:-0}/${TOTAL:-0}): see infer-<preset>.log"
  [ -z "$BLOCKED_WHY" ] || phase "FAIL: $BLOCKED_WHY"
  phase "INCOMPLETE: rc=$RC videos=${OK:-0}/${TOTAL:-0} upload_ok=${UP_OK} guardrails=${GR:-not_verified}; quality gate $QG_NOTE (on a 403, check the 3 HF licences; details in summary.json and infer-<preset>.log)"
  exit 1
fi
