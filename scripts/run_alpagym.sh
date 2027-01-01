#!/bin/bash
# =============================================================================
# run_alpagym.sh — Stage 7: AlpaGym closed-loop RL (Alpamayo, `alpamayo1_5`, drives in AlpaSim and learns with GRPO)
#
# What: the "Run Locally" of NVlabs/alpagym ONBOARDING.md on one instance (GPU 0 trains, GPU 1 runs AlpaSim). The
#       driver goes to driver/ of the run folder, for run_alpasim.sh ALPAGYM_RUN. On named scenes (NAMED_SCENES), a
#       failed driver upload fails the run. driver/ also holds the licence of the weights (LICENSE.OpenMDW-1.1, the
#       LICENSE of nvidia/Alpamayo-1.5-10B at A15_REV) and a NOTICE (scripts/lineage/model_licence.py; the licence
#       block of run.json).
# Instance: 2 or more GPUs with RT cores (the NuRec renderer: no H100 / A100), 40 GB or more each. NVIDIA tests on
#       2x RTX 6000 Ada, so the default is g6e.12xlarge (L40S, the same Ada generation).
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
SECRET_ARN="${SECRET_ARN:-}"
# ALPAGYM_REF (from pins.env, below): 40 hex, as a short form can become ambiguous. Its pyproject.toml pins AlpaSim,
# alpamayo and cosmos-rl.
# AlpaGym's smoke test. This line is the one copy of the default: bin/lib/alpagym.sh parses it.
EXPERIMENT="${EXPERIMENT:-alpamayo_1_5_local_2gpu_smoke}"
# REWARD: a group of AlpaGym's conf/reward/. REWARD_FILE=s3://…/datasets/….yaml with the sha256 of its bytes: its
# checked terms become the group pai_<sha256[:12]>.
REWARD_FILE="${REWARD_FILE:-}"
REWARD_FILE_SHA256="${REWARD_FILE_SHA256:-}"
if [ -z "$REWARD_FILE" ]; then
  REWARD="${REWARD:-progress_safety}"
fi
REWARD="${REWARD-}"   # empty with REWARD_FILE (both: refused below)
# Only these Hydra keys: stages.py ALPAGYM_OVERRIDE_KEYS has the same (a test compares them)
ALPAGYM_OVERRIDES="${ALPAGYM_OVERRIDES:-}"
ALPAGYM_OVERRIDE_KEYS=(cosmos.train.train_policy.kl_beta cosmos.train.optm_lr cosmos.rollout.n_generation)
# INIT_ALPAGYM_RUN=<alpagym run ID>: start from its driver/, not from the Alpamayo 1.5 release
INIT_ALPAGYM_RUN="${INIT_ALPAGYM_RUN:-}"
SCENE_IDS="${SCENE_IDS:-}"   # empty = the scenes of the experiment
STEPS="${STEPS:-}"           # empty = the experiment's own (run.json params.config_steps)
LOCAL_USDZ_DIR="${LOCAL_USDZ_DIR:-}"   # the operator's NuRec USDZ files (AlpaSim scenes.local_usdz_dir)
# NUREC_RUN=<launch nurec run ID>: train on its last.usdz (the improve loop), prepared by own_scene.sh
NUREC_RUN="${NUREC_RUN:-}"
# NUREC_RUNS=<run ID>,…: train on the USDZ of each, in one LOCAL_USDZ_DIR
NUREC_RUNS="${NUREC_RUNS:-}"
# SCENE_MAP: the opt-in map of the NUREC_RUN scene (docs/nurec-alpasim-extras.md). START_OFFSET_US is refused below.
SCENE_MAP="${SCENE_MAP:-}"
START_OFFSET_US="${START_OFFSET_US:-}"
# Spot resume, EC2 only (docs/design/spot-resume.md)
RESUME_CKPT="${RESUME_CKPT:-0}"   # 1 = save training checkpoints for the next attempt
# RESUME_FROM: another alpagym run that used all its attempts (with RESUME_CKPT=1 and the same identity)
RESUME_FROM="${RESUME_FROM:-}"
RESUME_CKPT_STEPS=20   # train.ckpt.save_freq of cosmos-rl (steps)
# The request variables of the identity, with their values from before the scene lookup replaces SCENE_IDS and
# LOCAL_USDZ_DIR. stages.py RESUME_IDENTITY_ENV has the same (a test compares them).
RESUME_REQUEST=(SCENE_IDS STEPS EXPERIMENT LOCAL_USDZ_DIR NUREC_RUN SCENE_MAP NUREC_RUNS REWARD REWARD_FILE
                REWARD_FILE_SHA256 ALPAGYM_OVERRIDES INIT_ALPAGYM_RUN)
# 1 on HyperPod (sbatch_alpagym.sh): a shared cluster, so no shutdown
PAI_NO_SHUTDOWN="${PAI_NO_SHUTDOWN:-0}"
guard_shutdown() { [ "$PAI_NO_SHUTDOWN" = 1 ] || sudo shutdown -h "$1" 2>/dev/null || true; }
IMAGE_CACHE="${IMAGE_CACHE:-1}"
ECR_REPO="${ECR_REPO:-pai-auto/cache/alpasim-base}"
# Only from the starter of the run: without it, the runner stops after its billing guard
RUN_ID="${RUN_ID:-}"
export HOME="${HOME:-/root}"
# PAI_SCRATCH: the NVMe instance store (instance_store.sh in the user data), else /opt
WORK="${PAI_SCRATCH:-/opt}/alpagym"
mkdir -p "$WORK"
LOG=$WORK/alpagym.log
# A new log per run: a HyperPod node reuses /opt/alpagym
exec > >(tee "$LOG") 2>&1
# The billing guard: UD_GUARD_MIN minutes, from the starter of the run. On HyperPod, the SLURM job's time limit.
if [[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]]; then
  guard_shutdown +"$UD_GUARD_MIN"
elif [ "$PAI_NO_SHUTDOWN" != 1 ]; then
  echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch alpagym)"; guard_shutdown +2; exit 1
fi
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpagym)"; guard_shutdown +2; exit 1; }
# The run's folder: the only one its role writes
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts alpagym "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; guard_shutdown +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/ experiment=$EXPERIMENT reward=${REWARD:-file $REWARD_FILE} scenes=${SCENE_IDS:-${NUREC_RUNS:-default}} steps=${STEPS:-default}"
# run.json (scripts/lineage/run_manifest.sh). Without the helper, the run continues.
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpagym "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
run_record param experiment "$EXPERIMENT"
[ -n "$REWARD" ] && run_record param reward "$REWARD"   # a shipped group; REWARD_FILE is an input (below)
[ -n "$SCENE_IDS" ] && run_record param scene_ids "$SCENE_IDS"
[ -n "$NUREC_RUNS" ] && run_record param nurec_runs "$NUREC_RUNS"
[ -n "$STEPS" ] && run_record param steps "$STEPS"
[ -n "$LOCAL_USDZ_DIR" ] && run_record param local_usdz_dir "$LOCAL_USDZ_DIR"
[ -n "$ALPAGYM_OVERRIDES" ] && run_record param alpagym_overrides "$ALPAGYM_OVERRIDES"
[ -n "$INIT_ALPAGYM_RUN" ] && run_record param init_alpagym_run "$INIT_ALPAGYM_RUN"
# Named scenes: the improve loop's next AlpaSim reads driver/ (stages.py outputs)
NAMED_SCENES="$SCENE_IDS$NUREC_RUN$NUREC_RUNS"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/alpagym.log" --quiet || true; }
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 30 > $WORK/gpu.csv 2>/dev/null &
( while sleep 60; do aws s3 cp "$LOG" "$S3/alpagym.log" --quiet; aws s3 cp $WORK/gpu.csv "$S3/gpu.csv" --quiet; done ) &
LOOP_PID=$!
# Stubs that resume.sh replaces. With RESUME_CKPT=0 or without the helper: no resume and no save.
resume_off() {
  resume_identity() { :; }; resume_fingerprint() { :; }; resume_check() { RESUME_SOURCE=none RESUME_FRESH=""; }
  resume_restore() { return 1; }; resume_saver_start() { :; }; resume_stop() { :; }; resume_release() { :; }
}
resume_off
cleanup() {
  local rc=$?
  kill $LOOP_PID 2>/dev/null
  # Leave no wizard container and no process that holds a GPU (ONBOARDING)
  pkill -9 -f 'cosmos.entrypoint|cosmos_rl.launcher|alpagym_host.cli|alpasim_wizard|torchrun' 2>/dev/null
  docker rm -f $(docker ps -aq -f name=wizard) >/dev/null 2>&1
  # Release the resume state only after a success: the next attempt and RESUME_FROM read an interrupted run's state
  phase "EXIT trap: syncing logs"; resume_stop; run_manifest_finish "$rc"; [ "$rc" = 0 ] && resume_release
  aws s3 cp $WORK/gpu.csv "$S3/gpu.csv" --quiet; guard_shutdown +2
}
trap cleanup EXIT
# Check the inputs after the trap, so that a stop on a bad value makes the status final and shuts down
[ -n "$NUREC_RUN" ] && [ -n "$LOCAL_USDZ_DIR" ] && { phase "FAIL: set only one of NUREC_RUN, LOCAL_USDZ_DIR"; exit 1; }
[ -n "$NUREC_RUNS" ] && [ -n "$NUREC_RUN$LOCAL_USDZ_DIR$SCENE_IDS" ] \
  && { phase "FAIL: NUREC_RUNS names every scene: no NUREC_RUN, LOCAL_USDZ_DIR or SCENE_IDS with it"; exit 1; }
[ -n "$REWARD_FILE" ] && [ -n "${REWARD:-}" ] && { phase "FAIL: set only one of REWARD, REWARD_FILE"; exit 1; }
# Pinned values, generated from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
ALPAGYM_REF="${ALPAGYM_REF:-$PIN_ALPAGYM_REF}"
[[ "$ALPAGYM_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || { phase "FAIL: ALPAGYM_REF='$ALPAGYM_REF' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }
case "$RESUME_CKPT" in 0|1) ;; *) phase "FAIL: RESUME_CKPT must be 0 or 1 (got '$RESUME_CKPT')"; exit 1 ;; esac
if [ -n "$RESUME_FROM" ] && { [ "$RESUME_CKPT" != 1 ] || ! [[ "$RESUME_FROM" =~ ^[A-Za-z0-9_-]{1,80}$ ]] || [ "$RESUME_FROM" = "$RUN_ID" ]; }; then
  phase "FAIL: RESUME_FROM='$RESUME_FROM' must be the run ID of another alpagym run, with RESUME_CKPT=1"; exit 1
fi
[ "$RESUME_CKPT" = 0 ] || [ "$PAI_NO_SHUTDOWN" != 1 ] || { phase "FAIL: RESUME_CKPT=1 is for EC2 Spot (HyperPod is not Spot)"; exit 1; }
# The saved state is read only after the scene, code, images and weights are known, so that the identity is complete
RESUME_DIR=$WORK/resume
if [ "$RESUME_CKPT" = 1 ]; then
  if aws s3 cp "s3://$BUCKET/code/scripts/resume.sh" /opt/resume.sh --quiet && . /opt/resume.sh \
       && resume_begin alpagym "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts"; then
    for k in "${RESUME_REQUEST[@]}"; do resume_identity request "$k=${!k}"; done
    resume_identity code "$(sha256sum < "$0" | cut -d' ' -f1)"   # this runner (it builds the training arguments)
    resume_identity config "reward=${REWARD:-file}"
  else
    [ -z "$RESUME_FROM" ] || { phase "FAIL: RESUME_FROM needs s3://$BUCKET/code/scripts/resume.sh and resume.py (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
    phase "WARNING: scripts/resume.sh / resume.py not found — this run neither resumes nor saves (pai infra deploy PhysicalAiAutoBase)"
    RESUME_CKPT=0
    resume_off
  fi
fi

# Only ALPAGYM_OVERRIDE_KEYS, each with a number (Validate checks the value forms too)
OVERRIDE_ARGS=()
IFS=',' read -ra _OV <<< "$ALPAGYM_OVERRIDES"
for o in ${_OV[@]+"${_OV[@]}"}; do
  [[ "$o" == *=* ]] && [[ " ${ALPAGYM_OVERRIDE_KEYS[*]} " == *" ${o%%=*} "* ]] && [[ "${o#*=}" =~ ^[0-9][0-9.eE-]{0,15}$ ]] \
    || { phase "FAIL: ALPAGYM_OVERRIDES item '$o': expected <key>=<number>, key one of ${ALPAGYM_OVERRIDE_KEYS[*]}"; exit 1; }
  OVERRIDE_ARGS+=("$o")
done
# A REWARD_FILE is checked before any GPU set-up: its sha256, then its terms against the metric contract (reward.py)
REWARD_DIR=$WORK/reward; rm -rf "$REWARD_DIR"; mkdir -p "$REWARD_DIR"
for f in reward.py metric_contract.py metric_contract.json mini_yaml.py; do
  aws s3 cp "s3://$BUCKET/code/scripts/flywheel/$f" "$REWARD_DIR/$f" --quiet \
    || { phase "FAIL: cannot load scripts/flywheel/$f (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
done
REWARD_GROUP="$REWARD"; REWARD_OUT=""
if [ -n "$REWARD_FILE" ]; then
  [[ "$REWARD_FILE" == "s3://$BUCKET/datasets/"* ]] && [[ "$REWARD_FILE_SHA256" =~ ^[0-9a-f]{64}$ ]] \
    || { phase "FAIL: REWARD_FILE must be in s3://$BUCKET/datasets/, with REWARD_FILE_SHA256 (64 hex)"; exit 1; }
  aws s3 cp "$REWARD_FILE" "$REWARD_DIR/terms.in" --quiet || { phase "FAIL: cannot download $REWARD_FILE"; exit 1; }
  REWARD_OUT=$(python3 -I "$REWARD_DIR/reward.py" group "$REWARD_DIR/terms.in" "$REWARD_FILE_SHA256" "$REWARD_DIR/group.yaml") \
    || { phase "FAIL: REWARD_FILE $REWARD_FILE refused (the reward: line above): nothing trained"; exit 1; }
  run_record input "$REWARD_FILE" reward_file "sha256:$REWARD_FILE_SHA256"
  REWARD_GROUP="pai_${REWARD_FILE_SHA256:0:12}"
fi

# The HF token (Secrets Manager, scripts/hf_token.sh) and the licence acceptance for the gated repositories of this run.
# Before the host set-up: Cosmos-Reason2-8B, and the NuRec dataset for NVIDIA scenes.
HF_REPOS=(nvidia/Cosmos-Reason2-8B)
[ -n "$NUREC_RUN$NUREC_RUNS$LOCAL_USDZ_DIR" ] || HF_REPOS+=(nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)
aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" /opt/hf_token.sh --quiet && . /opt/hf_token.sh && hf_token_export \
  && hf_token_check "${HF_REPOS[@]}" || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; exit 1; }
run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account of the licence acceptance (name only, no token)
# The shared cache (HF_HOME) is optional
aws s3 cp "s3://$BUCKET/code/scripts/cache.sh" /opt/cache.sh --quiet && source /opt/cache.sh
if [ -n "$SECRET_ARN" ]; then   # the AlpaSim renderer is the NRE image from nvcr.io
  aws secretsmanager get-secret-value --secret-id "$SECRET_ARN" --query SecretString --output text \
    | docker login nvcr.io -u '$oauthtoken' --password-stdin >/dev/null || { phase "FAIL: NGC login"; exit 1; }
fi

# A scene of your own: prepare the USDZ and check the map before the host set-up, as run_alpasim.sh does. Its wizard
# overrides go into OWN_EXTRA, after the preset's extra_overrides.
[ -z "$SCENE_MAP$START_OFFSET_US" ] || [ -n "$NUREC_RUN" ] \
  || { phase "FAIL: SCENE_MAP and START_OFFSET_US need a scene of your own (NUREC_RUN=)"; exit 1; }
[ -z "$START_OFFSET_US" ] \
  || { phase "FAIL: START_OFFSET_US does not apply to launch alpagym: the rollout starts at the scene's first camera frame; use launch alpasim for a chosen start"; exit 1; }
[ -z "$SCENE_MAP" ] || [[ "$SCENE_MAP" == "s3://$BUCKET/"* ]] \
  || { phase "FAIL: SCENE_MAP must be in s3://$BUCKET/ (got '$SCENE_MAP')"; exit 1; }
OWN_EXTRA=""
OWN_RUNS=()
LIC_INPUTS=()   # the training scenes and the starting driver's run, for the driver's licence records (model_licence.py)
[ -z "$NUREC_RUN" ] || OWN_RUNS=("$NUREC_RUN")
[ -z "$NUREC_RUNS" ] || IFS=',' read -ra OWN_RUNS <<< "$NUREC_RUNS"
if [ "${#OWN_RUNS[@]}" -gt 0 ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/own_scene.sh" /opt/own_scene.sh --quiet && source /opt/own_scene.sh \
    || { phase "FAIL: cannot load own_scene.sh"; exit 1; }
  # own_scene.sh needs its helpers next to it: the ground mesh (GROUND, on by default) and the map check (SCENE_MAP)
  OWN_HELPERS=(); [ "${GROUND:-auto}" = none ] || OWN_HELPERS+=(usdz_add_flat_ground.py scene_edit_usdz.py)
  [ -z "$SCENE_MAP" ] || OWN_HELPERS+=(map_check.py scene_edit_usdz.py)
  if [ "${#OWN_HELPERS[@]}" -gt 0 ]; then
    for f in $(printf '%s\n' "${OWN_HELPERS[@]}" | sort -u); do
      aws s3 cp "s3://$BUCKET/code/scripts/$f" "/opt/$f" --quiet || { phase "FAIL: cannot load $f (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
    done
  fi
  # Many scenes: one folder each under one LOCAL_USDZ_DIR. One wizard config serves them all, so their OWN_EXTRA must
  # be equal. The map check's Python has defusedxml.
  if [ -n "$SCENE_MAP" ]; then
    aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh \
      && install_map_tools /opt/pai-map-tools && export MAP_TOOLS_PYTHON \
      || { phase "FAIL: the map tools' Python (scripts/fetch_verified.sh install_map_tools; pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  fi
  rm -rf "$WORK/own-usdz"; mkdir -p "$WORK/own-usdz"
  RG0="${ROUTE_GENERATOR:-}"; OWN_IDS=()
  for i in "${!OWN_RUNS[@]}"; do
    R="${OWN_RUNS[$i]}"
    [[ "$R" =~ ^[A-Za-z0-9._-]+$ ]] || { phase "FAIL: NUREC_RUN(S) must be run IDs (got '$R')"; exit 1; }
    NR_DIR=$(pai_find_run artifacts nurec "$R" "$BUCKET") \
      || { phase "FAIL: nurec run $R: no folder of that nurec run in s3://$BUCKET/"; exit 1; }
    K=$(aws s3 ls "s3://$BUCKET/${NR_DIR}output/" --recursive | awk '/(artifacts|usd-out)\/last\.usdz$/ {print $4; exit}')
    [ -n "$K" ] || { phase "FAIL: no artifacts/last.usdz under s3://$BUCKET/${NR_DIR}output/"; exit 1; }
    run_record input "s3://$BUCKET/$K" scene_usdz   # in the nurec run's folder = the parent NuRec run
    LIC_INPUTS+=(--input "s3://$BUCKET/$K")
    resume_identity inputs "$(resume_fingerprint "s3://$BUCKET/$K")"
    D="$WORK/own-usdz"; [ "${#OWN_RUNS[@]}" = 1 ] || D="$WORK/own-usdz/s$i"
    ROUTE_GENERATOR="$RG0"; START_OFFSET_US=""   # each scene decides its own (own_scene.sh sets them)
    prepare_own_scene "s3://$BUCKET/$K" "$D"; RC_OWN=$?
    # Record a downloaded map also when the check refused it
    [ -n "${OWN_MAP_SHA256:-}" ] && run_record input "$SCENE_MAP" scene_map "sha256:$OWN_MAP_SHA256"
    [ "$RC_OWN" = 0 ] || exit 1
    # The Alpamayo 1.5 policy renders the four cameras
    own_scene_check_cameras "$D/scene.usdz" "the Alpamayo (1.5) policy of AlpaGym" "$OWN_FOUR_CAMERAS" || exit 1
    own_scene_check_alpagym_nurec "$D/scene.usdz" || exit 1
    [ -z "$SCENE_MAP" ] || resume_identity inputs "${OWN_MAP_SHA256:+map:$OWN_MAP_SHA256}"
    if [ "$i" = 0 ]; then   # the first scene's (the inputs list every scene)
      run_record param start_offset_us "$START_OFFSET_US"   # the map check's start (prepare_own_scene sets the default)
      run_record param ground "$OWN_GROUND"; [ -z "$OWN_GROUND_HEIGHT" ] || run_record param ground_height_m "$OWN_GROUND_HEIGHT"
      run_record param start_offset_applied 0   # AlpaGym runs take no start offset: 0
    fi
    # This AlpaSim reads the scenes from LOCAL_USDZ_DIR and dataset.scene_ids, and has no suite start
    E=""
    for a in "${OWN_SCENE_ARGS[@]}"; do
      case "$a" in scenes.local_usdz_dir=*|scenes.clip_ids=*|scenes.scene_ids=*|scenes.clip_catalog_csvs=*|scenes.suite_configs=*) ;;
        *) E+=" $a" ;; esac
    done
    [ "$i" = 0 ] && OWN_EXTRA="$E"
    [ "$E" = "$OWN_EXTRA" ] \
      || { phase "FAIL: your scene $OWN_ID (nurec run $R) needs other wizard overrides than ${OWN_IDS[0]}:$E vs$OWN_EXTRA (one AlpaGym run takes scenes with the same map and route setup)"; exit 1; }
    [[ " ${OWN_IDS[*]} " != *" $OWN_ID "* ]] || { phase "FAIL: two scenes with scene_id $OWN_ID (nurec run $R)"; exit 1; }
    OWN_IDS+=("$OWN_ID")
    phase "scene of your own (NuRec run $R): $OWN_ID${SCENE_MAP:+ with map $SCENE_MAP}"
  done
  LOCAL_USDZ_DIR="$WORK/own-usdz"; SCENE_IDS=$(IFS=,; echo "${OWN_IDS[*]}")
elif [ -n "$LOCAL_USDZ_DIR" ]; then
  LIC_INPUTS+=(--input "$LOCAL_USDZ_DIR")   # the operator's USDZ folder on this host: no source in its name
else
  LIC_INPUTS+=(--input hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)   # the NVIDIA scenes (sources.py)
fi

phase "setup: host dependencies (cuDNN / NCCL headers, redis-server, git-lfs)"
. /etc/os-release
# The DLAMI is 22.04, so the apt pins are of the ubuntu2204 repository (ONBOARDING uses ubuntu2404). dpkg installs
# the key as root: fetch it only at its pinned sha256.
CUDA_KEYRING_SHA256="$PIN_CUDA_KEYRING_SHA256"
[ "${VERSION_ID:-}" = 22.04 ] || { phase "FAIL: Ubuntu ${VERSION_ID:-?}: the CUDA apt pins are ubuntu2204's"; exit 1; }
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh \
  || { phase "FAIL: cannot load scripts/fetch_verified.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
fetch_verified https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb "$CUDA_KEYRING_SHA256" /tmp/cuda-keyring.deb \
  && dpkg -i /tmp/cuda-keyring.deb >/dev/null && apt-get update -q >/dev/null \
  || { phase "FAIL: CUDA apt repository"; exit 1; }
# apt_cached checks the cached .deb files against the signed index. Without cache.sh, pinned_rev is missing too.
declare -F apt_cached >/dev/null || { phase "FAIL: cannot load scripts/cache.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
apt_cached redis-server git-lfs >/dev/null || { phase "FAIL: apt install"; exit 1; }
# A pin that is not available warns. -dev needs the library and headers of the same version, so all 3 are named.
CUDNN_APT_VER="${CUDNN_APT_VER:-$PIN_CUDNN_APT_VER}"
CUDA_TOOLKIT_APT_VER="${CUDA_TOOLKIT_APT_VER:-$PIN_CUDA_TOOLKIT_APT_VER}"
apt_cached --allow-downgrades "libcudnn9-dev-cuda-12=$CUDNN_APT_VER" "libcudnn9-cuda-12=$CUDNN_APT_VER" \
    "libcudnn9-headers-cuda-12=$CUDNN_APT_VER" >/dev/null \
  || { echo "WARNING: pinned cuDNN $CUDNN_APT_VER not available — installing the repository's version"
       apt_cached libcudnn9-dev-cuda-12 >/dev/null || { phase "FAIL: apt install libcudnn9-dev-cuda-12"; exit 1; }; }
# NCCL as ONBOARDING pins it: the same version as torch cu128
apt_cached --allow-downgrades --allow-change-held-packages "libnccl-dev=$PIN_NCCL_APT_VER" "libnccl2=$PIN_NCCL_APT_VER" >/dev/null \
  || { echo "WARNING: pinned NCCL $PIN_NCCL_APT_VER not available — installing the repository's version"; apt_cached libnccl-dev libnccl2 >/dev/null; }
git lfs install >/dev/null
# The AlpaGym torch is cu128: with the DLAMI's CUDA 13.x the grouped-gemm build fails, so use the 12.8 toolkit
if [ ! -x /usr/local/cuda-12.8/bin/nvcc ]; then
  apt_cached "cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER" >/dev/null \
    || { echo "WARNING: pinned cuda-toolkit-12-8 $CUDA_TOOLKIT_APT_VER not available — installing the repository's version"
         apt_cached cuda-toolkit-12-8 >/dev/null || { phase "FAIL: cuda-toolkit-12-8"; exit 1; }; }
fi
export CUDA_HOME=/usr/local/cuda-12.8 PATH="/usr/local/cuda-12.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
phase "CUDA for builds: $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
install_uv || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; exit 1; }
# AlpaGym's uv sync of AlpaSim builds utils_rs with Rust (cargo)
install_rust || { phase "FAIL: Rust install (scripts/fetch_verified.sh)"; exit 1; }
source "$HOME/.cargo/env" 2>/dev/null || export PATH="$HOME/.cargo/bin:$PATH"
docker compose version || { phase "FAIL: docker compose missing"; exit 1; }

# AlpaGym's AlpaSim renders with NuRec: an experiment with a world-model renderer stops here (D15)
alpagym_renderer() {   # $1 = the experiment YAML
  [ -f "$1" ] || { phase "FAIL: no packages/**/experiment/$EXPERIMENT.yaml in AlpaGym $ALPAGYM_REF"; return 1; }
  if grep -q -E 'video_model|flashdreams' "$1"; then
    phase "FAIL: experiment $EXPERIMENT selects a world-model renderer (video_model / flashdreams); the runner refuses a world-model renderer in AlpaGym (generative-simulation.md D15)"
    return 1
  fi
  run_record param renderer nurec
}

phase "setup: clone AlpaGym $ALPAGYM_REF + uv sync --all-packages"
cd "$WORK"
[ -d alpagym ] || git clone -q https://github.com/NVlabs/alpagym.git
cd alpagym
git fetch -q origin 2>/dev/null || true
git checkout -q "$ALPAGYM_REF" || { phase "FAIL: cannot check out AlpaGym $ALPAGYM_REF"; exit 1; }
git lfs pull >/dev/null 2>&1 || true
EXP_YAML=$(find packages -path "*/experiment/$EXPERIMENT.yaml" -print -quit 2>/dev/null)
alpagym_renderer "$EXP_YAML" || exit 1
# A shipped group is checked as a REWARD_FILE is, so that run.json records the resolved terms of every run
RG_DIR=packages/host/src/alpagym_host/conf/reward
[ -d "$RG_DIR" ] || { phase "FAIL: no reward group $RG_DIR in AlpaGym $ALPAGYM_REF (scripts/flywheel/reward.py reads it)"; exit 1; }
if [ -n "$REWARD_FILE" ]; then
  cp "$REWARD_DIR/group.yaml" "$RG_DIR/$REWARD_GROUP.yaml" || { phase "FAIL: cannot write $RG_DIR/$REWARD_GROUP.yaml"; exit 1; }
else
  REWARD_OUT=$(python3 -I "$REWARD_DIR/reward.py" terms "$RG_DIR/$REWARD.yaml") \
    || { phase "FAIL: REWARD=$REWARD: no reward group $RG_DIR/$REWARD.yaml whose terms the metric contract takes (the reward: line above)"; exit 1; }
fi
run_record param reward_terms "$(sed -n 1p <<< "$REWARD_OUT")"; run_record param reward_sha256 "$(sed -n 2p <<< "$REWARD_OUT")"
phase "reward: ${REWARD:-file $REWARD_FILE} (group $REWARD_GROUP), terms sha256 $(sed -n 2p <<< "$REWARD_OUT")"
install/check_env.sh || { phase "FAIL: install/check_env.sh (host tools / headers)"; exit 1; }
timeout 40m uv sync --all-packages -q || { phase "FAIL: uv sync"; exit 1; }
run_record code alpagym https://github.com/NVlabs/alpagym "$(git rev-parse HEAD 2>/dev/null)"
resume_identity code "$(git rev-parse HEAD 2>/dev/null)"   # also the cosmos-rl, alpamayo and AlpaSim pins
[ -n "$INIT_ALPAGYM_RUN" ] || run_record model nvidia/Alpamayo-1.5-10B "" hf
# `nvidia/Alpamayo-1.5-10B` is built on `Cosmos-Reason2` (model card, NOTICE)
run_record attribution "Built on NVIDIA Cosmos"
# The licence of the weights that this run trains (also from INIT_ALPAGYM_RUN, an earlier run of the same model), in
# run.json, as run_alpamayo_export.sh records its note
LICENCE_NOTE="Alpamayo-1.5-10B: weights OpenMDW-1.1, code Apache-2.0 (licence notes: THIRD_PARTY_LICENSES.md); AlpaGym trains from those weights"
run_record param licence_note "$LICENCE_NOTE"

# --- alpasim-base image cache (ECR, the same repository as run_alpasim.sh) -------------------
# The wizard builds alpasim-base:<version> of the alpasim-grpc pin (pull_policy=missing): an ECR pull saves the build
ALPASIM_REV=$(sed -n 's/^alpasim-grpc = .*rev = "\([0-9a-f]*\)".*/\1/p' pyproject.toml | head -1)
CACHE_TAG="${ALPASIM_REV:0:12}"
# Stop if the AlpaSim Dockerfile that the wizard builds has NVIDIA DCGM: this runner cannot remove it from that build
# (scripts/alpasim_dockerfile.py)
case "${ALPASIM_DCGM_EXPORTER:-0}" in 0|1) ;; *) phase "FAIL: ALPASIM_DCGM_EXPORTER must be 0 or 1"; exit 1 ;; esac
if [ "${ALPASIM_DCGM_EXPORTER:-0}" != 1 ]; then
  # An unreadable revision (another pyproject.toml format) fails closed
  [[ "$ALPASIM_REV" =~ ^[0-9a-f]{7,40}$ ]] \
    || { phase "FAIL: cannot read AlpaGym's alpasim-grpc revision from pyproject.toml (needed for the NVIDIA DCGM check)"; exit 1; }
  aws s3 cp "s3://$BUCKET/code/scripts/alpasim_dockerfile.py" /tmp/alpasim_dockerfile.py --quiet \
    && curl -sf -o /tmp/alpasim-gym.Dockerfile "https://raw.githubusercontent.com/NVlabs/alpasim/$ALPASIM_REV/Dockerfile" \
    || { phase "FAIL: cannot check AlpaSim $ALPASIM_REV's Dockerfile for NVIDIA DCGM"; exit 1; }
  python3 /tmp/alpasim_dockerfile.py check /tmp/alpasim-gym.Dockerfile >/dev/null \
    || { phase "FAIL: AlpaSim $ALPASIM_REV (AlpaGym's pin) builds NVIDIA DCGM / dcgm-exporter, whose terms restrict copies (THIRD_PARTY_LICENSES.md); set ALPASIM_DCGM_EXPORTER=1 only after you check them"; exit 1; }
fi
ALPASIM_VER=$(curl -sf "https://raw.githubusercontent.com/NVlabs/alpasim/$ALPASIM_REV/pyproject.toml" | sed -n 's/^version *= *"\(.*\)"/\1/p' | head -1)
LOCAL_IMG="alpasim-base:$ALPASIM_VER"
[ -n "$ALPASIM_REV" ] && run_record code alpasim https://github.com/NVlabs/alpasim "$ALPASIM_REV"
[ -n "$ALPASIM_VER" ] && run_record image "$LOCAL_IMG"
# On a reused node, remove an image of that name with DCGM (or one that cannot be checked): the wizard would use it,
# and the push below could send it to ECR. Nothing in the image runs.
if [ "${ALPASIM_DCGM_EXPORTER:-0}" != 1 ] && [ -n "$ALPASIM_VER" ] && docker image inspect "$LOCAL_IMG" >/dev/null 2>&1; then
  C=$(docker create --entrypoint /pai-no-exec "$LOCAL_IMG" 2>/dev/null) || C=""
  if [ -z "$C" ] || docker cp "$C:/usr/bin/dcgm-exporter" - >/dev/null 2>&1 || docker cp "$C:/etc/dcgm-exporter" - >/dev/null 2>&1; then
    [ -n "$C" ] && docker rm -f "$C" >/dev/null 2>&1; C=""
    phase "image: local $LOCAL_IMG contains NVIDIA dcgm-exporter (or cannot be checked) — removing it"
    docker rmi -f "$LOCAL_IMG" >/dev/null 2>&1 || { phase "FAIL: cannot remove the local $LOCAL_IMG with dcgm-exporter"; exit 1; }
  fi
  [ -n "$C" ] && docker rm -f "$C" >/dev/null 2>&1
fi
ECR_URI=""; PULLED=0
if [ "$IMAGE_CACHE" = 1 ] && [ -n "$ALPASIM_REV" ] && [ -n "$ALPASIM_VER" ]; then
  ACCT=$(aws sts get-caller-identity --query Account --output text 2>/dev/null)
  if [ -n "$ACCT" ] && aws ecr describe-repositories --repository-names "$ECR_REPO" >/dev/null 2>&1; then
    ECR_URI="$ACCT.dkr.ecr.$AWS_DEFAULT_REGION.amazonaws.com/$ECR_REPO"
    aws ecr get-login-password | docker login --username AWS --password-stdin "${ECR_URI%%/*}" >/dev/null 2>&1 || ECR_URI=""
  fi
  if [ -n "$ECR_URI" ] && aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag="$CACHE_TAG" >/dev/null 2>&1; then
    phase "image cache: pulling $ECR_REPO:$CACHE_TAG (AlpaSim $ALPASIM_REV)"
    timeout 30m docker pull -q "$ECR_URI:$CACHE_TAG" >/dev/null && docker tag "$ECR_URI:$CACHE_TAG" "$LOCAL_IMG" \
      && PULLED=1 && phase "image cache: hit — using cached $LOCAL_IMG"
  else
    phase "image cache: miss ($ECR_REPO:$CACHE_TAG) — the wizard builds $LOCAL_IMG"
  fi
fi
# Only an image from the ECR cache has a digest: a wizard build leaves the identity unresolved (no resume, no save)
v=""; [ "$PULLED" = 1 ] && v=$(docker image inspect --format '{{index .RepoDigests 0}}' "$ECR_URI:$CACHE_TAG" 2>/dev/null)
resume_identity images "$v"

if [ -n "$INIT_ALPAGYM_RUN" ]; then
  # An earlier run's driver/ is in the Alpamayo 1.5 release format, so the same conversion takes it
  phase "model: the driver of AlpaGym run $INIT_ALPAGYM_RUN → AlpaGym checkpoint (the starting weights)"
  [[ "$INIT_ALPAGYM_RUN" =~ ^[A-Za-z0-9._-]+$ ]] || { phase "FAIL: INIT_ALPAGYM_RUN must be a run ID"; exit 1; }
  IG_DIR=$(pai_find_run artifacts alpagym "$INIT_ALPAGYM_RUN" "$BUCKET") \
    || { phase "FAIL: INIT_ALPAGYM_RUN=$INIT_ALPAGYM_RUN: no folder of that alpagym run in s3://$BUCKET/"; exit 1; }
  SRC=$WORK/init-driver; rm -rf "$SRC"
  aws s3 sync "s3://$BUCKET/${IG_DIR}driver/" "$SRC/" --quiet && [ -f "$SRC/config.json" ] \
    || { phase "FAIL: no driver/config.json of alpagym run $INIT_ALPAGYM_RUN (a finished run)"; exit 1; }
  run_record input "s3://$BUCKET/${IG_DIR}driver/" initial_weights
  run_record parent alpagym "$INIT_ALPAGYM_RUN" "s3://$BUCKET/$IG_DIR"
  resume_identity models "alpagym:$INIT_ALPAGYM_RUN"   # a finished run's driver/ does not change (no DeleteObject)
  # The data of that driver: licence.data of that run's run.json joins this run's (a copy that fails is an input of
  # unknown source in the NOTICE: it fails closed)
  aws s3 cp "s3://$BUCKET/${IG_DIR}run.json" "$WORK/init-run.json" --quiet || rm -f "$WORK/init-run.json"
  LIC_INPUTS+=(--data-of "$WORK/init-run.json")
  # The licence of the weights: the LICENSE and the card of the base model at the pin (no weights)
  A15_REV=$(pinned_rev nvidia/Alpamayo-1.5-10B "${A15_REV:-}") \
    || { phase "FAIL: Alpamayo-1.5-10B not pinned (or A15_REV is not a 40-hex commit)"; exit 1; }
  LIC_SNAP=$(uv run --no-sync python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download('nvidia/Alpamayo-1.5-10B', revision=sys.argv[1], allow_patterns=['LICENSE', 'README.md']))" "$A15_REV" | tail -1)
else
phase "model: Alpamayo-1.5-10B → AlpaGym checkpoint"
# pinned_rev: the commit of cache_manifest.json, which the read-only cache holds. An A15_REV override is 40 hex too.
A15_REV=$(pinned_rev nvidia/Alpamayo-1.5-10B "${A15_REV:-}") \
  || { phase "FAIL: Alpamayo-1.5-10B not pinned (or A15_REV is not a 40-hex commit)"; exit 1; }
SRC=$(uv run --no-sync python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download('nvidia/Alpamayo-1.5-10B', revision=sys.argv[1]))" "$A15_REV" | tail -1)
[ -d "$SRC" ] || { phase "FAIL: Alpamayo-1.5-10B download"; exit 1; }
resume_identity models "$A15_REV"
# The snapshot directory name is the downloaded HF commit
run_record input hf://nvidia/Alpamayo-1.5-10B initial_weights "$(basename "$SRC")"
LIC_SNAP="$SRC"
fi
# The licence of the weights and their notices, before the training (scripts/lineage/model_licence.py, with
# sources.py next to it): the LICENSE and the card of nvidia/Alpamayo-1.5-10B at A15_REV, and the source of each
# scene. LICENSE.OpenMDW-1.1 and NOTICE go into driver/ below; run.json gets the licence block after its upload
LIC="$WORK/licence"
mkdir -p /opt/lineage \
  && aws s3 cp "s3://$BUCKET/code/scripts/lineage/model_licence.py" /opt/lineage/model_licence.py --quiet \
  && aws s3 cp "s3://$BUCKET/code/scripts/lineage/sources.py" /opt/lineage/sources.py --quiet \
  && python3 -I /opt/lineage/model_licence.py write --snapshot "$LIC_SNAP" --model nvidia/Alpamayo-1.5-10B \
    --revision "$A15_REV" --run "alpagym/$RUN_ID" ${LIC_INPUTS[@]+"${LIC_INPUTS[@]}"} --out "$LIC" \
    --made "the AlpaSim driver of an AlpaGym run (GRPO of NVlabs/alpagym, experiment $EXPERIMENT${INIT_ALPAGYM_RUN:+, from the driver of alpagym run $INIT_ALPAGYM_RUN})" \
  || { phase "FAIL: the licence of nvidia/Alpamayo-1.5-10B at $A15_REV (above; scripts/lineage/model_licence.py)"; exit 1; }
CKPT=$WORK/checkpoints/alpamayo-1.5-10B_alpagym_ckpt
uv run --no-sync --package alpagym-alpamayo-r1 python \
  packages/policies/alpamayo_r1/scripts/convert_release_to_alpagym_checkpoint.py \
  --input "$SRC" --output "$CKPT" --overwrite || { phase "FAIL: checkpoint conversion"; exit 1; }

phase "NCCL peer-to-peer check (GPU 0 ↔ 1)"
# A PCIe instance (g6e) can fail P2P: then shared memory (ONBOARDING)
if ! CUDA_VISIBLE_DEVICES=0,1 timeout 120 uv run --no-sync torchrun --nproc-per-node=2 install/check_nccl_p2p.py; then
  export NCCL_P2P_DISABLE=1
  CUDA_VISIBLE_DEVICES=0,1 timeout 120 uv run --no-sync torchrun --nproc-per-node=2 install/check_nccl_p2p.py \
    || { phase "FAIL: NCCL check fails even with NCCL_P2P_DISABLE=1"; exit 1; }
  phase "NCCL: the direct P2P check failed — running with NCCL_P2P_DISABLE=1"
fi

ARGS=("experiment=$EXPERIMENT" "policy.model.path=$CKPT" "reward=$REWARD_GROUP"
      # The smoke default writes no weights
      "cosmos.train.ckpt.export_safetensors=true"
      # A cache miss builds alpasim-base (about 18 minutes): longer than AlpaGym's default wait of 1200 s
      "alpasim.startup_timeout_s=${ALPASIM_STARTUP_TIMEOUT_S:-2400}")
# cosmos-rl makes min(max_num_steps, scenes x n_generation x epochs) steps: with 1 epoch, one scene ends after 2. So
# the epochs follow STEPS, and max_num_steps ends the training.
[ -n "$STEPS" ] && ARGS+=("cosmos.train.max_num_steps=$STEPS" "cosmos.train.num_epochs=$STEPS")
ARGS+=(${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"})   # ALPAGYM_OVERRIDES (checked above)
[ -n "$SCENE_IDS" ] && ARGS+=("dataset.scene_ids=[$(echo "$SCENE_IDS" | sed "s/[^,][^,]*/'&'/g")]")
if [ -n "$LOCAL_USDZ_DIR" ]; then
  # Keep the preset's extra_overrides (camera set-up, pose interval)
  EXTRA=$(uv run --no-sync python -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['alpasim']['wizard_args'].get('extra_overrides',''))" "$EXP_YAML")
  ARGS+=("alpasim.wizard_args.extra_overrides=\"$EXTRA scenes.local_usdz_dir=$LOCAL_USDZ_DIR$OWN_EXTRA\"")
fi

if [ "$RESUME_CKPT" = 1 ]; then
  # An unreadable state or an unusable RESUME_FROM stops the run: a fresh start would overwrite the state
  resume_check "$RESUME_FROM" || { phase "FAIL: $RESUME_ERROR${RESUME_FROM:+ (without RESUME_FROM the run starts fresh)}"; exit 1; }
  [ "$RESUME_SOURCE" = from ] && run_record parent alpagym "$RESUME_FROM" "$RESUME_FROM_URI"   # its folder
  case "$RESUME_FRESH" in ""|"no saved state") ;; *) phase "WARNING: resume: the saved state is not used ($RESUME_FRESH) — starting fresh" ;; esac
  # cosmos-rl writes no checkpoints by default. With an incomplete identity, the next attempt cannot use them: they
  # are large and cost disk and time.
  if [ "$RESUME_SAVING" = 1 ]; then
    ARGS+=("cosmos.train.ckpt.enable_checkpoint=true" "cosmos.train.ckpt.save_freq=$RESUME_CKPT_STEPS"
           "cosmos.train.ckpt.max_keep=2")
  else
    phase "WARNING: resume: this run saves no checkpoints (an identity part is unresolved, e.g. alpasim-base built by the wizard instead of pulled from the ECR cache; run.json resume.identity_complete)"
  fi
  # Outside tmp/alpagym-runs, which the code below removes
  if resume_restore set "$WORK/restored"; then
    ARGS+=("cosmos.train.resume=$WORK/restored/$RESUME_SET_FILE")
    run_record param resume_from_step "$(sed -n 's|.*/step_\([0-9]*\)/.*|\1|p' <<< "$RESUME_SET_FILE/")"
    phase "resume: training continues from ${RESUME_SET_FILE#tmp/alpagym-runs/} (saved by an earlier attempt)"
  fi
fi
# On a reused HyperPod node, an earlier run's output would be uploaded, and its higher-step weights picked as driver
rm -rf tmp/alpagym-runs outputs
# cosmos-rl writes cosmos_config and .rank_<r>_complete of each rank last
resume_saver_start "$PWD" "tmp/alpagym-runs/**/checkpoints/step_*/policy" "" cosmos_config ".rank_*_complete"
phase "train: ${ARGS[*]}"
# Stop the training on "Process <n> failed with return code", so that the run fails in minutes
: > $WORK/train.log
( while sleep 20; do
    grep -qE -e '- ERROR - Process [0-9]+ failed with return code' $WORK/train.log || continue
    echo "train: a cosmos-rl process failed: the runner stops the training"
    pkill -TERM -f 'alpagym_host.cli|cosmos.entrypoint|cosmos_rl.launcher|torchrun'; break
  done ) &
TRAIN_WATCH=$!
CUDA_VISIBLE_DEVICES=0,1 timeout -k 2m 150m uv run --no-sync --all-packages python -m alpagym_host.cli "${ARGS[@]}" \
  > >(tee $WORK/train.log) 2>&1
RC=$?
kill $TRAIN_WATCH 2>/dev/null
aws s3 cp $WORK/train.log "$S3/train.log" --quiet
phase "train done rc=$RC"
[ "$RESUME_CKPT" = 0 ] || phase "resume: checkpoint directories: $(find tmp/alpagym-runs -type d -path '*/checkpoints/step_*' -prune 2>/dev/null | sort -V | tr '\n' ' ')"
# The NVIDIA scenes go into run.json as inputs, with the sha256 of each cached file
if [ -z "$LOCAL_USDZ_DIR" ] && aws s3 cp "s3://$BUCKET/code/scripts/alpasim_scenes.py" /opt/alpasim_scenes.py --quiet; then
  N_SCENES=0
  while IFS= read -r cfg; do
    while IFS=$'\t' read -r _ _ sid uri sha _ facts; do
      [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || continue
      run_record input "$uri" "scene:$sid" "sha256:$sha" "" "$facts"
      N_SCENES=$((N_SCENES + 1))
    done < <(python3 -I /opt/alpasim_scenes.py scenes "$cfg" 2>/dev/null)
  done < <(find tmp/alpagym-runs -name wizard-config.yaml 2>/dev/null)
  phase "scenes: $N_SCENES NVIDIA scene(s) in run.json with their sha256 (0: no readable wizard-config.yaml of AlpaGym's AlpaSim)"
fi

# ECR tags are immutable. In cache-mode read-only the role cannot push: the cache fill CodeBuild puts the image there.
if [ "$IMAGE_CACHE" = 1 ] && [ "${PAI_CACHE_MODE:-writable}" != read-only ] && [ -n "$ECR_URI" ] && [ "$PULLED" = 0 ] && docker image inspect "$LOCAL_IMG" >/dev/null 2>&1; then
  phase "image cache: pushing $ECR_REPO:$CACHE_TAG"
  docker tag "$LOCAL_IMG" "$ECR_URI:$CACHE_TAG" && timeout 30m docker push -q "$ECR_URI:$CACHE_TAG" >/dev/null \
    && phase "image cache: pushed" || phase "image cache: push failed or tag already exists — ignored"
fi

phase "collect results"
# Training checkpoints are not output: they go to resume/
aws s3 sync tmp/alpagym-runs/ "$S3/runs/" --quiet --exclude '*.safetensors' --exclude '*.pt' --exclude '*.distcp' \
  --exclude '*/checkpoints/*' || true
aws s3 sync outputs/ "$S3/hydra/" --quiet || true
# The resolved Hydra config, so that the effective settings are on record, not only the overrides
CFG=$(ls -t tmp/alpagym-runs/*/resolved_config.yaml 2>/dev/null | head -1)
if [ -n "$CFG" ] && aws s3 cp "$CFG" "$S3/resolved_config.yaml" --quiet; then
  run_record output "$S3/resolved_config.yaml" alpagym_config
else
  phase "WARNING: no resolved_config.yaml of AlpaGym under tmp/alpagym-runs/ uploaded: the settings are only in the request and params of run.json"
fi
# config_steps: the steps that it trained (null: the epochs decide). params.steps stays the request, which a relaunch
# and a resume send again.
if [ -n "$CFG" ]; then
  CFG_STEPS=$(uv run --no-sync python -I -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['cosmos']['train']['max_num_steps'])" "$CFG" 2>/dev/null)
  [[ "$CFG_STEPS" =~ ^[1-9][0-9]*$ ]] && run_record param config_steps "$CFG_STEPS"
fi
run_record output "$S3/runs/" alpagym_runs
EXPORT=$(ls -d tmp/alpagym-runs/*/cosmos/*/safetensors/step_* 2>/dev/null | sort -V | tail -1)
DRV=""
if [ -n "$EXPORT" ]; then
  # The alpamayo1_5 driver format (ONBOARDING). run_alpasim.sh ALPAGYM_RUN and the improve loop read only driver/.
  if [ "${PAI_CACHE_MODE:-writable}" != read-only ] && mountpoint -q /mnt/cache 2>/dev/null \
      && mkdir -p /mnt/cache/drivers 2>/dev/null; then DRV=/mnt/cache/drivers/alpagym-$RUN_ID
  else DRV=$WORK/driver-alpagym-$RUN_ID; rm -rf "$DRV"; fi
  uv run --no-sync --package alpagym-alpamayo-r1 python \
    packages/policies/alpamayo_r1/scripts/convert_alpagym_checkpoint_to_inference.py \
    --input "$EXPORT" --output "$DRV" --overwrite || DRV=""
  # The licence of the weights and their notices go with the driver (written before the training, above)
  if [ -n "$DRV" ] && ! cp "$LIC"/LICENSE.* "$LIC/NOTICE" "$DRV/"; then
    phase "WARNING: no licence files in $LIC: the driver is not uploaded"; DRV=""
  fi
  if [ -n "$DRV" ]; then
    # The role has no DeleteObject: a rerun with the same RUN_ID could leave files of the earlier driver. Fail, so
    # that no reader gets a mixed driver.
    STALE=$(aws s3 sync "$DRV/" "$S3/driver/" --delete --dryrun 2>/dev/null | grep -c '^(dryrun) delete:')
    if [ "${STALE:-0}" -gt 0 ]; then
      phase "FAIL: $S3/driver/ has $STALE object(s) from an earlier attempt with RUN_ID=$RUN_ID — rerun with a new RUN_ID"
      DRV=""
    else
      aws s3 sync "$DRV/" "$S3/driver/" --quiet && DRV="$S3/driver/" || DRV=""
    fi
    if [ -n "$DRV" ]; then
      run_record output "$DRV" alpasim_driver
      run_record licence "$(python3 -I /opt/lineage/model_licence.py record --out "$LIC" --at driver/)"
    fi
  fi
fi
# The improve loop's next AlpaSim reads this driver: fail, so that the next billed step does not start
if [ "$RC" -eq 0 ] && [ -n "$EXPORT" ] && [ -z "$DRV" ] && [ -n "$NAMED_SCENES" ]; then
  phase "FAIL: AlpaGym trained but the AlpaSim driver was not exported to $S3/driver/ (conversion or upload failed)"
  exit 1
fi
if [ "$RC" -eq 0 ] && [ -n "$EXPORT" ]; then
  phase "SUCCESS: AlpaGym run done, export ${EXPORT#tmp/alpagym-runs/}; AlpaSim driver checkpoint: ${DRV:-not exported (conversion or upload failed)}"
else
  phase "INCOMPLETE: rc=$RC export=${EXPORT:-none} (see train.log)"
  exit 1
fi
