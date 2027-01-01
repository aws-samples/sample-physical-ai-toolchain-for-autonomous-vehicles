#!/bin/bash
# =============================================================================
# run_alpasim_env.sh: the AlpaSim environment API (pai launch alpasim-env; docs/design/byo-models.md D10-D12)
#
# AlpaSim runs NuRec scenes of the operator's drives with driver_source=external_dynamic, and
# scripts/alpasim_env/server.py is that driver: a trainer outside the account steps episodes through its HTTP JSON API
# on 127.0.0.1:8765, over an SSM port forward. The containers publish on 127.0.0.1 only, cannot reach IMDS, and mount
# only the scenes and the code, read-only. The driver port binds the gateway of the compose bridge network only.
# A runner of its own: every step of run_alpasim.sh after the clone is about a driver or the oneshot wizard run.
# Instance: one GPU with RT cores for the NuRec renderer (g6e).
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
NUREC_RUNS="${NUREC_RUNS:-}"
SCENE_MAP="${SCENE_MAP:-}"
CAMERAS="${CAMERAS:-camera_front_wide_120fov}"
REWARD_FILE="${REWARD_FILE:-}"
REWARD_FILE_SHA256="${REWARD_FILE_SHA256:-}"
IDLE_MINUTES="${IDLE_MINUTES:-30}"
MAX_EPISODES="${MAX_EPISODES:-1000}"
ENV_PORT=8765   # the API on 127.0.0.1 (scripts/alpasim_env/core.py PORT)
RUNTIME_PORT=6999   # the runtime's gRPC port, on 127.0.0.1 only
COMPOSE_PROJECT=pai-alpasim-env
IMAGE_CACHE="${IMAGE_CACHE:-1}"
ECR_REPO="${ECR_REPO:-pai-auto/cache/alpasim-base}"
# Only from the starter of the run: without it, the runner stops after its billing guard
RUN_ID="${RUN_ID:-}"
LOG=/home/ubuntu/alpasim-env.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard: 10 minutes before the user data's shutdown -h +UD_GUARD_MIN (from the starter of the run)
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch alpasim-env)"; sudo shutdown -h +2; exit 1; }
GUARD_MIN=$(( UD_GUARD_MIN - 10 ))
sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpasim-env)"; sudo shutdown -h +2; exit 1; }
# The run's folder: the only one its role writes
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts alpasim-env "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
# The environment stops 10 minutes before the guard, so that the uploads and run.json fit
GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))
# run.json: without it, the run continues
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpasim-env "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
run_record param nurec_runs "$NUREC_RUNS"; run_record param cameras "$CAMERAS"
run_record param idle_minutes "$IDLE_MINUTES"; run_record param max_episodes "$MAX_EPISODES"
run_record param driver_source external_dynamic
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/alpasim-env.log" --quiet || true; }
WORK=/home/ubuntu/alpasim-env; ENV_DIR="$WORK/code"; COMPOSE=""; LOOP_PID=""; SERVER_PID=""
EPISODES="$WORK/episodes.jsonl"
env_json() {   # <state> [<stop reason>]
  python3 -I -c 'import json, sys
k = ["state", "stop", "region", "port", "port_forward", "nurec_runs", "cameras", "idle_minutes", "max_episodes"]
print(json.dumps(dict(zip(k, sys.argv[1:])), indent=1))' "$1" "${2:-}" "${AWS_DEFAULT_REGION:-}" "$ENV_PORT" \
    "${FORWARD:-}" "$NUREC_RUNS" "$CAMERAS" "$IDLE_MINUTES" "$MAX_EPISODES" > "$WORK/env.json" \
    && aws s3 cp "$WORK/env.json" "$S3/env.json" --quiet --content-type application/json || true
}
run_containers() {
  sudo docker ps -aq --filter "label=com.docker.compose.project=$COMPOSE_PROJECT" 2>/dev/null
}
services_down() {   # also the containers that the compose file no longer names: the services can write that file
  local c
  [ -z "$COMPOSE" ] || timeout 5m sudo docker compose -p "$COMPOSE_PROJECT" -f "$COMPOSE" down --timeout 30 --remove-orphans >/dev/null 2>&1
  c=$(run_containers)
  # shellcheck disable=SC2086  # $c: container IDs
  [ -z "$c" ] || timeout 5m sudo docker rm -f $c >/dev/null 2>&1
}
cleanup() {
  local rc=$?
  [ -z "$LOOP_PID" ] || kill "$LOOP_PID" 2>/dev/null
  [ -z "$SERVER_PID" ] || kill "$SERVER_PID" 2>/dev/null
  # Also after a failure: no container keeps the GPU or a port
  services_down
  phase "EXIT trap: syncing logs"
  run_manifest_finish "$rc"
  aws s3 cp "$LOG" "$S3/alpasim-env.log" --quiet
  sudo shutdown -h +2
}
trap cleanup EXIT
# The pins, generated from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
ALPASIM_REF="${ALPASIM_REF:-$PIN_ALPASIM_REF}"

# The rules of stages.py alpasim_env_errors, before any download
RUN_RE='^[0-7][0-9a-hjkmnp-tv-z]{25}$'
IFS=',' read -ra OWN_RUNS <<< "$NUREC_RUNS"
[ "${#OWN_RUNS[@]}" -ge 1 ] && [ "${#OWN_RUNS[@]}" -le 16 ] \
  || { phase "FAIL: NUREC_RUNS names 1 to 16 NuRec scenes from your drives (the run IDs of launch nurec, comma-separated)"; exit 1; }
for R in "${OWN_RUNS[@]}"; do
  [[ "$R" =~ $RUN_RE ]] || { phase "FAIL: NUREC_RUNS: '$R' is not a run ID"; exit 1; }
done
[ "$(printf '%s\n' "${OWN_RUNS[@]}" | sort -u | wc -l | tr -d ' ')" = "${#OWN_RUNS[@]}" ] || { phase "FAIL: NUREC_RUNS names a run twice"; exit 1; }
[ -z "$SCENE_MAP" ] || [ "${#OWN_RUNS[@]}" = 1 ] || { phase "FAIL: SCENE_MAP is the map of one scene: NUREC_RUNS names one run"; exit 1; }
[ -z "$SCENE_MAP" ] || [[ "$SCENE_MAP" == "s3://$BUCKET/"* ]] || { phase "FAIL: SCENE_MAP must be in s3://$BUCKET/"; exit 1; }
[[ "$CAMERAS" =~ ^[a-z0-9][a-z0-9_]{0,63}(,[a-z0-9][a-z0-9_]{0,63}){0,7}$ ]] \
  && [ "$(tr ',' '\n' <<< "$CAMERAS" | sort -u | wc -l | tr -d ' ')" = "$(tr ',' '\n' <<< "$CAMERAS" | wc -l | tr -d ' ')" ] \
  || { phase "FAIL: CAMERAS: 1 to 8 different camera names of the scene's rig ([a-z0-9_], comma-separated)"; exit 1; }
[[ "$IDLE_MINUTES" =~ ^[1-9][0-9]{0,3}$ ]] && [ "$IDLE_MINUTES" -le 1440 ] \
  || { phase "FAIL: IDLE_MINUTES must be 1 to 1440"; exit 1; }
[[ "$MAX_EPISODES" =~ ^[1-9][0-9]{0,5}$ ]] && [ "$MAX_EPISODES" -le 100000 ] \
  || { phase "FAIL: MAX_EPISODES must be 1 to 100000"; exit 1; }
if [ -n "$REWARD_FILE$REWARD_FILE_SHA256" ]; then
  [[ "$REWARD_FILE" == "s3://$BUCKET/datasets/"* ]] && [[ "$REWARD_FILE_SHA256" =~ ^[0-9a-f]{64}$ ]] \
    || { phase "FAIL: REWARD_FILE must be in s3://$BUCKET/datasets/, with REWARD_FILE_SHA256 (64 hex)"; exit 1; }
fi
[ "$IDLE_MINUTES" -lt "$GUARD_MIN" ] \
  || phase "WARNING: IDLE_MINUTES=$IDLE_MINUTES is not shorter than the billing guard ($GUARD_MIN min): the guard ends the run"

# The layout of scripts/: prepare.py and core.py find lineage/ and flywheel/ next to their folder
mkdir -p "$WORK" "$ENV_DIR/alpasim_env" "$ENV_DIR/lineage" "$ENV_DIR/flywheel"; : > "$EPISODES"
for f in alpasim_env/core.py alpasim_env/server.py alpasim_env/prepare.py lineage/sources.py flywheel/reward.py \
    flywheel/metric_contract.py flywheel/metric_contract.json flywheel/mini_yaml.py; do
  aws s3 cp "s3://$BUCKET/code/scripts/$f" "$ENV_DIR/$f" --quiet \
    || { phase "FAIL: cannot load scripts/$f (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
done
PREP="$ENV_DIR/alpasim_env/prepare.py"
# Operator data only, as the frames go to a trainer outside the account. sources.py walks the run.json files of each
# scene and of the runs that its data came from, and fails closed (D1).
python3 -I "$PREP" scene-check "$RP/layout.py" "$BUCKET" "${OWN_RUNS[@]}" || { phase "FAIL: the scene check above"; exit 1; }
# The reward terms (without distance_to_gt), before any GPU set-up
TERMS=()
if [ -n "$REWARD_FILE" ]; then
  aws s3 cp "$REWARD_FILE" "$WORK/reward.in" --quiet || { phase "FAIL: cannot download $REWARD_FILE"; exit 1; }
  REWARD_OUT=$(python3 -I "$PREP" reward "$WORK/reward.in" "$REWARD_FILE_SHA256" "$WORK/terms.json") \
    || { phase "FAIL: REWARD_FILE $REWARD_FILE refused (the line above)"; exit 1; }
  run_record input "$REWARD_FILE" reward_file "sha256:$REWARD_FILE_SHA256"
  run_record param reward_terms "$(sed -n 1p <<< "$REWARD_OUT")"; run_record param reward_sha256 "$(sed -n 2p <<< "$REWARD_OUT")"
  TERMS=(--reward-terms "$WORK/terms.json")
fi

# Each scene as launch alpasim prepares one, under one scenes.local_usdz_dir. One wizard config serves them all, so
# their wizard overrides must be equal.
aws s3 cp "s3://$BUCKET/code/scripts/own_scene.sh" "$ENV_DIR/own_scene.sh" --quiet && source "$ENV_DIR/own_scene.sh" \
  || { phase "FAIL: cannot load own_scene.sh"; exit 1; }
OWN_HELPERS=(); [ "${GROUND:-auto}" = none ] || OWN_HELPERS+=(usdz_add_flat_ground.py scene_edit_usdz.py)
[ -z "$SCENE_MAP" ] || OWN_HELPERS+=(map_check.py scene_edit_usdz.py fetch_verified.sh)
for f in $(printf '%s\n' ${OWN_HELPERS[@]+"${OWN_HELPERS[@]}"} | sort -u); do
  aws s3 cp "s3://$BUCKET/code/scripts/$f" "$ENV_DIR/$f" --quiet || { phase "FAIL: cannot load $f (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
done
if [ -n "$SCENE_MAP" ]; then
  . "$ENV_DIR/fetch_verified.sh" && install_map_tools /opt/pai-map-tools && export MAP_TOOLS_PYTHON \
    || { phase "FAIL: the map tools' Python (scripts/fetch_verified.sh install_map_tools)"; exit 1; }
fi
USDZ_ROOT="$WORK/own-usdz"; rm -rf "$USDZ_ROOT"; mkdir -p "$USDZ_ROOT"
SCENES_TSV="$WORK/scenes.tsv"; : > "$SCENES_TSV"
OWN_IDS=(); COMMON=""; CAMS_ARG=""
for i in "${!OWN_RUNS[@]}"; do
  R="${OWN_RUNS[$i]}"
  NR_DIR=$(pai_find_run artifacts nurec "$R" "$BUCKET") || { phase "FAIL: nurec run $R: no folder of that nurec run in s3://$BUCKET/"; exit 1; }
  K=$(aws s3 ls "s3://$BUCKET/${NR_DIR}output/" --recursive | awk '/(artifacts|usd-out)\/last\.usdz$/ {print $4; exit}')
  [ -n "$K" ] || { phase "FAIL: no artifacts/last.usdz under s3://$BUCKET/${NR_DIR}output/"; exit 1; }
  START_OFFSET_US=""; OWN_MIN_START_US=0; ROUTE_GENERATOR=""   # own_scene.sh sets them per scene
  prepare_own_scene "s3://$BUCKET/$K" "$USDZ_ROOT/s$i"; RC_OWN=$?
  [ -n "${SCENE_SHA256_GOT:-}" ] && run_record input "s3://$BUCKET/$K" scene_usdz "sha256:$SCENE_SHA256_GOT"
  [ -n "${OWN_MAP_SHA256:-}" ] && run_record input "$SCENE_MAP" scene_map "sha256:$OWN_MAP_SHA256"
  [ "$RC_OWN" = 0 ] || exit 1
  [ "${OWN_EGO_BOX:-1}" = 1 ] \
    || { phase "FAIL: scene $OWN_ID (nurec run $R) has no ego box: run launch nurec on a sequence with vehicle-bbox (docs/nurec-alpasim-extras.md §13)"; exit 1; }
  own_scene_ego_mask
  C=$(python3 -I "$PREP" cameras "$USDZ_ROOT/s$i/scene.usdz" "$CAMERAS") || { phase "FAIL: scene $OWN_ID (nurec run $R): the cameras above"; exit 1; }
  # Without the overrides that name the scenes: all start at policy_start_us AUTO, whatever START_OFFSET_US says
  E=""
  for a in "${OWN_SCENE_ARGS[@]}"; do
    case "$a" in scenes.local_usdz_dir=*|scenes.scene_ids=*|scenes.clip_ids=*|scenes.clip_catalog_csvs=*|scenes.suite_configs=*) ;; *) E+=" $a" ;; esac
  done
  [ "$i" = 0 ] && { COMMON="$E"; CAMS_ARG="$C"; }
  [ "$E" = "$COMMON" ] && [ "$C" = "$CAMS_ARG" ] \
    || { phase "FAIL: scene $OWN_ID (nurec run $R) needs other wizard overrides or camera sizes than ${OWN_IDS[0]} (one environment takes scenes with the same cameras, map and route setup)"; exit 1; }
  [[ " ${OWN_IDS[*]} " != *" $OWN_ID "* ]] || { phase "FAIL: two scenes with scene_id $OWN_ID (nurec run $R)"; exit 1; }
  OWN_IDS+=("$OWN_ID")
  printf '%s\t%s\t%s\t%s\n' "$OWN_ID" "$R" AUTO "${OWN_MIN_START_US:-0}" >> "$SCENES_TSV"
  phase "scene $OWN_ID from NuRec run $R (start AUTO: AlpaSim's first-frame start, not START_OFFSET_US=$START_OFFSET_US)"
done
python3 -I "$PREP" scenes "$WORK/scenes.json" < "$SCENES_TSV" || { phase "FAIL: the scene list above"; exit 1; }
read -ra COMMON_ARGS <<< "$COMMON"
run_record param scene_ids "$(IFS=,; echo "${OWN_IDS[*]}")"; run_record param ego_mask "$OWN_EGO_MASK"

# The renderer is the NuRec run image that `pai cache fill --fill nurec` builds, in place of base_config.yaml's
# (scripts/nurec_images.sh). NuRec 26.10 needs NVIDIA driver R580 or later: stop before the clone, the LFS data and the
# images.
NV_DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
[ -n "$NV_DRV" ] || NV_DRV=$(grep -oE '[0-9]{3}\.[0-9]+(\.[0-9]+)?' /proc/driver/nvidia/version 2>/dev/null | head -1)
[[ "${NV_DRV%%.*}" =~ ^[0-9]+$ ]] && [ "${NV_DRV%%.*}" -ge 580 ] \
  || { phase "FAIL: NVIDIA driver '${NV_DRV:-none}' is below R580, which the NuRec renderer needs: redeploy the stack of the launch template for the current DLAMI"; exit 1; }
aws s3 cp "s3://$BUCKET/code/scripts/nurec_images.sh" /opt/nurec_images.sh --quiet && . /opt/nurec_images.sh \
  || { phase "FAIL: no code/scripts/nurec_images.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
phase "pull the NuRec run image (private ECR)"
nurec_images_pull run || { phase "FAIL: $NUREC_IMAGES_ERR"; exit 1; }
run_record image "$NUREC_RUN_IMAGE"

phase "setup: deps + clone"
export HOME=/home/ubuntu
cd "$HOME" || exit 1
sudo apt-get install -y -q git-lfs > /dev/null 2>&1 || true
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh && install_uv \
  || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; exit 1; }
install_rust || { phase "FAIL: Rust install (scripts/fetch_verified.sh)"; exit 1; }
source "$HOME/.cargo/env" 2>/dev/null || export PATH="$HOME/.cargo/bin:$PATH"
AP_DIR=/opt/alpasim-patches
aws s3 cp "s3://$BUCKET/code/scripts/alpasim_patches.sh" /opt/alpasim_patches.sh --quiet && . /opt/alpasim_patches.sh \
  && alpasim_patches_fetch "$AP_DIR" || { phase "FAIL: cannot load the AlpaSim patches (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
[ -d alpasim ] || git clone -q https://github.com/NVlabs/alpasim.git
cd alpasim || exit 1
git fetch -q origin 2>/dev/null || true
[[ "$ALPASIM_REF" =~ ^[0-9a-f]{40}$ ]] || { phase "FAIL: ALPASIM_REF='$ALPASIM_REF' must be a 40-hex commit"; exit 1; }
git checkout -q "$ALPASIM_REF" || { phase "FAIL: cannot check out AlpaSim $ALPASIM_REF"; exit 1; }
git lfs pull 2>&1 | tail -1 || true
# DCGM out of the build, as run_alpasim.sh (scripts/alpasim_dockerfile.py)
aws s3 cp "s3://$BUCKET/code/scripts/alpasim_dockerfile.py" /tmp/alpasim_dockerfile.py --quiet \
  && DCGM_STRIP=$(python3 /tmp/alpasim_dockerfile.py strip Dockerfile) \
  || { phase "FAIL: could not remove DCGM from AlpaSim's Dockerfile (scripts/alpasim_dockerfile.py)"; exit 1; }
DCGM_TAG_SUFFIX=""; [ "$DCGM_STRIP" = stripped ] && DCGM_TAG_SUFFIX=-nodcgm
alpasim_patches_apply "$PWD" "$AP_DIR" || { phase "FAIL: the AlpaSim patches do not apply (above)"; exit 1; }
for p in ${ALPASIM_PATCH_FILES[@]+"${ALPASIM_PATCH_FILES[@]}"}; do
  run_record input "s3://$BUCKET/code/scripts/patches/${p##*/}" alpasim_patch "sha256:$(sha256sum "$p" | cut -c1-64)"
done
run_record code alpasim https://github.com/NVlabs/alpasim "$(git rev-parse HEAD 2>/dev/null)"
phase "setup_local_env.sh (protos + wizard install)"
timeout 25m bash -c 'source setup_local_env.sh' || { phase "FAIL: setup_local_env rc=$? (the wizard is not installed)"; exit 1; }

# The ECR cache tag of run_alpasim.sh, else compose builds the image
ALPASIM_VER=$(sed -n 's/^version *= *"\(.*\)"/\1/p' pyproject.toml | head -1)
LOCAL_IMG="alpasim-base:$ALPASIM_VER"
CACHE_TAG="$(git rev-parse --short=12 HEAD)$DCGM_TAG_SUFFIX$ALPASIM_PATCH_TAG"
if [ "$IMAGE_CACHE" = 1 ]; then
  ACCT=$(aws sts get-caller-identity --query Account --output text 2>/dev/null)
  ECR_URI="$ACCT.dkr.ecr.$AWS_DEFAULT_REGION.amazonaws.com/$ECR_REPO"
  if [ -n "$ACCT" ] && aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag="$CACHE_TAG" >/dev/null 2>&1 \
      && aws ecr get-login-password | sudo docker login --username AWS --password-stdin "${ECR_URI%%/*}" >/dev/null 2>&1 \
      && timeout 30m sudo docker pull -q "$ECR_URI:$CACHE_TAG" >/dev/null && sudo docker tag "$ECR_URI:$CACHE_TAG" "$LOCAL_IMG"; then
    phase "image cache: hit ($ECR_REPO:$CACHE_TAG)"
  else
    phase "image cache: miss ($ECR_REPO:$CACHE_TAG): compose builds $LOCAL_IMG (its build stops after 60 minutes; pai launch alpasim or pai cache fill --fill image puts it in the cache)"
  fi
fi
run_record image "$LOCAL_IMG"

# The trainer's input reaches the containers, and with IMDS hop limit 2 a container could get the role's credentials.
# The rule is the DOCKER-USER drop of driver_plugin.sh DRIVER_PLUGIN_IMDS_RULE, set before the first container (image
# builds too) and kept until the instance terminates. The host's aws CLI uses the OUTPUT chain, which it does not touch.
IMDS_RULE=(DOCKER-USER -d 169.254.169.254/32 -m comment --comment pai-alpasim-env -j DROP)
# Exits 3 if it reaches IMDS, else 0; python -S reads no site and no .pth files
IMDS_PROBE='import socket, sys
s = socket.socket()
s.settimeout(3)
try:
    r = s.connect_ex(("169.254.169.254", 80))
except OSError:
    r = -1
sys.exit(3 if r == 0 else 0)'
services_up() {   # <compose file>: the IMDS drop and its probe before any service starts, else return 1
  local net="${COMPOSE_PROJECT}_microservices_network" probe="${COMPOSE_PROJECT}-imds-probe" rc
  sudo iptables -C "${IMDS_RULE[@]}" 2>/dev/null || sudo iptables -I "${IMDS_RULE[@]}" \
    || { phase "FAIL: cannot block IMDS for the containers (iptables DOCKER-USER): nothing started"; return 1; }
  ( cd "$WORK/run" && timeout 60m sudo docker compose -p "$COMPOSE_PROJECT" -f "$1" up --no-start --remove-orphans ) \
    > "$WORK/compose.log" 2>&1 \
    || { tail -40 "$WORK/compose.log"; phase "FAIL: docker compose up --no-start (the image build or pull)"; return 1; }
  sudo docker rm -f "$probe" >/dev/null 2>&1
  timeout -k 30s 2m sudo docker run --rm --init --name "$probe" --network "$net" --entrypoint /repo/.venv/bin/python \
    "$LOCAL_IMG" -I -S -c "$IMDS_PROBE" < /dev/null >/dev/null 2>&1
  rc=$?
  sudo docker rm -f "$probe" >/dev/null 2>&1
  case "$rc" in
    0) phase "containers cannot reach IMDS (169.254.169.254) until the instance terminates (checked from $net)" ;;
    3) phase "FAIL: a container still reaches IMDS (169.254.169.254) with the DOCKER-USER drop in place"; return 1 ;;
    *) phase "FAIL: cannot check that the containers are cut off from IMDS (probe container rc=$rc)"; return 1 ;;
  esac
  ( cd "$WORK/run" && timeout 10m sudo docker compose -p "$COMPOSE_PROJECT" -f "$1" up -d ) >> "$WORK/compose.log" 2>&1 \
    || { tail -40 "$WORK/compose.log"; phase "FAIL: docker compose up"; return 1; }
}

# The warm-up runs without plans, and a failed rollout ends its episode without a retry. The last two win over every
# override before them: they keep the bridge network (the compose check rewrites each port) and send no recorded path
# to the driver (D12).
WIZ_ARGS=(deploy=local topology=1gpu driver_source=external_dynamic trafficsim=disabled wizard.run_method=NONE
  wizard.run_mode=SERVER "wizard.runtime_server_port=$RUNTIME_PORT" "wizard.log_dir=$WORK/run"
  runtime.simulation_config.skip_driver_during_force_gt=true runtime.max_rollout_retries=0
  "scenes.local_usdz_dir=$USDZ_ROOT"
  "scenes.clip_ids=[$(printf "'%s'," "${OWN_IDS[@]}" | sed 's/,$//')]" ${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"} "$CAMS_ARG"
  "services.renderer.image='$NUREC_RUN_IMAGE'"
  wizard.debug_flags.use_localhost=false runtime.simulation_config.send_recording_ground_truth=false)
phase "wizard: ${WIZ_ARGS[*]}"
sudo -E env PATH="$PATH" timeout 20m "$HOME/.local/bin/uv" run alpasim_wizard "${WIZ_ARGS[@]}" > "$WORK/wizard.log" 2>&1 \
  && [ -f "$WORK/run/docker-compose.yaml" ] || { tail -40 "$WORK/wizard.log"; phase "FAIL: the wizard wrote no docker-compose.yaml"; exit 1; }
# Ports on 127.0.0.1, no host namespace, and read-only mounts of the scenes and of src/ (the server imports
# alpasim_grpc from it). AlpaSim's venv has PyYAML.
COMPOSE="$WORK/run/docker-compose.loopback.yaml"
"$HOME/.local/bin/uv" run --no-sync python -I "$PREP" compose "$WORK/run/docker-compose.yaml" "$COMPOSE" "$RUNTIME_PORT" "$USDZ_ROOT" "$PWD/src" \
  || { COMPOSE=""; phase "FAIL: the compose check above"; exit 1; }
phase "services: docker compose up (the image build runs first on a cache miss)"
services_up "$COMPOSE" || exit 1
GATEWAY=$(sudo docker network inspect "${COMPOSE_PROJECT}_microservices_network" --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}' 2>/dev/null)
[[ "$GATEWAY" =~ ^(10\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])|192\.168)\.[0-9]{1,3}\.[0-9]{1,3}$ ]] \
  || { phase "FAIL: no private gateway address of the compose bridge network (got '$GATEWAY')"; exit 1; }

# The SSM port forward needs no inbound rule. The instance ID comes from `pai runs list`, as run.json exists only at
# the end.
FORWARD="aws ssm start-session --target <instance-id> --document-name AWS-StartPortForwardingSession --parameters portNumber=$ENV_PORT,localPortNumber=$ENV_PORT --region ${AWS_DEFAULT_REGION:-<region>}"
STOP_AT=(--stop-at "$(( GUARD_END - 600 ))")
phase "environment: the driver on $GATEWAY, the API on 127.0.0.1:$ENV_PORT (waiting for the AlpaSim runtime)"
"$HOME/.local/bin/uv" run --no-sync python -I "$ENV_DIR/alpasim_env/server.py" --runtime "127.0.0.1:$RUNTIME_PORT" \
  --bind "$GATEWAY" --port "$ENV_PORT" --scenes "$WORK/scenes.json" --episodes "$EPISODES" \
  --idle-minutes "$IDLE_MINUTES" --max-episodes "$MAX_EPISODES" ${TERMS[@]+"${TERMS[@]}"} ${STOP_AT[@]+"${STOP_AT[@]}"} \
  > "$WORK/server.log" 2>&1 &
SERVER_PID=$!
( while sleep 60; do aws s3 cp "$WORK/server.log" "$S3/server.log" --quiet; aws s3 cp "$EPISODES" "$S3/episodes.jsonl" --quiet; done ) &
LOOP_PID=$!
READY=0
while kill -0 "$SERVER_PID" 2>/dev/null; do
  if grep -q '^ready: ' "$WORK/server.log" 2>/dev/null; then READY=1; break; fi
  sleep 5
done
if [ "$READY" = 1 ]; then
  env_json ready
  phase "READY: $(grep -m1 '^ready: ' "$WORK/server.log")"
  phase "port forward (the operator's terminal; the instance ID: instance_id of pai runs list alpasim-env --json, relaunched_as after a Spot relaunch): $FORWARD"
  phase "then: Env($ENV_PORT) of scripts/alpasim_env/client.py; idle stop after $IDLE_MINUTES min without a request, at most $MAX_EPISODES episodes"
fi
wait "$SERVER_PID"; RC=$?
SERVER_PID=""
kill "$LOOP_PID" 2>/dev/null; LOOP_PID=""
STOP=$(sed -n 's/^stopped: \([a-z]*\) .*/\1/p' "$WORK/server.log" | tail -1)
N=$(grep -c . "$EPISODES" 2>/dev/null); N="${N:-0}"

phase "collect results"
aws s3 cp "$WORK/server.log" "$S3/server.log" --quiet || true
if aws s3 cp "$EPISODES" "$S3/episodes.jsonl" --quiet --content-type application/x-ndjson; then
  run_record output "$S3/episodes.jsonl" episodes "sha256:$(sha256sum "$EPISODES" | cut -c1-64)"
fi
# The containers write txt-logs/: stop them first, so that it does not change between the link check and the sync
services_down
if [ -z "$(run_containers)" ] && [ ! -L "$WORK/run/txt-logs" ]; then
  aws s3 sync "$WORK/run/txt-logs" "$S3/txt-logs/" --quiet --no-follow-symlinks 2>/dev/null || true
else
  phase "WARNING: txt-logs/ not uploaded (a container of the run remains, or it is a link)"
fi
run_record param stop "${STOP:-none}"; run_record param episodes "$N"
env_json ended "${STOP:-none}"
if [ "$READY" = 1 ] && [ "$RC" = 0 ] && [ -n "$STOP" ]; then
  phase "SUCCESS: the environment ended ($STOP) after $N episode(s)"
else
  tail -20 "$WORK/server.log"
  phase "FAIL: the environment server ended with rc=$RC before or without its stop (server.log, txt-logs/)"
  exit 1
fi
# the trap stops the services, does the last log sync and the shutdown
