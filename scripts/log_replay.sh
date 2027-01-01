#!/bin/bash
# =============================================================================
# log_replay.sh: AlpaSim log replay (EGO=logged) and the logged frames (RENDERER=recorded). run_alpasim.sh sources it.
#   docs/design/safety-evidence.md D3: the ego vehicle follows the logged path (physics, trafficsim and controller
#   are skipped, and the whole run is force-GT). The driver is called at every step, and AlpaSim's scorer compares its
#   plan with the logged future (min_ade and others).
#   D4: RENDERER=recorded shows the driver the logged camera frames instead of NuRec (see "Logged frames" below).
#
#   log_replay_validate      checks the values and their combinations (the same rules as
#                            stacks/sfn_runner/stages.py log_replay_errors; a test compares them) and the WIZ_EXTRA of
#                            RENDERER=recorded (recorded_wiz_extra_check)
#   log_replay_start         the rollout start of a driver that needs ego history (LOGGED_HISTORY_DRIVERS) when the
#                            launch gives none (START_OFFSET_US or SCENE_START_US = LOGGED_HISTORY_US)
#   log_replay_wizard_args   LOG_REPLAY_ARGS (wizard overrides; run_alpasim.sh adds them after WIZ_EXTRA)
#   recorded_source <usdz> <dir>   gets the frame source and the NCore venv (before the clone)
#   recorded_wizard_args           RECORDED_ARGS (the cache overrides; added last)
#   recorded_swap <c1> <c2> / recorded_check <c2> <json>   the swap, and the check that the logged pass has no NRE
#                                                          frame
# =============================================================================
type phase >/dev/null 2>&1 || phase() { echo "[log-replay] $*"; }

# The force-GT duration (µs) is longer than any drive. The log length ends the rollout (unbound_rollout.py), so the
# value does not come from WIZ_EXTRA. It is below 2^31, so an int32 field does not overflow (a drive longer than
# about 33 minutes goes back to the closed loop at the end).
FORCE_GT_DURATION_US=2000000000
# The drivers that need ego poses over 1.5 s before their first plan (AlpaSim's driver alpamayo_base.py
# _validate_ego_history_span), each with the earliest rollout start (µs after the recording's first pose) that gives
# them, with a margin. The driver is called from the rollout start, and its first plan comes when its frames are in
# (0.3 s for four 10 Hz frames, 0.9 s for alpamayo1_5_1cam). The patch alpasim-0fceec9e-logged-history.patch seeds
# the recorded poses from before the start (ego_history_us), but not from before the recording. Alpamayo 2 Edge
# waits for 2.3 s of frames, more than its 1.9 s. The same as LOGGED_HISTORY_DRIVERS in stages.py.
LOGGED_HISTORY_DRIVERS="alpamayo1:1400000 alpamayo1_5:1400000 alpamayo1_5_cfg_guidance:1400000 alpamayo1_5_1cam:800000 alpamayo2:1400000"
# The recorded poses before the start that seed the history, and the start of a launch that gives none
LOGGED_HISTORY_US=2000000
LOGGED_HISTORY_PATCH_NAME=alpasim-0fceec9e-logged-history.patch

logged_history_min() {   # <driver> -> its earliest start; false for a driver that needs no history
  local x
  for x in $LOGGED_HISTORY_DRIVERS; do [ "${x%%:*}" = "$1" ] && { echo "${x#*:}"; return 0; }; done
  return 1
}

log_replay_validate() {
  local min key start
  case "${EGO:-closed}" in closed|logged) ;; *) phase "FAIL: EGO must be closed or logged (got '${EGO:-}')"; return 1 ;; esac
  if [ "${EGO:-closed}" = logged ] && [ "${TRAFFIC:-replay}" != replay ]; then
    phase "FAIL: EGO=logged replays the log: TRAFFIC=${TRAFFIC} needs the closed loop (trafficsim is skipped)"; return 1
  fi
  if [ "${EGO:-closed}" = logged ] && min=$(logged_history_min "${DRIVER:-vavam}"); then
    if [ -n "${SCENE_USDZ:-}${NUREC_RUN:-}" ]; then key=START_OFFSET_US; start="${START_OFFSET_US:-}"
    elif [ -n "${SCENE_UUID:-}" ] && [ -z "${SUITE:-}" ]; then key=SCENE_START_US; start="${SCENE_START_US:-}"
    else
      phase "FAIL: EGO=logged with DRIVER=$DRIVER needs a scene of your own or one NVIDIA scene with SCENE_UUID: the runner starts it $LOGGED_HISTORY_US us after its first pose, for the driver's 1.5 s of ego poses"
      return 1
    fi
    if [ -n "$start" ] && [ "$start" != 0 ] && [ "$start" -lt "$min" ]; then
      phase "FAIL: EGO=logged with DRIVER=$DRIVER: $key=$start leaves the driver less than its 1.5 s of ego poses: give at least $min, or no start ($LOGGED_HISTORY_US)"
      return 1
    fi
  fi
  recorded_validate
}

log_replay_start() {
  [ "${EGO:-closed}" = logged ] && logged_history_min "${DRIVER:-vavam}" >/dev/null || return 0
  if [ -n "${SCENE_USDZ:-}${NUREC_RUN:-}" ]; then
    [ -z "${START_OFFSET_US:-}" ] || [ "$START_OFFSET_US" = 0 ] || return 0
    START_OFFSET_US=$LOGGED_HISTORY_US
  else
    [ -z "${SCENE_START_US:-}" ] || [ "$SCENE_START_US" = 0 ] || return 0
    SCENE_START_US=$LOGGED_HISTORY_US
  fi
  phase "log replay: DRIVER=$DRIVER needs 1.5 s of ego poses before its first plan: the rollout starts $LOGGED_HISTORY_US us after the recording's first pose"
}

log_replay_wizard_args() {
  LOG_REPLAY_ARGS=()
  [ "${EGO:-closed}" = logged ] || return 0
  # remove_preengagement_timesteps=false: the default drops the force-GT steps from the metrics (here every step is
  # force-GT).
  LOG_REPLAY_ARGS=(++runtime.endpoints.physics.skip=true ++runtime.endpoints.trafficsim.skip=true
    ++runtime.endpoints.controller.skip=true ++runtime.simulation_config.physics_update_mode=NONE
    "++runtime.simulation_config.force_gt_duration_us=$FORCE_GT_DURATION_US"
    ++runtime.simulation_config.skip_driver_during_force_gt=false
    ++eval.aggregation_modifiers.remove_preengagement_timesteps=false)
  # The recorded poses before the start as the driver's history (the patched tree of LOGGED_HISTORY_PATCH_NAME)
  if logged_history_min "${DRIVER:-vavam}" >/dev/null; then
    LOG_REPLAY_ARGS+=("++runtime.simulation_config.ego_history_us=$LOGGED_HISTORY_US")
  fi
}

# --- Logged frames (RENDERER=recorded, EGO=logged only; D4) -----------------------------------------------------------
# One launch runs twice. The NuRec pass fills the force-GT frame cache (in that pass's log dir, on this instance only)
# with NuRec frames at the runtime's own trigger times. recorded_frames.py then replaces each frame with the logged
# frame, and the logged pass reads that cache with the same arguments. AlpaSim runs from the patched tree
# (runtime_context.py: with render_bundling=NONE, the cache works while the driver is still called).
# Drivers: only Alpamayo (1) and (1.5), which match the logged cameras. VaVAM renders virtual cameras that the log
# does not have, and the camera settings of Alpamayo 2 are not checked. The same as RECORDED_DRIVERS in stages.py.
RECORDED_DRIVERS="alpamayo1 alpamayo1_5 alpamayo1_5_cfg_guidance alpamayo1_5_1cam"
# The USDZ of launch nurec in its run folder runs/stage=nurec/dt=<dt>/run_id=<ULID>/
# (the same as NUREC_USDZ and run_in in stages.py, which also checks that the dt is the ID's date). repackaged/ holds
# scenes with swapped assets, so it is refused.
RECORDED_USDZ_RE='^s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/(runs/stage=nurec/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/run_id=([0-7][0-9a-hjkmnp-tv-z]{25})/)output/(.+/)?(artifacts|usd-out)/last\.usdz$'
# The WIZ_EXTRA that RENDERER=recorded accepts: only what launch alpasim-batch writes. No override can reach the
# cameras, the renderer command or the cache settings. The start of a NuRec scene of this pipeline is
# START_OFFSET_US: own_scene.sh blocks a start override.
RECORDED_WIZ_EXTRA_RE='^(runtime\.simulation_config\.n_rollouts=[1-9][0-9]{0,3}|eval\.parse_unstructured_debug_info=false)$'

recorded_validate() {
  case "${RENDERER:-nurec}" in nurec|recorded) ;; *) phase "FAIL: RENDERER must be nurec or recorded (got '${RENDERER:-}')"; return 1 ;; esac
  [ "${RENDERER:-nurec}" = recorded ] || return 0
  [ "${EGO:-closed}" = logged ] \
    || { phase "FAIL: RENDERER=recorded needs EGO=logged (logged frames exist only along the logged path)"; return 1; }
  [[ " $RECORDED_DRIVERS " == *" ${DRIVER:-vavam} "* ]] \
    || { phase "FAIL: RENDERER=recorded needs an Alpamayo (1, 1.5) driver ($RECORDED_DRIVERS), got DRIVER=${DRIVER:-vavam}"; return 1; }
  if [ -n "${SCENE_USDZ:-}" ]; then
    [[ "$SCENE_USDZ" =~ $RECORDED_USDZ_RE ]] \
      || { phase "FAIL: RENDERER=recorded needs the scene of a nurec run (<its run folder>output/…/last.usdz, not repackaged/)"; return 1; }
  elif [ -z "${NUREC_RUN:-}" ]; then
    phase "FAIL: RENDERER=recorded needs the scene of a nurec run (NUREC_RUN=<run-id>)"; return 1
  fi
  [ -z "${ASSET_SWAP:-}${EXCLUDE_OBJECTS:-}" ] \
    || { phase "FAIL: RENDERER=recorded shows the logged scene: no ASSET_SWAP / EXCLUDE_OBJECTS"; return 1; }
  [ -z "${DRIVER_PLUGIN:-}${DRIVER_PLUGIN_SHA256:-}${DRIVER_PLUGIN_REQUIREMENTS_SHA256:-}${DRIVER_WEIGHTS:-}${DRIVER_WEIGHTS_SHA256:-}${DRIVER_DATA:-}${DRIVER_DATA_SHA256:-}" ] \
    || { phase "FAIL: RENDERER=recorded runs the built-in Alpamayo drivers only (no DRIVER_PLUGIN)"; return 1; }
  recorded_wiz_extra_check
}

recorded_wiz_extra_check() {
  local x wx
  [ "${RENDERER:-nurec}" = recorded ] || return 0
  IFS=';' read -ra wx <<< "${WIZ_EXTRA:-}"
  for x in ${wx[@]+"${wx[@]}"}; do
    [[ "$x" =~ $RECORDED_WIZ_EXTRA_RE ]] \
      || { phase "FAIL: RENDERER=recorded takes no WIZ_EXTRA '$x' (only runtime.simulation_config.n_rollouts=<n> and eval.parse_unstructured_debug_info=false)"; return 1; }
  done
  return 0
}

# Get the frame source (before the clone): the source that the run.json of the scene's nurec run names (in the run
# folder of the USDZ). This is an untrusted claim: recorded_frames.py source accepts only an NCore clip from HF or a
# listing of datasets/ or ncore/ in the same bucket.
# For a dataset, the script gets only the keys of the listing, and only when the ETag matches the listing (S3
# If-Match). The source becomes an input in run.json (the record of dataset copies).
# RENDERER=omnidreams on a scene from your drives (alpasim_renderer.sh renderer_own_scene) reads its first frame the
# same way and adds the pins of its converter to the venv (<more pinned versions>).
recorded_source() {   # <SCENE_USDZ> <work dir> [more pinned versions…]
  local dir="$2" rid folder kind id uri rev tag key etag size rel pillow
  : "${PIN_NCORE_VENV_PIP:?pins.env not loaded (the runner loads it before sourcing log_replay.sh)}"
  [[ "$1" =~ $RECORDED_USDZ_RE ]] || { phase "FAIL: RENDERER=recorded: $1 is not the scene of a nurec run"; return 1; }
  folder="${BASH_REMATCH[1]}"; rid="${BASH_REMATCH[2]}"; RECORDED_DIR="$dir"
  rm -rf "$dir"; mkdir -p "$dir/clip" "$dir/tools"
  aws s3 cp "s3://$BUCKET/code/scripts/recorded_frames.py" "$dir/tools/recorded_frames.py" --quiet \
    && aws s3 cp "s3://$BUCKET/code/scripts/ncore_clip.sh" "$dir/tools/ncore_clip.sh" --quiet \
    && aws s3 cp "s3://$BUCKET/code/scripts/transfer_ncore/" "$dir/tools/transfer_ncore/" --recursive --quiet \
    && . "$dir/tools/ncore_clip.sh" \
    || { phase "FAIL: cannot load recorded_frames.py / ncore_clip.sh / transfer_ncore/ (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  aws s3 cp "s3://$BUCKET/${folder}run.json" "$dir/nurec-run.json" --quiet \
    || { phase "FAIL: no s3://$BUCKET/${folder}run.json: the frame source of the scene is unknown"; return 1; }
  python3 -I "$dir/tools/recorded_frames.py" source "$dir/nurec-run.json" --bucket "$BUCKET" --run-id "$rid" \
    --out "$dir/source.json" > "$dir/source.tsv" \
    || { phase "FAIL: NuRec run $rid has no frame source this runner accepts (above)"; return 1; }
  IFS=$'\t' read -r kind id uri rev < "$dir/source.tsv"
  if [ "$kind" = clip ]; then
    ncore_clip_hf "$id" "$rev" "$dir/clip" || return 1
  else
    phase "recorded frames: fetching the objects of $uri that NuRec listed, by ETag"
    while IFS=$'\t' read -r tag key etag size rel; do
      [ "$tag" = object ] || continue
      mkdir -p "$(dirname "$dir/clip/$rel")" \
        && aws s3api get-object --bucket "$BUCKET" --key "$key" --if-match "\"$etag\"" "$dir/clip/$rel" > /dev/null \
        || { phase "FAIL: s3://$BUCKET/$key is missing or changed since NuRec listed it (ETag $etag)"; return 1; }
    done < "$dir/source.tsv"
    python3 -I "$dir/tools/recorded_frames.py" fetched "$dir/source.json" "$dir/clip" \
      || { phase "FAIL: the objects of $uri differ from NuRec's listing (above)"; return 1; }
    run_record input "$uri" dataset
  fi
  # Pillow at the version pinned for the NCore venv (PIN_NCORE_VENV_PIP)
  pillow=$(grep -o 'pillow==[^ ]*' <<< "$PIN_NCORE_VENV_PIP") || { phase "FAIL: no pillow in PIN_NCORE_VENV_PIP"; return 1; }
  ncore_venv "$dir/venv" "$pillow" "${@:3}" || return 1
  phase "recorded frames: source $kind $id"
}

recorded_wizard_args() {
  # NONE = one render_rgb per camera. The driver gets no renderer payload, so its input is the same when the frames
  # come from the cache.
  RECORDED_ARGS=(++runtime.simulation_config.render_bundling=NONE ++runtime.simulation_config.force_gt_frame_cache.enabled=true
    ++runtime.simulation_config.force_gt_frame_cache.cache_dir=/mnt/log_dir/force_gt_frame_cache)
}

recorded_swap() {   # <cache of the NuRec pass> <cache of the logged pass>
  local out
  phase "recorded frames: replacing the cached NuRec frames with the logged frames"
  out=$("$NCORE_PY" -I "$RECORDED_DIR/tools/recorded_frames.py" swap --nurec-cache "$1" --out-cache "$2" \
    --ncore-dir "$RECORDED_DIR/clip" --ncore-lib "$RECORDED_DIR/tools/transfer_ncore" --source "$RECORDED_DIR/source.json" \
    --index "$RECORDED_DIR/index.json") || { phase "FAIL: recorded frames: the swap stopped (above)"; return 1; }
  phase "recorded frames: $out"
}

recorded_check() {   # <cache of the logged pass> <recorded-frames.json>
  local out rc n m
  out=$(python3 -I "$RECORDED_DIR/tools/recorded_frames.py" check --out-cache "$1" --index "$RECORDED_DIR/index.json" \
    --out "$2"); rc=$?
  n=$(sed -n 's/^recorded_frames=\([0-9]*\) .*/\1/p' <<< "$out"); m=$(sed -n 's/.* nre_frames=\([0-9]*\).*/\1/p' <<< "$out")
  # The evidence of the logged pass. The batch uses only a launch with nre_frames=0 and recorded_frames > 0.
  run_record param recorded_frames "${n:-0}"; run_record param nre_frames "${m:-unknown}"
  phase "recorded frames: ${out:-the check stopped (above)}"
  [ "$rc" = 0 ]
}
