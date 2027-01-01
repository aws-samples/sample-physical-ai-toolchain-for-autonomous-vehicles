#!/bin/bash
# =============================================================================
# alpasim_renderer.sh: the OmniDreams world-model renderer of AlpaSim (RENDERER=omnidreams). run_alpasim.sh sources it
#   for that renderer only. The Cosmos guardrails run between AlpaSim and the FlashDreams server and fail closed. NuRec
#   stays the renderer of validation scores (docs/design/generative-simulation.md D2-D14).
# =============================================================================
type phase >/dev/null 2>&1 || phase() { echo "[renderer] $*"; }
type run_record >/dev/null 2>&1 || run_record() { :; }

RENDERER_DRIVER=vavam   # the default of every AlpaSim run
RENDERER_DRIVERS="vavam alpamayo1_5_1cam alpamayo2_edge_1cam"
# Alpamayo 2 Edge on 30 Hz frames: every third frame gives the 10 Hz of its rig. This warm-up (5*33_333 + 9*266_664, the
# form of AlpaSim's timing check) gives the 77 frames of its first plan; the 8-frame chunking's 2_033_313 gives 61 (D35)
RENDERER_A2E_SUBSAMPLE=3 RENDERER_A2E_FORCE_GT_US=2566641
RENDERER_SUITES="public_2601_video_model public_2604"   # in the order that check.py pins a scene to its row
# MiB as nvidia-smi reports it (one 96 GB RTX PRO 6000: 97887)
RENDERER_MIN_MIB=80000 RENDERER_SHARED_MIB=90000
# Refused keys, by what to do instead: the same keys as stages.py OMNIDREAMS_REFUSED_WHY
RENDERER_REFUSED_EDIT="ASSET_SWAP EXCLUDE_OBJECTS NAV_TEXT OPENSCENARIO OPENSCENARIO_TRACKS"
RENDERER_REFUSED_DRIVER="ALPAGYM_RUN"
# Refused WIZ_EXTRA keys, as globs (stages.py OMNIDREAMS_WIZ_EXTRA_REFUSED): the runner sets them. An external renderer
# would get sessions without the guardrail, and a session starts from the scene's first frames. The one taken key cuts
# a SUITE (OMNIDREAMS_WIZ_EXTRA_TAKEN).
RENDERER_WIZ_REFUSED=(cameras chunking scenes 'scenes.*' 'services.renderer*' 'wizard.external_services*' runtime
  runtime.simulation_config 'runtime.simulation_config.cameras*' runtime.simulation_config.start_time_offset_us
  runtime.simulation_config.planner_delay_us runtime.simulation_config.assert_zero_decision_delay
  runtime.simulation_config.control_timestep_us runtime.simulation_config.force_gt_duration_us
  runtime.renderer.video_model_config runtime.renderer.video_model_config.fps
  runtime.renderer.video_model_config.first_chunk_frames runtime.renderer.video_model_config.chunk_frames)
RENDERER_WIZ_TAKEN=scenes.limit_to_first_n
# As stages.py WORLD_MODEL_PROMPT_KEY, WORLD_MODEL_NEGATIVE_KEY and HYDRA_UNQUOTED_SYNTAX (D48)
RENDERER_PROMPT_KEY=runtime.renderer.video_model_config.text_prompt_positive
RENDERER_PROMPT_NEGATIVE=runtime.renderer.video_model_config.text_prompt_negative
RENDERER_HYDRA_SYNTAX=",'\"!&()={}[]#~\`<>^;"
RENDERER_PROMPT_ARGS=()
# The first start loads the models and JIT-builds the map renderer: the proxy waits this long for the server, the
# runtime a little longer for the proxy
RENDERER_START_S=1800 RENDERER_STARTUP_TIMEOUT_S=2100
# Minutes: timeouts and typical times of the downloads (about 21 GB) and the image build, the steps before the wizard,
# and the least for the wizard. The check before the downloads uses the typical times, so a cold first run starts. The
# billing guard is 60 min longer for this renderer (stages.py OMNIDREAMS_GUARD_EXTRA_MIN, D9)
RENDERER_FETCH_MIN=45 RENDERER_BUILD_MIN=60 RENDERER_FETCH_TYPICAL_MIN=20 RENDERER_BUILD_TYPICAL_MIN=30
RENDERER_PREWIZARD_MIN=20 RENDERER_ROLLOUT_MIN=$(( RENDERER_STARTUP_TIMEOUT_S / 60 + 20 ))
# The FlashDreams folders that the renderer never runs and that the checkout leaves out, also as git objects (their
# licence: THIRD_PARTY_LICENSES.md). The pyproject.toml of integrations_v2/hy_worldplay stays, for the uv sync
# --locked of the workspace
RENDERER_LEFT_OUT="integrations_v2/hy_worldplay/impl integrations_v2/hy_worldplay/tests"
RENDERER_HOME="${RENDERER_HOME:-/home/ubuntu/pai-omnidreams}"   # renderer-only: checkouts, image context, weights (D7)
RENDERER_CODE="${RENDERER_CODE:-/opt/pai-omnidreams}"
RENDERER_SCENE_DIR="${RENDERER_SCENE_DIR:-/home/ubuntu/pai-omnidreams-scene}"   # a scene from your drives: its frame source
# also names scripts/alpasim_prompts/<name>.txt (D48); sim_auto.sh sets its own
RENDERER_NAME=omnidreams
# The model frame ("<W>x<H>") and control step (us) for scene.py; empty: OmniDreams' 1280x704 and 8 frames
# (sim_auto.sh sets Sim-Auto's, D44)
RENDERER_MODEL_FRAME="" RENDERER_CONTROL_STEP_US=""
RENDERER_CAMERA=camera_front_wide_120fov   # the one camera (check.py, scene.py CAMERA)
RENDERER_SCENE_RECORD=""   # the converter's record (renderer-scene.json; KEEP_STEPS gives it to rollout_steps.py)
RENDERER_SCENE_PROXY=""    # the converter's camera files for the proxy (--scene-camera), mounted read-only (D33)
RENDERER_SCENE_MOUNT=/pai/scene
RENDERER_UPSTREAM_PORT=50051   # the FlashDreams server on the container's loopback (only the proxy reaches it)
RENDERER_IMAGE_NAME=pai-omnidreams-renderer   # local only: never tagged for or pushed to a registry (D5)
OMNIDREAMS_IMAGE=""
RENDERER_ARGS=()
RENDERER_COMMAND=()
RENDERER_SCENE_ARGS=()

renderer_refused() {   # <what to do instead> <key>…: FAIL when one of the keys is set
  local why="$1" k bad=""
  shift
  for k in "$@"; do [ -z "${!k:-}" ] || bad+="${bad:+, }$k"; done
  [ -z "$bad" ] || { phase "FAIL: RENDERER=omnidreams takes no $bad: $why"; return 1; }
}

# The same rules as stages.py renderer_errors and WIZ_EXTRA_REFUSED (tests/test_alpasim_traffic.py runs both on the
# same inputs). Empty values are defaults that run_alpasim.sh sets.
renderer_validate() {
  local k p x wx
  # a plugin names its own driver config; the dry-run check holds it to the one camera (D32)
  [ -n "${DRIVER_PLUGIN:-}" ] || case " $RENDERER_DRIVERS " in *" ${DRIVER:-$RENDERER_DRIVER} "*) ;; *)
    phase "FAIL: RENDERER=omnidreams drives ${RENDERER_DRIVERS// / or } or a driver plugin on its one camera, not DRIVER=$DRIVER: give one of them, or no DRIVER for $RENDERER_DRIVER"
    return 1 ;;
  esac
  [ -z "${SUITE:-}" ] || case " $RENDERER_SUITES " in *" $SUITE "*) ;; *)
    phase "FAIL: RENDERER=omnidreams runs the scenes of ${RENDERER_SUITES// / or }, not SUITE=$SUITE: give one of them, SCENE_IDS of their scenes, or no scene for the preset's"
    return 1 ;;
  esac
  # an NVIDIA scene's first frame is fixed in its artifact; renderer_own_scene cuts one of yours (D28)
  [ -z "${START_OFFSET_US:-}" ] || [ -n "${NUREC_RUN:-}${SCENE_USDZ:-}" ] \
    || { phase "FAIL: RENDERER=omnidreams starts an NVIDIA scene from its first frame: drop START_OFFSET_US, or give a scene from your drives (NUREC_RUN)"; return 1; }
  # shellcheck disable=SC2086  # one key per word
  { renderer_refused "scene edits and OpenSCENARIO change NuRec scenes: run them with RENDERER=nurec" $RENDERER_REFUSED_EDIT \
    && renderer_refused "AlpaGym weights run with RENDERER=nurec: give DRIVER=vavam or alpamayo1_5_1cam, or a driver plugin" \
      $RENDERER_REFUSED_DRIVER; } || return 1
  [ "${EGO:-closed}" = closed ] \
    || { phase "FAIL: RENDERER=omnidreams takes no EGO=$EGO: the logged path runs with RENDERER=nurec or recorded"; return 1; }
  [ "${HARMONIZER:-0}" = 0 ] \
    || { phase "FAIL: RENDERER=omnidreams takes no HARMONIZER=$HARMONIZER: the Harmonizer post-processes NuRec frames: drop it"; return 1; }
  [ "${SCENE_EDIT:-0}" = 0 ] \
    || { phase "FAIL: RENDERER=omnidreams takes no SCENE_EDIT=$SCENE_EDIT: scene edits run with RENDERER=nurec"; return 1; }
  [[ "${PLANNER_DELAY_MS:-0}" =~ ^0+$ ]] \
    || { phase "FAIL: RENDERER=omnidreams takes no PLANNER_DELAY_MS=$PLANNER_DELAY_MS: AlpaSim's video-model deploy asserts a zero decision delay: drop it"; return 1; }
  # no launch path passes it: renderer_gpu_check places the renderer and the driver
  [ "${TOPOLOGY:-1gpu}" = 1gpu ] \
    || { phase "FAIL: RENDERER=omnidreams takes no TOPOLOGY=$TOPOLOGY: the runner places the renderer and the driver itself: drop it"; return 1; }
  # as stages.py validate_for: alpasim_block_imds makes no IMDS drop on Batch
  [ -z "${AWS_BATCH_JOB_ID:-}" ] \
    || { phase "FAIL: RENDERER=omnidreams runs on BACKEND=ec2 (the default) only: the IMDS drop of its containers is made on EC2 runs"; return 1; }
  IFS=';' read -ra wx <<< "${WIZ_EXTRA:-}"
  for x in ${wx[@]+"${wx[@]}"}; do
    k="${x#"${x%%[!+~ ]*}"}"; k="${k%%[=@ ]*}"   # the Hydra key, as wizard_choices of run_alpasim.sh
    [ "$k" = "$RENDERER_WIZ_TAKEN" ] && continue
    renderer_prompt_rules "$x" "$k" || return 1
    # a scene from your drives: the guardrail proxy takes the session's camera only as the converter wrote it (D33)
    [[ -z "${NUREC_RUN:-}${SCENE_USDZ:-}" || "$k" != runtime.extra_cameras* ]] || {
      phase "FAIL: RENDERER=omnidreams on a scene from your drives: the converter sets the one camera at the scene camera's own size, which the guardrail proxy checks: drop WIZ_EXTRA '$x'"
      return 1; }
    for p in "${RENDERER_WIZ_REFUSED[@]}"; do
      # shellcheck disable=SC2053  # $p is a glob pattern
      [[ "$k" != $p ]] || {
        phase "FAIL: RENDERER=omnidreams: the runner sets the camera, the rollout start, the chunking and its control step, the zero decision delay, the scenes and the one renderer with its guardrail: drop WIZ_EXTRA '$x' (choose the scenes with SCENE_IDS or SUITE, and cut a SUITE with scenes.limit_to_first_n=<n>)"
        return 1; }
    done
    case "$k" in
      # the keys of wizard_choices (stages.py WIZ_EXTRA_REFUSED), so that this check stands alone too
      deploy|runtime.renderer|runtime.renderer.kind|wizard|wizard.debug_flags|wizard.debug_flags.*|wizard.run_mode|trafficsim|trafficsim.model|runtime.endpoints|runtime.endpoints.trafficsim|runtime.endpoints.trafficsim.skip)
        phase "FAIL: RENDERER=omnidreams: WIZ_EXTRA '$x' changes the renderer, the traffic or the host's exposure: drop it (TRAFFIC chooses the traffic)"
        return 1 ;;
    esac
  done
  # a warning, not a refusal: KEEP_STEPS=1 works (record_rollout_steps)
  [ "${KEEP_STEPS:-0}" != 1 ] \
    || phase "WARNING: KEEP_STEPS=1: steps/ holds generated frames and stays in the run folder only: pai flywheel mine leaves world-model launches out, so the Policy export never takes them"
  # Alpamayo (1.5) is tested with NuRec on the type below (stages.py DRIVER_TYPES), but the renderer needs Blackwell or
  # Hopper: a warning. Alpamayo 2 Edge's tested types include g7e.
  [ "${DRIVER:-$RENDERER_DRIVER}" != alpamayo1_5_1cam ] || [ -n "${DRIVER_PLUGIN:-}" ] \
    || phase "WARNING: DRIVER=$DRIVER runs on its tested type, g6e.12xlarge, with NuRec; this renderer runs it as a test (the default is DRIVER=vavam)"
  return 0
}

# The same rules as stages.py world_model_prompt_errors: refuse only what stops the run on the instance or changes
# nothing
renderer_prompt_rules() {   # <WIZ_EXTRA item> <its Hydra key>
  local x="$1" k="$2" pre v q="" text c i syntax=""
  if [ "$k" = "$RENDERER_PROMPT_NEGATIVE" ]; then
    phase "FAIL: RENDERER=$RENDERER_NAME: the runner refuses text_prompt_negative (WIZ_EXTRA '$x'): drop it"
    return 1
  fi
  [ "$k" = "$RENDERER_PROMPT_KEY" ] || return 0
  pre="${x%%[!+~ ]*}"; pre="${pre// /}"
  v=""; [[ "$x" != *=* ]] || v="${x#*=}"
  v="${v#"${v%%[! ]*}"}"   # Hydra takes spaces before a quoted value but not after it
  [[ "${v:0:1}" != [\"\'] ]] || q="${v:0:1}"
  if [ -n "$q" ]; then
    # A '\' escapes the quote after it, so one before the closing quote leaves the value open
    if [ "${#v}" -lt 2 ] || [ "${v:${#v}-1}" != "$q" ] || [[ "${v:1:${#v}-2}" == *"$q"* ]] \
      || [[ "${v:1:${#v}-2}" == *\\* ]]; then
      phase "FAIL: RENDERER=$RENDERER_NAME: Hydra stops on the instance on the quoted prompt of WIZ_EXTRA '$x': give the text in one pair of $q, with no other $q and no '\\' in it and nothing after it. A ';' separates the WIZ_EXTRA items, so the text cannot hold one"
      return 1
    fi
    text="${v:1:${#v}-2}"
  else
    text="${v%"${v##*[! ]}"}"
    for ((i = 0; i < ${#RENDERER_HYDRA_SYNTAX}; i++)); do
      c="${RENDERER_HYDRA_SYNTAX:i:1}"; [[ "$v" != *"$c"* ]] || syntax+="$c"
    done
  fi
  # An unquoted null is no value in Hydra, which the dry-run check refuses after the image build
  if [[ "$pre" == *"~"* ]] || [ -z "${text// /}" ] || { [ -z "$q" ] && [[ "$text" == [Nn][Uu][Ll][Ll] ]]; }; then
    phase "FAIL: RENDERER=$RENDERER_NAME: WIZ_EXTRA '$x' leaves the session without a positive prompt, which the guardrail proxy refuses: give a text, or drop it for scripts/alpasim_prompts/$RENDERER_NAME.txt"
  elif [ "$pre" = + ]; then
    phase "FAIL: RENDERER=$RENDERER_NAME: the runner adds the prompt key with ++ before WIZ_EXTRA, so Hydra refuses the '+' of WIZ_EXTRA '$x': drop the '+'"
  elif [[ "$v" == *'${'* ]]; then
    phase "FAIL: RENDERER=$RENDERER_NAME: Hydra reads '\${' in WIZ_EXTRA '$x' as an interpolation, also in quotes: drop the '\${' from the text"
  elif [ -n "$syntax" ]; then
    phase "FAIL: RENDERER=$RENDERER_NAME: Hydra reads $syntax in the unquoted prompt of WIZ_EXTRA '$x' as syntax (a ',' makes a sweep), and the wizard would stop after the image build: give the text in double quotes, $k=\"<text>\""
  else
    return 0
  fi
  return 1
}

renderer_code() {
  local f
  mkdir -p "$RENDERER_CODE" || return 1
  for f in omnidreams_renderer/Dockerfile omnidreams_renderer/guard_proxy.py omnidreams_renderer/fetch.py \
      omnidreams_renderer/check.py omnidreams_renderer/scene.py map_check.py scene_edit_usdz.py \
      desktop/lib/sim_auto_guard.py desktop/lib/sim_auto_fetch.py alpasim_prompts/omnidreams.txt; do
    aws s3 cp "s3://$BUCKET/code/scripts/$f" "$RENDERER_CODE/${f##*/}" --quiet \
      || { phase "FAIL: cannot load scripts/$f (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  done
}

# The session prompt goes in Hydra's double quotes: printable ASCII without '"', '\' or '${' (stages.py
# prompt_file_errors). It goes before WIZ_EXTRA, whose prompt replaces it. run.json records its sha256, not its text
# (D48)
renderer_prompt() {
  local src="alpasim_prompts/$RENDERER_NAME.txt" file="$RENDERER_CODE/$RENDERER_NAME.txt" text x k wx
  [ -f "$file" ] && text=$(<"$file") \
    || { phase "FAIL: cannot read scripts/$src (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  text="${text%$'\r'}"   # the line end of an editor on Windows
  if [ -z "${text// /}" ] || [[ "$text" == *$'\n'* || "$text" == *[\"\\]* || "$text" == *'${'* ]] \
      || printf '%s' "$text" | LC_ALL=C grep -q '[^ -~]'; then
    phase "FAIL: scripts/$src must hold one line of printable ASCII without \", \\ or \${ (the wizard takes it in double quotes): edit it, then pai infra deploy PhysicalAiAutoBase"
    return 1
  fi
  RENDERER_PROMPT_ARGS=("++$RENDERER_PROMPT_KEY=\"$text\"")
  IFS=';' read -ra wx <<< "${WIZ_EXTRA:-}"
  for x in ${wx[@]+"${wx[@]}"}; do
    k="${x#"${x%%[!+~ ]*}"}"; k="${k%%[=@ ]*}"   # the Hydra key, as renderer_validate
    [ "$k" != "$RENDERER_PROMPT_KEY" ] || src=wiz_extra
  done
  run_record param renderer_prompt "$src"
  if [ "$src" = wiz_extra ]; then
    phase "renderer: the session prompt of WIZ_EXTRA replaces scripts/alpasim_prompts/$RENDERER_NAME.txt (the text guardrail checks it)"
  else
    run_record param renderer_prompt_sha256 "$(sha256sum "$file" | cut -c1-64)"
    phase "renderer: the session prompt of scripts/$src (the text guardrail checks it)"
  fi
}

# The renderer stays on GPU 0; a driver can share it (48 GB with VaVAM: AlpaSim's docs/renderers/omnidreams.md).
# Alpamayo (1.5) never shares: with the renderer it needs 96 GB before the guardrail models (stages.py
# OMNIDREAMS_ALPAMAYO_TYPES)
renderer_gpu_check() {
  local mib g0 g1 drv cap driver="${DRIVER:-$RENDERER_DRIVER}"
  mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  g0=$(sed -n 1p <<< "$mib") g1=$(sed -n 2p <<< "$mib")
  [[ "$g0" =~ ^[0-9]+$ ]] || g0=0
  [[ "$g1" =~ ^[0-9]+$ ]] || g1=0
  if [ "$g0" -ge "$RENDERER_MIN_MIB" ] && [ "$g1" -ge "$RENDERER_MIN_MIB" ]; then
    DRIVER_GPU=1
  # a plugin never takes this rule: the runner cannot know its memory (D32)
  elif [ -z "${DRIVER_PLUGIN:-}" ] && [ "$driver" = alpamayo1_5_1cam ]; then
    phase "FAIL: RENDERER=omnidreams with DRIVER=$driver needs 2 GPUs of 80 GB or more (the renderer on GPU 0, the driver on GPU 1): the renderer and Alpamayo (1.5) need 96 GB before the guardrail models, so they cannot share one GPU; found: $(tr '\n' ' ' <<< "${mib:-none}")MiB: launch on g7e.12xlarge (this driver's default; --types g7e.12xlarge), or run the default DRIVER=vavam, which shares one 96 GB GPU"
    return 1
  elif [ "$g0" -ge "$RENDERER_SHARED_MIB" ]; then
    DRIVER_GPU=0
    phase "renderer: the renderer and the driver share GPU 0 (${g0} MiB), as AlpaSim's managed_flashdreams layout does (48 GB with VaVAM)"
    # a plugin's memory is the plugin's: a warning only (D32)
    [ -z "${DRIVER_PLUGIN:-}" ] \
      || phase "WARNING: the driver plugin $driver shares GPU 0 with the renderer: if it needs more than the renderer leaves, launch on 2 GPUs (--types g7e.12xlarge)"
    # Alpamayo 2 Edge needs about 12 GiB (D35), not measured beside the renderer on AWS
    [ -n "${DRIVER_PLUGIN:-}" ] || [ "$driver" != alpamayo2_edge_1cam ] \
      || phase "renderer: Alpamayo 2 Edge (about 12 GiB) shares GPU 0; on a CUDA out-of-memory in the driver log, --types g7e.12xlarge gives it GPU 1"
  else
    phase "FAIL: RENDERER=omnidreams needs one GPU of 90 GB or more (the renderer and DRIVER=$driver share it) or 2 GPUs of 80 GB or more (the renderer on GPU 0, the driver on GPU 1), found: $(tr '\n' ' ' <<< "${mib:-none}")MiB: launch on a g7e type (the default g7e.4xlarge, g7e.8xlarge or g7e.12xlarge)"
    return 1
  fi
  # the image is FROM CUDA 13 and takes CUDA 13 wheels
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [[ "${drv%%.*}" =~ ^[0-9]+$ ]] && [ "${drv%%.*}" -ge 580 ] \
    || { phase "FAIL: NVIDIA driver '${drv:-none}' is below 580 (CUDA 13, the renderer image): use a DLAMI with a newer driver"; return 1; }
  run_record param nvidia_driver "$drv"
  # OmniDreams' model card lists Blackwell and Hopper (compute capability 9.0 or more): a warning only
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [[ ! "${cap%%.*}" =~ ^[0-9]+$ ]] || [ "${cap%%.*}" -ge 9 ] \
    || phase "WARNING: GPU 0 has compute capability $cap: the renderer may not run; OmniDreams lists Blackwell or Hopper (the default g7e types)"
  phase "renderer: GPU 0 ${g0} MiB (renderer), the driver on GPU $DRIVER_GPU, NVIDIA driver $drv"
}

# A scene ID alone takes its newest artifact, for some scenes not the suite's: so each scene runs its suite row (D24)
renderer_scene_check() {   # <AlpaSim tree>
  local csv="$HOME/pai-scene-suite.csv"
  if [ -n "${SUITE:-}" ]; then
    RENDERER_SCENE_ARGS=("scenes.suite_ids=[$SUITE]")
    phase "renderer: the scenes of the $SUITE suite of the pinned AlpaSim, each at the artifact of its row"
    return 0
  fi
  python3 -I "$RENDERER_CODE/check.py" scenes "$1/data/scenes/scene_suites" "$csv" \
      "$SCENE_IDS" ${SCENE_UUID:+"$SCENE_UUID"} \
    || { phase "FAIL: RENDERER=omnidreams runs the scenes of ${RENDERER_SUITES// / and } (above): give SCENE_IDS of these suites in the pinned AlpaSim's data/scenes/scene_suites, or no scene for the preset's"; return 1; }
  RENDERER_SCENE_ARGS=("scenes.suite_configs=[{csv_path:'$csv',t0_offset_us:0}]")
  phase "renderer: each scene runs its artifact of the first suite of ${RENDERER_SUITES// / and } that has it ($csv)"
}

# A scene from your drives, after prepare_own_scene and before the clone. AlpaSim's video-model renderer takes no start
# offset, so the cut is in this run's copy (D27-D31, D33)
renderer_own_scene() {   # <this run's scene.usdz>
  local usdz="$1" dir="$RENDERER_SCENE_DIR" cam="${FRONT_CAMERA:-$RENDERER_CAMERA}" extra out kind key value i
  local src=() ins=()
  : "${PIN_INGEST_NCORE_PIP:?pins.env not loaded}" "${PIN_MAP_TOOLS_PIP:?pins.env not loaded}"
  # shellcheck disable=SC2086  # one pin per word
  extra=$(printf '%s\n' $PIN_INGEST_NCORE_PIP $PIN_MAP_TOOLS_PIP | grep -E '^(pyarrow|defusedxml)==' | sort -u)
  [ "$(grep -c . <<< "$extra")" = 2 ] || { phase "FAIL: no pyarrow or defusedxml pin in pins.env (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  # frames/<camera>/ when it holds the start frame (scene.py's rule: the first frame at or after it, within half a
  # period), else the NCore sequence. With no frame after the start, scene.py stops with the cause.
  if python3 -I -c 'import json, statistics, sys, zipfile
z, cam, off = zipfile.ZipFile(sys.argv[1]), sys.argv[2], int(sys.argv[3])
c = {cam, cam.replace("_", ":")}
have = [int(p[2][:-5]) for p in (n.split("/") for n in z.namelist())
        if len(p) == 3 and p[0] == "frames" and p[1] in c and p[2].endswith(".jpeg") and p[2][:-5].isdigit()]
rig = json.loads(z.read("rig_trajectories.json"))
t = rig["rig_trajectories"][0]
fr = next(f for u, f in t["cameras_frame_timestamps_us"].items() if rig["camera_calibrations"][u]["logical_sensor_name"] == cam)
start = int(t["T_rig_world_timestamps_us"][0]) + off
end = next((int(f[1]) for f in fr if off == 0 or int(f[0]) >= start), None)
if end is None:  # no frame after the start in any source: scene.py names it, without the NCore download
    sys.exit(0)
period = statistics.median(int(b[1]) - int(a[1]) for a, b in zip(fr, fr[1:]))
sys.exit(0 if any(2 * abs(h - end) <= period for h in have) else 1)' \
      "$usdz" "$cam" "${START_OFFSET_US:-0}" 2>/dev/null; then
    phase "renderer: the first frame from frames/$cam/ of the scene"
    rm -rf "$dir" && mkdir -p "$dir" && aws s3 cp "s3://$BUCKET/code/scripts/ncore_clip.sh" "$dir/ncore_clip.sh" --quiet \
      && . "$dir/ncore_clip.sh" || { phase "FAIL: cannot load ncore_clip.sh (pai infra deploy PhysicalAiAutoBase)"; return 1; }
    # shellcheck disable=SC2086  # one pin per word
    ncore_venv "$dir/venv" $extra || return 1
  else
    aws s3 cp "s3://$BUCKET/code/scripts/log_replay.sh" "$RENDERER_CODE/log_replay.sh" --quiet && . "$RENDERER_CODE/log_replay.sh" \
      || { phase "FAIL: cannot load log_replay.sh (pai infra deploy PhysicalAiAutoBase)"; return 1; }
    [[ "$SCENE_USDZ" =~ $RECORDED_USDZ_RE ]] \
      || { phase "FAIL: RENDERER=$RENDERER_NAME starts from the camera's frame at the rollout start: the scene's frames/$cam/ has no frame at that start, and $SCENE_USDZ is not the scene of a nurec run, whose NCore sequence has the frames: give NUREC_RUN=<run-id> (pai launch alpasim --nurec-run), or a START_OFFSET_US at a frame of frames/$cam/"; return 1; }
    # shellcheck disable=SC2086  # one pin per word
    recorded_source "$SCENE_USDZ" "$dir" $extra || return 1
    src=(--ncore-clip "$dir/clip" --ncore-tools "$dir/tools")
  fi
  [ -z "${SCENE_SHA256_GOT:-}" ] || ins+=(--input "scene_usdz=$SCENE_SHA256_GOT")
  [ -z "${OWN_MAP_SHA256:-}" ] || ins+=(--input "scene_map=$OWN_MAP_SHA256")
  [ -z "${OWN_MAP_STANDIN_SHA256:-}" ] || ins+=(--input "scene_map_standin=$OWN_MAP_STANDIN_SHA256")
  phase "renderer: converting the scene for the video model ($cam, start ${START_OFFSET_US:-0} us; D27-D31)"
  [ -z "$RENDERER_MODEL_FRAME" ] || ins+=(--model-frame "$RENDERER_MODEL_FRAME")
  [ -z "$RENDERER_CONTROL_STEP_US" ] || ins+=(--control-step-us "$RENDERER_CONTROL_STEP_US")
  out=$("$NCORE_PY" -I "$RENDERER_CODE/scene.py" "$usdz" --camera "$cam" --start-offset-us "${START_OFFSET_US:-0}" \
      --record "$dir/renderer-scene.json" --proxy-dir "$dir/proxy" ${ins[@]+"${ins[@]}"} ${src[@]+"${src[@]}"}) \
    || { phase "FAIL: the scene cannot be converted for RENDERER=$RENDERER_NAME (scene: above): give what that line names (--front-camera, --start-offset-us, --nurec-run), or run this scene with --renderer nurec"; return 1; }
  # the container's non-root user reads the proxy's camera files through a read-only mount
  chmod -R a+rX "$dir/proxy" || { phase "FAIL: cannot open the proxy's camera files for reading"; return 1; }
  RENDERER_SCENE_PROXY="$dir/proxy"
  while read -r kind key value; do
    case "$kind" in
      param) run_record param "$key" "$value" ;;
      warning) phase "WARNING: $key $value" ;;
      note) phase "renderer: $key $value" ;;
    esac
  done <<< "$out"
  RENDERER_SCENE_RECORD="$dir/renderer-scene.json"
  aws s3 cp "$RENDERER_SCENE_RECORD" "$S3/renderer-scene.json" --quiet \
    || { phase "FAIL: cannot upload renderer-scene.json to the run folder"; return 1; }
  run_record param renderer_scene_record "sha256:$(sha256sum "$RENDERER_SCENE_RECORD" | cut -c1-64)"
  # the suite stays AUTO: own_scene_start_resolve writes no explicit start
  OWN_START_PENDING=0
}

# The scene of a route b scenario (TRANSFER_AUTO_RUN), from its cosmos3, WSM and preview runs. ROUTE_B_SCENE_FILES: the
# same list as stages.py ROUTE_B_SCENE_FILES (tests/test_route_b_scene.py runs the converter with only these). The
# Cosmos container wrote the video, so FFmpeg decodes it with one MP4 demuxer and local files only, and the converter
# reads the arrays with allow_pickle=False (D49)
ROUTE_B_SCENE_FILES=(route_b_scene.py cosmos3/scenario_rds_hq.py cosmos3/rds_hq_write.py cosmos3/wsm_scene.py
  transfer_ncore/ncore_plan.py annotation/overlay.py scenario/preview.py openscenario.py map_check.py scene_edit_usdz.py)
ROUTE_B_SCENE_DIR="${ROUTE_B_SCENE_DIR:-/home/ubuntu/pai-route-b}"
route_b_scene() {   # <TRANSFER_AUTO_RUN> <the scene's URI in this run's folder>
  local run="$1" uri="$2" dir="$ROUTE_B_SCENE_DIR" f k pins a w s wsm scn clip preset out kind key value
  : "${PIN_NCORE_VENV_PIP:?pins.env not loaded}" "${PIN_MAP_TOOLS_PIP:?pins.env not loaded}"
  # shellcheck disable=SC2086  # one pin per word
  pins=$(printf '%s\n' $PIN_NCORE_VENV_PIP $PIN_MAP_TOOLS_PIP | grep -E '^(numpy|pillow|defusedxml)==' | sort -u)
  [ "$(grep -c . <<< "$pins")" = 3 ] || { phase "FAIL: no numpy, pillow or defusedxml pin in pins.env (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  phase "route b: the scene of Cosmos 3 (Nano Transfer-Auto) run $run (D49)"
  rm -rf "$dir" && mkdir -p "$dir/code" "$dir/auto" "$dir/wsm/rds-hq"/{ftheta_intrinsic,pose,vehicle_pose} \
      "$dir/scenario/input" "$dir/scenario/preview" "$dir/frames" \
    || { phase "FAIL: cannot make $dir"; return 1; }
  for f in "${ROUTE_B_SCENE_FILES[@]}" fetch_verified.sh; do
    mkdir -p "$(dirname "$dir/code/$f")" && aws s3 cp "s3://$BUCKET/code/scripts/$f" "$dir/code/$f" --quiet \
      || { phase "FAIL: cannot load $f (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  done
  # shellcheck disable=SC2086  # one pin per word
  . "$dir/code/fetch_verified.sh" && install_uv >/dev/null \
    && uv venv -q --no-config --python 3.12 "$dir/venv" >/dev/null \
    && timeout 20m uv pip install -q --no-config --python "$dir/venv/bin/python" $pins \
    || { phase "FAIL: the converter's Python ($(paste -sd' ' <<< "$pins"))"; return 1; }
  a=$(pai_find_run artifacts cosmos3 "$run" "$BUCKET") && aws s3 cp "s3://$BUCKET/${a}run.json" "$dir/auto/run.json" --quiet \
    || { phase "FAIL: TRANSFER_AUTO_RUN=$run: no run.json of that cosmos3 run in s3://$BUCKET/"; return 1; }
  read -r wsm scn clip preset < <("$dir/venv/bin/python" -I "$dir/code/route_b_scene.py" inputs "$dir/auto/run.json") \
    && [ -n "${preset:-}" ] || { phase "FAIL: TRANSFER_AUTO_RUN=$run: not a Cosmos 3 (Nano Transfer-Auto) run of a route b scenario (above)"; return 1; }
  w=$(pai_find_run artifacts cosmos3 "$wsm" "$BUCKET") && s=$(pai_find_run artifacts scenario "$scn" "$BUCKET") \
    || { phase "FAIL: TRANSFER_AUTO_RUN=$run: no folder of its WSM run $wsm or preview run $scn in s3://$BUCKET/"; return 1; }
  # the scene's sources for scripts/lineage/sources.py
  run_record input "s3://$BUCKET/${a}outputs/$preset/" transfer_auto
  run_record input "s3://$BUCKET/${w}rds-hq/" wsm
  run_record input "s3://$BUCKET/${s}input/" scenario
  # check the video against the WSM timeline before its download
  { aws s3 cp "s3://$BUCKET/${a}summary.json" "$dir/auto/summary.json" --quiet \
      && aws s3 cp "s3://$BUCKET/${w}run.json" "$dir/wsm/run.json" --quiet \
      && aws s3 cp "s3://$BUCKET/${w}timeline.json" "$dir/wsm/timeline.json" --quiet; } \
    || { phase "FAIL: cannot read summary.json of $run, or run.json and timeline.json of its WSM run $wsm"; return 1; }
  "$dir/venv/bin/python" -I "$dir/code/route_b_scene.py" check --auto "$dir/auto" --wsm "$dir/wsm" \
    || { phase "FAIL: TRANSFER_AUTO_RUN=$run: its video does not fit its WSM run (above)"; return 1; }
  for k in ftheta_intrinsic pose vehicle_pose; do
    aws s3 cp "s3://$BUCKET/${w}rds-hq/$k/$clip.tar" "$dir/wsm/rds-hq/$k/$clip.tar" --quiet \
      || { phase "FAIL: cannot read rds-hq/$k/$clip.tar of WSM run $wsm"; return 1; }
  done
  for f in input/scenario.json input/map.xodr preview/tracks.json; do
    aws s3 cp "s3://$BUCKET/$s$f" "$dir/scenario/$f" --quiet || { phase "FAIL: cannot read $f of preview run $scn"; return 1; }
  done
  aws s3 cp "s3://$BUCKET/${a}outputs/$preset/${clip}_${preset}_camera_front_wide_120fov.mp4" "$dir/front.mp4" --quiet \
    || { phase "FAIL: cannot read the camera_front_wide_120fov video of preset $preset of $run"; return 1; }
  install_ffmpeg "$dir/bin" \
    && "$dir/bin/ffmpeg" -nostdin -v error -protocol_whitelist file -f mov,mp4,m4a,3gp,3g2,mj2 -i "$dir/front.mp4" \
      -map 0:v:0 -fps_mode passthrough -q:v 2 "$dir/frames/%06d.jpg" \
    || { phase "FAIL: cannot decode the front-wide video of $run (the pinned FFmpeg of scripts/fetch_verified.sh)"; return 1; }
  out=$("$dir/venv/bin/python" -I "$dir/code/route_b_scene.py" build --auto "$dir/auto" --wsm "$dir/wsm" \
      --scenario "$dir/scenario" --video "$dir/front.mp4" --frames "$dir/frames" --out "$dir/scene.usdz" \
      --record "$dir/route-b-scene.json") \
    || { phase "FAIL: the scene of Cosmos 3 (Nano Transfer-Auto) run $run cannot be built (above)"; return 1; }
  rm -rf "$dir/front.mp4" "$dir/frames"
  aws s3 cp "$dir/scene.usdz" "$uri" --quiet && aws s3 cp "$dir/route-b-scene.json" "$S3/route-b-scene.json" --quiet \
    || { phase "FAIL: cannot upload the route b scene to the run folder"; return 1; }
  while read -r kind key value; do
    case "$kind" in
      param) run_record param "$key" "$value" ;;
      note) phase "route b: $key $value" ;;
    esac
  done <<< "$out"
  run_record param route_b_scene_record "sha256:$(sha256sum "$dir/route-b-scene.json" | cut -c1-64)"
}

# The driver gets frames at the scene camera's own size, so a built-in driver's MIN_FRAME_HW (own_scene_min_hw)
# applies to that camera (D33)
renderer_scene_min_hw() {   # <scene.usdz> <camera>
  local low mh mw w h
  low=$(own_scene_min_hw "${DRIVER:-$RENDERER_DRIVER}"); [ -n "$low" ] || return 0
  read -r mh mw <<< "$low"
  read -r w h <<< "$(python3 -I -c 'import json, sys, zipfile
for c in json.loads(zipfile.ZipFile(sys.argv[1]).read("rig_trajectories.json"))["camera_calibrations"].values():
    if c.get("logical_sensor_name") == sys.argv[2]:
        print(*(int(v) for v in c["camera_model"]["parameters"]["resolution"]))
        break' "$1" "$2" 2>/dev/null)"
  [[ "$w" =~ ^[0-9]+$ && "$h" =~ ^[0-9]+$ ]] || return 0   # scene.py reads the size again and stops on a bad one
  [ "$w" -ge "$mw" ] && [ "$h" -ge "$mh" ] \
    || { phase "FAIL: DRIVER=${DRIVER:-$RENDERER_DRIVER} takes frames of at least ${mw}x${mh} (MIN_FRAME_HW of AlpaSim), and RENDERER=$RENDERER_NAME gives it the scene's $2 at its own size, ${w}x${h}: use DRIVER=vavam, or --front-camera of a camera of at least ${mw}x${mh}"; return 1; }
}

# The camera rule on the plugin's own driver config, before the downloads; renderer_dryrun_check proves the composed
# config (D32)
renderer_plugin_check() {   # <the plugin's configs dir>
  "$HOME/.local/bin/uv" run --with "${PIN_DRIVER_PLUGIN_PIP// /,}" python -I "$RENDERER_CODE/check.py" plugin "$1" "$DRIVER" \
    || { phase "FAIL: the driver plugin $DRIVER asks for another camera than the one $RENDERER_CAMERA of RENDERER=omnidreams (check: above): give the plugin a driver config of that one camera, or run it with RENDERER=nurec"; return 1; }
  phase "renderer: the driver plugin $DRIVER's config names no other camera than $RENDERER_CAMERA (the dry-run check reads the composed config)"
}

renderer_left_min() { echo $(( (GUARD_END - 600 - $(date +%s)) / 60 )); }   # minutes before the billing guard

renderer_budget_check() {   # <minutes> <what for>
  local left
  left=$(renderer_left_min)
  [ "$left" -ge "$1" ] \
    || { phase "FAIL: the billing guard leaves $left min, and $2 need $1 min (D9): stopping before them; raise guard_min of [stages.alpasim] in pai.toml, or fill the shared cache with the driver's weights first (pai cache fill)"; return 1; }
}

renderer_checkout() {   # <url> <dir> <commit> [<folder to leave out>…]: exactly that commit
  local url="$1" dir="$2" rev="$3" p filter=()
  shift 3
  [[ "$rev" =~ ^[0-9a-f]{40}$ ]] || { phase "FAIL: $url needs a 40-hex commit (got '$rev')"; return 1; }
  git init -q "$dir" && git -C "$dir" remote add origin "$url" || { phase "FAIL: cannot make $dir"; return 1; }
  if [ $# -gt 0 ]; then
    # partial clone and sparse checkout: the left-out folders are never fetched
    filter=(--filter=blob:none)
    { git -C "$dir" config remote.origin.promisor true && git -C "$dir" config remote.origin.partialclonefilter blob:none \
        && git -C "$dir" config core.sparseCheckout true \
        && { echo '/*'; for p in "$@"; do echo "!/$p/"; done; } > "$dir/.git/info/sparse-checkout"; } \
      || { phase "FAIL: cannot set the sparse checkout of $dir"; return 1; }
  fi
  { GIT_LFS_SKIP_SMUDGE=1 timeout 15m git -C "$dir" fetch -q --depth 1 ${filter[@]+"${filter[@]}"} origin "$rev" \
      && GIT_LFS_SKIP_SMUDGE=1 timeout 15m git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && [ "$(git -C "$dir" rev-parse HEAD)" = "$rev" ]; } \
    || { phase "FAIL: cannot check out $url at $rev"; return 1; }
  for p in "$@"; do
    [ ! -e "$dir/$p" ] || { phase "FAIL: the checkout of $url has $p, which it leaves out"; return 1; }
  done
}

renderer_prepare() {
  local ctx="$RENDERER_HOME/build"
  : "${PIN_FLASHDREAMS_GRPC_REF:?pins.env not loaded (the runner loads it before sourcing alpasim_renderer.sh)}"
  FLASHDREAMS_GRPC_REF="${FLASHDREAMS_GRPC_REF:-$PIN_FLASHDREAMS_GRPC_REF}"
  COSMOS_FRAMEWORK_REF="${COSMOS_FRAMEWORK_REF:-$PIN_COSMOS_FRAMEWORK_REF}"
  phase "WARNING: OmniDreams (nvidia/omni-dreams-models) is under the NVIDIA Open Model License, Built on NVIDIA Cosmos, and not intended for deployment in a vehicle; its videos of PhysicalAI-AV scenes are confidential, and NuRec stays the renderer of validation scores"
  phase "WARNING: the guardrails are Cosmos Guardrail (text checks of each session's prompts, face blur on every frame, fail closed); this repository runs them for every world-model renderer"
  renderer_budget_check $(( RENDERER_FETCH_TYPICAL_MIN + RENDERER_BUILD_TYPICAL_MIN + RENDERER_PREWIZARD_MIN + RENDERER_ROLLOUT_MIN + 5 )) \
    "the renderer's downloads and its image build (at their typical times), the steps before the wizard, the wizard and the uploads" \
    || return 1
  sudo rm -rf "$RENDERER_HOME" && mkdir -p "$ctx/pai" "$RENDERER_HOME/hf/hub" "$RENDERER_HOME/guard-hf/hub" \
    || { phase "FAIL: cannot make $RENDERER_HOME"; return 1; }
  phase "renderer: FlashDreams@${FLASHDREAMS_GRPC_REF:0:12} and cosmos-framework@${COSMOS_FRAMEWORK_REF:0:12} (the guardrail worker)"
  # shellcheck disable=SC2086  # RENDERER_LEFT_OUT: one folder per word
  renderer_checkout https://github.com/NVIDIA/flashdreams.git "$ctx/flashdreams" "$FLASHDREAMS_GRPC_REF" $RENDERER_LEFT_OUT \
    || return 1
  run_record code flashdreams https://github.com/NVIDIA/flashdreams "$FLASHDREAMS_GRPC_REF"
  renderer_checkout https://github.com/NVIDIA/cosmos-framework.git "$ctx/cosmos-framework" "$COSMOS_FRAMEWORK_REF" || return 1
  run_record code cosmos-framework https://github.com/NVIDIA/cosmos-framework "$COSMOS_FRAMEWORK_REF"
  renderer_fetch "$ctx/flashdreams" || return 1
  renderer_build "$ctx" || return 1
  run_record param renderer_pipeline_config "$PIN_OMNIDREAMS_PIPELINE_CONFIG"
  run_record param renderer_seed "$PIN_OMNIDREAMS_SEED"
  run_record param guardrail cosmos-guardrail1
  run_record attribution "Built on NVIDIA Cosmos"
}

# The weights go into the renderer's own HF caches, never the shared cache: only this step has the HF token. So every
# HF cache variable (cache.sh hf_cache_env), Xet too, points into the renderer's folder.
renderer_fetch() {   # <FlashDreams checkout>
  local out log="$RENDERER_HOME/fetch.log" kind name rev src
  phase "renderer: the pinned OmniDreams, LightVAE, LightTAE, Cosmos Reason (Reason1-7B) and guardrail files (up to $RENDERER_FETCH_MIN min)"
  out=$(env -u HF_HUB_CACHE -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_DATASETS_CACHE \
        HF_HOME="$RENDERER_HOME/hf" HF_XET_CACHE="$RENDERER_HOME/xet" HF_HUB_DISABLE_TELEMETRY=1 \
        timeout "${RENDERER_FETCH_MIN}m" uvx --with "huggingface_hub[hf_xet]==$PIN_HF_HUB_VERSION" \
        python -I "$RENDERER_CODE/fetch.py" --hf-home "$RENDERER_HOME/hf" --guard-hf-home "$RENDERER_HOME/guard-hf" \
        --flashdreams "$1" --guard-fetch "$RENDERER_CODE/sim_auto_fetch.py" 2> "$log") \
    || { tail -5 "$log"; grep -qE "401|403|GatedRepo" "$log" \
           && echo "(gated: accept the licence of nvidia/omni-dreams-models and nvidia/Cosmos-Guardrail1 on huggingface.co with the token's account)"
         phase "FAIL: the renderer's downloads (above)"; return 1; }
  # the container's non-root user reads the caches through read-only mounts
  sudo chmod -R a+rX "$RENDERER_HOME/hf" "$RENDERER_HOME/guard-hf" \
    || { phase "FAIL: cannot open the renderer caches for reading"; return 1; }
  while IFS=$'\t' read -r kind name rev src; do
    [ "$kind" = model ] && run_record model "$name" "$rev" "$src"
  done <<< "$out"
  phase "renderer: $(grep -c '^model' <<< "$out") model(s) checked and recorded"
}

# Built on the default bridge, so the IMDS drop applies to its RUN steps. The tag names the commits and the code (D5)
renderer_build() {   # <build context with the checkouts>
  local ctx="$1" key rc
  { cp "$RENDERER_CODE/Dockerfile" "$ctx/Dockerfile" \
      && cp "$RENDERER_CODE/guard_proxy.py" "$RENDERER_CODE/sim_auto_guard.py" "$ctx/pai/" \
      && cp "$HOME/.local/bin/uv" "$ctx/uv" && printf '**/.git\n' > "$ctx/.dockerignore"; } \
    || { phase "FAIL: cannot stage the renderer image"; return 1; }
  key=$( { cat "$ctx/Dockerfile" "$ctx/pai/guard_proxy.py" "$ctx/pai/sim_auto_guard.py"; echo "$PIN_OMNIDREAMS_CUDA_BASE"; } \
    | sha256sum | cut -c1-12)
  OMNIDREAMS_IMAGE="$RENDERER_IMAGE_NAME:${FLASHDREAMS_GRPC_REF:0:12}-${COSMOS_FRAMEWORK_REF:0:12}-$key"
  phase "renderer: building $OMNIDREAMS_IMAGE (local only, never pushed; up to $RENDERER_BUILD_MIN min)"
  timeout "${RENDERER_BUILD_MIN}m" sudo docker build -t "$OMNIDREAMS_IMAGE" --build-arg "CUDA_BASE=$PIN_OMNIDREAMS_CUDA_BASE" \
    "$ctx" > "$RENDERER_HOME/image-build.log" 2>&1
  rc=$?
  aws s3 cp "$RENDERER_HOME/image-build.log" "$S3/renderer-image-build.log" --quiet 2>/dev/null || true
  [ "$rc" = 0 ] || { tail -20 "$RENDERER_HOME/image-build.log"; phase "FAIL: the renderer image build (rc=$rc; renderer-image-build.log)"; return 1; }
  run_record image "$OMNIDREAMS_IMAGE"
  phase "renderer: image built"
}

# 0.0.0.0 is inside the container only, which publishes no port: renderer_dryrun_check refuses a published port or host
# networking. The guardrail lookup (`uv run … hf download`) writes to the hf CLI's env and uv's cache, which the image
# user owns; each run starts from the image's copy (D3, D6)
renderer_command() {
  local kv genv=(HOME=/home/flashdreams PATH=/usr/local/bin:/usr/bin:/bin HF_HOME=/pai/guard-hf HF_HUB_OFFLINE=1
                 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never UV_PYTHON_INSTALL_DIR=/opt/uv-python
                 UV_CACHE_DIR=/home/flashdreams/.cache/uv-hf-cli COSMOS_TRAINING=0 COSMOS_INTERNAL=0
                 IMAGINAIRE_HF_CLI_ENVIRONMENT=/home/flashdreams/hf-cli-env HF_MODULES_CACHE=/tmp/pai-guard-modules)
  RENDERER_COMMAND=(/opt/flashdreams/bin/python -I /opt/pai-renderer/guard_proxy.py --host 0.0.0.0 --port "{port}"
    --upstream-port "$RENDERER_UPSTREAM_PORT" --start-timeout-s "$RENDERER_START_S"
    --guard-python /opt/cosmos-framework/.venv/bin/python --guard-script /opt/pai-renderer/sim_auto_guard.py)
  for kv in "${genv[@]}"; do RENDERER_COMMAND+=(--guard-env "$kv"); done
  # a scene from your drives: the proxy gives the model its FTheta camera, AlpaSim the scene camera (D33)
  [ -z "$RENDERER_SCENE_PROXY" ] || RENDERER_COMMAND+=(--scene-camera "$RENDERER_SCENE_MOUNT")
  RENDERER_COMMAND+=(-- /opt/flashdreams/bin/python -m omnidreams.impl.grpc.server
    --pipeline_config_name "${PIN_OMNIDREAMS_PIPELINE_CONFIG:-}" --host 127.0.0.1 --port "$RENDERER_UPSTREAM_PORT"
    --seed_for_every_rollout "${PIN_OMNIDREAMS_SEED:-}" --output_format jpeg --jpeg_quality 90)
}

# The wizard joins the words and runs them with bash -c, so each word must be a plain token. Callers take stdout with
# $(…), so FAIL goes to stderr.
renderer_hydra_list() {   # <word>… -> ['w1','w2',…], a Hydra list of quoted strings
  local w out=""
  for w in "$@"; do
    [[ "$w" =~ ^[A-Za-z0-9_./:=@,{}+-]+$ ]] \
      || { phase "FAIL: a renderer override word is empty or holds a character that the wizard's shell would read: '$w'" >&2; return 1; }
    out+="${out:+,}'$w'"
  done
  printf '[%s]' "$out"
}

# These go last, after WIZ_EXTRA: renderer_validate refused its keys for what they set, and the dry-run check proves
# the result. The environments replace the preset's list, which passes HF_TOKEN. Writable caches are under /workspace,
# which the image user owns. Alpamayo 2 Edge's values come after +chunking=8frame, so they win (D35)
renderer_wizard_args() {
  local vols envs cmd mounts=("$RENDERER_HOME/hf:/pai/hf:ro" "$RENDERER_HOME/guard-hf:/pai/guard-hf:ro")
  renderer_command
  [ -z "$RENDERER_SCENE_PROXY" ] || mounts+=("$RENDERER_SCENE_PROXY:$RENDERER_SCENE_MOUNT:ro")
  vols=$(renderer_hydra_list "${mounts[@]}") || return 1
  envs=$(renderer_hydra_list HF_HOME=/pai/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    HF_MODULES_CACHE=/tmp/pai-hf-modules FLASHDREAMS_CACHE_DIR=/workspace/.cache/flashdreams \
    TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions FLASHDREAMS_MIN_CACHE_FREE_GB=0) || return 1
  cmd=$(renderer_hydra_list "${RENDERER_COMMAND[@]}") || return 1
  RENDERER_ARGS=("services.renderer.image=$OMNIDREAMS_IMAGE" services.renderer.external_image=true
    services.renderer.pull_policy=never services.renderer.workdir=/workspace/flashdreams
    "services.renderer.volumes=$vols" "services.renderer.environments=$envs" "services.renderer.command=$cmd"
    runtime.endpoints.renderer.n_concurrent_rollouts=1 +chunking=8frame)
  [ "${DRIVER:-}" != alpamayo2_edge_1cam ] \
    || RENDERER_ARGS+=("driver.inference.subsample_factor=$RENDERER_A2E_SUBSAMPLE"
      "runtime.simulation_config.force_gt_duration_us=$RENDERER_A2E_FORCE_GT_US")
  return 0
}

renderer_wizard_timeout() {
  local left want
  # the last 5 minutes before the guard's end go to the uploads
  renderer_budget_check $(( RENDERER_ROLLOUT_MIN + 5 )) "the renderer's first start, the rollouts and the uploads" \
    || return 1
  # want: the minutes of WIZARD_TIMEOUT (timeout's N, Ns, Nm or Nh); another form is capped to the time left
  left=$(( $(renderer_left_min) - 5 )) want=999999
  if [[ "$WIZARD_TIMEOUT" =~ ^([0-9]+)([smh]?)$ ]]; then
    case "${BASH_REMATCH[2]}" in
      m) want=$(( 10#${BASH_REMATCH[1]} )) ;;
      h) want=$(( 10#${BASH_REMATCH[1]} * 60 )) ;;
      *) want=$(( (10#${BASH_REMATCH[1]} + 59) / 60 )) ;;
    esac
  fi
  [ "$left" -ge "$want" ] || { WIZARD_TIMEOUT="${left}m"; phase "renderer: the wizard gets ${left} min (the time before the billing guard)"; }
  return 0
}

# check.py proves that the dry run's configs run what this file set, with no host port, host access or HF token.
# --reuse checks the scene cache's dry run (same arguments), so no second dry run writes that cache outside its lock
# (D14)
renderer_dryrun_check() {   # [--reuse <log dir of that dry run>] <log dir> <the wizard's driver preset> <wizard arguments…>
  local dir preset from="" plugin=()
  [ "${1:-}" = --reuse ] && { from="$2"; shift 2; }
  dir="$1" preset="$2"
  shift 2
  if [ -n "$from" ]; then
    dir="$from"
    phase "renderer: the check of the scene-cache dry run's configs (the same arguments; D14)"
  else
    phase "renderer: wizard dry run and the check of its configs (D14)"
    sudo -E env PATH="$PATH" timeout 40m "$HOME/.local/bin/uv" run alpasim_wizard "$@" wizard.dry_run=true \
        wizard.log_dir="$dir" > "$RENDERER_HOME/dryrun.log" 2>&1 \
      || { tail -30 "$RENDERER_HOME/dryrun.log"; phase "FAIL: the wizard refuses the renderer configuration (log above)"; return 1; }
  fi
  # PLUGIN=1 of run_alpasim.sh (D32)
  [ "${PLUGIN:-0}" != 1 ] || plugin=(--plugin)
  "$HOME/.local/bin/uv" run --with "${PIN_DRIVER_PLUGIN_PIP// /,}" python -I "$RENDERER_CODE/check.py" dryrun "$dir" \
      --image "$OMNIDREAMS_IMAGE" --command "${RENDERER_COMMAND[*]}" --driver-gpu "$DRIVER_GPU" --driver "$preset" \
      ${plugin[@]+"${plugin[@]}"} \
    || { phase "FAIL: the wizard's configs do not run the renderer that the runner set (D14, above)"; return 1; }
  phase "renderer: the dry-run configs run $OMNIDREAMS_IMAGE with the guardrail proxy on the compose bridge (no host port), the driver $preset on GPU $DRIVER_GPU"
}

# 0 when the logs hold guard_proxy.py's STOP_MARK (a check failed) or END_MARK (the worker or server ended): the run
# fails
renderer_stopped() {   # <wizard output log> <log dir>
  local mark
  for mark in "guard_proxy: STOP" "guard_proxy: END"; do
    grep -qsF "$mark" "$1" || grep -rqsF "$mark" "$2/txt-logs" || continue
    case "$mark" in
      *STOP) phase "FAIL: the Cosmos guardrails stopped the renderer (guard_proxy: STOP above): the run is not complete" ;;
      *) phase "FAIL: the guardrail worker or the FlashDreams server of the renderer ended or did not start, or the proxy could not check a frame or the scene's camera (guard_proxy: END above, and the renderer's log in the wizard's txt-logs): the run is not complete" ;;
    esac
    return 0
  done
  return 1
}
