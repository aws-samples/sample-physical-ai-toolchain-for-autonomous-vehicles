#!/bin/bash
# sim_auto.sh: the Cosmos 3 (Nano Sim-Auto) renderer of AlpaSim, RENDERER=sim-auto. run_alpasim.sh sources it after
# alpasim_renderer.sh, and it defines the same renderer_* functions. sim_auto_proxy.py runs the Cosmos guardrails
# between AlpaSim's runtime and the generator, fail closed (docs/design/generative-simulation.md D36-D45).
type phase >/dev/null 2>&1 || phase() { echo "[renderer] $*"; }
type run_record >/dev/null 2>&1 || run_record() { :; }

RENDERER_DRIVER=vavam   # the default, as for every AlpaSim run
RENDERER_DRIVERS="vavam alpamayo1_5_1cam alpamayo2_edge_1cam"
# Alpamayo 2 Edge reads every third 30 Hz frame, 10 Hz as its rig. Its warm-up, the first chunk and 6 chunks
# (1*33_333 + 6*399_996 us), holds 73 frames for the 70 of its first plan: the chunking's own 2_033_313 gives 61 (D41)
RENDERER_A2E_SUBSAMPLE=3 RENDERER_A2E_FORCE_GT_US=2433309
RENDERER_SUITES="public_2601_video_model public_2604"   # in the order that check.py pins a scene to its row
# nvidia-smi MiB (a 96 GB RTX PRO 6000 reports 97887, an 80 GB H100 81559). The renderer and the driver need 80 GB each,
# or VaVAM or Alpamayo 2 Edge share one GPU of 90 GB with it (not measured, D41)
RENDERER_MIN_MIB=80000 RENDERER_SHARED_MIB=90000
# As stages.py SIM_AUTO_FLASH4_CAPS, SIM_AUTO_FLEX_CAPS and SIM_AUTO_FLASH4_TYPES: flash4 on RENDERER_FLASH4_CAPS only
# (H100, H200, B200, B300); flex, the copy of attention.py with FlexAttention's Triton kernels, on these and on
# RENDERER_FLEX_CAPS (the RTX PRO 6000 of g7e) (D37)
RENDERER_FLASH4_CAPS="9.0 10.0 10.3" RENDERER_FLEX_CAPS="12.0"
RENDERER_FLASH4_TYPES="p5.48xlarge p5e.48xlarge p5en.48xlarge p6-b200.48xlarge"
RENDERER_ATTENTION=""
# flex's copy of the checkpoint folder, in the renderer's HF home
RENDERER_FLEX_DIR=pai-attention/Cosmos3-Nano-Sim-Auto-flex
# The physics and traffic GPU: off GPU 0 when the renderer has it alone, as AlpaSim's 8gpu_cosmos3_sim_auto topology
# keeps them off its generators' GPUs. The renderer's generator, Ludus and guardrail worker share GPU 0 (D36)
RENDERER_AUX_GPU=0
# guard_proxy.py's line when the guardrail worker and the generator are up
RENDERER_READY_MARK="guard_proxy: listening on"
# The keys that RENDERER=sim-auto refuses, by what to do instead: the same keys as stages.py SIM_AUTO_REFUSED_WHY
RENDERER_REFUSED_EDIT="ASSET_SWAP EXCLUDE_OBJECTS NAV_TEXT OPENSCENARIO OPENSCENARIO_TRACKS"
RENDERER_REFUSED_DRIVER="ALPAGYM_RUN"
RENDERER_REFUSED_OWN_SCENE="SCENE_START_US"
RENDERER_REFUSED_PLUGIN="DRIVER_PLUGIN"
# The WIZ_EXTRA keys that it also refuses, as glob patterns (as stages.py SIM_AUTO_WIZ_EXTRA_REFUSED): the OmniDreams
# list, and the renderer preset with its defines, which the runner sets. The one scenes key that it takes cuts a SUITE
# to its first scenes
RENDERER_WIZ_REFUSED=(cameras chunking scenes 'scenes.*' 'services.renderer*' 'wizard.external_services*' runtime
  runtime.simulation_config 'runtime.simulation_config.cameras*' runtime.simulation_config.start_time_offset_us
  runtime.simulation_config.planner_delay_us runtime.simulation_config.assert_zero_decision_delay
  runtime.simulation_config.control_timestep_us runtime.simulation_config.force_gt_duration_us
  runtime.renderer.video_model_config runtime.renderer.video_model_config.fps
  runtime.renderer.video_model_config.first_chunk_frames runtime.renderer.video_model_config.chunk_frames
  renderer 'renderer.*' 'defines.cosmos3_sim_auto*')
RENDERER_WIZ_TAKEN=scenes.limit_to_first_n
# The first start loads the guardrail models and 32 GB of weights, and Ludus builds its rasterizer (JIT): the proxy
# waits this long for the server, and the runtime a little longer for the proxy
RENDERER_START_S=1800 RENDERER_STARTUP_TIMEOUT_S=2100
# The download (about 36 GB) and build timeouts, their typical minutes (estimates), the steps before the wizard and
# the least for the wizard. The billing guard is 90 minutes longer here (stages.py SIM_AUTO_GUARD_EXTRA_MIN, D9)
RENDERER_FETCH_MIN=60 RENDERER_BUILD_MIN=90 RENDERER_FETCH_TYPICAL_MIN=25 RENDERER_BUILD_TYPICAL_MIN=45
RENDERER_PREWIZARD_MIN=20 RENDERER_ROLLOUT_MIN=$(( RENDERER_STARTUP_TIMEOUT_S / 60 + 20 ))
RENDERER_HOME="${RENDERER_HOME:-/home/ubuntu/pai-sim-auto}"   # renderer-only: checkouts, image context, weights (D7)
RENDERER_CODE="${RENDERER_CODE:-/opt/pai-sim-auto}"
RENDERER_CAMERA=camera_front_wide_120fov   # the one camera of the renderer and its drivers
# A scene from your drives gets the generator's 480p frame, so the rescale ratio is 1, and one 12-frame chunk per
# control step, as stages.py SIM_AUTO_FRAME and SIM_AUTO_CONTROL_STEP_US (D44)
RENDERER_NAME=sim-auto RENDERER_MODEL_FRAME=832x480 RENDERER_CONTROL_STEP_US=399996
RENDERER_UPSTREAM_PORT=50051   # the generator on the container's loopback (only the proxy reaches it)
RENDERER_IMAGE_NAME=pai-sim-auto-renderer   # local only: never tagged for or pushed to a registry (D5)
RENDERER_LOG_DIR=/workspace/cosmos3   # the launcher's logs in the container
RENDERER_CADENCE=native RENDERER_RESOLUTION=480p
RENDERER_SEED=1   # the proxy zeroes the request's seed, and the adapter then takes 1 (server.py: random_seed or 1)
SIM_AUTO_IMAGE=""
RENDERER_ARGS=()
RENDERER_COMMAND=()
RENDERER_SCENE_ARGS=()

sim_auto_refused() {   # <what to do instead> <key>…: FAIL when one of the keys is set
  local why="$1" k bad=""
  shift
  for k in "$@"; do [ -z "${!k:-}" ] || bad+="${bad:+, }$k"; done
  [ -z "$bad" ] || { phase "FAIL: RENDERER=sim-auto takes no $bad: $why"; return 1; }
}

# The input rules, before any download. stages.py sim_auto_errors holds the same rules, and a test runs both. Empty
# values are the defaults
renderer_validate() {
  local k p x wx
  # The checkpoint's camera mapping is for the camera of the NVIDIA scenes. This renderer does not check a plugin's own
  # camera (D37)
  # shellcheck disable=SC2086  # one key per word
  sim_auto_refused "drop it, or run the plugin with RENDERER=omnidreams or nurec" \
    $RENDERER_REFUSED_PLUGIN || return 1
  case " $RENDERER_DRIVERS " in *" ${DRIVER:-$RENDERER_DRIVER} "*) ;; *)
    phase "FAIL: RENDERER=sim-auto drives ${RENDERER_DRIVERS// / or }, not DRIVER=$DRIVER: give one of them, or no DRIVER for $RENDERER_DRIVER"
    return 1 ;;
  esac
  [ -z "${SUITE:-}" ] || case " $RENDERER_SUITES " in *" $SUITE "*) ;; *)
    phase "FAIL: RENDERER=sim-auto runs the scenes of ${RENDERER_SUITES// / or }, not SUITE=$SUITE: give one of them, SCENE_IDS of their scenes, or no scene for the default"
    return 1 ;;
  esac
  # an NVIDIA scene's first frame is fixed in its artifact (D44)
  [ -z "${START_OFFSET_US:-}" ] || [ -n "${NUREC_RUN:-}${SCENE_USDZ:-}" ] \
    || { phase "FAIL: RENDERER=sim-auto starts an NVIDIA scene from its first frame: drop START_OFFSET_US, or give a scene from your drives (NUREC_RUN)"; return 1; }
  # NVIDIA scenes carry their own map, ground and camera
  [ -n "${NUREC_RUN:-}${SCENE_USDZ:-}" ] \
    || sim_auto_refused "they belong to a scene from your drives: drop them, or give NUREC_RUN" SCENE_MAP GROUND FRONT_CAMERA \
    || return 1
  # shellcheck disable=SC2086  # one key per word
  { sim_auto_refused "it starts an NVIDIA scene of ${RENDERER_SUITES// / or } from its first frame: drop it, or give a scene from your drives (NUREC_RUN) with START_OFFSET_US" \
      $RENDERER_REFUSED_OWN_SCENE \
    && sim_auto_refused "scene edits and OpenSCENARIO change NuRec scenes: run them with RENDERER=nurec" $RENDERER_REFUSED_EDIT \
    && sim_auto_refused "AlpaGym weights run with RENDERER=nurec: give DRIVER=vavam, alpamayo1_5_1cam or alpamayo2_edge_1cam" \
      $RENDERER_REFUSED_DRIVER; } || return 1
  [ "${EGO:-closed}" = closed ] \
    || { phase "FAIL: RENDERER=sim-auto takes no EGO=$EGO: the logged path runs with RENDERER=nurec or recorded"; return 1; }
  [ "${HARMONIZER:-0}" = 0 ] \
    || { phase "FAIL: RENDERER=sim-auto takes no HARMONIZER=$HARMONIZER: the Harmonizer post-processes NuRec frames: drop it"; return 1; }
  [ "${SCENE_EDIT:-0}" = 0 ] \
    || { phase "FAIL: RENDERER=sim-auto takes no SCENE_EDIT=$SCENE_EDIT: scene edits run with RENDERER=nurec"; return 1; }
  [[ "${PLANNER_DELAY_MS:-0}" =~ ^0+$ ]] \
    || { phase "FAIL: RENDERER=sim-auto takes no PLANNER_DELAY_MS=$PLANNER_DELAY_MS: AlpaSim's renderer preset asserts a zero decision delay: drop it"; return 1; }
  # as stages.py FORMATS. renderer_gpu_check checks the value against the GPU
  case "${ATTENTION:-auto}" in auto|flash4|flex) ;; *)
    phase "FAIL: RENDERER=sim-auto takes ATTENTION=auto, flash4 or flex, not ATTENTION=$ATTENTION: give one of them, or none for auto"
    return 1 ;;
  esac
  # no launch path passes it: renderer_gpu_check places the renderer and the driver
  [ "${TOPOLOGY:-1gpu}" = 1gpu ] \
    || { phase "FAIL: RENDERER=sim-auto takes no TOPOLOGY=$TOPOLOGY: the runner places the renderer and the driver itself: drop it"; return 1; }
  # alpasim_block_imds makes no IMDS drop on Batch (stages.py validate_for refuses it too)
  [ -z "${AWS_BATCH_JOB_ID:-}" ] \
    || { phase "FAIL: RENDERER=sim-auto runs on BACKEND=ec2 (the default) only: the IMDS drop of its containers is made on EC2 runs"; return 1; }
  IFS=';' read -ra wx <<< "${WIZ_EXTRA:-}"
  for x in ${wx[@]+"${wx[@]}"}; do
    k="${x#"${x%%[!+~ ]*}"}"; k="${k%%[=@ ]*}"   # the Hydra key, as wizard_choices of run_alpasim.sh
    [ "$k" = "$RENDERER_WIZ_TAKEN" ] && continue
    renderer_prompt_rules "$x" "$k" || return 1   # alpasim_renderer.sh (D48)
    # the guardrail proxy takes a converted scene's camera only as the converter wrote it (D33, D44)
    [[ -z "${NUREC_RUN:-}${SCENE_USDZ:-}" || "$k" != runtime.extra_cameras* ]] || {
      phase "FAIL: RENDERER=sim-auto on a scene from your drives: the converter sets the one camera at the scene camera's own size, which the guardrail proxy checks: drop WIZ_EXTRA '$x'"
      return 1; }
    for p in "${RENDERER_WIZ_REFUSED[@]}"; do
      # shellcheck disable=SC2053  # $p is a glob pattern
      [[ "$k" != $p ]] || {
        phase "FAIL: RENDERER=sim-auto: the runner sets the camera, the chunking and its control step, the zero decision delay, the scenes and the one renderer with its guardrail: drop WIZ_EXTRA '$x' (choose the scenes with SCENE_IDS or SUITE, and cut a SUITE with scenes.limit_to_first_n=<n>)"
        return 1; }
    done
    case "$k" in
      # the keys of wizard_choices (stages.py WIZ_EXTRA_REFUSED), so that this check stands alone too
      deploy|runtime.renderer|runtime.renderer.kind|wizard|wizard.debug_flags|wizard.debug_flags.*|wizard.run_mode|trafficsim|trafficsim.model|runtime.endpoints|runtime.endpoints.trafficsim|runtime.endpoints.trafficsim.skip)
        phase "FAIL: RENDERER=sim-auto: WIZ_EXTRA '$x' changes the renderer, the traffic or the host's exposure: drop it (TRAFFIC chooses the traffic)"
        return 1 ;;
    esac
  done
  [ "${KEEP_STEPS:-0}" != 1 ] \
    || phase "WARNING: KEEP_STEPS=1: steps/ holds generated frames and stays in the run folder only: pai flywheel mine leaves world-model launches out, so the Policy export never takes them"
  # Alpamayo 1.5 is tested with NuRec (stages.py DRIVER_TYPES): a warning, not a refusal
  [ "${DRIVER:-$RENDERER_DRIVER}" != alpamayo1_5_1cam ] \
    || phase "WARNING: DRIVER=$DRIVER runs on its tested type, g6e.12xlarge, with NuRec; this renderer runs it as a test (the default is DRIVER=vavam)"
  return 0
}

# bin/run-gpu.sh SIM_AUTO_DEPLOYED is the same list. The OmniDreams check.py goes in as omnidreams_check.py: this
# check.py loads its shared rules from it
renderer_code() {
  local f to
  mkdir -p "$RENDERER_CODE" || return 1
  for f in sim_auto_renderer/Dockerfile sim_auto_renderer/fetch.py sim_auto_renderer/check.py \
      sim_auto_renderer/attention.py sim_auto_renderer/sim_auto_proxy.py omnidreams_renderer/guard_proxy.py \
      omnidreams_renderer/check.py omnidreams_renderer/scene.py map_check.py scene_edit_usdz.py \
      desktop/lib/sim_auto_guard.py desktop/lib/sim_auto_fetch.py alpasim_prompts/sim-auto.txt; do
    to="${f##*/}"; [ "$f" != omnidreams_renderer/check.py ] || to=omnidreams_check.py
    aws s3 cp "s3://$BUCKET/code/scripts/$f" "$RENDERER_CODE/$to" --quiet \
      || { phase "FAIL: cannot load scripts/$f (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  done
}

# Before the downloads: sets RENDERER_ATTENTION, DRIVER_GPU and RENDERER_AUX_GPU. Alpamayo 1.5 never shares a GPU
# (D36, D37)
renderer_gpu_check() {
  local mib n g0 g1 drv cap alone="" driver="${DRIVER:-$RENDERER_DRIVER}" want="${ATTENTION:-auto}"
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  if [[ " $RENDERER_FLEX_CAPS " == *" ${cap:-none} "* ]]; then
    [ "$want" != flash4 ] \
      || { phase "FAIL: RENDERER=sim-auto: ATTENTION=flash4 runs on compute capability ${RENDERER_FLASH4_CAPS// /, } only; GPU 0 has $cap: give ATTENTION=auto or flex, or launch on $RENDERER_FLASH4_TYPES"; return 1; }
    RENDERER_ATTENTION=flex
  elif [[ " $RENDERER_FLASH4_CAPS " == *" ${cap:-none} "* ]]; then
    RENDERER_ATTENTION=flash4
    [ "$want" != flex ] || RENDERER_ATTENTION=flex
  else
    phase "FAIL: RENDERER=sim-auto runs its generator on GPUs of compute capability ${RENDERER_FLASH4_CAPS// /, } (H100, H200, B200, B300) or $RENDERER_FLEX_CAPS (the RTX PRO 6000 of g7e), GPU 0 has ${cap:-none}: launch on a g7e type or on $RENDERER_FLASH4_TYPES (the default types)"
    return 1
  fi
  mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  n=$(grep -c '^[0-9][0-9]*$' <<< "$mib")
  g0=$(sed -n 1p <<< "$mib") g1=$(sed -n 2p <<< "$mib")
  [[ "$g0" =~ ^[0-9]+$ ]] || g0=0
  [[ "$g1" =~ ^[0-9]+$ ]] || g1=0
  if [ "$g0" -ge "$RENDERER_MIN_MIB" ] && [ "$g1" -ge "$RENDERER_MIN_MIB" ]; then
    DRIVER_GPU=1 RENDERER_AUX_GPU=1
    [ "$n" -lt 3 ] || RENDERER_AUX_GPU=2
  elif [ "$driver" = alpamayo1_5_1cam ]; then
    phase "FAIL: RENDERER=sim-auto with DRIVER=$driver needs 2 GPUs of 80 GB or more (the renderer alone on GPU 0, the driver on GPU 1): they cannot share one GPU; found: $(tr '\n' ' ' <<< "${mib:-none}")MiB: launch on g7e.12xlarge (this driver's default; --types g7e.12xlarge), or run the default DRIVER=vavam, which shares one 96 GB GPU"
    return 1
  elif [ "$g0" -ge "$RENDERER_SHARED_MIB" ]; then
    DRIVER_GPU=0 RENDERER_AUX_GPU=0
    phase "renderer: the renderer and the driver share GPU 0 (${g0} MiB; the generator needs 80 GB or more, the sharing is not measured: on a CUDA out-of-memory in the driver log, --types g7e.12xlarge gives the driver GPU 1)"
  else
    phase "FAIL: RENDERER=sim-auto needs one GPU of 90 GB or more (the renderer and DRIVER=$driver share it) or 2 GPUs of 80 GB or more (the renderer alone on GPU 0, the driver on GPU 1), found: $(tr '\n' ' ' <<< "${mib:-none}")MiB: launch on a g7e type (the default g7e.4xlarge, g7e.8xlarge or g7e.12xlarge)"
    return 1
  fi
  # The image and its wheels are CUDA 13
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [[ "${drv%%.*}" =~ ^[0-9]+$ ]] && [ "${drv%%.*}" -ge 580 ] \
    || { phase "FAIL: NVIDIA driver '${drv:-none}' is below 580 (CUDA 13, the renderer image): use a DLAMI with a newer driver"; return 1; }
  run_record param nvidia_driver "$drv"
  run_record param attention "$RENDERER_ATTENTION"
  [ "$DRIVER_GPU" = 0 ] || alone=" alone"
  phase "renderer: attention $RENDERER_ATTENTION (ATTENTION=$want on compute capability $cap); GPU 0 (${g0} MiB) the renderer$alone: its generator, Ludus and guardrail worker; GPU $DRIVER_GPU the driver; GPU $RENDERER_AUX_GPU physics and traffic; NVIDIA driver $drv"
}

# So that a later generator failure shows what each GPU held. It runs in the background and ends with the runner
renderer_gpu_log() {   # <wizard output log>
  until grep -qsF "$RENDERER_READY_MARK" "$1"; do
    kill -0 "$$" 2>/dev/null || return 0
    sleep 10
  done
  phase "renderer: GPU memory when the renderer is up (index, used, total): $(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader 2>/dev/null | paste -sd';' -)"
}

# A scene ID alone takes the newest artifact of that ID, which for some scenes is not the suite's. So each scene runs
# from its row of the first suite that has it (D24)
renderer_scene_check() {   # <AlpaSim tree>
  local csv="$HOME/pai-scene-suite.csv"
  if [ -n "${SUITE:-}" ]; then
    RENDERER_SCENE_ARGS=("scenes.suite_ids=[$SUITE]")
    phase "renderer: the scenes of the $SUITE suite of the pinned AlpaSim, each at the artifact of its row"
    return 0
  fi
  python3 -I "$RENDERER_CODE/check.py" scenes "$1/data/scenes/scene_suites" "$csv" \
      "$SCENE_IDS" ${SCENE_UUID:+"$SCENE_UUID"} \
    || { phase "FAIL: RENDERER=sim-auto runs the scenes of ${RENDERER_SUITES// / and } (above): give SCENE_IDS of these suites in the pinned AlpaSim's data/scenes/scene_suites, or no scene for the default"; return 1; }
  RENDERER_SCENE_ARGS=("scenes.suite_configs=[{csv_path:'$csv',t0_offset_us:0}]")
  phase "renderer: each scene runs its artifact of the first suite of ${RENDERER_SUITES// / and } that has it ($csv)"
}

renderer_prepare() {
  local ctx="$RENDERER_HOME/build" tree="${ALPASIM_TREE:-$PWD}"
  : "${PIN_SIM_AUTO_FLASHDREAMS_REF:?pins.env not loaded (the runner loads it before sourcing sim_auto.sh)}"
  : "${PIN_SIM_AUTO_COSMOS_FRAMEWORK_REF:?pins.env not loaded}" "${PIN_COSMOS_FRAMEWORK_REF:?pins.env not loaded}"
  : "${PIN_SIM_AUTO_HF_REV:?pins.env not loaded}"
  phase "WARNING: Cosmos 3 (Nano Sim-Auto) (nvidia/Cosmos3-Nano-Sim-Auto, OpenMDW-1.1) makes the frames: generated, not recorded. Videos of PhysicalAI-AV scenes are confidential, and NuRec stays the renderer of validation scores. Built on NVIDIA Cosmos"
  phase "renderer: the guardrails are Cosmos Guardrail (text checks of each session's prompts, face blur on every frame, fail closed); this repository runs them for every world-model renderer"
  renderer_budget_check $(( RENDERER_FETCH_TYPICAL_MIN + RENDERER_BUILD_TYPICAL_MIN + RENDERER_PREWIZARD_MIN + RENDERER_ROLLOUT_MIN + 5 )) \
    "the renderer's downloads and its image build (at their typical times), the steps before the wizard, the wizard and the uploads" \
    || return 1
  sudo rm -rf "$RENDERER_HOME" && mkdir -p "$ctx/pai" "$RENDERER_HOME/hf/hub" "$RENDERER_HOME/guard-hf/hub" \
    || { phase "FAIL: cannot make $RENDERER_HOME"; return 1; }
  phase "renderer: FlashDreams@${PIN_SIM_AUTO_FLASHDREAMS_REF:0:12}, cosmos-framework@${PIN_SIM_AUTO_COSMOS_FRAMEWORK_REF:0:12} (the generator) and cosmos-framework@${PIN_COSMOS_FRAMEWORK_REF:0:12} (the guardrail worker)"
  renderer_checkout https://github.com/NVIDIA/flashdreams.git "$ctx/flashdreams" "$PIN_SIM_AUTO_FLASHDREAMS_REF" || return 1
  run_record code flashdreams-sim-auto https://github.com/NVIDIA/flashdreams "$PIN_SIM_AUTO_FLASHDREAMS_REF"
  renderer_checkout https://github.com/NVIDIA/cosmos-framework.git "$ctx/cosmos-framework" "$PIN_SIM_AUTO_COSMOS_FRAMEWORK_REF" \
    || return 1
  run_record code cosmos-framework-sim-auto https://github.com/NVIDIA/cosmos-framework "$PIN_SIM_AUTO_COSMOS_FRAMEWORK_REF"
  renderer_checkout https://github.com/NVIDIA/cosmos-framework.git "$ctx/guard-framework" "$PIN_COSMOS_FRAMEWORK_REF" || return 1
  run_record code cosmos-framework https://github.com/NVIDIA/cosmos-framework "$PIN_COSMOS_FRAMEWORK_REF"
  renderer_fetch "$tree" "$ctx/cosmos-framework" || return 1
  renderer_attention_config || return 1
  renderer_build "$ctx" "$tree" || return 1
  run_record param renderer_checkpoint "nvidia/Cosmos3-Nano-Sim-Auto@$PIN_SIM_AUTO_HF_REV"
  run_record param renderer_cadence "$RENDERER_CADENCE"
  run_record param renderer_resolution "$RENDERER_RESOLUTION"
  run_record param renderer_seed "$RENDERER_SEED"
  run_record param guardrail cosmos-guardrail1
  run_record attribution "Built on NVIDIA Cosmos"
}

# Only this step has the Hugging Face token. Every HF cache variable, the Xet cache too, points into the renderer's
# own folder, never the shared one
renderer_fetch() {   # <AlpaSim tree> <the generator's cosmos-framework checkout>
  local out log="$RENDERER_HOME/fetch.log" kind name rev src
  phase "renderer: the pinned Cosmos 3 (Nano Sim-Auto) checkpoint, its auxiliary models and the guardrail files (up to $RENDERER_FETCH_MIN min)"
  out=$(env -u HF_HUB_CACHE -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_DATASETS_CACHE \
        HF_HOME="$RENDERER_HOME/hf" HF_XET_CACHE="$RENDERER_HOME/xet" HF_HUB_DISABLE_TELEMETRY=1 \
        timeout "${RENDERER_FETCH_MIN}m" uvx --with "huggingface_hub[hf_xet]==$PIN_HF_HUB_VERSION" \
        python -I "$RENDERER_CODE/fetch.py" --hf-home "$RENDERER_HOME/hf" --guard-hf-home "$RENDERER_HOME/guard-hf" \
        --alpasim "$1" --cosmos "$2" --guard-fetch "$RENDERER_CODE/sim_auto_fetch.py" 2> "$log") \
    || { tail -5 "$log"; grep -qE "401|403|GatedRepo" "$log" \
           && echo "(gated: accept the licence of nvidia/Cosmos-Guardrail1 on huggingface.co with the token's account)"
         phase "FAIL: the renderer's downloads (above)"; return 1; }
  # the container's non-root user reads the caches through read-only mounts
  sudo chmod -R a+rX "$RENDERER_HOME/hf" "$RENDERER_HOME/guard-hf" \
    || { phase "FAIL: cannot open the renderer caches for reading"; return 1; }
  while IFS=$'\t' read -r kind name rev src; do
    [ "$kind" = model ] && run_record model "$name" "$rev" "$src"
  done <<< "$out"
  phase "renderer: $(grep -c '^model' <<< "$out") model(s) checked and recorded"
}

# flash4 reads the released config.json, flex attention.py's copy, which links to the snapshot's other entries.
# run.json records the config's sha256 and the keys that the copy changes (D37)
renderer_attention_config() {
  local snap out sha
  snap=$(RENDERER_ATTENTION=flash4 renderer_checkpoint "$RENDERER_HOME/hf")
  if [ "$RENDERER_ATTENTION" = flex ]; then
    out=$(python3 -I "$RENDERER_CODE/attention.py" flex "$snap" "$(renderer_checkpoint "$RENDERER_HOME/hf")") \
      || { phase "FAIL: cannot write the FlexAttention copy of the Cosmos 3 (Nano Sim-Auto) config (above): the checkpoint's config.json is not the one of SIM_AUTO_HF_REV"; return 1; }
    sha=$(awk -F'\t' '$1 == "sha256" {print $2}' <<< "$out")
    run_record param renderer_config_changes "$(awk -F'\t' '$1 == "change" {printf "%s%s=%s", sep, $2, $4; sep=","}' <<< "$out")"
    phase "renderer: the generator reads the FlexAttention copy of the released config ($(awk -F'\t' '$1 == "change" {printf "%s%s: %s -> %s", sep, $2, $3, $4; sep="; "}' <<< "$out"))"
  else
    sha=$(sha256sum "$snap/config.json" 2>/dev/null | cut -d' ' -f1)
    phase "renderer: the generator reads the released config (FlashAttention-4)"
  fi
  [ -n "$sha" ] || { phase "FAIL: no config.json in $snap"; return 1; }
  run_record param renderer_config_sha256 "$sha"
}

# Built on the default bridge, so the IMDS drop applies to its RUN steps. Its tag names the commits and the code that
# went in (D5)
renderer_build() {   # <build context with the checkouts> <AlpaSim tree>
  local ctx="$1" tree="$2" key rc a="$2/src/cosmos3_sim_auto" w="$2/src/grpc/alpasim_grpc/v0"
  { cp "$RENDERER_CODE/Dockerfile" "$ctx/Dockerfile" \
      && cp "$RENDERER_CODE/guard_proxy.py" "$RENDERER_CODE/sim_auto_proxy.py" "$RENDERER_CODE/sim_auto_guard.py" "$ctx/pai/" \
      && mkdir -p "$ctx/src/cosmos3_sim_auto" "$ctx/src/grpc/alpasim_grpc/v0" \
      && cp "$a"/*.py "$a/cosmos-framework-block-preview.patch" "$ctx/src/cosmos3_sim_auto/" \
      && cp "$w/common.proto" "$w/sensorsim.proto" "$w/video_model.proto" "$ctx/src/grpc/alpasim_grpc/v0/" \
      && cp "$HOME/.local/bin/uv" "$ctx/uv" && printf '**/.git\n' > "$ctx/.dockerignore"; } \
    || { phase "FAIL: cannot stage the renderer image"; return 1; }
  key=$( { cat "$ctx/Dockerfile" "$ctx/pai/guard_proxy.py" "$ctx/pai/sim_auto_proxy.py" "$ctx/pai/sim_auto_guard.py" \
      "$ctx/src/cosmos3_sim_auto/"*.py "$ctx/src/cosmos3_sim_auto/cosmos-framework-block-preview.patch" \
      "$ctx/src/grpc/alpasim_grpc/v0/"*.proto; echo "$PIN_OMNIDREAMS_CUDA_BASE $PIN_SIM_AUTO_WIRE_PIP"; } | sha256sum | cut -c1-12)
  SIM_AUTO_IMAGE="$RENDERER_IMAGE_NAME:${PIN_SIM_AUTO_FLASHDREAMS_REF:0:12}-${PIN_SIM_AUTO_COSMOS_FRAMEWORK_REF:0:12}-$key"
  phase "renderer: building $SIM_AUTO_IMAGE (local only, never pushed; up to $RENDERER_BUILD_MIN min)"
  timeout "${RENDERER_BUILD_MIN}m" sudo docker build -t "$SIM_AUTO_IMAGE" --build-arg "CUDA_BASE=$PIN_OMNIDREAMS_CUDA_BASE" \
    --build-arg "WIRE_PIP=$PIN_SIM_AUTO_WIRE_PIP" "$ctx" > "$RENDERER_HOME/image-build.log" 2>&1
  rc=$?
  aws s3 cp "$RENDERER_HOME/image-build.log" "$S3/renderer-image-build.log" --quiet 2>/dev/null || true
  [ "$rc" = 0 ] || { tail -20 "$RENDERER_HOME/image-build.log"; phase "FAIL: the renderer image build (rc=$rc; renderer-image-build.log)"; return 1; }
  run_record image "$SIM_AUTO_IMAGE"
  phase "renderer: image built"
}

# The generator's --checkpoint under an HF home. The flex copy's links are relative, so they resolve in the container's
# mount too
renderer_checkpoint() {   # <the HF home: /pai/hf in the container, $RENDERER_HOME/hf on the host>
  if [ "$RENDERER_ATTENTION" = flex ]; then printf '%s/%s' "$1" "$RENDERER_FLEX_DIR"; return 0; fi
  printf '%s/hub/models--nvidia--Cosmos3-Nano-Sim-Auto/snapshots/%s' "$1" "$PIN_SIM_AUTO_HF_REV"
}

# 0.0.0.0 binds inside the container only: renderer_dryrun_check refuses a published port or host networking. The
# guard worker runs offline. The generator listens on the loopback, and the proxy starts it without the base image's
# CUDA LD_LIBRARY_PATH (D3, D6, D36)
renderer_command() {
  local kv genv=(HOME=/home/flashdreams PATH=/usr/local/bin:/usr/bin:/bin HF_HOME=/pai/guard-hf HF_HUB_OFFLINE=1
                 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never UV_PYTHON_INSTALL_DIR=/opt/uv-python
                 UV_CACHE_DIR=/home/flashdreams/.cache/uv-hf-cli COSMOS_TRAINING=0 COSMOS_INTERNAL=0
                 IMAGINAIRE_HF_CLI_ENVIRONMENT=/home/flashdreams/hf-cli-env-guard HF_MODULES_CACHE=/tmp/pai-guard-modules)
  RENDERER_COMMAND=(/opt/cosmos/bin/python -I /opt/pai-renderer/sim_auto_proxy.py --host 0.0.0.0 --port "{port}"
    --upstream-port "$RENDERER_UPSTREAM_PORT" --start-timeout-s "$RENDERER_START_S" --log-dir "$RENDERER_LOG_DIR"
    --guard-python /opt/cosmos-framework/.venv/bin/python --guard-script /opt/pai-renderer/sim_auto_guard.py)
  for kv in "${genv[@]}"; do RENDERER_COMMAND+=(--guard-env "$kv"); done
  # A scene from your drives: the proxy gives the generator its FTheta camera and AlpaSim the scene camera's own model
  # and size (D33, D44)
  [ -z "$RENDERER_SCENE_PROXY" ] || RENDERER_COMMAND+=(--scene-camera "$RENDERER_SCENE_MOUNT")
  RENDERER_COMMAND+=(-- /opt/cosmos/bin/python -m cosmos3_sim_auto.launch --ports "$RENDERER_UPSTREAM_PORT"
    --checkpoint "$(renderer_checkpoint /pai/hf)" --output-dir "$RENDERER_LOG_DIR" --cadence "$RENDERER_CADENCE"
    --resolution "$RENDERER_RESOLUTION")
}

# After WIZ_EXTRA, whose camera, chunking and renderer service keys renderer_validate refuses. The preset's volumes
# and command read the checkpoint and image defines. The service's environments replace the preset's list, which
# passes HF_TOKEN. Alpamayo 2 Edge's subsample and warm-up come last, so they win over the chunking's and the driver
# config's values (D41)
renderer_wizard_args() {
  local vols envs cmd mounts=("$RENDERER_HOME/hf:/pai/hf:ro" "$RENDERER_HOME/guard-hf:/pai/guard-hf:ro")
  renderer_command
  [ -z "$RENDERER_SCENE_PROXY" ] || mounts+=("$RENDERER_SCENE_PROXY:$RENDERER_SCENE_MOUNT:ro")
  vols=$(renderer_hydra_list "${mounts[@]}") || return 1
  envs=$(renderer_hydra_list HF_HOME=/pai/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    HF_MODULES_CACHE=/tmp/pai-hf-modules TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions \
    PYTHONUNBUFFERED=1) || return 1
  cmd=$(renderer_hydra_list "${RENDERER_COMMAND[@]}") || return 1
  RENDERER_ARGS=(renderer=cosmos3_sim_auto "defines.cosmos3_sim_auto_image=$SIM_AUTO_IMAGE"
    "defines.cosmos3_sim_auto_checkpoint=$(renderer_checkpoint "$RENDERER_HOME/hf")"
    "services.renderer.image=$SIM_AUTO_IMAGE" services.renderer.external_image=true
    services.renderer.pull_policy=never services.renderer.workdir=/workspace
    "services.renderer.volumes=$vols" "services.renderer.environments=$envs" "services.renderer.command=$cmd"
    runtime.endpoints.renderer.n_concurrent_rollouts=1
    "services.physics.gpus=[$RENDERER_AUX_GPU]" "services.trafficsim.gpus=[$RENDERER_AUX_GPU]")
  [ "${DRIVER:-}" != alpamayo2_edge_1cam ] \
    || RENDERER_ARGS+=("driver.inference.subsample_factor=$RENDERER_A2E_SUBSAMPLE"
      "runtime.simulation_config.force_gt_duration_us=$RENDERER_A2E_FORCE_GT_US")
  return 0
}

# The dry run downloads the run's scenes. --reuse checks the configs of this run's scene-cache dry run (the same
# arguments), so no second dry run writes that cache outside its lock (D14)
renderer_dryrun_check() {   # [--reuse <log dir of that dry run>] <log dir> <the wizard's driver preset> <wizard arguments…>
  local dir preset from=""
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
  "$HOME/.local/bin/uv" run --with "${PIN_DRIVER_PLUGIN_PIP// /,}" python -I "$RENDERER_CODE/check.py" dryrun "$dir" \
      --image "$SIM_AUTO_IMAGE" --command "${RENDERER_COMMAND[*]}" --driver-gpu "$DRIVER_GPU" --driver "$preset" \
    || { phase "FAIL: the wizard's configs do not run the renderer that the runner set (D14, above)"; return 1; }
  phase "renderer: the dry-run configs run $SIM_AUTO_IMAGE with the guardrail proxy on the compose bridge (no host port), the driver $preset on GPU $DRIVER_GPU"
}

# guard_proxy.py STOP_MARK (a check failed) or END_MARK (the guard worker or the generator ended or did not answer)
# fails the run
renderer_stopped() {   # <wizard output log> <log dir>
  local mark
  for mark in "guard_proxy: STOP" "guard_proxy: END"; do
    grep -qsF "$mark" "$1" || grep -rqsF "$mark" "$2/txt-logs" || continue
    case "$mark" in
      *STOP) phase "FAIL: the Cosmos guardrails stopped the renderer (guard_proxy: STOP above): the run is not complete" ;;
      *) phase "FAIL: the guardrail worker or the Cosmos 3 (Nano Sim-Auto) generator of the renderer ended or did not start, or the proxy could not check a frame (guard_proxy: END above, and the generator's and Ludus' lines in the renderer's log in the wizard's txt-logs): the run is not complete" ;;
    esac
    return 0
  done
  return 1
}
