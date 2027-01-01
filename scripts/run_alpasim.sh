#!/bin/bash
# =============================================================================
# run_alpasim.sh: Stage 8, AlpaSim closed-loop evaluation (official tutorial Level 1)
#
# What it does: alpasim_wizard downloads the scenes, starts the microservices (docker compose), runs the
#       simulation and writes the metrics and videos.
#       DRIVER selects the driver (default VaVAM; Alpamayo (1) and (1.5) need about 40 GB, (1.5) + CFG about 60 GB,
#       Alpamayo 2 Super about 72 GB).
# Instance: a GPU with RT cores (the NuRec renderer needs them; g6e = L40S 48 GB), Base DLAMI (Docker included).
#       alpamayo2 needs a GPU with 80 GB or more in addition to the renderer's (for example g7e.12xlarge).
# Output: s3://$BUCKET/runs/stage=alpasim/dt=<dt>/run_id=<RUN_ID>/ with aggregate/ + videos/ (rollout videos) + all logs
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
SECRET_ARN="${SECRET_ARN:-}"
# Drivers: vavam (default) / alpamayo1 / alpamayo1_5 / alpamayo1_5_cfg_guidance / alpamayo1_5_1cam / alpamayo2
#   (Alpamayo 2 Super) / alpamayo2_edge / alpamayo2_edge_1cam (Alpamayo 2 Edge in its own venv, scripts/alpasim_a2e_driver/)
#   / DRIVER=a2e_robotics_1cam [A2ER_MODE=indoor|offroad] [A2ER_INSTRUCTION=...] (Alpamayo 2 Edge for Robotics in its
#   own venv, scripts/alpasim_a2er_driver/; research or evaluation only)
#   HF: alpamayo1 = nvidia/Alpamayo-R1-10B, 1.5 = nvidia/Alpamayo-1.5-10B + nvidia/Cosmos-Reason2-8B (gated),
#   alpamayo2 = nvidia/Alpamayo2-Super (about 70 GB, inference peak about 72 GB: it needs one GPU of 80 GB or more
#   for itself)
# Licences (NOTICE / THIRD_PARTY_LICENSES.md):
#   vavam (default) = VaVAM-B of valeoai/VideoActionModel v1.0.0. The weights are under the VideoActionModel
#     Research-Only RAIL-M (academic and research use only; the upstream README excludes products and commercial
#     use), the code is MIT. Use it only for research and evaluation.
#   alpamayo1 / alpamayo1_5* / alpamayo2 / alpamayo2_edge*: the weights are under OpenMDW-1.1, the code under
#     Apache-2.0.
#   a2e_robotics_1cam: the weights are under the NVIDIA OneWay Noncommercial License (research or evaluation only),
#     the code under Apache-2.0.
# Custom driver (DRIVER_PLUGIN=s3://.../models/alpasim/<plugin>/[.../]<file>.whl + DRIVER_PLUGIN_SHA256, opt-in;
#   scripts/driver_plugin.sh, docs/nurec-alpasim-extras.md §6): DRIVER is the plugin's driver/<name>.yaml (no
#   default). The weights are DRIVER_WEIGHTS ([DRIVER_WEIGHTS_SHA256]), the data DRIVER_DATA ([DRIVER_DATA_SHA256]),
#   the dependencies [DRIVER_PLUGIN_REQUIREMENTS_SHA256]. The code, weights and licence belong to the author.
# RENDERER=omnidreams takes the same default driver, vavam (alpamayo1_5_1cam and alpamayo2_edge_1cam are the others;
# as bin/run-gpu.sh and stages.py validate_params)
if [ -n "${DRIVER_PLUGIN:-}" ]; then DRIVER="${DRIVER:-}"; else DRIVER="${DRIVER:-vavam}"; fi
# Scenes: SCENE_IDS (comma-separated clipgt-... IDs, the wizard's scenes.clip_ids) or SUITE (a suite ID, the file stem
# of data/scenes/scene_suites/<suite>.csv: scenes.suite_ids). If neither is set, the wizard default applies. A scene ID
# takes the newest artifact of that ID; SCENE_UUID (with one SCENE_IDS scene) pins one artifact, the uuid of its row in
# the pinned data/scenes/clip_catalog.csv: the wizard then gets a one-row suite file (scenes.suite_configs; AlpaSim
# data/scenes/scene_suites/README.md). run.json records every NVIDIA scene with its sha256
# (scripts/alpasim_scenes.py).
SCENE_IDS="${SCENE_IDS:-}"
SUITE="${SUITE:-}"
# A route b scenario (TRANSFER_AUTO_RUN: the run ID of a cosmos3-auto run of a scenario): route_b_scene
# (scripts/alpasim_renderer.sh) builds the scene of the run from it, its WSM run and its preview run, for
# RENDERER=sim-auto (its default: stages.py TRANSFER_AUTO_RENDERER) or omnidreams.
TRANSFER_AUTO_RUN="${TRANSFER_AUTO_RUN:-}"
[ -z "$TRANSFER_AUTO_RUN" ] || RENDERER="${RENDERER:-sim-auto}"
# RENDERER=omnidreams without a scene: the scene of AlpaSim's managed_flashdreams preset (stages.py OMNIDREAMS_SCENE)
[ "${RENDERER:-}" != omnidreams ] || [ -n "$SCENE_IDS$SUITE${SCENE_USDZ:-}${NUREC_RUN:-}$TRANSFER_AUTO_RUN" ] \
  || SCENE_IDS=clipgt-01d503d4-449b-46fc-8d78-9085e70d3554
# RENDERER=sim-auto: the same scene (stages.py OMNIDREAMS_SCENE), so the two world models can be compared on it, or a
# scene from your drives (D44)
[ "${RENDERER:-}" != sim-auto ] || [ -n "$SCENE_IDS$SUITE${SCENE_USDZ:-}${NUREC_RUN:-}$TRANSFER_AUTO_RUN" ] \
  || SCENE_IDS=clipgt-01d503d4-449b-46fc-8d78-9085e70d3554
SCENE_UUID="${SCENE_UUID:-}"
# The bytes of the one scene of the run (SCENE_SHA256 = 64 hex: a library scenario's sha256:; docs/nurec-alpasim-extras.md
# §4). A NuRec scene of this pipeline is checked when it is downloaded (own_scene.sh scene_sha256_check), an NVIDIA
# scene by the sha256 of its cached file (scripts/alpasim_scenes.py): before the wizard when the shared scene cache
# prepared it, else after the wizard. Other bytes stop the run with "FAIL: scene sha256 <got> is not <want>". Without
# it, run.json records the value.
SCENE_SHA256="${SCENE_SHA256:-}"
# A NuRec scene of this pipeline (the S3 URI of artifacts/last.usdz from launch nurec). AlpaSim loads it
# through a one-row clip catalog (scenes.clip_catalog_csvs, artifact_repository=local) and a one-row suite
# (scenes.suite_configs) with the scene_id of the USDZ's metadata.yaml (no clash with NVIDIA's clipgt-...; own_scene.sh
# own_scene_suite_files). NuRec makes no map.
SCENE_USDZ="${SCENE_USDZ:-}"
# The map of a NuRec scene (SCENE_USDZ; SCENE_MAP=s3://.../datasets|runs|maps/.../map.xodr, opt-in;
# docs/nurec-alpasim-extras.md §8): an OpenDRIVE map of the same drive. scripts/own_scene.sh checks it with AlpaSim's
# MAP route rule and adds it to this run's copy of the scene as map.xodr.
SCENE_MAP="${SCENE_MAP:-}"
# The rollout start of a NuRec scene of this pipeline (START_OFFSET_US = µs from the first rig pose):
# scripts/own_scene.sh gives it to the wizard, and the map check uses the same value. Empty = the own_scene.sh default.
# WIZ_EXTRA cannot change it (own_scene_start_check).
START_OFFSET_US="${START_OFFSET_US:-}"
# The rollout start of an NVIDIA scene (SCENE_START_US = µs from the scene's first rig pose; needs SCENE_UUID): a row of
# the scene's one-row suite file (event_t0_us) sets it (own_scene.sh scene_start_check).
SCENE_START_US="${SCENE_START_US:-}"
# The camera of a NuRec scene (NUREC_RUN or SCENE_USDZ) that DRIVER=alpamayo2_edge_1cam takes as its front wide
# camera (FRONT_CAMERA=camera_front of a Boreas import; scripts/own_scene.sh own_scene_front_camera), or that
# RENDERER=omnidreams or sim-auto starts the world model from (renderer_own_scene). Empty = camera_front_wide_120fov.
FRONT_CAMERA="${FRONT_CAMERA:-}"
# The reasoning budget of DRIVER=alpamayo2_edge* (a2e_driver.sh writes it into settings.json; run.json records it).
# Empty = A2E_DEFAULT_REASONING_TOKENS
A2E_REASONING_TOKENS="${A2E_REASONING_TOKENS:-}"
# The fine-tuned model of DRIVER=alpamayo2_edge*: the run ID of an alpamayo2edgesft run. a2e_driver.sh loads its last
# model/checkpoint-<N>/ from its run folder in place of the weights of nvidia/Alpamayo2-Edge (no copy to datasets/).
# Empty = the release weights at A2E_REV
A2E_CHECKPOINT_RUN="${A2E_CHECKPOINT_RUN:-}"
# DRIVER=a2e_robotics_1cam: the model's mode (indoor, the default, or offroad) and the language goal of indoor (empty =
# A2ER_DEFAULT_INSTRUCTION of a2er_driver.sh). The check below runs before the default
A2ER_MODE="${A2ER_MODE:-}"
A2ER_INSTRUCTION="${A2ER_INSTRUCTION:-}"
# OpenSCENARIO (OPENSCENARIO=s3://.../datasets/.../<name>.xosc OPENSCENARIO_TRACKS="Lead:4[,...]";
# docs/openscenario.md): on the map of a NuRec scene of this pipeline, the tracks bound to the file's entities move
# along the paths that esmini writes (scripts/openscenario.sh; the entities do not react to the driver). All checks run
# before the clone.
OPENSCENARIO="${OPENSCENARIO:-}"
OPENSCENARIO_TRACKS="${OPENSCENARIO_TRACKS:-}"
# Other traffic (TRAFFIC=replay|catk|track_idm, docs/nurec-alpasim-extras.md §9): replay (default) plays the logged
# paths. catk is AlpaSim's reactive traffic (SMART + CAT-K, the wizard's trafficsim=catk): it plays the log up to the
# handover time, then predicts the other vehicles from the ego plan. The weights are in AlpaSim's Git LFS
# (data/trafficsim-models). A NuRec scene of this pipeline needs a map. track_idm is AlpaSim's track-based IDM (the
# wizard's trafficsim=track_idm): each agent keeps its logged path, and vehicles and riders brake for the ego and each
# other. It runs as one CPU container and needs no weights, scene data or map.
TRAFFIC="${TRAFFIC:-replay}"
# The requirements that this launch checks (REQUIREMENT=REQ-1[,REQ-2], launch alpasim only;
# docs/design/safety-evidence.md D6): run.json records only the IDs (the text and rationale stay in the requirements
# tool). The IDs go into UserData, run.json and the lineage, so use IDs that are not confidential.
REQUIREMENT="${REQUIREMENT:-}"
# The ego vehicle (EGO=closed|logged, docs/nurec-alpasim-extras.md §4): closed (default) is the closed loop. logged
# drives on the logged path (physics, trafficsim and controller are skipped; scripts/log_replay.sh), and AlpaSim's
# scorer compares the driver's plans with the logged future.
EGO="${EGO:-closed}"
# The camera frames (RENDERER=nurec|recorded|omnidreams): nurec (default) is the NuRec renderer. recorded runs the same
# launch twice with EGO=logged and shows the driver of the second pass the logged camera frames instead of NuRec
# (scripts/log_replay.sh; a launch nurec scene and Alpamayo (1) and (1.5) only). The results of the NuRec pass go to
# nurec/aggregate/ and nurec/videos/. Note: the videos of the logged pass are real PhysicalAI-AV footage
# (confidential). omnidreams: the OmniDreams world model makes the front-wide camera of vavam, alpamayo1_5_1cam,
# alpamayo2_edge_1cam (D35) or a driver plugin of that one camera (D32) on NVIDIA scenes of the public_2601_video_model
# and public_2604 suites, or on
# a scene from your drives (NUREC_RUN / SCENE_USDZ: renderer_own_scene converts it, D27-D31; the driver gets its frames
# in the scene camera's own model and size, D33), with the Cosmos guardrails (scripts/alpasim_renderer.sh;
# docs/design/generative-simulation.md). NuRec stays the renderer of validation scores, and the videos of omnidreams on
# PhysicalAI-AV scenes are confidential. sim-auto (scripts/sim_auto_renderer/sim_auto.sh): Cosmos3-Nano-Sim-Auto on the
# same scenes, also a scene from your drives (the same converter at its 832x480 frame and 399,996 us control step, D44).
RENDERER="${RENDERER:-nurec}"
# ATTENTION=auto|flash4|flex (RENDERER=sim-auto only): the attention of its generator (sim_auto.sh renderer_gpu_check,
# docs/design/generative-simulation.md D37); empty is auto
ATTENTION="${ATTENTION:-}"
# The world-model renderers: omnidreams (scripts/alpasim_renderer.sh) and sim-auto (scripts/sim_auto_renderer/sim_auto.sh,
# which defines the same renderer_* functions on top of that helper)
world_model_renderer() { case "$RENDERER" in omnidreams|sim-auto) return 0 ;; esac; return 1; }
# GPU placement: AlpaSim's 2gpu topology puts 3 driver replicas on GPU 0 (for small drivers; with Alpamayo 10B that
# is about 120 GB). One driver replica cannot span GPUs. Thus the topology stays 1gpu, and with 2 or more GPUs only
# the driver moves to GPU 1 (services.driver.gpus=[1]). The renderer, physics and trafficsim stay on GPU 0 (checked
# in the AlpaSim source). trafficsim=track_idm sets no GPU for its one container (gpus: null, which wins over the
# topology's slots); RENDERER=sim-auto still places it on RENDERER_AUX_GPU (a command-line override wins over the
# config group), where it computes on the CPU.
TOPOLOGY="${TOPOLOGY:-1gpu}"
DRIVER_GPU="${DRIVER_GPU:-}"
WIZARD_TIMEOUT="${WIZARD_TIMEOUT:-90m}"
# The seconds that the runtime waits for the driver to start (AlpaSim default 120). If empty, every driver except VaVAM
# gets 900 s: Alpamayo loads 10B + Cosmos-Reason2 8B (about 38 GB) first (the AlpaSim docs recommend 600 or more).
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-}"
# ALPASIM_REF: the pinned AlpaSim commit (default PIN_ALPASIM_REF, for reproducibility; docs/pinned-dependencies.md).
# It is also the key of the image cache. The default comes from pins.env after the billing guard.
# The ECR cache of the alpasim-base image (a repository that PhysicalAiAutoBase makes). 0 turns it off.
IMAGE_CACHE="${IMAGE_CACHE:-1}"
ECR_REPO="${ECR_REPO:-pai-auto/cache/alpasim-base}"
# The BuildKit layer cache (an ECR remote cache). On an image cache miss (= a new AlpaSim commit), the build uses
# the unchanged layers again (the CUDA base, apt, most dependencies). The cache tag is overwritten, so it has its
# own repository.
BUILD_CACHE_REPO="${BUILD_CACHE_REPO:-pai-auto/cache/alpasim-buildcache}"
# Harmonizer (HARMONIZER=1): the post-process that NVIDIA's NuRec renderer provides (NuRec's serve-grpc
# --enable-harmonizer), used as provided. A diffusion model (based on Cosmos-Predict2 0.6B) corrects rendering artefacts
# in novel views. The NuRec docs recommend it in place of the older Fixer / Difix
# (docs.nvidia.com/nurec/nurec/harmonizer.html; flags in api/grpc_api_guide.html). The weights
# are HF nvidia/Harmonizer (NVIDIA Open Model License), downloaded from a revision-pinned URL (HARMONIZER_URL,
# default PIN_HARMONIZER_URL). The flag only loads the model: NuRec applies it to a frame only when the render request
# asks (RGBRenderRequest.apply_harmonizer). The harmonizer patch (scripts/alpasim_patches.sh ALPASIM_HARMONIZER_PATCH)
# makes the pinned AlpaSim ask on each request.
HARMONIZER="${HARMONIZER:-0}"
# Reasoning view (REASONING_OVERLAY=1): in addition to the default video (DEFAULT), also draw AlpaSim's
# REASONING_OVERLAY layout (camera image + the driver's reasoning text + an ego-centred path plot). Only drivers that
# return reasoning (Alpamayo (1), Alpamayo (1.5) and Alpamayo 2) have text. The output goes to the same
# videos/<scene>/<rollout>/ as *_reasoning_overlay.mp4.
REASONING_OVERLAY="${REASONING_OVERLAY:-0}"
# Planner latency (PLANNER_DELAY_MS, whole ms; 0, the default, is upstream's): AlpaSim's
# runtime.simulation_config.planner_delay_us. AlpaSim calls the driver synchronously, so the driver's own inference
# time never moves simulated time. With a delay, the controller follows each plan that long after the frames that the
# plan was made from (the DelayBuffer of AlpaSim's event loop), as an onboard stack does.
PLANNER_DELAY_MS="${PLANNER_DELAY_MS:-0}"
# The steps of each rollout as the driver saw them (KEEP_STEPS=1; docs/design/byo-models.md D2): the frames, the ego
# poses, the route, the plans, the recorded path and the rig's cameras, from each rollout's own rollout.asl, to steps/
# of the run folder (record_rollout_steps below). Off by default: the frames of a run can be gigabytes.
KEEP_STEPS="${KEEP_STEPS:-0}"
# CPU_DECODE=1 (opt-in): the built-in Alpamayo drivers decode the camera images on the CPU (driver_decode_args below)
CPU_DECODE="${CPU_DECODE:-0}"
# Weights trained by AlpaGym (launch alpagym / the Step Functions improve loop): ALPAGYM_RUN=<AlpaGym run ID> ->
# driver/ of its run folder (run_alpagym.sh converts them to the Alpamayo (1.5) driver format). The
# driver is alpamayo1_5. As in AlpaGym's ONBOARDING "Evaluate a Checkpoint in AlpaSim", they go to defines.drivers
# (/mnt/drivers in the container), and driver.model.checkpoint_path points to them.
ALPAGYM_RUN="${ALPAGYM_RUN:-}"
# Scene edit (SCENE_EDIT=1, opt-in; scripts/scene_edit.sh, docs/alpasim-scene-edit.md): applies the AlpaSim scene-edit
#   patch for 0fceec9 (scripts/patches/) to a separate directory ~/alpasim-scene-edit and runs from there.
#   The default path does not change.
#   ASSET_SWAP="4:12,0:7" (object 4 gets the look of asset 12), EXCLUDE_OBJECTS="107,106" (remove objects),
#   NAV_TEXT="Turn left in 40m" (a fixed navigation text for Alpamayo (1.5)), ASSET_SWAP_SCALE (the scale of the
#   replacement PLY, default 1: its own size)
SCENE_EDIT="${SCENE_EDIT:-0}"
# One output prefix per run (with a shared prefix, a later run overwrites the outputs, and the output count also
# counts the earlier run). RUN_ID comes only from the starter of the run (bin/run-gpu.sh, Step Functions, Batch);
# without it, the runner stops after its billing guard.
RUN_ID="${RUN_ID:-}"
LOG=/home/ubuntu/alpasim.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard (minutes), 10 minutes before the user data's: UD_GUARD_MIN is the user data's shutdown -h +N, from
# the starter of the run (the stage's guard: stacks/sfn_runner/stages.py, or [stages.alpasim] guard_min of pai.toml).
# Without it, the runner stops at once.
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch alpasim)"; sudo shutdown -h +2; exit 1; }
GUARD_MIN=$(( UD_GUARD_MIN - 10 ))
sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true   # billing guard
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpasim)"; sudo shutdown -h +2; exit 1; }
# The run's folder, runs/stage=alpasim/dt=<dt>/run_id=<RUN_ID>/: the only one its role writes (scripts/run_paths.sh
# with layout.py next to it)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts alpasim "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
# GUARD_END, the billing guard's time (the measures and the post_eval hooks of a plugin run end 10 minutes before it)
GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))
# The set-ups before the wizard that extend the guard (bin/run-gpu.sh WAIT_EXTRA_MIN and stages.py guard_minutes and
# max_wait_min add the same). Alpamayo 2 Edge prepares its venv, code and weights (a2e_driver_prepare of
# scripts/alpasim_a2e_driver/a2e_driver.sh: git fetch, uv sync, two installs, the import check, the weights), and
# Alpamayo 2 Edge for Robotics the same (a2er_driver_prepare of scripts/alpasim_a2er_driver/a2er_driver.sh): 45
# minutes (A2E_GUARD_EXTRA_MIN, stages.py PREPARED_DRIVERS). RENDERER=omnidreams builds its renderer image and gets its
# weights and guardrail models: 60 minutes (OMNIDREAMS_GUARD_EXTRA_MIN). With both, they run one after the other, so
# the minutes add. The guard is extended, never removed: cancel the scheduled shutdown explicitly before the new one; do
# not rely on a replacement.
GUARD_ADD_MIN=0
case "$DRIVER" in alpamayo2_edge|alpamayo2_edge_1cam|a2e_robotics_1cam) GUARD_ADD_MIN=$(( GUARD_ADD_MIN + 45 )) ;; esac
[ "$RENDERER" != omnidreams ] || GUARD_ADD_MIN=$(( GUARD_ADD_MIN + 60 ))
# RENDERER=sim-auto builds a larger image (three CUDA environments) and gets about 36 GB of weights and the guardrail
# models: 90 minutes (SIM_AUTO_GUARD_EXTRA_MIN)
[ "$RENDERER" != sim-auto ] || GUARD_ADD_MIN=$(( GUARD_ADD_MIN + 90 ))
if [ "$GUARD_ADD_MIN" -gt 0 ]; then
  sudo shutdown -c 2>/dev/null; sudo shutdown -h +$(( GUARD_MIN + GUARD_ADD_MIN )) 2>/dev/null || true
  GUARD_END=$(( GUARD_END + GUARD_ADD_MIN * 60 ))
fi
# run.json (inputs, driver, AlpaSim version, instance type, durations; scripts/lineage/run_manifest.sh). Without it,
# the run continues.
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpasim "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
run_record param driver "$DRIVER"; run_record param topology "$TOPOLOGY"; run_record param harmonizer "$HARMONIZER"
run_record param reasoning_overlay "$REASONING_OVERLAY"; run_record param planner_delay_ms "$PLANNER_DELAY_MS"
[ -n "$SCENE_IDS" ] && run_record param scene_ids "$SCENE_IDS"
[ -n "$SUITE" ] && run_record param suite "$SUITE"
[ -n "$SCENE_UUID" ] && run_record param scene_uuid "$SCENE_UUID"
[ -n "$SCENE_START_US" ] && run_record param scene_start_us "$SCENE_START_US"
[ -n "$SCENE_SHA256" ] && run_record param scene_sha256 "$SCENE_SHA256"
# A NuRec scene of this pipeline (a launch nurec USDZ) is an input. In a nurec run folder, that run is recorded as
# the parent.
[ -n "$SCENE_USDZ" ] && run_record input "$SCENE_USDZ" scene_usdz
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/alpasim.log" --quiet || true; }
# On a failure, keep the log and stop (the plugin cleanup runs after run.json has the image digests).
driver_plugin_cleanup() { :; }   # scripts/driver_plugin.sh replaces it for DRIVER_PLUGIN
trap 'RC_EXIT=$?; phase "EXIT trap: syncing logs"; run_manifest_finish "$RC_EXIT"; driver_plugin_cleanup; aws s3 cp "$LOG" "$S3/alpasim.log" --quiet; sudo shutdown -h +2' EXIT
# The pins (generated from pins/; PhysicalAiAutoBase puts them at s3://$BUCKET/code/scripts/pins.env;
# docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
ALPASIM_REF="${ALPASIM_REF:-$PIN_ALPASIM_REF}"
HARMONIZER_URL="${HARMONIZER_URL:-$PIN_HARMONIZER_URL}"
# A route b scenario: the rules of stages.py. The scene that route_b_scene builds (below, before the clone) goes to this
# run's folder, and the rest of the run takes it as a scene of your own (SCENE_USDZ; its input record comes with its
# download, and lineage follows the route b runs that route_b_scene records)
if [ -n "$TRANSFER_AUTO_RUN" ]; then
  [[ "$TRANSFER_AUTO_RUN" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] \
    || { phase "FAIL: TRANSFER_AUTO_RUN must be a run ID (the RUN_ID= of a cosmos3-auto run)"; exit 1; }
  [ -z "$SCENE_IDS$SUITE$SCENE_USDZ${NUREC_RUN:-}$SCENE_MAP$FRONT_CAMERA$SCENE_SHA256" ] \
    || { phase "FAIL: TRANSFER_AUTO_RUN takes no SCENE_IDS, SUITE, SCENE_USDZ, NUREC_RUN, SCENE_MAP, FRONT_CAMERA or SCENE_SHA256: the route b scene is the scene of the run (its map.xodr, camera_front_wide_120fov)"; exit 1; }
  [ "${GROUND:-auto}" != none ] \
    || { phase "FAIL: TRANSFER_AUTO_RUN takes no GROUND=none: the scene has no ground mesh of its own, and AlpaSim's physics needs one (GROUND=auto adds a flat ground)"; exit 1; }
  world_model_renderer \
    || { phase "FAIL: TRANSFER_AUTO_RUN needs RENDERER=sim-auto or RENDERER=omnidreams: the scene has the camera frames of a Cosmos 3 (Nano Transfer-Auto) run and no NuRec reconstruction"; exit 1; }
  run_record param transfer_auto_run "$TRANSFER_AUTO_RUN"
  SCENE_USDZ="$S3/scene/scene.usdz"
fi

# The traffic mode and the renderer kind decide which scores can be compared (params.traffic / params.renderer in
# run.json). If WIZ_EXTRA chose them again, run.json would not match the real run, so the runner stops (before the
# clone, so only the start-up time is lost).
# It also stops host networking (wizard.debug_flags.use_localhost) and the runtime's server mode
# (wizard.run_mode=SERVER): the 0.0.0.0 listeners in the service containers would be on every interface of the
# instance.
# launch alpasim-batch stops the same keys with --plan (alpasim_batch.py WIZ_EXTRA_REFUSED; a test checks that both
# match).
# The launch choices (requirement IDs, WIZ_EXTRA overrides) are recorded here too. WIZ_EXTRA is a value from the
# person who launches and must hold no secret.
wizard_choices() {   # -> TRAFFICSIM (the wizard's trafficsim=)
  local x k wx req_re='^[A-Za-z][A-Za-z0-9._:-]{0,63}(,[A-Za-z][A-Za-z0-9._:-]{0,63})*$'
  [ -z "$REQUIREMENT" ] || [[ "$REQUIREMENT" =~ $req_re ]] \
    || { phase "FAIL: REQUIREMENT must be requirement ids [A-Za-z][A-Za-z0-9._:-]{0,63} separated by commas (got '$REQUIREMENT')"; return 1; }
  case "$TRAFFIC" in
    replay) TRAFFICSIM=disabled ;;
    catk) TRAFFICSIM=catk ;;
    track_idm) TRAFFICSIM=track_idm ;;
    *) phase "FAIL: TRAFFIC must be replay, catk or track_idm (got '$TRAFFIC')"; return 1 ;;
  esac
  case "$EGO" in closed|logged) ;; *) phase "FAIL: EGO must be closed or logged (got '$EGO')"; return 1 ;; esac
  case "$RENDERER" in nurec|recorded|omnidreams|sim-auto) ;; *) phase "FAIL: RENDERER must be nurec, recorded, omnidreams or sim-auto (got '$RENDERER')"; return 1 ;; esac
  IFS=';' read -ra wx <<< "${WIZ_EXTRA:-}"
  for x in ${wx[@]+"${wx[@]}"}; do
    k="${x#"${x%%[!+~ ]*}"}"; k="${k%%[=@ ]*}"   # the Hydra key (no leading + ++ ~, = value, @ package)
    case "$k" in
      # trafficsim.model selects the model inside one trafficsim config (catk or track_idm); runtime.endpoints is the
      # parent block (runtime.endpoints={trafficsim:{skip:true}}), its other leaf keys pass
      trafficsim|trafficsim.model|runtime.endpoints|runtime.endpoints.trafficsim|runtime.endpoints.trafficsim.skip)
        phase "FAIL: WIZ_EXTRA '$x': choose the traffic with TRAFFIC=replay|catk|track_idm (recorded in run.json)"; return 1 ;;
      deploy|runtime.renderer|runtime.renderer.kind)
        phase "FAIL: WIZ_EXTRA '$x': this runner renders with NuRec, the logged frames, OmniDreams or Cosmos 3 (Nano Sim-Auto) (RENDERER, in run.json)"; return 1 ;;
      wizard|wizard.debug_flags|wizard.debug_flags.*|wizard.run_mode)
        phase "FAIL: WIZ_EXTRA '$x': host networking and the runtime's server mode publish AlpaSim's service ports on the instance"
        return 1 ;;
    esac
  done
  run_record param traffic "$TRAFFIC"; run_record param renderer "$RENDERER"; run_record param ego "$EGO"
  [ -n "$REQUIREMENT" ] && run_record param requirement "$REQUIREMENT"
  [ -n "${WIZ_EXTRA:-}" ] && run_record param wiz_extra "$WIZ_EXTRA"
  return 0
}
wizard_choices || exit 1

# Custom driver: check the values, get the wheel, compare its sha256 and check the wheel first (with a wheel that
# has no pin, a wrong pin or no download, there is no clone and no GPU set-up). If not set, nothing is loaded.
# Alpamayo 2 Edge (DRIVER=alpamayo2_edge / alpamayo2_edge_1cam; docs/design/alpamayo2-edge.md D13) is built in, but runs
# as a plugin built from scripts/alpasim_a2e_driver/ (its model needs transformers 5.17, AlpaSim's driver venv has
# 4.57.1): the same checks, image and sandbox as a custom driver (scripts/alpasim_a2e_driver/README.md). Alpamayo 2
# Edge for Robotics (DRIVER=a2e_robotics_1cam) runs the same way, as a plugin built from scripts/alpasim_a2er_driver/,
# whose host side uses the mount of a2e_driver.sh (scripts/alpasim_a2er_driver/README.md).
PLUGIN=0 A2E_DRIVER=0 A2ER_DRIVER=0
case "$DRIVER" in alpamayo2_edge|alpamayo2_edge_1cam) A2E_DRIVER=1 ;; esac
case "$DRIVER" in a2e_robotics_1cam) A2ER_DRIVER=1 ;; esac
if [ "$A2E_DRIVER" = 1 ] || [ "$A2ER_DRIVER" = 1 ] || [ -n "${DRIVER_PLUGIN:-}${DRIVER_PLUGIN_SHA256:-}${DRIVER_PLUGIN_REQUIREMENTS_SHA256:-}${DRIVER_WEIGHTS:-}${DRIVER_WEIGHTS_SHA256:-}${DRIVER_DATA:-}${DRIVER_DATA_SHA256:-}" ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/driver_plugin.sh" /opt/driver_plugin.sh --quiet \
    && aws s3 cp "s3://$BUCKET/code/scripts/driver_plugin.py" /opt/driver_plugin.py --quiet && source /opt/driver_plugin.sh \
    || { phase "FAIL: cannot load driver_plugin.sh / driver_plugin.py (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  driver_plugin_validate /opt/driver_plugin.py || exit 1
  if [ "$A2E_DRIVER" = 1 ]; then
    aws s3 cp "s3://$BUCKET/code/scripts/alpasim_a2e_driver/a2e_driver.sh" /opt/a2e_driver.sh --quiet && source /opt/a2e_driver.sh \
      || { phase "FAIL: cannot load scripts/alpasim_a2e_driver/a2e_driver.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
    a2e_driver_register /opt/driver_plugin.py || exit 1
  fi
  if [ "$A2ER_DRIVER" = 1 ]; then
    aws s3 cp "s3://$BUCKET/code/scripts/alpasim_a2e_driver/a2e_driver.sh" /opt/a2e_driver.sh --quiet && source /opt/a2e_driver.sh \
      && aws s3 cp "s3://$BUCKET/code/scripts/alpasim_a2er_driver/a2er_driver.sh" /opt/a2er_driver.sh --quiet \
      && source /opt/a2er_driver.sh \
      || { phase "FAIL: cannot load scripts/alpasim_a2e_driver/a2e_driver.sh and scripts/alpasim_a2er_driver/a2er_driver.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
    a2er_driver_register /opt/driver_plugin.py || exit 1
  fi
  driver_plugin_enabled && PLUGIN=1
  # The driver container mounts AlpaSim's src/ and the log directory, so this run's evidence is graded by the plugin,
  # also after the measures in the sandbox
  [ "$PLUGIN" = 1 ] && run_record param graded_by plugin
fi

# Scene edit: check the inputs first (stop before any download or build). If not set, nothing is loaded.
if [ "$SCENE_EDIT" != 0 ] || [ -n "${ASSET_SWAP:-}${ASSET_SWAP_SCALE:-}${EXCLUDE_OBJECTS:-}${NAV_TEXT:-}" ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/scene_edit.sh" /opt/scene_edit.sh --quiet && source /opt/scene_edit.sh \
    || { phase "FAIL: cannot load scene_edit.sh"; exit 1; }
  scene_edit_validate "$DRIVER" || exit 1
  run_record param scene_edit 1
  [ -n "${ASSET_SWAP:-}" ] && run_record param asset_swap "$ASSET_SWAP"
  [ -n "${EXCLUDE_OBJECTS:-}" ] && run_record param exclude_objects "$EXCLUDE_OBJECTS"
  [ -n "${NAV_TEXT:-}" ] && run_record param nav_text "$NAV_TEXT"
  [ -n "${ASSET_SWAP:-}" ] && run_record param asset_swap_scale "${ASSET_SWAP_SCALE:-1}"
fi

# The world-model renderer (RENDERER=omnidreams; scripts/alpasim_renderer.sh, docs/design/generative-simulation.md D8):
# its input rules first (the same rules as stages.py renderer_errors), then its code and its session prompt (D48). For
# nurec and recorded, nothing is loaded.
if [ "$RENDERER" = omnidreams ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/alpasim_renderer.sh" /opt/alpasim_renderer.sh --quiet && source /opt/alpasim_renderer.sh \
    || { phase "FAIL: cannot load alpasim_renderer.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  renderer_validate || exit 1
  renderer_code || exit 1
  renderer_prompt || exit 1
fi
# RENDERER=sim-auto: the helper of OmniDreams (its renderer_checkout, renderer_hydra_list, prompt and time-budget
# functions) and then the Sim-Auto helper, which defines the renderer_* functions again for this renderer
# (docs/design/generative-simulation.md D36, D37): the same input rules as stages.py sim_auto_errors, then its code and
# its session prompt (D48)
[ -z "$ATTENTION" ] || [ "$RENDERER" = sim-auto ] \
  || { phase "FAIL: ATTENTION needs RENDERER=sim-auto (the attention of the Cosmos 3 (Nano Sim-Auto) generator): drop it"; exit 1; }
if [ "$RENDERER" = sim-auto ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/alpasim_renderer.sh" /opt/alpasim_renderer.sh --quiet \
    && aws s3 cp "s3://$BUCKET/code/scripts/sim_auto_renderer/sim_auto.sh" /opt/sim_auto.sh --quiet \
    && source /opt/alpasim_renderer.sh && source /opt/sim_auto.sh \
    || { phase "FAIL: cannot load sim_auto.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  renderer_validate || exit 1
  renderer_code || exit 1
  renderer_prompt || exit 1
fi
# A route b scenario: its scene, built on this instance before the clone (scripts/alpasim_renderer.sh route_b_scene)
[ -z "$TRANSFER_AUTO_RUN" ] || route_b_scene "$TRANSFER_AUTO_RUN" "$SCENE_USDZ" || exit 1
# Log replay and logged frames: check the combinations first (the same rules as stages.py log_replay_errors). For
# the closed loop with NuRec or OmniDreams frames, nothing is loaded.
if [ "$EGO" != closed ] || [ "$RENDERER" = recorded ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/log_replay.sh" /opt/log_replay.sh --quiet && source /opt/log_replay.sh \
    || { phase "FAIL: cannot load log_replay.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  log_replay_validate || exit 1
  # A driver that needs ego history: the start that gives it, when the launch gives none (recorded in run.json)
  log_replay_start
  [ -z "$SCENE_START_US" ] || run_record param scene_start_us "$SCENE_START_US"
fi
# The Python of the map tools (map_check.py and openscenario.py parse XML with defusedxml; fetch_verified.sh
# install_map_tools sets MAP_TOOLS_PYTHON): for the OpenSCENARIO file and the map of a NuRec scene of this pipeline
# only. The stand-in map of sim-auto (own_scene_standin_map) is for a scene of your own from SCENE_USDZ or NUREC_RUN:
# NUREC_RUN becomes SCENE_USDZ only further down, so both count here
STANDIN_MAP=0; [ "$RENDERER" = sim-auto ] && [ -n "$SCENE_USDZ${NUREC_RUN:-}" ] && [ -z "$SCENE_MAP" ] && STANDIN_MAP=1
if [ -n "$OPENSCENARIO$OPENSCENARIO_TRACKS$SCENE_MAP" ] || [ "$STANDIN_MAP" = 1 ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh \
    && install_map_tools /opt/pai-map-tools && export MAP_TOOLS_PYTHON \
    || { phase "FAIL: the map tools' Python (scripts/fetch_verified.sh install_map_tools; pai infra deploy PhysicalAiAutoBase)"; exit 1; }
fi
# OpenSCENARIO: get, record and check the file first (the scene, map and track rules come after the set-up of the
# NuRec scene and before the clone). If not set, nothing is loaded.
if [ -n "$OPENSCENARIO$OPENSCENARIO_TRACKS" ]; then
  for f in openscenario.sh openscenario.py map_check.py scene_edit_usdz.py; do
    aws s3 cp "s3://$BUCKET/code/scripts/$f" "/opt/$f" --quiet || { phase "FAIL: cannot load $f (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  done
  source /opt/openscenario.sh && openscenario_validate "$S3" || exit 1
fi
# The patched AlpaSim tree (scripts/scene_edit.sh scene_edit_tree, an image with its own tag): for scene edit, for
# logged frames (the patch's runtime_context.py hunk: with render_bundling=NONE, the force-GT cache works while the
# driver is still called) and for the logged path of a driver that needs ego history (log_replay.sh
# LOGGED_HISTORY_DRIVERS: the logged-history patch on top)
PATCHED_TREE=0 LOGGED_HISTORY=0
if [ "$EGO" = logged ] && logged_history_min "$DRIVER" >/dev/null; then LOGGED_HISTORY=1; fi
if [ "$SCENE_EDIT" = 1 ] || [ "$RENDERER" = recorded ] || [ "$LOGGED_HISTORY" = 1 ]; then PATCHED_TREE=1; fi
if [ "$PATCHED_TREE" = 1 ] && ! type scene_edit_tree >/dev/null 2>&1; then
  aws s3 cp "s3://$BUCKET/code/scripts/scene_edit.sh" /opt/scene_edit.sh --quiet && source /opt/scene_edit.sh \
    || { phase "FAIL: cannot load scene_edit.sh"; exit 1; }
fi

# The containers of this run cannot reach the instance metadata service (IMDS), whose credentials are the instance
# role's (the launch template's hop limit 2; docs/design/generative-simulation.md D10). The
# DOCKER-USER drop comes before any third-party code runs in a container or an image build (the esmini build, AlpaSim's
# image and services, a plugin, the renderer). The runner and the wizard on the host use the OUTPUT chain, which the
# rule does not touch, and the instance is disposable, so the rule stays. A probe from a container on the default
# bridge checks it (the compose network is a bridge too), fail closed. A Batch job does not change its host's
# firewall: there the drop is not made, and run.json says so.
ALPASIM_IMDS_RULE=(DOCKER-USER -d 169.254.169.254/32 -m comment --comment pai-alpasim -j DROP)
alpasim_block_imds() {
  local rc i
  if [ -n "${AWS_BATCH_JOB_ID:-}" ]; then
    phase "WARNING: a Batch job: its containers can reach IMDS (the IMDS drop is made on EC2 runs only)"
    run_record param container_imds open-on-batch
    return 0
  fi
  # dockerd makes the DOCKER-USER chain when it starts: no docker command ran before this one, and the runner can start
  # before the daemon at boot, so wait for it to answer: 24 tries 5 s apart, each within 10 s (about 2 minutes when
  # docker info fails at once without a socket, at most 6 when the daemon hangs)
  for i in $(seq 24); do
    timeout 10s sudo docker info >/dev/null 2>&1 && break
    [ "$i" -lt 24 ] || { phase "FAIL: the Docker daemon does not answer (no DOCKER-USER chain for the IMDS drop)"; return 1; }
    sleep 5
  done
  sudo iptables -C "${ALPASIM_IMDS_RULE[@]}" 2>/dev/null || sudo iptables -I "${ALPASIM_IMDS_RULE[@]}" \
    || { phase "FAIL: cannot keep the containers off IMDS (iptables DOCKER-USER)"; return 1; }
  timeout 10m sudo docker pull -q "$PIN_PYTHON_312_SLIM" >/dev/null \
    || { phase "FAIL: cannot pull the IMDS probe image $PIN_PYTHON_312_SLIM"; return 1; }
  # 3: it reaches IMDS; 0: timeout, refused or no route (python -S reads no site and no .pth files)
  timeout 2m sudo docker run --rm --network bridge --cap-drop ALL "$PIN_PYTHON_312_SLIM" python -I -S -c 'import socket, sys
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
    3) phase "FAIL: a container still reaches IMDS (169.254.169.254) with the DOCKER-USER drop in place"; return 1 ;;
    *) phase "FAIL: cannot check that the containers are off IMDS (probe container rc=$rc)"; return 1 ;;
  esac
  run_record param container_imds blocked
  phase "imds: the containers of this run cannot reach IMDS (169.254.169.254; checked from a bridge container)"
}
alpasim_block_imds || exit 1

export HOME=/home/ubuntu
cd "$HOME"
# The HF token (Secrets Manager; scripts/hf_token.sh) and the acceptance of the gated repositories that this run
# reads (stop before the clone, the image and setup_local_env.sh): `nvidia/Cosmos-Reason2-8B` for the Alpamayo (1.5)
# driver, the NuRec dataset for NVIDIA scenes.
HF_REPOS=()
case "$DRIVER" in alpamayo1_5*) [ "$PLUGIN" = 1 ] || HF_REPOS+=(nvidia/Cosmos-Reason2-8B) ;; esac
[ -n "$SCENE_USDZ${NUREC_RUN:-}" ] || HF_REPOS+=(nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)
# the OmniDreams weights and the guardrail models (scripts/omnidreams_renderer/fetch.py)
[ "$RENDERER" != omnidreams ] || HF_REPOS+=(nvidia/omni-dreams-models nvidia/Cosmos-Guardrail1)
# the Sim-Auto checkpoint, the tokenizer files and the Wan VAE are not gated: only the guardrail models are
# (scripts/sim_auto_renderer/fetch.py)
[ "$RENDERER" != sim-auto ] || HF_REPOS+=(nvidia/Cosmos-Guardrail1)
aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" /opt/hf_token.sh --quiet && . /opt/hf_token.sh && hf_token_export \
  && hf_token_check ${HF_REPOS[@]+"${HF_REPOS[@]}"} || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; exit 1; }
# run.json: the HF account whose acceptance the downloads used (name only, never the token)
run_record hf_account "$HF_ACCOUNT"
# The S3 Files shared cache (scripts/cache.sh sets HF_HOME / PIP_CACHE_DIR: on the shared cache when it is
# writable, on this instance in read-only mode). Not uv, which needs hard links. Without the cache, the run
# continues.
aws s3 cp "s3://$BUCKET/code/scripts/cache.sh" /opt/cache.sh --quiet && source /opt/cache.sh
# The pinned revisions come from pinned_rev (scripts/cache.sh: the 40-hex commits of scripts/cache_manifest.json,
# the same ones that CodeBuild fills, so the read-only cache gets a hit). Without cache.sh there is no pinned_rev,
# and the run fails (fail-closed).
# The alpasim-base push: not in cache-mode read-only (-c cacheReadOnly=true). Then the PhysicalAiAutoCacheFill CodeBuild
# puts the image.
if [ -z "${IMAGE_PUSH:-}" ]; then
  IMAGE_PUSH=1; [ "${PAI_CACHE_MODE:-writable}" = read-only ] && IMAGE_PUSH=0
fi

# From Step Functions (PhysicalAiAutoOrchestration) / Batch: NUREC_RUN=<run ID of launch nurec> -> its USDZ (resolved
# as in run-gpu.sh)
if [ -n "${NUREC_RUN:-}" ] && [ -z "$SCENE_USDZ" ]; then
  [[ "$NUREC_RUN" =~ ^[A-Za-z0-9._-]+$ ]] || { phase "FAIL: NUREC_RUN must be a run ID (got '$NUREC_RUN')"; exit 1; }
  NR_DIR=$(pai_find_run artifacts nurec "$NUREC_RUN" "$BUCKET") \
    || { phase "FAIL: NUREC_RUN=$NUREC_RUN: no folder of that nurec run in s3://$BUCKET/"; exit 1; }
  K=$(aws s3 ls "s3://$BUCKET/${NR_DIR}output/" --recursive | awk '/(artifacts|usd-out)\/last\.usdz$/ {print $4; exit}')
  [ -n "$K" ] || { phase "FAIL: no artifacts/last.usdz under s3://$BUCKET/${NR_DIR}output/"; exit 1; }
  SCENE_USDZ="s3://$BUCKET/$K"
  phase "scene of your own (NuRec run $NUREC_RUN): $SCENE_USDZ"
  # The record above ran while SCENE_USDZ was empty. Record the resolved USDZ as an input here (= the parent NuRec
  # run).
  run_record input "$SCENE_USDZ" scene_usdz
fi

# A NuRec scene of this pipeline: get and prepare it and check the map (SCENE_MAP) before the clone, the image and
# the weights (on a failure, no GPU set-up).
[ -z "$SCENE_MAP" ] || [ -n "$SCENE_USDZ" ] \
  || { phase "FAIL: SCENE_MAP needs a scene of your own (SCENE_USDZ= or NUREC_RUN=): NVIDIA scenes carry their own map"; exit 1; }
[ -z "$SCENE_MAP" ] || [[ "$SCENE_MAP" == "s3://$BUCKET/"* ]] \
  || { phase "FAIL: SCENE_MAP must be in s3://$BUCKET/ (got '$SCENE_MAP')"; exit 1; }
# One pinned artifact: exactly one scene ID and a lower-case UUID (both go into the one-row suite CSV; the rules of
# stages.py)
[ -z "$SCENE_UUID" ] || { [[ "$SCENE_UUID" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] \
    && [[ "$SCENE_IDS" =~ ^[A-Za-z0-9_.-]+$ ]]; } \
  || { phase "FAIL: SCENE_UUID needs exactly one SCENE_IDS scene and the uuid of its row in data/scenes/clip_catalog.csv (got SCENE_IDS='$SCENE_IDS' SCENE_UUID='$SCENE_UUID')"; exit 1; }
# The pinned bytes of one scene: 64 hex, and a NuRec scene of this pipeline or exactly one SCENE_IDS scene (the
# rules of stages.py)
[ -z "$SCENE_SHA256" ] || { [[ "$SCENE_SHA256" =~ ^[0-9a-f]{64}$ ]] \
    && { [ -n "$SCENE_USDZ" ] || [[ "$SCENE_IDS" =~ ^[A-Za-z0-9_.-]+$ ]]; }; } \
  || { phase "FAIL: SCENE_SHA256 needs 64 lower-case hex and one scene (a scene of your own, or exactly one SCENE_IDS scene; got SCENE_IDS='$SCENE_IDS')"; exit 1; }
[ -z "$START_OFFSET_US" ] || [ -n "$SCENE_USDZ" ] \
  || { phase "FAIL: START_OFFSET_US needs a scene of your own (SCENE_USDZ= or NUREC_RUN=): an NVIDIA scene's start is SCENE_START_US with SCENE_UUID (RENDERER=omnidreams and sim-auto start it from its first frame)"; exit 1; }
# The start of one NVIDIA scene: its suite row (SCENE_UUID), not a scene of your own (START_OFFSET_US), not the world model
[ -z "$SCENE_START_US" ] || { [ -z "$SCENE_USDZ" ] && [ "$RENDERER" != omnidreams ] && [ "$RENDERER" != sim-auto ] && [ -z "$SUITE" ]; } \
  || { phase "FAIL: SCENE_START_US is for an NVIDIA scene (SCENE_IDS with SCENE_UUID) on RENDERER=nurec or recorded: a scene of your own takes START_OFFSET_US, and RENDERER=omnidreams and sim-auto start from the first frame"; exit 1; }
if [ -n "$SCENE_START_US" ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/own_scene.sh" /opt/own_scene.sh --quiet && source /opt/own_scene.sh \
    && declare -F scene_start_check >/dev/null && scene_start_check \
    || { phase "FAIL: SCENE_START_US: cannot load own_scene.sh with scene_start_check (pai infra deploy PhysicalAiAutoBase), or the value is refused (above)"; exit 1; }
fi
[ -z "$A2E_REASONING_TOKENS" ] || { [[ "$A2E_REASONING_TOKENS" =~ ^[1-9][0-9]{1,3}$ ]] && [ "$A2E_REASONING_TOKENS" -ge 64 ] \
    && [ "$A2E_REASONING_TOKENS" -le 4096 ] && [[ "$DRIVER" == alpamayo2_edge* ]]; } \
  || { phase "FAIL: A2E_REASONING_TOKENS='$A2E_REASONING_TOKENS' must be 64 to 4096, with DRIVER=alpamayo2_edge or alpamayo2_edge_1cam"; exit 1; }
[ -z "$A2E_CHECKPOINT_RUN" ] || { [[ "$A2E_CHECKPOINT_RUN" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] \
    && [[ "$DRIVER" == alpamayo2_edge* ]] && [ -z "${DRIVER_CKPT_S3:-}" ]; } \
  || { phase "FAIL: A2E_CHECKPOINT_RUN='${A2E_CHECKPOINT_RUN:0:60}' must be an alpamayo2edgesft run ID, with DRIVER=alpamayo2_edge or alpamayo2_edge_1cam and no DRIVER_CKPT_S3"; exit 1; }
# DRIVER=a2e_robotics_1cam: its mode and its indoor goal (the rules of stages.py a2er_errors; the character set of
# NAV_TEXT), on the NuRec renderer only; then the default mode
A2ER_INSTRUCTION_RE='^[A-Za-z0-9 ,.:;!?()/%+-]{1,160}$'
[ -z "$A2ER_MODE$A2ER_INSTRUCTION" ] || { [ "$A2ER_DRIVER" = 1 ] && [[ "$A2ER_MODE" =~ ^(indoor|offroad)?$ ]] \
    && { [ -z "$A2ER_INSTRUCTION" ] || { [[ "$A2ER_INSTRUCTION" =~ $A2ER_INSTRUCTION_RE ]] && [ "$A2ER_MODE" != offroad ]; }; }; } \
  || { phase "FAIL: A2ER_MODE='${A2ER_MODE:0:20}' must be indoor or offroad, and A2ER_INSTRUCTION (indoor only) 1-160 characters of letters, digits, spaces and , . : ; ! ? ( ) / % + -, with DRIVER=a2e_robotics_1cam"; exit 1; }
if [ "$A2ER_DRIVER" = 1 ]; then
  [ "$RENDERER" = nurec ] || { phase "FAIL: DRIVER=a2e_robotics_1cam runs with RENDERER=nurec only (got RENDERER=$RENDERER)"; exit 1; }
  A2ER_MODE="${A2ER_MODE:-indoor}"
fi
[ -z "$FRONT_CAMERA" ] || { [[ "$FRONT_CAMERA" =~ ^[a-z0-9][a-z0-9_]{0,63}$ ]] && [ -n "$SCENE_USDZ" ] \
    && { [ "$DRIVER" = alpamayo2_edge_1cam ] || world_model_renderer; }; } \
  || { phase "FAIL: FRONT_CAMERA='$FRONT_CAMERA' needs a camera name of the scene ([a-z0-9_]), a scene of your own, and DRIVER=alpamayo2_edge_1cam, RENDERER=omnidreams or RENDERER=sim-auto"; exit 1; }
if [ -n "$SCENE_USDZ" ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/own_scene.sh" /opt/own_scene.sh --quiet && source /opt/own_scene.sh \
    || { phase "FAIL: cannot load own_scene.sh"; exit 1; }
  # own_scene.sh needs its helpers next to it: the ground mesh (GROUND, on by default) and the map check (SCENE_MAP)
  OWN_HELPERS=(); [ "${GROUND:-auto}" = none ] || OWN_HELPERS+=(usdz_add_flat_ground.py scene_edit_usdz.py)
  [ -z "$SCENE_MAP" ] || OWN_HELPERS+=(map_check.py scene_edit_usdz.py)
  [ "$STANDIN_MAP" != 1 ] || OWN_HELPERS+=(map_from_path.py map_check.py scene_edit_usdz.py)
  for f in $(printf '%s\n' ${OWN_HELPERS[@]+"${OWN_HELPERS[@]}"} | sort -u); do
    aws s3 cp "s3://$BUCKET/code/scripts/$f" "/opt/$f" --quiet || { phase "FAIL: cannot load $f (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  done
  # WIZ_EXTRA comes after OWN_SCENE_ARGS, so prepare_own_scene first stops a value that changes the start.
  IFS=';' read -ra OWN_WX <<< "${WIZ_EXTRA:-}"
  prepare_own_scene "$SCENE_USDZ" "$HOME/own-usdz" ${OWN_WX[@]+"${OWN_WX[@]}"}; RC_OWN=$?
  # The map is an input (if it was downloaded, record it with its sha256, also when the check stopped it).
  [ -n "${OWN_MAP_SHA256:-}" ] && run_record input "$SCENE_MAP" scene_map "sha256:$OWN_MAP_SHA256"
  # A stand-in map that the runner wrote along the path (own_scene_standin_map): a param, not an input of S3
  [ "${OWN_MAP_STANDIN:-0}" = 1 ] && { run_record param scene_map_source standin_from_path; run_record param scene_map_standin_sha256 "$OWN_MAP_STANDIN_SHA256"; }
  # The scene's bytes as downloaded (also when SCENE_SHA256 stopped them): its content identity in run.json
  [ -n "${SCENE_SHA256_GOT:-}" ] && run_record input "$SCENE_USDZ" scene_usdz "sha256:$SCENE_SHA256_GOT"
  [ "$RC_OWN" = 0 ] || exit 1
  if world_model_renderer; then
    # the one camera that the world model starts from (FRONT_CAMERA, else camera_front_wide_120fov); renderer_own_scene
    # converts it after the set-up of uv (below)
    own_scene_check_cameras "$HOME/own-usdz/scene.usdz" "RENDERER=$RENDERER (--front-camera <camera> names another camera)" \
      "${FRONT_CAMERA:-$RENDERER_CAMERA}" || exit 1
    # the driver gets its frames at that camera's own size (D33; a plugin keeps its own sizes)
    [ "$PLUGIN" = 1 ] || renderer_scene_min_hw "$HOME/own-usdz/scene.usdz" "${FRONT_CAMERA:-$RENDERER_CAMERA}" || exit 1
    [ -z "$FRONT_CAMERA" ] || run_record param front_camera "$FRONT_CAMERA"
    # Alpamayo 2 Edge: front tele is a crop of the frames that it gets, in that camera's own model (D33, D35), so the
    # crop comes from its lens (a2e_driver_prepare writes it). No camera map: scene.py renames the camera
    if [ "$DRIVER" = alpamayo2_edge_1cam ]; then
      own_scene_front_lens "$HOME/own-usdz/scene.usdz" "${FRONT_CAMERA:-$RENDERER_CAMERA}" || exit 1
      run_record param front_camera_lens "$OWN_FRONT_LENS"; run_record param tele_crop_fraction "$A2E_TELE_CROP"
    fi
  else
    own_scene_check_cameras "$HOME/own-usdz/scene.usdz" "--driver $DRIVER" "$(own_scene_driver_cameras "$DRIVER")" || exit 1
    # FRONT_CAMERA: that camera as the driver's front wide camera (a2e_driver_prepare writes the map and the crop)
    own_scene_front_camera "$HOME/own-usdz/scene.usdz" "$DRIVER" || exit 1
    [ -z "$FRONT_CAMERA" ] || { run_record param front_camera "$FRONT_CAMERA"; run_record param front_camera_lens "$OWN_FRONT_LENS"
      run_record param tele_crop_fraction "$A2E_TELE_CROP"; }
  fi
  # A scene needs an ego box: stop here, before the GPU set-up, unless a driver plugin is set (its own config can give
  # vehicle).
  if [ "${OWN_EGO_BOX:-1}" = 0 ] && [ -z "${DRIVER_PLUGIN:-}" ]; then
    phase "FAIL: own scene $OWN_ID has no ego box: add \`--wiz-extra '++runtime.simulation_config.vehicle={…}'\` or run \`launch nurec\` on a sequence with vehicle-bbox (docs/nurec-alpasim-extras.md §13)"
    exit 1
  fi
  # No hood of NVIDIA's test car on the frames, and each camera at its size in the scene (own_scene.sh; WIZ_EXTRA can
  # set the keys)
  own_scene_ego_mask ${OWN_WX[@]+"${OWN_WX[@]}"}; run_record param ego_mask "$OWN_EGO_MASK"
  # RENDERER=omnidreams: the camera of the converted scene at its own size, whatever size the driver config names
  # (renderer_own_scene; the video-model runtime takes the camera's size from the scene's calibration)
  if world_model_renderer; then OWN_CAMERAS=renderer
  else own_scene_cameras "$HOME/own-usdz/scene.usdz" "$DRIVER" ${OWN_WX[@]+"${OWN_WX[@]}"} || exit 1; fi
  run_record param cameras "$OWN_CAMERAS"
  run_record param start_offset_us "$START_OFFSET_US"   # the real start (prepare_own_scene sets the default)
  # Map or no map (0 = no map-based metrics such as offroad; the batch gate marks those metrics NO_MAP).
  run_record param scene_has_map "$OWN_SCENE_HAS_MAP"
  # The tracks that AlpaSim can load as other road users (information only: the batch's NO_ACTORS reads the rollouts)
  [ -z "${OWN_SCENE_TRACKS:-}" ] || run_record param scene_tracks "$OWN_SCENE_TRACKS"
  run_record param ground "$OWN_GROUND"; [ -z "$OWN_GROUND_HEIGHT" ] || run_record param ground_height_m "$OWN_GROUND_HEIGHT"
  # OpenSCENARIO: the scene, map, track and time rules, the esmini build and run, and the check of its output (no
  # USDZ write yet).
  if [ -n "$OPENSCENARIO" ]; then openscenario_prepare "$USDZ_DIR/scene.usdz" || exit 1; fi
fi

# NGC login when a key is given (SECRET_ARN: the AlpaSim stack's user data, the Batch job): the nvcr.io bases of the
# AlpaSim build are public, so they also pull without it. The renderer comes from private ECR (below).
if [ -n "$SECRET_ARN" ]; then
  NGC=$(aws secretsmanager get-secret-value --secret-id "$SECRET_ARN" --query SecretString --output text 2>/dev/null) && \
    echo "$NGC" | sudo docker login nvcr.io -u '$oauthtoken' --password-stdin && unset NGC
fi

phase "setup: deps + clone"
sudo apt-get install -y -q git-lfs > /dev/null 2>&1 || true
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet && . /opt/fetch_verified.sh && install_uv \
  || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; exit 1; }
# The source of the logged frames (the clip or dataset that the NuRec run.json names) and the NCore venv: before
# the clone and the image (stop if they cannot be got).
if [ "$RENDERER" = recorded ]; then recorded_source "$SCENE_USDZ" "$HOME/recorded" || exit 1; fi
# A world-model renderer on a scene from your drives: the first frame's source and the conversion of this run's copy
# (scripts/alpasim_renderer.sh renderer_own_scene; D27-D31, D44), before the clone
if world_model_renderer && [ -n "$SCENE_USDZ" ]; then renderer_own_scene "$USDZ_DIR/scene.usdz" || exit 1; fi
# setup_local_env.sh needs Rust (cargo) to build utils_rs (without it the wizard does not install). Install it with
# the pinned rustup-init.
install_rust || { phase "FAIL: Rust install (scripts/fetch_verified.sh)"; exit 1; }
source "$HOME/.cargo/env" 2>/dev/null || export PATH="$HOME/.cargo/bin:$PATH"
# let the ubuntu user run docker
sudo usermod -aG docker ubuntu 2>/dev/null || true
# The AlpaSim patches that the pinned commit always gets (scripts/alpasim_patches.sh, scripts/patches/;
# docs/alpasim-patches.md). A world-model renderer also gets the patch that logs its cameras' calibration, for the
# plan overlay of the eval video (ALPASIM_WORLD_MODEL_PATCH), and HARMONIZER=1 the patch that asks NuRec for the
# Harmonizer on each frame (ALPASIM_HARMONIZER_PATCH): each image has its own cache tag (CACHE_TAG below).
AP_DIR=/opt/alpasim-patches
aws s3 cp "s3://$BUCKET/code/scripts/alpasim_patches.sh" /opt/alpasim_patches.sh --quiet && . /opt/alpasim_patches.sh \
  && { ! world_model_renderer || alpasim_patches_world_model; } \
  && { [ "$HARMONIZER" != 1 ] || alpasim_patches_harmonizer; } \
  && alpasim_patches_fetch "$AP_DIR" || { phase "FAIL: cannot load the AlpaSim patches (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
# On Batch, the next job runs in the same ~/alpasim: the patches that this run's list does not have, so that apply
# takes them out of the tree
alpasim_patches_fetch_extra "$AP_DIR" || { phase "FAIL: cannot load the AlpaSim patches (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
# HARMONIZER=1 needs the harmonizer patch, which is for the pinned commit only (not for another ALPASIM_REF or a
# harness candidate's own base): without it, NuRec applies its Harmonizer to no frame. Stop before the clone.
case " ${ALPASIM_PATCHES[*]-} " in *" $ALPASIM_HARMONIZER_PATCH "*) HMZ_LISTED=1 ;; *) HMZ_LISTED=0 ;; esac
[ "$HARMONIZER" != 1 ] || { [ "$HMZ_LISTED" = 1 ] && [ "$ALPASIM_REF" = "$ALPASIM_PATCHES_BASE" ]; } \
  || { phase "FAIL: HARMONIZER=1 needs $ALPASIM_HARMONIZER_PATCH, which is for AlpaSim ${PIN_ALPASIM_PATCHES_BASE:0:12}, not ${ALPASIM_REF:0:12} (docs/alpasim-patches.md)"; exit 1; }
[ -d alpasim ] || git clone -q https://github.com/NVlabs/alpasim.git
cd alpasim
git fetch -q origin 2>/dev/null || true
# A caller's ALPASIM_REF must also be a 40-hex commit (a moving reference such as a branch name only with
# ALLOW_UNPINNED=1).
[[ "$ALPASIM_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || { phase "FAIL: ALPASIM_REF='$ALPASIM_REF' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }
git checkout -q -- Dockerfile 2>/dev/null || true   # undo the last DCGM removal before the switch (removed again below)
# Restore the patched files only for a switch to another commit. On the same commit they stay patched, so another
# job that uses the same tree on a Batch host never sees an unpatched file.
[ "$(git rev-parse HEAD 2>/dev/null)" = "$ALPASIM_REF" ] || alpasim_patches_restore "$PWD" "$AP_DIR"
git checkout -q "$ALPASIM_REF" || { phase "FAIL: cannot check out AlpaSim $ALPASIM_REF"; exit 1; }
# The NuRec renderer (every RENDERER but the world models omnidreams and sim-auto): the NuRec run image that
# `pai cache fill --fill nurec` builds from NuRec's source (private ECR), in place of services.renderer.image of
# base_config.yaml (scripts/nurec_images.sh; the override is below). NuRec 26.10 needs NVIDIA driver R580 or later
# (NuRec's skills/nurec/SKILL.md): stop before the LFS data, the images and the weights.
if ! world_model_renderer; then
  NV_DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [ -n "$NV_DRV" ] || NV_DRV=$(grep -oE '[0-9]{3}\.[0-9]+(\.[0-9]+)?' /proc/driver/nvidia/version 2>/dev/null | head -1)
  [[ "${NV_DRV%%.*}" =~ ^[0-9]+$ ]] && [ "${NV_DRV%%.*}" -ge 580 ] \
    || { phase "FAIL: NVIDIA driver '${NV_DRV:-none}' is below R580, which the NuRec renderer needs: redeploy the stack of this host's launch template or Batch environment for the current AMI"; exit 1; }
  aws s3 cp "s3://$BUCKET/code/scripts/nurec_images.sh" /opt/nurec_images.sh --quiet && . /opt/nurec_images.sh \
    || { phase "FAIL: no code/scripts/nurec_images.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  phase "pull the NuRec run image (private ECR)"
  nurec_images_pull run || { phase "FAIL: $NUREC_IMAGES_ERR"; exit 1; }
fi
git lfs pull 2>&1 | tail -1 || true
# By default, remove NVIDIA DCGM / dcgm-exporter (the reason: scripts/alpasim_dockerfile.py). The cache tag of the
# image without it is <commit>-nodcgm (the tag <commit> with DCGM is not used for it). ALPASIM_DCGM_EXPORTER=1 keeps
# upstream's build.
ALPASIM_DCGM_EXPORTER="${ALPASIM_DCGM_EXPORTER:-0}"
case "$ALPASIM_DCGM_EXPORTER" in 0|1) ;; *) phase "FAIL: ALPASIM_DCGM_EXPORTER must be 0 or 1"; exit 1 ;; esac
DCGM_TAG_SUFFIX=""
if [ "$ALPASIM_DCGM_EXPORTER" != 1 ]; then
  aws s3 cp "s3://$BUCKET/code/scripts/alpasim_dockerfile.py" /tmp/alpasim_dockerfile.py --quiet \
    || { phase "FAIL: s3://$BUCKET/code/scripts/alpasim_dockerfile.py missing (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  DCGM_STRIP=$(python3 /tmp/alpasim_dockerfile.py strip Dockerfile) \
    || { phase "FAIL: could not remove DCGM from AlpaSim's Dockerfile (unexpected layout; ALPASIM_DCGM_EXPORTER=1 only after your legal team confirms the DCGM terms: THIRD_PARTY_LICENSES.md)"; exit 1; }
  [ "$DCGM_STRIP" = stripped ] && DCGM_TAG_SUFFIX=-nodcgm && phase "image: NVIDIA DCGM / dcgm-exporter removed from the AlpaSim build (GPU metrics off)"
fi
run_record param dcgm_exporter "$ALPASIM_DCGM_EXPORTER"
# The patches also go into the image (COPY . /repo): the cache tag has ALPASIM_PATCH_TAG (CACHE_TAG below).
alpasim_patches_apply "$PWD" "$AP_DIR" || { phase "FAIL: the AlpaSim patches do not apply (above)"; exit 1; }
for p in ${ALPASIM_PATCH_FILES[@]+"${ALPASIM_PATCH_FILES[@]}"}; do
  run_record input "s3://$BUCKET/code/scripts/patches/${p##*/}" alpasim_patch "sha256:$(sha256sum "$p" | cut -c1-64)"
done
run_record param alpasim_patches "$([ -n "$ALPASIM_PATCH_TAG" ] && echo "${ALPASIM_PATCHES[*]}" || echo none)"
[ -n "$ALPASIM_PATCH_TAG" ] && phase "AlpaSim patches: ${ALPASIM_PATCHES[*]} (image tag key ${ALPASIM_PATCH_TAG#-})"
run_record code alpasim https://github.com/NVlabs/alpasim "$(git rev-parse HEAD 2>/dev/null)"
# RENDERER=omnidreams: the GPUs (and the driver's GPU, DRIVER_GPU) and the suite of each scene in this commit, before
# the renderer's downloads and build (D8; decision C: the suite's own artifact of each scene)
if world_model_renderer; then
  renderer_gpu_check || exit 1
  [ -n "$SCENE_USDZ" ] || renderer_scene_check "$PWD" || exit 1   # NVIDIA scenes (renderer_own_scene converted the other)
fi
# NVIDIA scenes: the helper that records them with their sha256 and checks the shared cache (scripts/alpasim_scenes.py),
# and the pinned artifact of SCENE_UUID in this commit's scene catalogue (else the wizard refuses it after the GPU
# set-up)
SCENES_PY=""; SCENES_TSV=/tmp/nvidia-scenes.tsv; : > "$SCENES_TSV"
if [ -z "$SCENE_USDZ" ]; then
  if aws s3 cp "s3://$BUCKET/code/scripts/alpasim_scenes.py" /opt/alpasim_scenes.py --quiet; then
    SCENES_PY=/opt/alpasim_scenes.py
  else
    phase "WARNING: no s3://$BUCKET/code/scripts/alpasim_scenes.py (pai infra deploy PhysicalAiAutoBase): run.json does not record the NVIDIA scenes"
  fi
  [ -z "$SCENE_SHA256" ] || [ -n "$SCENES_PY" ] \
    || { phase "FAIL: SCENE_SHA256 needs s3://$BUCKET/code/scripts/alpasim_scenes.py to hash the NVIDIA scene (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  if [ -n "$SCENE_UUID" ] && [ -n "$SCENES_PY" ]; then
    SCENE_FACTS=$(python3 -I "$SCENES_PY" pair data/scenes/clip_catalog.csv "$SCENE_IDS" "$SCENE_UUID") \
      || { phase "FAIL: SCENE_UUID: the error above (AlpaSim $ALPASIM_REF)"; exit 1; }
    phase "scene: $SCENE_IDS artifact $SCENE_UUID (nre_version_string hf_revision: $SCENE_FACTS)"
  fi
fi
if [ "$PATCHED_TREE" = 1 ]; then
  # Do not patch ~/alpasim (on Batch, the host's alpasim/ is shared with the next job). Make a worktree and run there.
  SE_PATCH="/opt/$SCENE_EDIT_PATCH_NAME"
  aws s3 cp "s3://$BUCKET/code/scripts/patches/$SCENE_EDIT_PATCH_NAME" "$SE_PATCH" --quiet \
    && aws s3 cp "s3://$BUCKET/code/scripts/scene_edit_usdz.py" /opt/scene_edit_usdz.py --quiet \
    || { phase "FAIL: cannot download the scene-edit patch / scene_edit_usdz.py"; exit 1; }
  run_record input "s3://$BUCKET/code/scripts/patches/$SCENE_EDIT_PATCH_NAME" scene_edit_patch \
    "sha256:$(sha256sum "$SE_PATCH" | cut -c1-64)"
  # The logged path of a driver that needs ego history: the recorded poses before the start (ego_history_us), applied
  # after the scene-edit patch, in this tree only
  LH_PATCH=()
  if [ "$LOGGED_HISTORY" = 1 ]; then
    LH_PATCH=("/opt/$LOGGED_HISTORY_PATCH_NAME")
    aws s3 cp "s3://$BUCKET/code/scripts/patches/$LOGGED_HISTORY_PATCH_NAME" "${LH_PATCH[0]}" --quiet \
      || { phase "FAIL: cannot download the logged-history patch (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
    run_record input "s3://$BUCKET/code/scripts/patches/$LOGGED_HISTORY_PATCH_NAME" logged_history_patch \
      "sha256:$(sha256sum "${LH_PATCH[0]}" | cut -c1-64)"
  fi
  phase "patched AlpaSim (scene edit / recorded frames / logged history) in $HOME/alpasim-scene-edit"
  # The worktree starts from the commit, so apply the ~/alpasim patches again (the last arguments of
  # scene_edit_tree).
  flock -w 1800 "$HOME/.alpasim-scene-edit.lock" bash -c '. /opt/scene_edit.sh; scene_edit_tree "$@"' _ \
    "$PWD" "$HOME/alpasim-scene-edit" "$SE_PATCH" ${LH_PATCH[@]+"${LH_PATCH[@]}"} \
    ${ALPASIM_PATCH_FILES[@]+"${ALPASIM_PATCH_FILES[@]}"} || { phase "FAIL: scene-edit patch"; exit 1; }
  cd "$HOME/alpasim-scene-edit" || exit 1
  run_record param scene_edit_patch_sha256 "$(scene_edit_sha "$SE_PATCH")"
fi
# The CATK weights (TRAFFIC=catk): AlpaSim's Git LFS (data/trafficsim-models; not in alpasim-base because of
# AlpaSim's .dockerignore). CATK unpickles the checkpoint and tokens/*.pkl, so every file is compared with the sha256
# of the LFS pointer at the pinned commit (if git lfs pull fails, the pointer stays). The check uses the tree that the
# wizard uses ($PWD, or the worktree for a scene edit).
catk_weights() {   # <AlpaSim tree>
  local f want got ckpt="" n=0
  while IFS= read -r f; do
    want=$(git -C "$1" cat-file -p "HEAD:$f" 2>/dev/null | sed -n 's/^oid sha256:\([0-9a-f]\{64\}\)$/\1/p')
    got=$(sha256sum "$1/$f" 2>/dev/null | cut -c1-64)
    if [ -z "$want" ] || [ "$got" != "$want" ]; then
      phase "FAIL: CATK weights: $f is not the Git LFS object of the pinned AlpaSim commit (git lfs pull failed?)"; return 1
    fi
    n=$((n + 1)); [ "$f" = data/trafficsim-models/catk_v120/latest.ckpt ] && ckpt="$got"
  done < <(git -C "$1" ls-files data/trafficsim-models)
  [ -n "$ckpt" ] || { phase "FAIL: CATK weights: no data/trafficsim-models/catk_v120/latest.ckpt in AlpaSim"; return 1; }
  run_record model catk_v120 "sha256:$ckpt" alpasim:data/trafficsim-models
  phase "traffic: CATK weights match the pinned commit ($n files, catk_v120 sha256 ${ckpt:0:12})"
}
if [ "$TRAFFIC" = catk ]; then catk_weights "$PWD" || exit 1; fi
# The driver weights (HF; run.json takes the revision from the HF cache). For a plugin, driver_plugin_validate
# records them.
[ "$PLUGIN" = 1 ] || case "$DRIVER" in
  alpamayo1) run_record model nvidia/Alpamayo-R1-10B "" hf ;;
  alpamayo1_5*) run_record model nvidia/Alpamayo-1.5-10B "" hf; run_record model nvidia/Cosmos-Reason2-8B "" hf ;;
  alpamayo2) run_record model nvidia/Alpamayo2-Super "" hf ;;
  vavam) run_record model vavam-b "" alpasim:data/download_vavam_assets.sh ;;
esac
[ "$HARMONIZER" = 1 ] && run_record model nvidia/Harmonizer "$HARMONIZER_URL" hf-url \
  && run_record attribution "Built on NVIDIA Cosmos"   # Harmonizer: built on Cosmos Predict2 0.6B (NOTICE)

phase "setup_local_env.sh (protos + wizard install)"
# Interactive prompts: with HF_TOKEN set, none are expected. The timeout is a safety net.
timeout 25m bash -c 'source setup_local_env.sh' || { phase "FAIL: setup_local_env rc=$? — the wizard is not installed, stopping"; exit 1; }
# Custom driver: extract and check only the wheel's driver/*.yaml (they must not clash with the pinned AlpaSim
# configs and model names).
if [ "$PLUGIN" = 1 ]; then driver_plugin_configs "$PWD" || exit 1; fi
# RENDERER=omnidreams: the camera rules on what the plugin's own config sets, before the renderer's downloads (D32)
if [ "$PLUGIN" = 1 ] && [ "$RENDERER" = omnidreams ]; then renderer_plugin_check "$PLUGIN_DIR/configs" || exit 1; fi

# A one-line warning at run time (also in the timings of run.json). For a plugin, driver_plugin_weights prints it.
[ "$PLUGIN" = 1 ] || case "$DRIVER" in
  vavam) phase "WARNING: VaVAM weights are research-only (VideoActionModel Research-Only RAIL-M): not for commercial use or deployment" ;;
esac
[ "$TRAFFIC" = catk ] \
  && phase "WARNING: reactive traffic (traffic=catk, the CATK weights catk_v120): for evaluation only; use it beyond that only when your legal team confirms that the terms allow it (THIRD_PARTY_LICENSES.md)"
# Download with the hf CLI. On a failure, print the end of the error, and for gated (401/403) only, point to the
# licence acceptance.
hf_dl() {   # <repo> <revision> <timeout>
  local log=/tmp/hf-download.log
  timeout "$3" uvx --with "click==$PIN_HF_CLI_CLICK_VERSION" "hf==$PIN_HF_HUB_VERSION" download "$1" --revision "$2" > /dev/null 2> "$log" && return 0
  tail -5 "$log"
  grep -qE "401|403|GatedRepo" "$log" && echo "(gated: accept the licence for $1 on huggingface.co with the token's account)"
  return 1
}
case "$DRIVER" in
  vavam)
    phase "download VaVAM assets"
    timeout 20m bash data/download_vavam_assets.sh --model vavam-b || { phase "FAIL: vavam assets"; exit 1; } ;;
  alpamayo1)
    phase "download Alpamayo-R1-10B"
    REV=$(pinned_rev nvidia/Alpamayo-R1-10B) || { phase "FAIL: Alpamayo-R1-10B not pinned"; exit 1; }
    hf_dl nvidia/Alpamayo-R1-10B "$REV" 30m || { phase "FAIL: Alpamayo-R1-10B download (error above)"; exit 1; } ;;
  alpamayo1_5|alpamayo1_5_cfg_guidance|alpamayo1_5_1cam)
    phase "download Alpamayo-1.5-10B + Cosmos-Reason2-8B"
    for m in nvidia/Alpamayo-1.5-10B nvidia/Cosmos-Reason2-8B; do
      REV=$(pinned_rev "$m") || { phase "FAIL: $m not pinned"; exit 1; }
      hf_dl "$m" "$REV" 30m || { phase "FAIL: $m download (error above)"; exit 1; }
    done ;;
  alpamayo2)
    phase "download Alpamayo2-Super (~70 GB)"
    REV=$(pinned_rev nvidia/Alpamayo2-Super) || { phase "FAIL: Alpamayo2-Super not pinned"; exit 1; }
    hf_dl nvidia/Alpamayo2-Super "$REV" 60m || { phase "FAIL: Alpamayo2-Super download (error above)"; exit 1; } ;;
  alpamayo2_edge|alpamayo2_edge_1cam)
    # The worker venv, upstream's code and the weights at A2E_REV under /mnt/drivers (a2e_driver.sh)
    a2e_driver_prepare "$PWD" || exit 1 ;;
  a2e_robotics_1cam)
    # The worker venv, upstream's code and the weights at A2ER_REV under /mnt/drivers (a2er_driver.sh)
    a2er_driver_prepare "$PWD" || exit 1 ;;
  *)
    # Only a custom driver (DRIVER_PLUGIN) can use a name that is not built in. The weights (DRIVER_WEIGHTS) go to
    # data/drivers/pai-weights, the data (DRIVER_DATA) to data/drivers/pai-data.
    if [ "$PLUGIN" = 1 ]; then
      driver_plugin_weights "$PWD" || exit 1
      driver_plugin_data "$PWD" || exit 1
    else
      phase "FAIL: unknown DRIVER=$DRIVER (vavam|alpamayo1|alpamayo1_5|alpamayo1_5_cfg_guidance|alpamayo1_5_1cam|alpamayo2|alpamayo2_edge|alpamayo2_edge_1cam|a2e_robotics_1cam, or DRIVER_PLUGIN=…)"; exit 1
    fi ;;
esac

# RENDERER=omnidreams: its checkouts, its pinned weights and guardrail models, and its image (D5, D7, D9)
if world_model_renderer; then renderer_prepare || exit 1; fi

# The wizard always mounts data/drivers, and only the VaVAM asset script makes it: make it here.
mkdir -p "$PWD/data/drivers"
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ -z "$DRIVER_GPU" ] && [ "$DRIVER" != vavam ] && [ "$NGPU" -ge 2 ]; then DRIVER_GPU=1; fi
if [ "$DRIVER" = alpamayo2 ] && [ -z "$DRIVER_GPU" ]; then
  phase "FAIL: alpamayo2 needs its own >=80 GB GPU next to the renderer (e.g. g7e.12xlarge, 2x 96 GB); found $NGPU GPU(s)"
  exit 1
fi
# With deploy=local, the wizard mounts the HF cache into the driver container. The driver checks a gated repository
# (Cosmos-Reason2 and others) online, so the run gives it HF_TOKEN as an environment
# variable (compose takes the host's HF_TOKEN; never write the token to the shared cache, a location that syncs to
# S3).
# Custom driver: pass neither HF_TOKEN nor the HF cache (driver_plugin_wizard_args: searchpath, the PAI_DRIVER_*
# environment variables, checkpoint_path). The dedicated driver GPU (2 or more GPUs) and the 900 s start-up wait
# follow the rules below (all drivers but vavam).
# RENDERER=omnidreams: AlpaSim's deploy of a wizard-managed FlashDreams renderer (the runner overrides its service).
# DRIVER=vavam there is AlpaSim's vavam_video_model preset: the same VaVAM, which rectifies the model's FTheta frames
# itself (AlpaSim's docs/renderers/omnidreams.md)
WIZ_DEPLOY=local WIZ_DRIVER="${DRIVER_PLUGIN_WIZ_DRIVER:-$DRIVER}"   # DRIVER=alpamayo2_edge: our pai_alpamayo2_edge plugin config, not the upstream one
if [ "$RENDERER" = omnidreams ]; then
  WIZ_DEPLOY=managed_flashdreams
  [ "$DRIVER" != vavam ] || { WIZ_DRIVER=vavam_video_model; run_record param driver_preset "$WIZ_DRIVER"; }
fi
# RENDERER=sim-auto: the same driver presets with AlpaSim's own deploy=local, which the preset renderer=cosmos3_sim_auto
# (renderer_wizard_args) completes: its renderer service, chunking and video-model settings
if [ "$RENDERER" = sim-auto ]; then
  [ "$DRIVER" != vavam ] || { WIZ_DRIVER=vavam_video_model; run_record param driver_preset "$WIZ_DRIVER"; }
fi
WIZ_ARGS=("deploy=$WIZ_DEPLOY" "topology=$TOPOLOGY" "driver=$WIZ_DRIVER" "trafficsim=$TRAFFICSIM")   # TRAFFICSIM: wizard_choices
# RENDERER=omnidreams or sim-auto: the session prompt of scripts/alpasim_prompts/<renderer>.txt before WIZ_EXTRA, which
# can replace it (alpasim_renderer.sh renderer_prompt, D48)
! world_model_renderer || WIZ_ARGS+=("${RENDERER_PROMPT_ARGS[@]}")
if [ "$PLUGIN" = 1 ]; then
  driver_plugin_wizard_args "$PWD" || exit 1
  WIZ_ARGS+=("${DRIVER_PLUGIN_ARGS[@]}")
else
  WIZ_ARGS+=("++services.driver.environments=[HF_TOKEN]")
fi
[ -n "$DRIVER_GPU" ] && WIZ_ARGS+=("services.driver.gpus=[$DRIVER_GPU]")
# CPU_DECODE=1 (--cpu-decode of launch alpasim, launch alpasim-batch and pipeline improve): the built-in Alpamayo
# drivers decode the camera JPEGs on the CPU (driver.model.image_decode_device=cpu). Off by default: the default is
# the GPU decode of AlpaSim's wizard configs. The runner recommends it when one driver serves several rollouts at once
# (several scenes, a suite, or n_rollouts above 1). WIZ_EXTRA can set the key itself.
driver_decode_args() {   # -> DECODE_ARGS
  DECODE_ARGS=()
  case "$DRIVER" in alpamayo1|alpamayo1_5|alpamayo1_5_*|alpamayo2) ;; *) return 0 ;; esac
  [ "$PLUGIN" = 1 ] && return 0
  [[ "${WIZ_EXTRA:-}" == *image_decode_device* ]] && return 0
  if [ "$CPU_DECODE" = 1 ]; then
    DECODE_ARGS=("driver.model.image_decode_device=cpu")
    run_record param image_decode_device cpu
    phase "driver: decodes the camera images on the CPU (CPU_DECODE=1)"
  elif [[ "$SCENE_IDS" == *,* ]] || [ -n "$SUITE" ] || [[ "${WIZ_EXTRA:-}" =~ n_rollouts=([2-9]|[1-9][0-9]) ]]; then
    phase "WARNING: the driver serves several rollouts at once with the GPU image decode: --cpu-decode is recommended (docs/nurec-alpasim-extras.md)"
  fi
}
case "$CPU_DECODE" in 0|1) ;; *) phase "FAIL: CPU_DECODE must be 0 or 1"; exit 1 ;; esac
driver_decode_args
WIZ_ARGS+=(${DECODE_ARGS[@]+"${DECODE_ARGS[@]}"})
# RENDERER=omnidreams: the renderer's first start (the guardrail models, the weights, the map renderer's JIT build)
[ -z "$STARTUP_TIMEOUT_S" ] && world_model_renderer && STARTUP_TIMEOUT_S=$RENDERER_STARTUP_TIMEOUT_S
[ -z "$STARTUP_TIMEOUT_S" ] && [ "$DRIVER" != vavam ] && STARTUP_TIMEOUT_S=900
[ -n "$STARTUP_TIMEOUT_S" ] && WIZ_ARGS+=("++runtime.endpoints.startup_timeout_s=$STARTUP_TIMEOUT_S")
if [ -n "$ALPAGYM_RUN" ]; then
  [[ "$ALPAGYM_RUN" =~ ^[A-Za-z0-9._-]+$ ]] || { phase "FAIL: ALPAGYM_RUN must be a run ID (got '$ALPAGYM_RUN')"; exit 1; }
  [ "$DRIVER" = alpamayo1_5 ] || { phase "FAIL: ALPAGYM_RUN needs DRIVER=alpamayo1_5 (got $DRIVER)"; exit 1; }
  G_DIR=$(pai_find_run artifacts alpagym "$ALPAGYM_RUN" "$BUCKET") \
    || { phase "FAIL: ALPAGYM_RUN=$ALPAGYM_RUN: no folder of that alpagym run in s3://$BUCKET/"; exit 1; }
  DRV_DIR="$PWD/data/drivers/alpagym-$ALPAGYM_RUN"
  aws s3 sync "s3://$BUCKET/${G_DIR}driver/" "$DRV_DIR/" --quiet \
    && [ -n "$(ls -A "$DRV_DIR" 2>/dev/null)" ] \
    || { phase "FAIL: no AlpaGym driver checkpoint under s3://$BUCKET/${G_DIR}driver/"; exit 1; }
  # The trained weights are an input: the AlpaGym run is recorded as the parent.
  run_record input "s3://$BUCKET/${G_DIR}driver/" alpagym_driver
  WIZ_ARGS+=("defines.drivers=$PWD/data/drivers" "driver.model.checkpoint_path=/mnt/drivers/alpagym-$ALPAGYM_RUN")
  phase "driver: AlpaGym checkpoint of run $ALPAGYM_RUN"
fi
if [ -n "$SCENE_USDZ" ]; then
  WIZ_ARGS+=("${OWN_SCENE_ARGS[@]}")   # prepare_own_scene (above, before the clone)
  # Scene edit: check the IDs and scale up the replacement PLY (only this run's copy $USDZ_DIR/scene.usdz; the
  # USDZ in S3 does not change).
  if [ "$SCENE_EDIT" = 1 ]; then scene_edit_prepare_usdz "$USDZ_DIR/scene.usdz" /opt/scene_edit_usdz.py || exit 1; fi
  # OpenSCENARIO: rewrite the bound tracks with the esmini paths (the same copy; the scene-edit ID check already ran on
  # the original tracks) and add the rollout length (WIZ_EXTRA comes later, but openscenario.py env_errors stopped the
  # keys that would change it).
  if [ -n "$OPENSCENARIO" ]; then
    openscenario_apply "$USDZ_DIR/scene.usdz" || exit 1
    WIZ_ARGS+=("${OPENSCENARIO_ARGS[@]}")
  fi
elif world_model_renderer; then
  WIZ_ARGS+=("${RENDERER_SCENE_ARGS[@]}")   # the suite rows of the scenes (renderer_scene_check, after the clone)
elif [ -n "$SCENE_UUID" ]; then
  # One artifact: a one-row suite file, the pinned AlpaSim's own way to name it (a suite row pins the UUID; the wizard
  # joins it with data/scenes/clip_catalog.csv and refuses a pair that is not there; AUTO: the runtime's earliest valid
  # handoff). A suite_configs override alone clears the wizard's default clip_ids (setup_omegaconf.py)
  printf 'clip_id,uuid,event_t0_us\n%s,%s,AUTO\n' "$SCENE_IDS" "$SCENE_UUID" > "$HOME/pai-scene-suite.csv"
  WIZ_ARGS+=("scenes.suite_configs=[{csv_path:'$HOME/pai-scene-suite.csv',t0_offset_us:0}]")
  # SCENE_START_US: the row's event_t0_us is written after the overrides are final (scene_start_resolve, below)
elif [ -n "$SCENE_IDS" ]; then
  phase "WARNING: SCENE_IDS takes the newest artifact of each scene ID (not reproducible): SCENE_UUID pins one; run.json records each scene's sha256"
  WIZ_ARGS+=("scenes.clip_ids=[$(echo "$SCENE_IDS" | sed "s/[^,][^,]*/'&'/g")]")
elif [ -n "$SUITE" ]; then
  WIZ_ARGS+=("scenes.suite_ids=[$SUITE]")
fi

# Give SFT weights (an S3 directory) to the driver. The wizard mounts ${repo}/data/drivers as /mnt/drivers.
if [ -n "${DRIVER_CKPT_S3:-}" ]; then
  CK_NAME=$(basename "${DRIVER_CKPT_S3%/}")
  mkdir -p data/drivers; rm -rf "data/drivers/$CK_NAME"
  aws s3 sync "$DRIVER_CKPT_S3" "data/drivers/$CK_NAME" --only-show-errors || { phase "FAIL: cannot download $DRIVER_CKPT_S3"; exit 1; }
  phase "driver checkpoint: $DRIVER_CKPT_S3 -> /mnt/drivers/$CK_NAME ($(du -sh data/drivers/$CK_NAME | cut -f1))"
  WIZ_ARGS+=("driver.model.checkpoint_path=/mnt/drivers/$CK_NAME")
fi
# Harmonizer: Hydra cannot append to a list. Thus read the renderer command from the pinned AlpaSim's
# base_config.yaml and override it with the whole list plus the flags (the ${defines....} interpolations stay).
case "$HARMONIZER" in 0|1) ;; *) phase "FAIL: HARMONIZER must be 0 or 1"; exit 1 ;; esac
if [ "$HARMONIZER" = 1 ]; then
  HMZ_ARG=$("$HOME/.local/bin/uv" run --with "$PIN_DRIVER_PLUGIN_PIP" python - src/wizard/configs/base_config.yaml "$HARMONIZER_URL" <<'PYHMZ' 2>/tmp/harmonizer.err | tail -1
import sys, yaml
cmd = list(yaml.safe_load(open(sys.argv[1]))["services"]["renderer"]["command"])
cmd = [c for c in cmd if not str(c).startswith(("--enable-harmonizer", "--no-enable-harmonizer", "--harmonizer-url"))]
cmd += ["--enable-harmonizer", f"--harmonizer-url={sys.argv[2]}"]
q = lambda c: "'" + str(c).replace("\\", "\\\\").replace("'", "\\'") + "'"
print("services.renderer.command=[" + ",".join(q(c) for c in cmd) + "]")
PYHMZ
)
  [[ "$HMZ_ARG" == services.renderer.command=* ]] \
    || { cat /tmp/harmonizer.err; phase "FAIL: could not build the Harmonizer renderer override"; exit 1; }
  # Each render request asks for it (the harmonizer patch's RendererConfig field)
  WIZ_ARGS+=("$HMZ_ARG" "++runtime.renderer.apply_harmonizer=true")
  phase "harmonizer: enabled on the NuRec renderer (--enable-harmonizer), asked for on each frame (runtime.renderer.apply_harmonizer)"
fi
# The renderer image: the NuRec run image of private ECR (pulled above; the digest is resolved at the end). Measure the
# gap to real footage (docs/design/safety-evidence.md D3) again when the renderer version changes.
# RENDERER=omnidreams: renderer_build recorded its own image.
if ! world_model_renderer; then
  WIZ_ARGS+=("services.renderer.image='$NUREC_RUN_IMAGE'")
  run_record image "$NUREC_RUN_IMAGE"
fi
# Reasoning view: override eval.video.video_layouts of base_config.yaml (default ["DEFAULT"]) with the whole list.
case "$REASONING_OVERLAY" in 0|1) ;; *) phase "FAIL: REASONING_OVERLAY must be 0 or 1"; exit 1 ;; esac
case "$KEEP_STEPS" in 0|1) ;; *) phase "FAIL: KEEP_STEPS must be 0 or 1"; exit 1 ;; esac
if [ "$REASONING_OVERLAY" = 1 ]; then
  WIZ_ARGS+=("eval.video.video_layouts=[DEFAULT,REASONING_OVERLAY]")
  phase "reasoning overlay: rendering the REASONING_OVERLAY video next to the DEFAULT one"
fi
# Planner latency: the key is in base_config.yaml at the pin, so a plain override (no ++)
[[ "$PLANNER_DELAY_MS" =~ ^[0-9]{1,4}$ ]] || { phase "FAIL: PLANNER_DELAY_MS must be whole milliseconds, 0 to 9999"; exit 1; }
PLANNER_DELAY_MS=$((10#$PLANNER_DELAY_MS))
if [ "$PLANNER_DELAY_MS" -gt 0 ]; then
  WIZ_ARGS+=("runtime.simulation_config.planner_delay_us=$((PLANNER_DELAY_MS * 1000))")
  phase "planner delay: the controller follows each plan ${PLANNER_DELAY_MS} ms after its frames"
fi

if [ "$SCENE_EDIT" = 1 ]; then
  scene_edit_wizard_args "$PWD" || exit 1
  WIZ_ARGS+=("${SCENE_EDIT_ARGS[@]}")
  [ -z "$SCENE_USDZ" ] && [ -n "${ASSET_SWAP:-}${EXCLUDE_OBJECTS:-}" ] \
    && phase "scene edit: NVIDIA scene — IDs are not checked before the run and swap assets are not rescaled"
  phase "scene edit: ${SCENE_EDIT_ARGS[*]}"
elif [ "$PATCHED_TREE" = 1 ]; then
  scene_edit_image "$PWD" || exit 1   # logged frames: only the patched image (no edit overrides)
  WIZ_ARGS+=("defines.base_image=$SCENE_EDIT_IMAGE")
fi

# On Batch, /home/ubuntu is shared with the host and alpasim/ is used again. A tutorial/ left by the last job would
# sync to this RUN_ID prefix and count in COUNT (the NuRec pass of RENDERER=recorded uses tutorial-nurec/).
sudo rm -rf "$PWD/tutorial" "$PWD/tutorial-nurec"

# --- alpasim-base image cache (ECR) ------------------------------------------------
# The wizard builds one alpasim-base:<pyproject version> from the Dockerfile, and all services (except the NuRec
# renderer) use it. With pull_policy=missing, it does not build when a local image of that name exists (checked in
# the AlpaSim source). The cache key is the pinned AlpaSim commit (and the patches). If ECR has it, pull it; else
# build as usual and push after a success. The repository has immutable tags (IMMUTABLE) and scan on push. The NuRec
# renderer has its own cache (pai-auto/cache/nurec-run, `pai cache fill --fill nurec`).
ALPASIM_VER=$(sed -n 's/^version *= *"\(.*\)"/\1/p' pyproject.toml | head -1)
LOCAL_IMG="alpasim-base:$ALPASIM_VER"
# An image without DCGM has its own tag (ALPASIM_DCGM_EXPORTER above), and the patches are also a tag key
# (scripts/alpasim_patches.sh): a world-model renderer's image and a HARMONIZER=1 run's image, each with its patch, have
# the tags that the ECR lifecycle rule keeps beside the pinned ones (stacks/base_stack.py alpasim_world_model_tag,
# alpasim_harmonizer_tag). The patched tree below never runs with a world-model renderer (scene edits and the logged
# path refuse it); with HARMONIZER=1 its tag key has the harmonizer patch too.
CACHE_TAG="$(git rev-parse --short=12 HEAD)$DCGM_TAG_SUFFIX$ALPASIM_PATCH_TAG"
if [ "$PATCHED_TREE" = 1 ]; then
  # The patched image has its own tag (the wizard already has it through defines.base_image). It does not go into the
  # ECR image cache (immutable tags, latest 5 kept), so it cannot push out the cache of the default path. The BuildKit
  # layer cache is read only (IMAGE_PUSH=0 -> --cache-from only).
  LOCAL_IMG="$SCENE_EDIT_IMAGE"; CACHE_TAG="$CACHE_TAG-${SCENE_EDIT_IMAGE##*-scene-edit-}-scene-edit"; IMAGE_PUSH=0
fi
run_record image "$LOCAL_IMG"   # the digest is resolved at the end (after a cache pull or a build)
# On a reused host (Batch and others), remove an older image of the same name with DCGM. Else the wizard
# (pull_policy=missing) would use it, and the writable mode would push it with the -nodcgm tag.
# Nothing in it runs (docker create does not start it; docker cp only checks whether the files exist; if the check
# cannot decide, the image is removed).
if [ "$ALPASIM_DCGM_EXPORTER" != 1 ] && sudo docker image inspect "$LOCAL_IMG" >/dev/null 2>&1; then
  C=$(sudo docker create --entrypoint /pai-no-exec "$LOCAL_IMG" 2>/dev/null) || C=""
  if [ -z "$C" ] || sudo docker cp "$C:/usr/bin/dcgm-exporter" - >/dev/null 2>&1 || sudo docker cp "$C:/etc/dcgm-exporter" - >/dev/null 2>&1; then
    [ -n "$C" ] && sudo docker rm -f "$C" >/dev/null 2>&1; C=""
    phase "image: local $LOCAL_IMG contains NVIDIA dcgm-exporter (older build) — removing it"
    sudo docker rmi -f "$LOCAL_IMG" >/dev/null 2>&1 || { phase "FAIL: cannot remove the local $LOCAL_IMG with dcgm-exporter"; exit 1; }
  fi
  [ -n "$C" ] && sudo docker rm -f "$C" >/dev/null 2>&1
fi
# Also remove an image of the same name whose patched files differ from this tree (a build before the patches or with
# other patches). The services mount this tree's src/, but a container without that mount (such as the plugin's
# post_eval) reads the copy in the image.
if sudo docker image inspect "$LOCAL_IMG" >/dev/null 2>&1 \
    && ALPASIM_DOCKER="sudo docker" alpasim_patches_image_stale "$LOCAL_IMG" "$PWD" "$AP_DIR"; then
  phase "image: local $LOCAL_IMG has other AlpaSim patches than this tree (scripts/alpasim_patches.sh) — removing it"
  sudo docker rmi -f "$LOCAL_IMG" >/dev/null 2>&1 || { phase "FAIL: cannot remove the local $LOCAL_IMG (other AlpaSim patches)"; exit 1; }
fi
ECR_URI=""; PULLED=0
if [ "$IMAGE_CACHE" = 1 ]; then
  ACCT=$(aws sts get-caller-identity --query Account --output text 2>/dev/null)
  if [ -n "$ACCT" ] && aws ecr describe-repositories --repository-names "$ECR_REPO" >/dev/null 2>&1; then
    ECR_URI="$ACCT.dkr.ecr.$AWS_DEFAULT_REGION.amazonaws.com/$ECR_REPO"
    aws ecr get-login-password | sudo docker login --username AWS --password-stdin "${ECR_URI%%/*}" >/dev/null 2>&1 || ECR_URI=""
  fi
  if [ -n "$ECR_URI" ] && aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag="$CACHE_TAG" >/dev/null 2>&1; then
    phase "image cache: pulling $ECR_REPO:$CACHE_TAG"
    if timeout 30m sudo docker pull -q "$ECR_URI:$CACHE_TAG" >/dev/null && sudo docker tag "$ECR_URI:$CACHE_TAG" "$LOCAL_IMG"; then
      PULLED=1; phase "image cache: hit — using cached $LOCAL_IMG"
    else
      phase "image cache: pull failed — wizard will build $LOCAL_IMG"
    fi
  elif [ -n "$ECR_URI" ]; then
    phase "image cache: miss ($ECR_REPO:$CACHE_TAG) — building $LOCAL_IMG"
  else
    phase "image cache: ECR repository $ECR_REPO not reachable — building without cache"
  fi
fi

PUSHED=0
push_image() {   # put the image that this run built in ECR (tags are immutable: no overwrite of an existing tag)
  [ "$IMAGE_CACHE" = 1 ] && [ "$IMAGE_PUSH" = 1 ] && [ -n "$ECR_URI" ] && [ "$PULLED" = 0 ] && [ "$PUSHED" = 0 ] || return 0
  sudo docker image inspect "$LOCAL_IMG" >/dev/null 2>&1 || return 0
  phase "image cache: pushing $ECR_REPO:$CACHE_TAG"
  if sudo docker tag "$LOCAL_IMG" "$ECR_URI:$CACHE_TAG" && timeout 30m sudo docker push -q "$ECR_URI:$CACHE_TAG" >/dev/null 2>&1; then
    PUSHED=1; phase "image cache: pushed"
  else
    phase "image cache: push failed or tag already exists — ignored"
  fi
}

# --- On an image cache miss, build with buildx and the ECR layer cache instead of the wizard (compose) ----------
# A compose build cannot take cache options. Thus build here with the same context, Dockerfile and tag, and let the
# wizard use the local image of that name (pull_policy=missing). On a failure, the wizard builds.
# In cache-mode read-only (IMAGE_PUSH=0): --cache-from only (read the layers that CodeBuild put; write nothing back).
CACHE_TO=()
if [ "$IMAGE_CACHE" = 1 ] && [ -n "$ECR_URI" ] && [ "$PULLED" = 0 ] \
    && aws ecr describe-repositories --repository-names "$BUILD_CACHE_REPO" >/dev/null 2>&1 \
    && sudo docker buildx version >/dev/null 2>&1 && BK=$(buildkit_image); then
  BC_REF="${ECR_URI%%/*}/$BUILD_CACHE_REPO:alpasim-base"
  # mode=min (the layers of the final image only; mode=max also writes the NGC dcgm-exporter stage to ECR; the same
  # as cache_fill.sh)
  [ "$IMAGE_PUSH" = 1 ] && CACHE_TO=(--cache-to "type=registry,ref=$BC_REF,mode=min,image-manifest=true,oci-mediatypes=true")
  # BuildKit runs from a digest-pinned image (scripts/cache.sh buildkit_image; the buildx default is a moving Docker
  # Hub tag).
  sudo docker buildx inspect alpasim-builder >/dev/null 2>&1 \
    || sudo docker buildx create --name alpasim-builder --driver docker-container --driver-opt "image=$BK" >/dev/null 2>&1
  phase "image build: docker buildx with ECR layer cache ($BUILD_CACHE_REPO)"
  if timeout 60m sudo docker buildx build --builder alpasim-builder \
      --cache-from "type=registry,ref=$BC_REF" "${CACHE_TO[@]}" \
      -t "$LOCAL_IMG" --load . > /home/ubuntu/image-build.log 2>&1; then
    phase "image build: done$([ "$IMAGE_PUSH" = 1 ] && echo ' (layer cache updated)')"
    push_image   # push before the simulation (a driver failure does not waste the build)
  else
    tail -20 /home/ubuntu/image-build.log
    phase "image build: buildx failed — the wizard will build $LOCAL_IMG itself"
  fi
  aws s3 cp /home/ubuntu/image-build.log "$S3/image-build.log" --quiet 2>/dev/null || true
fi
# --- Custom driver: make a derived image from alpasim-base (only the driver service uses it; local, never pushed) ---
if [ "$PLUGIN" = 1 ]; then
  # The derived image needs its base. If the cache and buildx did not make it, run the wizard's build here.
  if ! sudo docker image inspect "$LOCAL_IMG" >/dev/null 2>&1; then
    phase "image build: docker build $LOCAL_IMG (the plugin image starts from it)"
    timeout 60m sudo docker build -t "$LOCAL_IMG" . > /home/ubuntu/image-build.log 2>&1 \
      || { tail -20 /home/ubuntu/image-build.log; phase "FAIL: docker build $LOCAL_IMG"; exit 1; }
    push_image
  fi
  driver_plugin_image "$PWD" "$LOCAL_IMG" "$CACHE_TAG" || exit 1
  WIZ_ARGS+=("${DRIVER_PLUGIN_IMAGE_ARGS[@]}")
fi

# Extra wizard overrides (';'-separated, added last, so they can override the values above). For example: the
# vehicle size, or other cameras or an ego mask than own_scene.sh gives a NuRec scene of this pipeline.
[ -n "${WIZ_EXTRA:-}" ] && { IFS=';' read -ra WX <<< "$WIZ_EXTRA"; WIZ_ARGS+=("${WX[@]}"); }
# The log replay overrides come after WIZ_EXTRA (no change by WIZ_EXTRA, so params.ego in run.json matches the run).
if [ "$EGO" != closed ]; then log_replay_wizard_args; WIZ_ARGS+=("${LOG_REPLAY_ARGS[@]}"); fi
# Logged frames: the frame cache and the renderer call (last; recorded_wiz_extra_check limited WIZ_EXTRA to two
# values).
if [ "$RENDERER" = recorded ]; then recorded_wizard_args; WIZ_ARGS+=("${RECORDED_ARGS[@]}"); fi
# OmniDreams: its renderer service, the chunking and one rollout at a time (last; renderer_validate limited WIZ_EXTRA,
# and the dry-run check below proves the result)
if world_model_renderer; then renderer_wizard_args || exit 1; WIZ_ARGS+=("${RENDERER_ARGS[@]}"); fi
# A scene of your own with an explicit start (START_OFFSET_US > 0): its suite's event_t0_us needs the
# force_gt_duration_us of the final config, and a short scene a lower n_sim_steps (own_scene.sh
# own_scene_start_resolve; last, so nothing after it changes them)
if [ -n "$SCENE_USDZ" ]; then
  own_scene_start_resolve "$HOME/.local/bin/uv" run python -- "${WIZ_ARGS[@]}" || exit 1
  WIZ_ARGS+=(${OWN_START_ARGS[@]+"${OWN_START_ARGS[@]}"})
  if [ -n "$OPENSCENARIO" ]; then
    openscenario_length_check "$HOME/.local/bin/uv" run python -- "${WIZ_ARGS[@]}" || exit 1
  fi
fi
# An NVIDIA scene with an explicit start (SCENE_START_US > 0): the row of its suite file (own_scene.sh scene_start_resolve)
if [ -n "$SCENE_START_US" ] && [ "$SCENE_START_US" != 0 ]; then
  scene_start_resolve "$HOME/pai-scene-suite.csv" "$HOME/.local/bin/uv" run python -- "${WIZ_ARGS[@]}" || exit 1
fi
phase "wizard: ${WIZ_ARGS[*]} (gpus=$NGPU; scene auto-DL + sim)"

# --- Shared scene cache (S3 Files) ------------------------------------------------
# The wizard keeps one file per artifact (all-usdzs/<uuid>.usdz): it downloads to a temporary directory, checks the
# UUID in the metadata and renames the file into place, and it never downloads an existing file again (checked in the
# AlpaSim source). NVIDIA replaced artifacts of the 26.01 and 26.04 revisions in place on Hugging Face (AlpaSim
# data/scenes/README.md), so the cache keeps manifest.json: the sha256 of each file at its first download
# (scripts/alpasim_scenes.py). A file with another sha256, or one that was cached before the manifest, is removed and
# downloaded again once. A wizard dry run (scene download only, no containers) does the download, under an exclusive
# lock on the shared directory, so several runs never download the same scene at once. A dry run that stops at its
# timeout keeps its whole files: the next run takes them as new, so a large scene set fills the cache over runs.
# If the preparation fails, this run uses the local scene cache.
scene_prep() {   # the wizard dry run that downloads this run's scenes into $SCENE_DIR
  sudo -E env PATH="$PATH" \
    timeout 40m "$HOME/.local/bin/uv" run alpasim_wizard "${WIZ_ARGS[@]}" \
    "scenes.scene_cache=$SCENE_DIR" wizard.dry_run=true wizard.log_dir="$PWD/tutorial-scene-prep" \
    >> /tmp/scene-prep.log 2>&1
}
scene_cache_log() {   # the scenes of $SCENES_TSV that the check removed or replaced
  local st uuid sid sha prev
  while IFS=$'\t' read -r st uuid sid _ sha prev _; do
    case "$st" in
      mismatch) phase "scene cache: $sid ($uuid) has sha256 ${sha:0:12}, not the manifest's ${prev:0:12}: downloading it again" ;;
      unverified) phase "scene cache: $sid ($uuid) was cached before the manifest: downloading it again" ;;
      replaced) phase "scene cache: $sid ($uuid) replaced: sha256 ${prev:0:12} -> ${sha:0:12}" ;;
    esac
  done < "$SCENES_TSV"
}
scene_cache_prepare() {   # -> $SCENES_TSV (the scenes with their sha256; empty without the helper)
  local cfg="$PWD/tutorial-scene-prep/wizard-config.yaml" m="$SCENE_DIR/manifest.json" rc
  [ -z "$SCENES_PY" ] || sudo python3 -I "$SCENES_PY" init "$m" || return 1
  scene_prep || return 1
  [ -n "$SCENES_PY" ] || return 0
  sudo python3 -I "$SCENES_PY" scenes "$cfg" --manifest "$m" > "$SCENES_TSV"; rc=$?
  [ "$rc" = 0 ] || [ "$rc" = 3 ] || return 1
  scene_cache_log
  [ "$rc" = 0 ] && return 0
  scene_prep || return 1
  sudo python3 -I "$SCENES_PY" scenes "$cfg" --manifest "$m" > "$SCENES_TSV" || return 1
  scene_cache_log
  return 0
}
record_nvidia_scenes() {   # <scenes.tsv>: each scene as an input, its artifact's hf:// URI with the sha256 of the file
  local st uuid sid uri sha prev facts n=0
  while IFS=$'\t' read -r st uuid sid uri sha prev facts; do
    [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || continue
    run_record input "$uri" "scene:$sid" "sha256:$sha" "" "$facts"
    n=$((n + 1))
  done < "$1"
  phase "scenes: $n NVIDIA scene(s) in run.json with their sha256"
}
nvidia_scene_sha256_check() {   # <scenes.tsv> [<wizard rc>]: SCENE_SHA256 against the one NVIDIA scene of this run
  local got
  got=$(awk -F'\t' '$5 ~ /^[0-9a-f]+$/ && length($5) == 64 {print $5}' "$1" | sort -u | paste -sd' ' -)
  # A wizard that failed before it had the scene leaves no bytes to check: the INCOMPLETE line names that failure
  # (the run fails, and txt-logs/ is uploaded). After a passed wizard, no sha256 is a FAIL (fail closed).
  if [ -z "$got" ] && [ "${2:-0}" != 0 ]; then
    phase "scene sha256: not checked, the wizard failed (rc=$2) before a scene was hashed"
    return 0
  fi
  [ "$got" = "$SCENE_SHA256" ] \
    || { phase "FAIL: scene sha256 ${got:-none} is not $SCENE_SHA256 (the bytes that the scenario pins)"; return 1; }
}
SCENE_ARGS=()
# A NuRec scene of this pipeline (a local catalog row) needs no shared cache preparation: the wizard links it into
# this instance's default scene cache.
# In cache-mode read-only, /mnt/cache is not mounted (the shared cache is read-only at /mnt/cache-shared and HF_HOME
# is on this instance), so there is no shared scene cache: skip the preparation.
if [ -z "$SCENE_USDZ" ] && [ "${HF_HOME:-}" = /mnt/cache/hf ] && mountpoint -q /mnt/cache \
    && [ "${PAI_CACHE_MODE:-writable}" != read-only ]; then
  SCENE_DIR=/mnt/cache/alpasim/nre-artifacts
  mkdir -p "$SCENE_DIR"
  phase "scene cache: preparing scenes in $SCENE_DIR (exclusive lock)"
  : > /tmp/scene-prep.log
  if ( flock -w 2400 9 && scene_cache_prepare ) 9>"$SCENE_DIR/.download.lock"; then
    SCENE_ARGS=("scenes.scene_cache=$SCENE_DIR")
    phase "scene cache: ready ($(ls "$SCENE_DIR/all-usdzs" 2>/dev/null | grep -c '\.usdz$') scene(s) cached)"
  else
    tail -20 /tmp/scene-prep.log
    : > "$SCENES_TSV"
    phase "scene cache: preparation failed — using the local scene cache for this run"
  fi
fi
# The pinned bytes of an NVIDIA scene, before the wizard when the shared cache has hashed it (else after the wizard)
if [ -n "$SCENE_SHA256" ] && [ -z "$SCENE_USDZ" ] && [ -s "$SCENES_TSV" ]; then
  nvidia_scene_sha256_check "$SCENES_TSV" || exit 1
fi
# Custom driver: before the 90-minute wizard, check that the derived image can load the driver-config.yaml of a dry
# run (if the shared scene cache preparation passed, use the output of that dry run, which had the same arguments).
if [ "$PLUGIN" = 1 ]; then
  REUSE=(); [ ${#SCENE_ARGS[@]} -gt 0 ] && REUSE=(--reuse "$PWD/tutorial-scene-prep")
  driver_plugin_check ${REUSE[@]+"${REUSE[@]}"} "${WIZ_ARGS[@]}" ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"} || exit 1
fi
# OmniDreams: the wizard's dry-run configs run the renderer that the runner set (D14; a driver plugin's config asks for
# exactly its one camera, D32: renderer_dryrun_check reads PLUGIN), and the wizard gets the time that the billing
# guard leaves (D9). With the shared scene cache, the check reads the configs of its preparation's
# dry run (the same arguments, under the cache's lock), so no second dry run writes that cache outside the lock
if world_model_renderer; then
  REUSE=(); [ ${#SCENE_ARGS[@]} -gt 0 ] && REUSE=(--reuse "$PWD/tutorial-scene-prep")
  renderer_dryrun_check ${REUSE[@]+"${REUSE[@]}"} "$PWD/tutorial-renderer-check" "$WIZ_DRIVER" "${WIZ_ARGS[@]}" \
    ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"} || exit 1
  renderer_wizard_timeout || exit 1
fi

# One wizard run (the first is long: image pull and scene download). All output (with the driver and renderer
# logs) goes to <output log>. The echo into this runner's log leaves out the drivers' per-step reasoning text
# (Chain-of-Causation: an output about the scene, which <output log> in the run folder keeps) and the lines that its
# text wraps onto, up to a blank line or the next log record (a time after the compose prefix; pipeline_cli's
# core/mask.py withholds the same block). awk exits 0, so the wizard's exit code stays the run's.
NO_REASONING_AWK='/Chain-of-Causation:/ { skip = 1; next }
skip { t = $0; sub(/^[^|]*[|] ?/, "", t)
  if (t ~ /^[ \t]*$/ || t ~ /^[ \t]*[[]?([0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9][T ])?[0-9][0-9]:[0-9][0-9]:[0-9][0-9]/) skip = 0
  else next }
{ print }'
run_wizard() {   # <log dir name> <timeout> <output log>
  sudo -E env PATH="$PATH" \
    timeout "$2" "$HOME/.local/bin/uv" run alpasim_wizard "${WIZ_ARGS[@]}" ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"} \
    wizard.log_dir="$PWD/$1" 2>&1 | tee "$3" | awk "$NO_REASONING_AWK" | tail -150
}
if [ "$RENDERER" = recorded ]; then
  # 1. The NuRec pass fills the cache (tutorial-nurec/force_gt_frame_cache, this instance only) with NuRec frames
  # along the logged path.
  run_wizard tutorial-nurec "$WIZARD_TIMEOUT" /home/ubuntu/wizard-output-nurec.log; RC_NUREC=$?
  aws s3 cp /home/ubuntu/wizard-output-nurec.log "$S3/nurec/wizard-output.log" --quiet 2>/dev/null || true
  NUREC_OBJECTS=$(find "$PWD/tutorial-nurec/aggregate" -type f 2>/dev/null | wc -l)
  phase "recorded frames: NuRec pass rc=$RC_NUREC aggregate_objects=$NUREC_OBJECTS"
  # 2. The swap. 3. The logged pass (the same arguments, the time left before the billing guard; every frame hits
  # the cache).
  RC=1
  if [ "$RC_NUREC" = 0 ] && [ "$NUREC_OBJECTS" -gt 0 ] \
      && recorded_swap "$PWD/tutorial-nurec/force_gt_frame_cache" "$PWD/tutorial/force_gt_frame_cache"; then
    LEFT=$(( GUARD_END - 600 - $(date +%s) ))
    if [ "$LEFT" -gt 0 ]; then
      run_wizard tutorial "${LEFT}s" /home/ubuntu/wizard-output.log; RC=$?
    else
      phase "FAIL: recorded frames: no time left before the billing guard for the recorded pass"
    fi
  fi
else
  # A renderer with renderer_gpu_log (sim-auto): one line of each GPU's memory when it is up, in the background
  GPU_LOG_PID=""
  if world_model_renderer && declare -F renderer_gpu_log >/dev/null; then
    renderer_gpu_log /home/ubuntu/wizard-output.log & GPU_LOG_PID=$!
  fi
  run_wizard tutorial "$WIZARD_TIMEOUT" /home/ubuntu/wizard-output.log; RC=$?
  [ -z "$GPU_LOG_PID" ] || kill "$GPU_LOG_PID" 2>/dev/null || true
fi
aws s3 cp /home/ubuntu/wizard-output.log "$S3/wizard-output.log" --quiet 2>/dev/null || true
# OmniDreams: a stop of the guardrail proxy, or an end of the FlashDreams server, fails the run (fail closed), whatever
# the wizard's exit code. The videos hold only the frames that passed the face blur.
if world_model_renderer && renderer_stopped /home/ubuntu/wizard-output.log "$PWD/tutorial"; then RC=1; fi

# If the wizard built the image itself (no buildx, or buildx failed), cache it whatever the simulation result (after
# a failed build there is no image). A driver failure then does not repeat the build of about 25 minutes.
push_image
phase "wizard done rc=$RC"
# Custom driver: remove the containers that the plugin code can reach (they stay after a wizard timeout or failure)
# before the results are counted and uploaded. If they cannot be removed, tutorial/ is not uploaded, so that no
# container writes between the link check and aws s3.
if [ "$PLUGIN" = 1 ]; then driver_plugin_stop || exit 1; fi
# The NVIDIA scenes of this run as inputs with their sha256 (the run.json identity): those of the shared cache
# preparation, else those of this run's wizard-config.yaml (a cache on this instance, without a manifest; not a link)
if [ -n "$SCENES_PY" ]; then
  [ -s "$SCENES_TSV" ] || { [ ! -L "$PWD/tutorial/wizard-config.yaml" ] \
      && python3 -I "$SCENES_PY" scenes "$PWD/tutorial/wizard-config.yaml" > "$SCENES_TSV" 2>/tmp/scenes.err; } \
    || phase "WARNING: run.json does not record the NVIDIA scenes: $(tail -1 /tmp/scenes.err 2>/dev/null)"
  record_nvidia_scenes "$SCENES_TSV"
  # Fail closed: a run on other bytes than the pinned ones uploads no results (a failed wizard without a hashed scene
  # goes on to its INCOMPLETE line)
  if [ -n "$SCENE_SHA256" ]; then nvidia_scene_sha256_check "$SCENES_TSV" "$RC" || exit 1; fi
fi
# Count the files of this run (in S3, the count would include an earlier run in the same prefix). AlpaSim's own
# output decides the result.
COUNT=$(find "$PWD/tutorial/aggregate" -type f 2>/dev/null | wc -l)
# Logged frames: the cache of the logged pass must have no file except the swapped ones (= no frame that NRE
# rendered; aggregate/recorded-frames.json, recorded_frames / nre_frames in run.json). The cache directory is not
# uploaded.
RECORDED_OK=1
if [ "$RENDERER" = recorded ]; then
  RECORDED_OK=0
  [ "$COUNT" -gt 0 ] && recorded_check "$PWD/tutorial/force_gt_frame_cache" "$PWD/tutorial/aggregate/recorded-frames.json" \
    && RECORDED_OK=1
fi

phase "collect results"
# A custom driver run: the plugin code (the driver container) can write to tutorial/. Do not follow symbolic links
# (aws s3 sync / cp follow them by default).
SYNC_OPTS=(); [ "$PLUGIN" = 1 ] && SYNC_OPTS=(--no-follow-symlinks)
upload_dir() {   # <directory under the log dir> [<log dir (default tutorial)> <target prefix (default $S3)>]
  local log="${2:-tutorial}" dest="${3:-$S3}"
  if [ "$PLUGIN" = 1 ] && [ -L "$PWD/$log/$1" ]; then phase "WARNING: $log/$1 is a symbolic link: not uploaded"; return 0; fi
  aws s3 sync "$PWD/$log/$1" "$dest/$1/" --quiet ${SYNC_OPTS[@]+"${SYNC_OPTS[@]}"} 2>/dev/null || true
}
# Rollout videos (the output that lets a person check a run quickly): AlpaSim writes
# tutorial/rollouts/<scene>/<rollout>/<name>.mp4 and puts only relative links to them in aggregate/videos/all/ (a
# plugin run does not follow links, so those do not upload). Every run uploads them to
# videos/<scene>/<rollout>/<name>.mp4. Only real files count (find does not follow links by default), and only if
# they resolve inside tutorial/rollouts/, their names have only letters, digits and . _ - @ = (the scene key
# <clip>@t0=<start> of later AlpaSim commits names a scene folder and its videos), and they are within the size limits.
VIDEO_MAX_BYTES=$((1024 * 1024 * 1024)) VIDEO_TOTAL_MAX_BYTES=$((8 * 1024 * 1024 * 1024))
upload_videos() {   # [<log dir (default tutorial)> <target prefix (default $S3)>]
  local log="${1:-tutorial}" dest="${2:-$S3}"
  local dir="$PWD/$log/rollouts" root f rel real up conv tmp="" ff="" size sum links total=0 k=0 n=0 rc
  local fs=${MP4_FASTSTART:-/opt/mp4_faststart.py}
  if [ -L "$dir" ]; then phase "WARNING: $log/rollouts/ is a symbolic link: rollout videos not uploaded"; return 0; fi
  if [ ! -d "$dir" ]; then phase "WARNING: no rollout video rendered (no $log/rollouts/)"; return 0; fi
  root=$(readlink -f "$dir") || return 0
  if [ "$root" != "$(readlink -f "$PWD")/$log/rollouts" ]; then
    phase "WARNING: $log/rollouts/ resolves elsewhere: rollout videos not uploaded"; return 0
  fi
  while IFS= read -r -d '' f; do
    k=$((k + 1)) rel=${f#"$dir"/}
    real=$(readlink -f "$f") || continue
    if [ "$real" != "$root/$rel" ] || ! [[ "$rel" =~ ^[A-Za-z0-9@=._-]+(/[A-Za-z0-9@=._-]+)*\.mp4$ ]] \
       || [[ "/$rel/" == */../* ]]; then
      phase "WARNING: rollout video $(printf '%s' "$rel" | tr -c 'A-Za-z0-9@=._/-' '?') not uploaded (unexpected name or location)"
      continue
    fi
    up="$real"
    # Upstream writes the reasoning view (REASONING_OVERLAY) videos as OpenCV mp4v (MPEG-4 Part 2). For the browser,
    # convert them to H.264 (yuv420p, even width and height, faststart) before the upload. Upstream writes DEFAULT as
    # H.264 with ffmpeg.
    # The containers (and plugin code) write these files, and the host's ffmpeg decodes them. Thus decode only when
    # this run asked for the reasoning view, with the one MP4 demuxer and local files only (no other demuxer or
    # protocol).
    if [ "$REASONING_OVERLAY" = 1 ] && [[ "$rel" == *_reasoning_overlay.mp4 ]]; then
      [ -n "$tmp" ] || tmp=$(mktemp -d)
      conv="$tmp/$k.mp4"   # a short name (rel with / as _ can exceed 255 bytes with the operator's scene names)
      # Once: the static FFmpeg of the pinned imageio-ffmpeg wheel (fetch_verified.sh install_ffmpeg, seconds); apt's
      # ffmpeg only as the fallback
      if [ -z "$ff" ]; then
        phase "rollout videos: the static FFmpeg (install_ffmpeg) for the reasoning view"
        if install_ffmpeg "$tmp/bin"; then
          ff=$tmp/bin/ffmpeg
        else
          phase "WARNING: no static FFmpeg (the lines above): apt-get install ffmpeg"
          command -v ffmpeg >/dev/null || { sudo apt-get -o DPkg::Lock::Timeout=600 update -q >/dev/null; \
            sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q ffmpeg >/dev/null; }
          ff=$(command -v ffmpeg) || ff=none
        fi
      fi
      if [ "$ff" != none ] \
         && "$ff" -nostdin -loglevel error -y -protocol_whitelist file -f mov,mp4,m4a,3gp,3g2,mj2 -i "$real" \
              -an -c:v libx264 -crf 20 -preset veryfast -pix_fmt yuv420p \
              -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -movflags +faststart "$conv" && [ -s "$conv" ]; then
        up="$conv"
      else
        phase "WARNING: rollout video $rel: not converted to H.264 (uploaded as rendered; it plays after download)"
      fi
    elif [ -f "$fs" ] && size=$(wc -c < "$real" | tr -d ' ') && [ "$size" -le "$VIDEO_MAX_BYTES" ] \
         && [ $((total + size)) -le "$VIDEO_TOTAL_MAX_BYTES" ]; then
      # Upstream writes the index (moov) after the frames, so a browser reads the end of the file before it plays.
      # mp4_faststart.py moves the index first: it copies the frames and reads only box headers and offset tables
      # (no FFmpeg on the host reads a file that a container wrote, see above). The copy has the file's size, so a
      # file over the size limits is not copied
      [ -n "$tmp" ] || tmp=$(mktemp -d)
      conv="$tmp/$k.mp4"
      python3 -I "$fs" "$real" "$conv" 2>/dev/null; rc=$?
      if [ "$rc" = 0 ] && [ -s "$conv" ]; then
        up="$conv"
      elif [ "$rc" != 3 ]; then
        phase "WARNING: rollout video $rel: index not moved first (uploaded as rendered)"
      fi
    fi
    size=$(wc -c < "$up" | tr -d ' ')
    if [ "$size" -gt "$VIDEO_MAX_BYTES" ] || [ $((total + size)) -gt "$VIDEO_TOTAL_MAX_BYTES" ]; then
      [ "$up" = "$real" ] || rm -f "$up"
      phase "WARNING: rollout video $rel not uploaded ($size bytes, over the size limit)"; continue
    fi
    sum=$(sha256sum "$up" 2>/dev/null | cut -c1-64)
    # The reason of a failure (S3 / KMS error) goes to stderr = alpasim.log (--quiet would hide failures too).
    if aws s3 cp "$up" "$dest/videos/$rel" --only-show-errors --no-follow-symlinks --content-type video/mp4; then
      run_record output "$dest/videos/$rel" "video:$rel" ${sum:+"sha256:$sum"}
      n=$((n + 1)) total=$((total + size))
    else
      phase "WARNING: rollout video $rel: upload failed (S3 error above)"
    fi
    [ "$up" = "$real" ] || rm -f "$up"   # a converted or index-first copy: not kept until the loop ends
  done < <(find "$dir" -type f -name '*.mp4' -print0 2>/dev/null | sort -z)
  [ -z "$tmp" ] || rm -rf "$tmp"
  links=$(find "$dir" -type l -name '*.mp4' 2>/dev/null | wc -l | tr -d ' ')
  [ "$links" -gt 0 ] && phase "WARNING: $links symbolic link(s) named *.mp4 under $log/rollouts/: not followed"
  if [ "$k" -eq 0 ]; then phase "WARNING: no rollout video rendered"
  elif [ "$n" -eq 0 ]; then phase "WARNING: $k rollout video(s) found, none uploaded (see the warnings above)"
  else phase "videos: $n of $k uploaded to $dest/videos/"; fi
}
# Metrics and videos (after a success, aggregate/ is the main output)
upload_dir aggregate
upload_dir eval
# Alpamayo 2 Edge: rig.json and steps.jsonl (the navigation text, the reasoning text or <NOMINAL> and the inference
# time of each step) in driver/alpamayo2_edge/ of the run
[ "$A2E_DRIVER" = 1 ] && upload_dir driver/alpamayo2_edge
# Alpamayo 2 Edge for Robotics: config.json, steps.jsonl (the replan kind, the model's waypoints and their times of each
# worker call) and the kept frames in driver/a2e_robotics/ of the run
[ "$A2ER_DRIVER" = 1 ] && upload_dir driver/a2e_robotics
# The rollout videos with their index first (scripts/mp4_faststart.py in upload_videos); without it they go up as
# rendered
aws s3 cp "s3://$BUCKET/code/scripts/mp4_faststart.py" /opt/mp4_faststart.py --quiet 2>/dev/null \
  || phase "WARNING: no s3://$BUCKET/code/scripts/mp4_faststart.py (pai infra deploy PhysicalAiAutoBase): rollout videos keep their index at the end"
upload_videos
for f in metrics_plot.png run_metadata.yaml wizard-config.yaml; do
  [ "$PLUGIN" = 1 ] && [ -L "$PWD/tutorial/$f" ] && continue
  aws s3 cp "$PWD/tutorial/$f" "$S3/$f" --quiet ${SYNC_OPTS[@]+"${SYNC_OPTS[@]}"} 2>/dev/null || true
done
# txt-logs, to diagnose a failure
upload_dir txt-logs
# Logged frames: the metrics, videos and logs of the NuRec pass (to nurec/, with the same rules)
if [ "$RENDERER" = recorded ]; then
  upload_dir aggregate tutorial-nurec "$S3/nurec"
  upload_dir txt-logs tutorial-nurec "$S3/nurec"
  upload_videos tutorial-nurec "$S3/nurec"
  run_record output "$S3/nurec/aggregate/" nurec_aggregate
fi
run_record output "$S3/aggregate/" aggregate
# The time aggregation of each scorer metric: the time_aggregation column of AlpaSim's long-form metrics
# (aggregate/metrics_unprocessed.parquet, uploaded with aggregate/), read with the python of the AlpaSim venv (its
# pyarrow). launch alpasim-batch checks the run.json param against its metric contract
# (scripts/flywheel/metric_contract.json). When the read fails, the param is "unreadable" and the batch's gates on the
# launch are ERROR (fail closed: an AlpaSim pin move can rename the file or its columns). Not on a plugin run (a custom
# driver, and the Alpamayo 2 Edge drivers, which a library can run): its containers can write tutorial/ and the
# AlpaSim checkout of the host, so it measures in the sandbox instead (record_plugin_measures below).
record_time_aggregation() {   # <log dir>
  local pq="$PWD/$1/aggregate/metrics_unprocessed.parquet" line
  if [ -L "$PWD/$1/aggregate" ] || [ -L "$pq" ] || [ ! -f "$pq" ]; then
    phase "WARNING: no $1/aggregate/metrics_unprocessed.parquet: run.json records time_aggregation=unreadable"
    run_record param time_aggregation unreadable
    return 0
  fi
  if aws s3 cp "s3://$BUCKET/code/scripts/flywheel/metric_contract.py" /tmp/metric_contract.py --quiet \
      && line=$(timeout 5m "$HOME/.local/bin/uv" run --no-sync python -I /tmp/metric_contract.py aggregations "$pq" \
        2>/tmp/metric_contract.err) && [ -n "$line" ]; then
    run_record param time_aggregation "$line"
  else
    phase "WARNING: run.json records time_aggregation=unreadable: $(tail -1 /tmp/metric_contract.err 2>/dev/null)"
    run_record param time_aggregation unreadable
  fi
}
[ "$COUNT" -gt 0 ] && [ "$PLUGIN" != 1 ] && record_time_aggregation tutorial
# The facts of each rollout from the same parquet (scripts/flywheel/rollout_facts.py, with the metric contract and
# scripts/ego_motion.py next to it): the time of each event in AlpaSim's scored window and the ego's motion there, as
# rollout-facts.json in the run folder, and, from each rollout's rollout.asl (rollouts/<scene>/<rollout>/, not
# uploaded), the comfort of the driver and of the logged path over that window (kinematics, the batch's own
# measures). Mining names each failure's own video and event time from it. Not on a plugin run (as above). A failure
# only warns: a failure then names its rollout's video without a time. The log line holds counts of rollouts only
# (R-CONF: the times and measures are results).
record_rollout_facts() {   # <log dir>
  local pq="$PWD/$1/aggregate/metrics_unprocessed.parquet" ro="$PWD/$1/rollouts" d f line
  if [ -L "$PWD/$1/aggregate" ] || [ -L "$pq" ] || [ ! -f "$pq" ]; then
    phase "WARNING: no $1/aggregate/metrics_unprocessed.parquet: no rollout-facts.json"; return 0
  fi
  # the rollout logs only from the run's own folder (rollout_facts.py follows no link below it either)
  if [ ! -d "$ro" ] || [ -L "$ro" ]; then
    phase "WARNING: no $1/rollouts/: no kinematics in rollout-facts.json"; ro=""
  fi
  d=$(mktemp -d) || return 0
  for f in flywheel/rollout_facts.py flywheel/metric_contract.py flywheel/metric_contract.json ego_motion.py; do
    aws s3 cp "s3://$BUCKET/code/scripts/$f" "$d/${f##*/}" --quiet \
      || { phase "WARNING: cannot load scripts/$f (pai infra deploy PhysicalAiAutoBase): no rollout-facts.json"
           rm -rf "$d"; return 0; }
  done
  if line=$(timeout 5m "$HOME/.local/bin/uv" run --no-sync python -I "$d/rollout_facts.py" "$pq" \
        "$d/rollout-facts.json" ${ro:+"$ro"} 2>"$d/err") \
      && aws s3 cp "$d/rollout-facts.json" "$S3/rollout-facts.json" --quiet --content-type application/json; then
    run_record output "$S3/rollout-facts.json" rollout_facts "sha256:$(sha256sum "$d/rollout-facts.json" | cut -c1-64)"
    phase "$line"
  else
    phase "WARNING: no rollout-facts.json: $(tail -1 "$d/err" 2>/dev/null)"
  fi
  rm -rf "$d"
}
[ "$COUNT" -gt 0 ] && [ "$PLUGIN" != 1 ] && record_rollout_facts tutorial
# A plugin run: the same two measures from the same files, read in one container of the plugin image with the
# sandbox of the post_eval hooks (driver_plugin_measure: no network, no environment, uid 65534, read-only inputs). The
# host runs no AlpaSim venv after plugin code ran, and reads only the two outputs, with the readers' checks. Then the
# same records as above: time_aggregation (unreadable without a checked line, so the batch's gates fail closed) and
# rollout-facts.json. Plugin code can write the parquet during the run, so its evidence is graded_by plugin. The
# measure ends 10 minutes before the billing guard, as the post_eval hooks do; with less than a minute left it reads
# nothing and records nothing, so the batch's gates count the launch as not checked.
record_plugin_measures() {   # <log dir>
  local d f line rc
  d=$(mktemp -d) || { run_record param time_aggregation unreadable; return 0; }
  mkdir -p "$d/code" && chmod 0755 "$d/code" || { run_record param time_aggregation unreadable; rm -rf "$d"; return 0; }
  for f in flywheel/metric_contract.py flywheel/metric_contract.json flywheel/rollout_facts.py ego_motion.py; do
    aws s3 cp "s3://$BUCKET/code/scripts/$f" "$d/code/${f##*/}" --quiet && chmod 0644 "$d/code/${f##*/}" \
      || { phase "WARNING: cannot load scripts/$f (pai infra deploy PhysicalAiAutoBase): run.json records time_aggregation=unreadable, no rollout-facts.json"
           run_record param time_aggregation unreadable; rm -rf "$d"; return 0; }
  done
  driver_plugin_measure "$PWD/$1" "$d/code" "$d/out" "$(( GUARD_END - 600 ))"; rc=$?
  if [ "$rc" = 3 ]; then rm -rf "$d"; return 0; fi
  if line=$(head -n 1 "$d/out/time_aggregation.txt" 2>/dev/null) && [ -n "$line" ]; then
    run_record param time_aggregation "$line"
  else
    phase "WARNING: run.json records time_aggregation=unreadable (plugin measures above)"
    run_record param time_aggregation unreadable
  fi
  if [ -s "$d/out/rollout-facts.json" ] \
      && aws s3 cp "$d/out/rollout-facts.json" "$S3/rollout-facts.json" --quiet --content-type application/json; then
    run_record output "$S3/rollout-facts.json" rollout_facts "sha256:$(sha256sum "$d/out/rollout-facts.json" | cut -c1-64)"
  else
    phase "WARNING: no rollout-facts.json (plugin measures above)"
  fi
  rm -rf "$d"
}
[ "$COUNT" -gt 0 ] && [ "$PLUGIN" = 1 ] && record_plugin_measures tutorial
# KEEP_STEPS=1: the steps of each rollout (scripts/flywheel/rollout_steps.py, with rollout_facts.py's decoder next to
# it), with the host's own python3 -I and never AlpaSim's venv, so also on a plugin run: no container that plugin code
# can reach runs here (driver_plugin_stop above; driver_plugin_run removed the container of the plugin measures). The
# rollout logs come only from the run's own folder, never through a link; the logs are untrusted and a rollout that
# breaks a rule is refused, never the run. steps/ goes up without following links, and run.json records it with the
# sha256 of its index.json. A failure only warns. The log line holds counts only (the steps are results). The extract
# and its upload end 10 minutes before the billing guard, as a post_eval hook does, so that run.json is still written;
# the frames go to the disk of the rollouts (the instance store), not to /tmp of the root volume.
record_rollout_steps() {   # <log dir>
  local ro="$PWD/$1/rollouts" d f line left
  if [ ! -d "$ro" ] || [ -L "$ro" ] || [ -L "$PWD/$1" ]; then
    phase "WARNING: no $1/rollouts/: no steps/"; return 0
  fi
  left=$(( GUARD_END - 600 - $(date +%s) )); [ "$left" -le 1800 ] || left=1800
  [ "$left" -ge 60 ] || { phase "WARNING: no time left before the billing guard: no steps/"; return 0; }
  d=$(mktemp -d "$PWD/.pai-steps.XXXXXX") || return 0
  for f in flywheel/rollout_steps.py flywheel/rollout_facts.py flywheel/metric_contract.py \
      flywheel/metric_contract.json ego_motion.py; do
    aws s3 cp "s3://$BUCKET/code/scripts/$f" "$d/${f##*/}" --quiet \
      || { phase "WARNING: cannot load scripts/$f (pai infra deploy PhysicalAiAutoBase): no steps/"
           rm -rf "$d"; return 0; }
  done
  # Each WARNING names its cause (the export's reason for such a launch points at this line); an upload that did not
  # end can leave objects under steps/ that run.json does not record, which the export refuses
  # A world-model renderer on a scene from your drives: the converter's record adds the scene's own camera model to
  # calibration.json (renderer_own_scene)
  if ! line=$(timeout "${left}s" python3 -I "$d/rollout_steps.py" "$ro" "$d/steps" \
      ${RENDERER_SCENE_RECORD:+"$RENDERER_SCENE_RECORD"} 2>"$d/err"); then
    phase "WARNING: no steps/: the extract failed or ran out of time ($(tail -1 "$d/err" 2>/dev/null))"
  elif left=$(( GUARD_END - 600 - $(date +%s) )); [ "$left" -lt 60 ]; then
    phase "WARNING: no steps/: no time left before the billing guard for the upload"
  elif timeout "${left}s" aws s3 sync "$d/steps" "$S3/steps/" --quiet --no-follow-symlinks; then
    run_record output "$S3/steps/" rollout_steps "sha256:$(sha256sum "$d/steps/index.json" | cut -c1-64)"
    phase "$line"
  else
    phase "WARNING: no steps/: the upload of steps/ failed or ran out of time"
  fi
  rm -rf "$d"
}
[ "$COUNT" -gt 0 ] && [ "$KEEP_STEPS" = 1 ] && record_rollout_steps tutorial
# The post_eval hooks of a custom driver (WARN-ONLY), after the AlpaSim results are uploaded. log_dir is read only,
# and each hook's output goes directly to aggregate/<name>.json in S3 (tutorial/ and COUNT above do not change).
if [ "$PLUGIN" = 1 ]; then
  driver_plugin_post_eval "$PWD/tutorial" "$S3" "$RC" "$COUNT" "$(( GUARD_END - 600 ))" \
    "${SCENE_USDZ:+${USDZ_DIR:-}/scene.usdz}"
fi
if [ "$RC" -eq 0 ] && [ "$COUNT" -gt 0 ] && [ "$RECORDED_OK" = 1 ]; then
  phase "SUCCESS: simulation completed, $COUNT aggregate objects synced"
else
  phase "INCOMPLETE: rc=$RC aggregate_objects=$COUNT$([ "$RENDERER" = recorded ] && echo " recorded_frames_ok=$RECORDED_OK") (see txt-logs/ and alpasim.log)"
  # exit non-zero (with 0, Batch shows the failure as SUCCEEDED)
  exit 1
fi
# the trap does the last log sync and the shutdown
