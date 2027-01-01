#!/bin/bash
# =============================================================================
# run-gpu.sh — runs one GPU stage on one instance and waits for the end (Stages 3 and 5 to 8; the Stage 3b captions
# and the Stage 4 embed run on the state machines of PhysicalAiAutoIngest and PhysicalAiAutoSearch, not here)
#
# Usage (usually through the CLI):
#   [CLIP_S3=s3://…/clips/….mp4 | CLIPS="s3://… s3://…"] [PRESET=real2real_rain[,sim2real]] \
#     bin/run-gpu.sh transfer          # Stage 5: Cosmos (Transfer 2.5); many clips: bin/transfer-fanout.sh
#   INPUT=ncore CLIP_ID=<uuid>|NCORE_S3=s3://…/datasets/… [NCORE_CONTROL=preset|lidar|both] [NCORE_CAMERA=…] \
#   [NCORE_LIDAR=…] [NCORE_OUT=1] [KEEP_CLASSES=car,pedestrian] \
#     bin/run-gpu.sh transfer          # Stage 5: NCore (PhysicalAI-AV) -> 720p mp4 (+ LiDAR depth control)
#   SCENARIO_RUN=<scenario preview run ID> [SCENARIO_CONTROL=preset|preview|both] [PRESET=sim2real] \
#     bin/run-gpu.sh transfer          # Stage 5: the preview's renders as controls (docs/scenario-builder.md)
#   PRESET_FILE="/abs/path/<name>.json …" [PRESET=…] \
#     bin/run-gpu.sh transfer          # Stage 5: presets of your own
#   CLIP_ID=<uuid>|NCORE_S3=… [MV_VIEWS=…] [MV_CHUNKS=1-4, default 3] [MV_CONTROL=lidar|s3 MV_CONTROL_S3=…] \
#     bin/run-gpu.sh transfer-mv       # Stage 5: multiview (an 8-GPU instance, -c transferMultiview=true)
#   [DRIVER=alpamayo1_5|alpamayo2|alpamayo2_edge|a2e_robotics_1cam] \
#   [SCENE_IDS=clipgt-…,…|SUITE=public_2601|NUREC_RUN=<id>|SCENE_USDZ=s3://…] [SCENE_UUID=<uuid>] [SCENE_SHA256=<hex>] \
#   [SCENE_MAP=s3://…/map.xodr] [START_OFFSET_US=<µs>] [SCENE_START_US=<µs>] [GROUND=auto|none] [FRONT_CAMERA=…] \
#   [HARMONIZER=1] [REASONING_OVERLAY=1] [PLANNER_DELAY_MS=<ms>] [KEEP_STEPS=1] [CPU_DECODE=1] [ALPAGYM_RUN=<id>] \
#   [TRAFFIC=replay|catk|track_idm] [A2E_REASONING_TOKENS=64-4096] [A2E_CHECKPOINT_RUN=<id>] \
#   [A2ER_MODE=indoor|offroad] [A2ER_INSTRUCTION=<text>] [REQUIREMENT=<id>[,…]] [EGO=closed|logged] \
#   [RENDERER=nurec|recorded|omnidreams|sim-auto (sim-auto: Cosmos 3 (Nano Sim-Auto) makes the front-wide camera, on
#    the types of omnidreams, then p5.48xlarge p5e.48xlarge p5en.48xlarge
#    p6-b200.48xlarge; docs/design/generative-simulation.md D36-D45. omnidreams: the OmniDreams world model makes the
#    front-wide camera)] \
#   [ATTENTION=auto|flash4|flex (RENDERER=sim-auto: the attention of its generator; auto: FlexAttention on the RTX PRO
#    6000 of g7e, the released FlashAttention-4 config on H100, H200 and B200; flash4 takes only the p types; D37)] \
#   [OPENSCENARIO=s3://…/<name>.xosc OPENSCENARIO_TRACKS=<Entity>:<track>[,…]] [WIZ_EXTRA='<Hydra override>[;…]'] \
#   [DRIVER_CKPT_S3=s3://…/datasets/…/<name>/] [HARNESS=<flywheel-candidate run ID>] \
#   [DRIVER_PLUGIN=s3://…/models/alpasim/<plugin>/…/<file>.whl DRIVER_PLUGIN_SHA256=<hex> DRIVER=<name> \
#    [DRIVER_WEIGHTS=s3://…] [DRIVER_DATA=s3://…] [DRIVER_TYPES=…]] \
#     bin/run-gpu.sh alpasim           # Stage 8: AlpaSim closed loop (docs/nurec-alpasim-extras.md)
#   [CLIP_ID=<uuid> [HF_DATASET_REV=<commit>]] [CAMERAS=cam1,…] [EPOCHS=N] [INSTANT_NUREC=1] [HARVEST=1] \
#   [RESUME=0] [RESUME_CKPT=1] [RESUME_FROM=<id>] [DATASET_S3=s3://…/datasets/…/ AUTOLABEL_RUN=<id>] \
#   [HARVEST=1 NUREC_RUN=<id> (harvest its scene, no training)] [HARVEST_TRACKS=<id,…>] \
#     bin/run-gpu.sh nurec             # Stage 6: NuRec AV reconstruction (NCore clip -> USDZ)
#   NUREC_RUN=<id>|SCENE_USDZ=s3://…/runs/….usdz [RIG_JSON=s3://…/datasets/….json] [HARMONIZE=temporal|nontemporal|0] \
#     bin/run-gpu.sh nurec-render      # Stage 6: renders a scene with a target rig + Harmonizer
#   NUREC_RUN=<id>|NUREC_RUNS=<id>,… [IDLE_MINUTES=N] [HOURS=H] \
#     bin/run-gpu.sh nurec-serve       # Stage 6: the NuRec render service, through an SSM port forward
#   [SCENE_IDS=clipgt-…|NUREC_RUN=<id> [SCENE_MAP=s3://…/map.xodr]|NUREC_RUNS=<id>,…] [STEPS=N] [EXPERIMENT=…] \
#   [RESUME_CKPT=1 [RESUME_FROM=<id>]] [REWARD=progress_safety|metrics|distance_to_gt | REWARD_FILE=s3://….yaml \
#    REWARD_FILE_SHA256=<sha256>] [ALPAGYM_OVERRIDES=cosmos.train.train_policy.kl_beta=<x>,…] [INIT_ALPAGYM_RUN=<id>] \
#     bin/run-gpu.sh alpagym           # Stage 7: AlpaGym closed-loop RL (Alpamayo (1.5), one instance)
#   NUREC_RUNS=<id>[,…] [CAMERAS=<camera>,…] [SCENE_MAP=s3://…/map.xodr (one scene)] \
#   [REWARD_FILE=s3://…/datasets/….yaml REWARD_FILE_SHA256=<sha256>] [IDLE_MINUTES=N] [MAX_EPISODES=N] \
#     bin/run-gpu.sh alpasim-env       # Stage 8: the AlpaSim environment API for an outside trainer
#   DRIVE=<drive>|CLIPS_PREFIX=clips/…|datasets/… [SPLIT_ALGO=transnetv2|fixed-stride] [CAPTION=0] [LIMIT=N] \
#     bin/run-gpu.sh curate            # Stage 3: Cosmos Curator (scene split + embeddings + captions)
#   [CLIP_ID=<uuid>|DATASET_S3=s3://…/datasets/…|POINTS_S3=<datasets/ or the _points/ of a cosmos3-auto run>] \
#   [CHECKPOINT_S3=…] [CHECKPOINT_SHA256=…] \
#     bin/run-gpu.sh autolabel         # Stage 3: lidar 3D cuboid auto-labelling (CenterPoint)
#   AUTOLABEL_RUN=<id> [CAMERAS=all|cam1,cam2] [SOURCE=cuboids|detections|both] \
#     bin/run-gpu.sh annotation        # overlay videos to review auto-labels (-c annotationRender=true)
#   [TRAIN_CLIPS="<uuid> …" EVAL_CLIPS="<uuid> …"|DATASET_S3=s3://…/datasets/…| \
#   LABELS_S3=s3://…/datasets/labels/<set>/] [CHECKPOINT_S3=…] [EPOCHS=N] [RESUME=0] [RESUME_FROM=<id>] \
#     bin/run-gpu.sh autolabel-train   # Stage 3: CenterPoint fine-tune + evaluation
#   CLIPS="s3://…/clips|datasets/….mp4 …"|CLIP_ID=<uuid>|NCORE_S3=s3://…/datasets/… [PRESET=cut_in,…] \
#   [CONTEXT_END_S=1-19] [NCORE_CAMERA=…] [NEGATIVE_PROMPT_S3=s3://…/datasets/….txt] \
#     bin/run-gpu.sh cosmos3           # Cosmos 3 future prediction (-c cosmos3=true; docs/design/cosmos3.md D5)
#   CLIP_ID=<uuid> [NCORE_START_S=0-10] [MV_VIEWS=…] [WSM_V3=1] | SCENARIO_RUN=<id of a kept preview> [MV_VIEWS=…] |
#   NCORE_S3=s3://…/datasets/…/ SCENE_MAP=s3://…/datasets/….xodr [NCORE_START_S=0-3600] [MV_VIEWS=…] \
#     bin/run-gpu.sh cosmos3-wsm       # World Scenario Map controls (docs/design/cosmos3.md D6)
#   WSM_RUN=<id> [CAPTIONS_S3=s3://…/datasets/…/] [PRESET=night_rain,…] [LIDAR_OUT=1] [NEGATIVE_PROMPT_S3=s3://…] \
#     bin/run-gpu.sh cosmos3-auto      # Cosmos3-Nano-Transfer-Auto (7 views, LiDAR, 8 GPUs; docs/design/cosmos3.md D7)
#   CLIPS_PREFIX=clips/source=<s>/drive_id=<drive>/window=4s CAMERA=<camera> [MAX_CLIPS=N] [OFFLOAD_GUARDRAIL=1] \
#     bin/run-gpu.sh cosmos3-caption   # Cosmos 3 caption A/B against Stage 3b (docs/design/cosmos3.md)
#   CLIPS="s3://…/clips/….mp4 …" | INPUT=ncore CLIP_ID=<uuid> | INPUT=ncore NCORE_S3=s3://…/datasets/…/ [PRESET=…] \
#     bin/run-gpu.sh cosmos3-transfer  # Stage 5 transfer with Cosmos3-Nano (docs/design/cosmos3.md D4)
#   [ALPAMAYO_CHECKPOINT=s3://…/datasets/alpamayo/<name>/ [ALPAMAYO_CHECKPOINT_SHA256=<hex>]] \
#   [EVAL_CLIPS="<uuid> …" [HF_DATASET_REV=<commit>] [SEED=N]] \
#     bin/run-gpu.sh alpamayo-export   # Alpamayo (1) -> TensorRT Edge-LLM ONNX (-c alpamayoExport=true)
#   SOURCE_RUN=<alpasim|alpasim-batch|flywheel-mine|flywheel-label-sample>/<run-id> [VOTES=1|3|5] \
#   [MILESTONES=auto|always|off] [ORDER_CHECK=1] [REUSE=0] [MAX_ROLLOUTS=N] \
#     bin/run-gpu.sh rollout-judge     # the advisory rollout judge (-c rolloutJudge=true; docs/flywheel-ops.md)
#
# Steps:
#   1. Read the bucket, launch template and VPC from the SSM contract. REGION is one of the CDK -c gpuRegions.
#   2. Allocate the run ID in the data lake of SRC_REGION. Start the first instance that launches of TYPES x the
#      private subnets (no public IP), Spot first. Print RUN_ID= and RUN_URI=.
#   3. Follow the log through S3 until the instance terminates itself. A lost instance starts again with the same
#      RUN_ID, up to stages.py SPOT_RELAUNCHES times, only while this script follows it.
#
# env: REGION / TYPES / PRESET (alias VARIANT) / GUIDANCE / SEED / NUM_STEPS / OFFLOAD_GUARDRAIL=1 / QUALITY_GATE=0 /
#      DRY_RUN=1 (checks only the permissions and the lookups) / FORCE=1 / RUN_TAG (the run's label) / SRC_REGION
#      (the data lake's region; default REGION) / PYTHON / RESERVATION=cr-…|none (one try in that capacity
#      reservation, no Spot; default [global] gpu_reservation of pai.toml)
# =============================================================================
set -uo pipefail
. "$(dirname "$0")/lib/contract.sh"
. "$(dirname "$0")/lib/cost-tags.sh"
. "$(dirname "$0")/lib/launch.sh"
. "$(dirname "$0")/lib/secrets.sh"
. "$(dirname "$0")/lib/cli.sh"
. "$(dirname "$0")/lib/alpagym.sh"
. "$(dirname "$0")/lib/nurec_images.sh"
. "$(dirname "$0")/lib/hf_clips.sh"
. "$(dirname "$0")/lib/ncore_lidars.sh"
CLI=$(pai_cli)   # the command name in the hint lines
die() { echo "ERROR: $*" >&2; exit 1; }
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"; SCRIPTS_DIR="$REPO_DIR/scripts"

JOBS_USAGE="transfer|transfer-mv|alpasim|nurec|nurec-render|nurec-serve|alpagym|alpasim-env|curate|autolabel|annotation|autolabel-train|cosmos3|cosmos3-wsm|cosmos3-auto|cosmos3-caption|cosmos3-transfer|alpamayo-export|rollout-judge"
JOB="${1:?usage: run-gpu.sh $JOBS_USAGE}"
REGION=$(pai_region)
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
# The Stage 5 model (TRANSFER_MODEL, stages.py) must be this job's.
case "$JOB" in transfer|cosmos3-transfer)
  T_JOB=$("${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" transfer-model "$JOB") || exit 1
  [ "$T_JOB" = "$JOB" ] \
    || die "TRANSFER_MODEL=${TRANSFER_MODEL:-} runs $T_JOB: $CLI launch $T_JOB" ;;
esac
# Only this script sets PRESET_FILES: it hashes the files itself.
[ -z "${PRESET_FILES:-}" ] || die "PRESET_FILES is set by the launcher only: $CLI launch transfer --preset-file <name>.json"
[ -z "${PRESET_FILE:-}" ] || { [ "$JOB" = transfer ] && [ "${MULTIVIEW:-0}" != 1 ]; } \
  || die "PRESET_FILE is for single-view Cosmos (Transfer 2.5) only ($CLI launch transfer --preset-file …), not $CLI launch $JOB"
unset PRESET_FILES   # not exported: WORKED and NCE pass it
PF_LINES=""
# Other jobs stop on OpenSCENARIO instead of ignoring it.
[ "$JOB" = alpasim ] || [ -z "${OPENSCENARIO:-}${OPENSCENARIO_TRACKS:-}" ] \
  || die "OPENSCENARIO / OPENSCENARIO_TRACKS apply to alpasim only (docs/openscenario.md)"
CLIPS_PREFIX_SET="${CLIPS_PREFIX:-}"   # no default: it names the clips
TYPES_SET="${TYPES:-}${DRIVER_TYPES:-}"   # RESERVATION takes none
# The default TYPES of each job, and WAIT_EXTRA_MIN: the minutes that its options add to the follow's wait.
WAIT_EXTRA_MIN=0
if [ "$JOB" = transfer ]; then
  # About 65GB of VRAM on one GPU: RTX PRO 6000 96GB (g7e) or H100 80GB, not L40S 48GB. 8-GPU types cost $10 or more
  # a run, so only TYPES names them.
  TYPES="${TYPES:-g7e.2xlarge g7e.4xlarge g7e.8xlarge p5.4xlarge}"
elif [ "$JOB" = transfer-mv ]; then
  # GPUs >= views (7 views -> 8 GPUs). Same as stages.py TRANSFER_MV_TYPES.
  TYPES="${TYPES:-g7e.48xlarge p5.48xlarge p5en.48xlarge}"
elif [ "$JOB" = alpasim ]; then
  # The NuRec renderer needs RT cores (no H100 / A100). A driver replica cannot span GPUs: with 2 or more GPUs, the
  # runner puts the driver on GPU 1. The GPU memory of each driver sets its types:
  #   vavam: shares one L40S with the renderer
  #   alpamayo1, alpamayo1_5 (about 40GB): an L40S of its own (g6e.12xlarge), or one 96GB g7e
  #   alpamayo1_5_cfg_guidance (about 60GB): g7e
  #   alpamayo2 (about 72GB): a 96GB GPU of its own (g7e.12xlarge)
  #   alpamayo2_edge (about 12GB, docs/design/alpamayo2-edge.md D13), a2e_robotics_1cam: an L40S of its own
  #     (g6e.12xlarge), or one 96GB g7e beside the renderer
  # VaVAM-B weights (the default vavam) are research-only (VideoActionModel Research-Only RAIL-M, NOTICE).
  # ALPAGYM_RUN weights have the Alpamayo (1.5) format, so their default driver is alpamayo1_5: the default vavam must
  # not evaluate the base weights without notice.
  # RENDERER=omnidreams (docs/design/generative-simulation.md D8) needs Blackwell or Hopper. One 96GB GPU holds it and
  # vavam or alpamayo2_edge_1cam. With Alpamayo (1.5) it fills 96GB before the guardrail models, so that driver gets
  # its own GPU (stages.py OMNIDREAMS_TYPES, OMNIDREAMS_ALPAMAYO_TYPES). On another type the runner needs 2 GPUs of
  # 80GB or more, or one of 90GB or more for the other drivers. It refuses ALPAGYM_RUN, so the AlpaGym default below
  # skips this renderer.
  # A route b scenario (TRANSFER_AUTO_RUN) without RENDERER takes the runner's default renderer (stages.py
  # validate_params). The check reads every launch value, so its refusal can name any of them.
  if [ -n "${TRANSFER_AUTO_RUN:-}" ] && [ -z "${RENDERER:-}" ]; then
    P_JSON=$(env DRIVER="${DRIVER:-}" "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params alpasim) \
      || die "fix the alpasim values above (the same rules as Step Functions)"
    RENDERER=$(printf '%s' "$P_JSON" | "${PYTHON:-python3}" -I -c 'import json, sys; print(json.load(sys.stdin)["RENDERER"])')
  fi
  if [ "${RENDERER:-}" = omnidreams ]; then
    [ -n "${DRIVER_PLUGIN:-}" ] || DRIVER="${DRIVER:-vavam}"
    # A plugin's DRIVER_TYPES is TYPES here too
    [ -z "${DRIVER_PLUGIN:-}" ] || TYPES="${TYPES:-${DRIVER_TYPES:-}}"
    if [ -z "${DRIVER_PLUGIN:-}" ] && [ "${DRIVER:-}" = alpamayo1_5_1cam ]; then TYPES="${TYPES:-g7e.12xlarge}"; else TYPES="${TYPES:-g7e.4xlarge g7e.8xlarge g7e.12xlarge}"; fi
  fi
  # RENDERER=sim-auto (D36-D45): the same default driver, and no driver plugin. Its default
  # types are those of OmniDreams, where its generator runs FlexAttention, then the 8-GPU H100, H200 and B200 types,
  # where it runs the released FlashAttention-4 config, the only types of ATTENTION=flash4 (stages.py
  # SIM_AUTO_FLASH4_TYPES)
  if [ "${RENDERER:-}" = sim-auto ]; then
    DRIVER="${DRIVER:-vavam}"
    SIM_FLASH4_TYPES="p5.48xlarge p5e.48xlarge p5en.48xlarge p6-b200.48xlarge"
    if [ "${ATTENTION:-}" = flash4 ]; then TYPES="${TYPES:-$SIM_FLASH4_TYPES}"
    elif [ "$DRIVER" = alpamayo1_5_1cam ]; then TYPES="${TYPES:-g7e.12xlarge $SIM_FLASH4_TYPES}"
    else TYPES="${TYPES:-g7e.4xlarge g7e.8xlarge g7e.12xlarge $SIM_FLASH4_TYPES}"; fi
  fi
  if [ -n "${ALPAGYM_RUN:-}" ] && [ -z "${DRIVER_PLUGIN:-}" ] && [ "${RENDERER:-}" != omnidreams ] \
      && [ "${RENDERER:-}" != sim-auto ]; then
    [[ "$ALPAGYM_RUN" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || die "ALPAGYM_RUN must be a run ID (the RUN_ID= of an alpagym run)"
    DRIVER="${DRIVER:-alpamayo1_5}"
    [ "$DRIVER" = alpamayo1_5 ] || die "ALPAGYM_RUN needs DRIVER=alpamayo1_5 (the AlpaGym export format)"
  fi
  if [ -n "${DRIVER_PLUGIN:-}" ]; then
    # DRIVER is the plugin's driver/<name>.yaml (no default). The default types (stages.py PLUGIN_DRIVER_TYPES) can
    # give the driver its own GPU.
    TYPES="${TYPES:-${DRIVER_TYPES:-g6e.12xlarge g7e.4xlarge g7e.8xlarge}}"
    echo "WARNING: DRIVER=${DRIVER:-} comes from the plugin ${DRIVER_PLUGIN##*/}: its code, weights and licence terms are its author's" >&2
  else
    [ -z "${DRIVER_TYPES:-}" ] || die "DRIVER_TYPES applies to DRIVER_PLUGIN=… only (use TYPES=… for a built-in driver)"
    DRIVER="${DRIVER:-vavam}"
    if [ "$DRIVER" = vavam ]; then
      echo "WARNING: DRIVER=vavam (default): VaVAM weights are research-only (Research-Only RAIL-M), not for commercial use or deployment" >&2
    fi
    case "$DRIVER" in
      vavam)                    TYPES="${TYPES:-g6e.4xlarge g6e.8xlarge}" ;;
      alpamayo1)                TYPES="${TYPES:-g6e.12xlarge g7e.4xlarge g7e.8xlarge}" ;;
      # its tested type (stages.py DRIVER_TYPES)
      alpamayo1_5|alpamayo1_5_1cam) TYPES="${TYPES:-g6e.12xlarge}" ;;
      alpamayo1_5_cfg_guidance) TYPES="${TYPES:-g7e.4xlarge g7e.8xlarge g7e.12xlarge}" ;;
      alpamayo2)                TYPES="${TYPES:-g7e.12xlarge}" ;;
      alpamayo2_edge|alpamayo2_edge_1cam) TYPES="${TYPES:-g6e.12xlarge g7e.4xlarge g7e.8xlarge}" ;;
      a2e_robotics_1cam)        TYPES="${TYPES:-g7e.4xlarge g7e.8xlarge g6e.12xlarge}" ;;
      *) die "unknown DRIVER=$DRIVER (a driver from a plugin needs DRIVER_PLUGIN=…)" ;;
    esac
    if [[ "$DRIVER" == alpamayo2_edge* ]]; then
      echo "WARNING: DRIVER=$DRIVER: NVIDIA validates Alpamayo 2 Edge on H100 only; these GPUs are not validated (docs/design/alpamayo2-edge.md D13)" >&2
    fi
    if [ "$DRIVER" = a2e_robotics_1cam ]; then
      echo "WARNING: DRIVER=$DRIVER: the weights of Alpamayo 2 Edge for Robotics are for research or evaluation only (NVIDIA OneWay Noncommercial License)" >&2
      echo "WARNING: DRIVER=$DRIVER: NVIDIA does not validate Alpamayo 2 Edge for Robotics on these GPUs" >&2
    fi
  fi
  # These drivers prepare a venv, code and weights first: the runner extends its billing guard, and the follow waits
  # as long (stages.py A2E_GUARD_EXTRA_MIN).
  case "${DRIVER:-}" in alpamayo2_edge|alpamayo2_edge_1cam|a2e_robotics_1cam) WAIT_EXTRA_MIN=45 ;; esac
  # omnidreams builds its image and gets its weights first (stages.py OMNIDREAMS_GUARD_EXTRA_MIN). With Alpamayo 2
  # Edge the set-ups run in sequence, so the minutes add.
  [ "${RENDERER:-}" != omnidreams ] || WAIT_EXTRA_MIN=$(( WAIT_EXTRA_MIN + 60 ))
  # sim-auto: three CUDA environments and 36 GB of weights (stages.py SIM_AUTO_GUARD_EXTRA_MIN)
  [ "${RENDERER:-}" != sim-auto ] || WAIT_EXTRA_MIN=$(( WAIT_EXTRA_MIN + 90 ))
elif [ "$JOB" = nurec ]; then
  # RT cores (no P family), a GPU of more than 24GB (48GB recommended), and RAM 128GB or more (--shm-size=64g)
  TYPES="${TYPES:-g6e.4xlarge g7e.4xlarge g6e.8xlarge g7e.8xlarge}"
  # as stages.py LIDAR_ONE
  case "${LIDAR:-}" in
    *,*) die "LIDAR=$LIDAR names more than one lidar: NuRec trains on exactly one (--lidar <id>) or none (--lidar none)" ;;
  esac
  # The runner extends its billing guard with the formula of WAIT_EXTRA_MIN below (stages.py NUREC_QUALITY_MIN).
  for v in INSTANT_NUREC HARVEST RESUME RESUME_CKPT; do
    case "${!v:-0}" in 0|1) ;; *) die "$v must be 0 or 1" ;; esac
  done
  # RESUME_FROM: continue another nurec run from its saved state (run_nurec.sh).
  [ -z "${RESUME_FROM:-}" ] || [[ "$RESUME_FROM" =~ ^[A-Za-z0-9_-]{1,80}$ ]] || die "RESUME_FROM must be a nurec run ID (the RUN_ID= line)"
  [ "${RESUME:-1}" = 0 ] && { [ -n "${RESUME_FROM:-}" ] || [ "${RESUME_CKPT:-0}" = 1 ]; } \
    && die "RESUME=0 turns resume off; it does not combine with RESUME_FROM or RESUME_CKPT=1"
  case "${INSTANT_NUREC_MODEL:-pa-front}" in pa-front|pa-multiview|pq-front) ;; *) die "INSTANT_NUREC_MODEL must be pa-front|pa-multiview|pq-front" ;; esac
  HT="${HARVEST_TIMEOUT:-150m}"
  [[ "$HT" =~ ^[1-9][0-9]*m$ ]] || die "HARVEST_TIMEOUT must be minutes, e.g. 150m"
  WAIT_EXTRA_MIN=$(( ${INSTANT_NUREC:-0} * 30 + ${HARVEST:-0} * ${HT%m} + 30 ))
elif [ "$JOB" = nurec-render ]; then
  # RT cores, as launch nurec. The Harmonizer shares the one GPU.
  TYPES="${TYPES:-g6e.4xlarge g7e.4xlarge g6e.8xlarge g7e.8xlarge}"
  # The Harmonizer runs as NVIDIA provides it (NVIDIA/harmonizer). The runner adds the Cosmos video guardrail (content
  # safety and face blur) on every harmonized frame, fail closed, always on (NVIDIA Open Model
  # License; scripts/nurec_render/harmonize.py).
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] || die "disabling the Cosmos guardrails is not supported"
elif [ "$JOB" = nurec-serve ]; then
  # RT cores and 24GB or more (as nurec-render)
  TYPES="${TYPES:-g6e.4xlarge g7e.4xlarge g6e.8xlarge g7e.8xlarge}"
elif [ "$JOB" = alpasim-env ]; then
  # Renderer, physics and controller on one RT-core GPU, no driver: the vavam types and one 96 GB g7e (as stages.py)
  TYPES="${TYPES:-g6e.4xlarge g6e.8xlarge g7e.4xlarge}"
elif [ "$JOB" = alpagym ]; then
  # run_alpagym.sh refuses START_OFFSET_US: stop before any instance starts.
  [ -z "${START_OFFSET_US:-}" ] \
    || die "launch alpagym takes no START_OFFSET_US (the AlpaSim of AlpaGym starts the rollout at the scene's first camera frame); for a chosen start: $CLI launch alpasim --nurec-run <id> --start-offset-us <us> (an NVIDIA scene: --scene-uuid <uuid> --scene-start-us <us>)"
  # as the Step Functions path, before the lookups
  [ -z "${NUREC_RUN:-}${NUREC_RUNS:-}" ] || pai_alpagym_own_scene_warning
  case "${ALPASIM_DCGM_EXPORTER:-0}" in 0|1) ;; *) die "ALPASIM_DCGM_EXPORTER must be 0 or 1" ;; esac
  # 2 or more GPUs (training + rollout) of 40GB or more, with RT cores. L40S is the Ada generation of NVIDIA's test
  # machine; the sample does not test the flash-attn wheel on g7e (Blackwell).
  TYPES="${TYPES:-g6e.12xlarge g6e.24xlarge}"
  # Spot resume is off by default (run_alpagym.sh).
  case "${RESUME_CKPT:-0}" in 0|1) ;; *) die "RESUME_CKPT must be 0 or 1" ;; esac
  [ -z "${RESUME_FROM:-}" ] || { [ "${RESUME_CKPT:-0}" = 1 ] && [[ "$RESUME_FROM" =~ ^[A-Za-z0-9_-]{1,80}$ ]]; } \
    || die "RESUME_FROM must be an alpagym run ID (the RUN_ID= line), with RESUME_CKPT=1"
elif [ "$JOB" = curate ]; then
  # No default drive. Checked before any AWS call.
  [ -n "${DRIVE:-}" ] && [ -n "$CLIPS_PREFIX_SET" ] && die "set only one of DRIVE, CLIPS_PREFIX"
  [ -n "${DRIVE:-}${CLIPS_PREFIX_SET}" ] \
    || die "curate: set DRIVE=<drive> (its clips/source=<source>/drive_id=<drive>/window=4s/) or CLIPS_PREFIX=clips/…|datasets/…: nothing launched"
  # GPU 48GB and RAM 32GB or more (Cosmos-Reason2-8B captions + Embed1). On g6e.12xlarge (4xL40S), Ray uses the GPUs
  # in parallel, for large inputs.
  TYPES="${TYPES:-g6e.2xlarge g6e.4xlarge g7e.2xlarge g6e.12xlarge}"
elif [ "$JOB" = autolabel ]; then
  # One CUDA GPU. The first run builds the OpenPCDet CUDA extensions on the CPU.
  TYPES="${TYPES:-g6.2xlarge g5.2xlarge g6e.xlarge g6.4xlarge g6e.2xlarge}"
elif [ "$JOB" = annotation ]; then
  # The render and the H.264 encode use CPU: the smallest GPU types on which the DLAMI runs as is.
  TYPES="${TYPES:-g6.xlarge g5.xlarge g6.2xlarge g5.2xlarge}"
elif [ "$JOB" = autolabel-train ]; then
  # A single-GPU fine-tune. The CPU runs the DataLoader (WORKERS=8) and builds the GT database.
  TYPES="${TYPES:-g6e.8xlarge g6e.4xlarge g6e.16xlarge p5.4xlarge}"
  # Spot resume is on by default (run_autolabel_train.sh).
  case "${RESUME:-1}" in 0|1) ;; *) die "RESUME must be 0 or 1" ;; esac
  [ -z "${RESUME_FROM:-}" ] || { [ "${RESUME:-1}" = 1 ] && [[ "$RESUME_FROM" =~ ^[A-Za-z0-9_-]{1,80}$ ]]; } \
    || die "RESUME_FROM must be an autolabel-train run ID (the RUN_ID= line), not with RESUME=0"
elif [ "$JOB" = cosmos3-wsm ]; then
  # The WSM renderer needs EGL (H100 has only 2 TPCs for graphics: no p5). Same as stages.py COSMOS3_RENDER_TYPES.
  TYPES="${TYPES:-g7e.2xlarge g7e.4xlarge g7e.8xlarge}"
  [ -f "$SCRIPTS_DIR/cosmos3/wsm-requirements.txt" ] \
    || die "cosmos3-wsm: scripts/cosmos3/wsm-requirements.txt is missing: run the renderer's pin step first (docs/design/cosmos3.md D10): nothing launched"
elif [ "$JOB" = cosmos3 ]; then
  # One GPU. Same as stages.py COSMOS3_PREDICT_TYPES.
  TYPES="${TYPES:-g7e.2xlarge g7e.4xlarge g7e.8xlarge p5.4xlarge}"
  # The Cosmos guardrail is always on (NVIDIA Open Model License; THIRD_PARTY_LICENSES.md).
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || die "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  [ -f "$SCRIPTS_DIR/cosmos3/framework-interface.json" ] \
    || die "cosmos3: scripts/cosmos3/framework-interface.json is missing: run the pin step first (docs/design/cosmos3.md D10): nothing launched"
elif [ "$JOB" = cosmos3-auto ]; then
  # Transfer-Auto renders 7 views at 720p on 8 GPUs of H200 or B200 (stages.py COSMOS3_AUTO_TYPES).
  TYPES="${TYPES:-p5en.48xlarge p5e.48xlarge p6-b200.48xlarge}"
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || die "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  for f in wsm-requirements.txt framework-interface.json; do
    [ -f "$SCRIPTS_DIR/cosmos3/$f" ] \
      || die "cosmos3-auto: scripts/cosmos3/$f is missing: run the pin step first (docs/design/cosmos3.md D10): nothing launched"
  done
elif [ "$JOB" = cosmos3-caption ]; then
  # The Nano backend loads the omni weights (about 34 GB for the reasoner alone): the types of cosmos3 (stages.py
  # COSMOS3_PREDICT_TYPES).
  TYPES="${TYPES:-g7e.2xlarge g7e.4xlarge g7e.8xlarge p5.4xlarge}"
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || die "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  [ -f "$SCRIPTS_DIR/cosmos3/framework-interface.json" ] \
    || die "cosmos3-caption: scripts/cosmos3/framework-interface.json is missing: run the pin step first (docs/design/cosmos3.md D10): nothing launched"
  [ -n "$CLIPS_PREFIX_SET" ] && [ -n "${CAMERA:-}" ] \
    || die "cosmos3-caption: CLIPS_PREFIX=clips/source=<s>/drive_id=<drive>/window=4s and CAMERA=<camera> are required (the clips Stage 3b captioned): nothing launched"
  CLIPS_PREFIX="${CLIPS_PREFIX_SET%/}"
elif [ "$JOB" = cosmos3-transfer ]; then
  # One GPU of 64 GiB or more (the NIM Nano BF16 transfer). Same as stages.py COSMOS3_PREDICT_TYPES.
  TYPES="${TYPES:-g7e.2xlarge g7e.4xlarge g7e.8xlarge p5.4xlarge}"
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || die "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  [ -f "$SCRIPTS_DIR/cosmos3/framework-interface.json" ] \
    || die "cosmos3-transfer: scripts/cosmos3/framework-interface.json is missing: run the pin step first (docs/design/cosmos3.md D10): nothing launched"
elif [ "$JOB" = alpamayo-export ]; then
  # One RTX PRO 6000 (SM120) and RAM 128GiB or more (1.5 times the checkpoint). Same as stages.py ALPAMAYO_EXPORT_TYPES.
  TYPES="${TYPES:-g7e.4xlarge g7e.8xlarge}"
  [ -f "$SCRIPTS_DIR/alpamayo_export/export-requirements.txt" ] \
    || die "alpamayo-export: scripts/alpamayo_export/export-requirements.txt is missing: run the pin step first (docs/design/alpamayo-export.md D10): nothing launched"
elif [ "$JOB" = rollout-judge ]; then
  # Cosmos-Reason2-8B in bf16 with its frames: one L40S or RTX PRO 6000. Same as stages.py ROLLOUT_JUDGE_TYPES.
  TYPES="${TYPES:-g6e.2xlarge g6e.4xlarge g7e.2xlarge}"
fi
# The billing guard in minutes: the stages.py default, or [stages.<stage>] guard_min of pai.toml. UD_GUARD_MIN is the
# user data's shutdown -h +N; the follow gives up at WAIT_MIN, a little later. GUARD_EXTRA_MIN, the difference to the
# default, goes to the inference time of transfer and to the budget of run_cosmos3.sh.
GUARD=$("${PYTHON:-python3}" -I "$REPO_DIR/stacks/config.py" guard "$JOB") || die "no billing guard for $JOB (above; jobs: $JOBS_USAGE)"
read -r UD_GUARD_MIN WAIT_MIN GUARD_EXTRA_MIN <<< "$GUARD"
WAIT_MIN=$(( WAIT_MIN + WAIT_EXTRA_MIN ))

# Checks the NCore sequence names (<name>.json + <name>.ncore4*.itar) in aws s3 ls output.
check_ncore_names() {   # <aws s3 ls output>
  local keys n bad=0
  # column 4 on: a name with spaces stays whole
  keys=$(printf '%s\n' "$1" | awk '{ $1 = $2 = $3 = ""; sub(/^ +/, ""); print }')
  while IFS= read -r n; do
    [ -n "$n" ] || continue
    grep -qxF -- "$n.json" <<<"$keys" || continue
    [[ "$n" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "NCore sequence name '$n' has characters outside [A-Za-z0-9_-]" >&2; bad=1; }
  done < <(sed -n 's/\.ncore4.*\.itar$//p' <<<"$keys" | sort -u)
  return $bad
}
# autolabel / autolabel-train: the location, existence and sha256 pin of the weights and config (the runner's rules).
check_model_inputs() {
  local v
  CKPT_S3="${CHECKPOINT_S3:-s3://$BUCKET/datasets/autolabel/model/centerpoint_v3.pth}"
  for v in "$CKPT_S3" "${MODEL_CONFIG_S3:-}"; do
    [ -z "$v" ] && continue
    # stages.py AUTOLABEL_MODEL_PREFIXES
    [[ "$v" == "s3://$BUCKET/datasets/"* || "$v" == "s3://$BUCKET/runs/stage=autolabel-train/"* ]] && [[ "$v" != *..* ]] \
      || die "$v must be under s3://$BUCKET/datasets/ or an autolabel-train run folder (not writable by other GPU jobs)"
    obj "$v" || die "$v not found (no weights are shipped: upload your CenterPoint checkpoint, see docs/components.md)"
  done
  if [ -z "${CHECKPOINT_SHA256:-}" ] && [ "${ALLOW_UNPINNED:-0}" != 1 ]; then
    obj "$CKPT_S3.sha256" \
      || die "checkpoint not pinned: set CHECKPOINT_SHA256=... or upload $CKPT_S3.sha256 (or ALLOW_UNPINNED=1)"
  fi
}
# 0 if the object changed at or after T0: the outputs of an earlier run do not count.
fresh() {
  local lm
  lm=$(aws s3api head-object --bucket "$BUCKET" --key "$1" \
    --query LastModified --output text 2>/dev/null) || return 1
  python3 -c "import sys,datetime as d; sys.exit(0 if d.datetime.fromisoformat(sys.argv[1]).timestamp() >= int(sys.argv[2]) else 1)" \
    "$lm" "$T0"
}
# An exact match: s3 ls matches a prefix, so a lone .sha256 would pass.
obj() { aws s3api head-object --bucket "$BUCKET" --key "${1#s3://$BUCKET/}" >/dev/null 2>&1; }
# Text from the instance: no escape sequence or C0 / C1 control character, token values masked. -X utf8: a byte that
# is not UTF-8 does not stop the filter.
remote_text() { "${PYTHON:-python3}" -I -X utf8 "$REPO_DIR/bin/lib/mask_lines.py"; }
# 0 if the prefix holds an object: no GPU starts on an empty or missing prefix.
s3_nonempty() {
  local k
  k=$(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$1" --max-keys 1 --query KeyCount --output text 2>/dev/null)
  [ "${k:-0}" != 0 ] && [ "$k" != None ]
}
# NEGATIVE_PROMPT_S3: one object under the stages.py size limit. The runner checks the content, not this script.
check_negative_prompt() {
  local n
  [ -n "${NEGATIVE_PROMPT_S3:-}" ] || return 0
  n=$(aws s3api head-object --bucket "$BUCKET" --key "${NEGATIVE_PROMPT_S3#s3://$BUCKET/}" --query ContentLength \
    --output text 2>/dev/null) || die "$NEGATIVE_PROMPT_S3 not found"
  "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" negative-prompt-size "$n" || die "fix NEGATIVE_PROMPT_S3 (above)"
}
# A cosmos3 run folder at the start of a key (stages.py run_in also checks that dt is the ID's date)
C3_RUN_RE='^(runs/stage=cosmos3/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/run_id=[0-7][0-9a-hjkmnp-tv-z]{25}/)'
# POINTS_S3: datasets/ or the LiDAR points of a cosmos3-auto run (stages.py cosmos3_points_run)
points_ok() {
  [[ "$1" == "s3://$BUCKET/datasets/"* ]] && return 0
  [[ "${1#s3://$BUCKET/}" =~ ^runs/stage=cosmos3/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/run_id=[0-7][0-9a-hjkmnp-tv-z]{25}/outputs/[a-z0-9_]{1,64}/[A-Za-z0-9_-]+_points/?$ ]]
}
# Compares the deployed copy with the checkout by content: with KMS the ETag is not an MD5. A file made from pins/
# (stacks/pins.py GENERATED) is compared with that output.
same_as_deployed() {
  case "$1" in
    hf_gated.json|pins.env|cache_manifest.json|desktop/compose_pins.json)
      aws s3 cp "s3://$BUCKET/code/scripts/$1" - 2>/dev/null | cmp -s - <("${PYTHON:-python3}" -I "$REPO_DIR/stacks/pins.py" "$1") ;;
    *) aws s3 cp "s3://$BUCKET/code/scripts/$1" - 2>/dev/null | cmp -s - "$SCRIPTS_DIR/$1" ;;
  esac
}
# Stops on a difference; ALLOW_STALE_SCRIPTS=1 only warns.
require_deployed() {   # <file under scripts/>…
  local f
  for f in "$@"; do
    same_as_deployed "$f" && continue
    [ "${ALLOW_STALE_SCRIPTS:-0}" = 1 ] \
      || die "s3://$BUCKET/code/scripts/$f differs from the repo (the instance runs the deployed copy) — run: $CLI infra deploy PhysicalAiAutoBase, or ALLOW_STALE_SCRIPTS=1 (--allow-stale-scripts)"
    echo "WARN: s3://$BUCKET/code/scripts/$f differs from the repo (ALLOW_STALE_SCRIPTS=1)" >&2
  done
}
# As handler.py poll: the status of this attempt's run.json, else SUCCEEDED from a log line that starts with
# [PHASE +Ns] SUCCESS: (the log also holds container and driver output). Empty if neither.
runner_status() {   # <run folder> <log key>
  local st=""
  fresh "${1}run.json" && st=$(aws s3 cp "s3://$BUCKET/${1}run.json" - 2>/dev/null \
    | "${PYTHON:-python3}" -I -c 'import json, sys; print(json.load(sys.stdin).get("status") or "UNKNOWN")' 2>/dev/null)
  if [ -n "$st" ]; then echo "$st"; return 0; fi
  fresh "$2" && aws s3 cp "s3://$BUCKET/$2" - 2>/dev/null | tr '\r' '\n' | grep -qE '^\[PHASE \+[0-9]+s\] SUCCESS:' \
    && echo SUCCEEDED
  return 0
}
runner_succeeded() { [ "$(runner_status "$@")" = SUCCEEDED ]; }   # <run folder> <log key>
# A DRIVER_PLUGIN file exists, and its full-object SHA256 checksum equals the pin. A composite or missing checksum
# passes: the GPU side's sha256sum decides (as handler.py _check_plugin).
check_plugin_object() {   # <s3 URI> [pinned sha256]
  local out sum typ
  out=$(aws s3api head-object --bucket "$BUCKET" --key "${1#s3://$BUCKET/}" --checksum-mode ENABLED \
    --query '[ChecksumSHA256,ChecksumType]' --output text 2>/dev/null) \
    || die "$1 not found (upload it first: docs/nurec-alpasim-extras.md §6)"
  [ -n "${2:-}" ] || return 0
  read -r sum typ <<<"$out"
  "${PYTHON:-python3}" -I "$SCRIPTS_DIR/driver_plugin.py" s3-checksum "${sum:-None}" "${typ:-None}" "$2" >/dev/null \
    || die "$1: its S3 SHA256 checksum differs from the pinned sha256 $2 (wrong pin, or the object was replaced)"
}
# The stages.py rules of Validate for the AlpaSim values (with a bucket, also the S3 locations)
check_alpasim_params() {   # <text on stop> [<bucket>]
  env DRIVER="${DRIVER:-}" "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params alpasim ${2:+"$2"} >/dev/null \
    || die "$1"
}
check_driver_plugin() {
  local v f
  check_alpasim_params "fix the driver plugin parameters above (the same rules as Step Functions)"
  for v in "$DRIVER_PLUGIN" "${DRIVER_WEIGHTS:-}" "${DRIVER_DATA:-}"; do
    [ -z "$v" ] || [[ "$v" == "s3://$BUCKET/models/alpasim/"* ]] \
      || die "$v must be under s3://$BUCKET/models/alpasim/ (the operator uploads it; the AlpaSim role reads it)"
  done
  check_plugin_object "$DRIVER_PLUGIN" "$DRIVER_PLUGIN_SHA256"
  [ -z "${DRIVER_PLUGIN_REQUIREMENTS_SHA256:-}" ] \
    || check_plugin_object "${DRIVER_PLUGIN%.whl}.requirements.txt" "$DRIVER_PLUGIN_REQUIREMENTS_SHA256"
  # A prefix (ends with '/') must not be empty; an object is compared with its pin.
  for v in DRIVER_WEIGHTS DRIVER_DATA; do
    f="${v}_SHA256"
    if [[ "${!v:-}" == */ ]]; then
      s3_nonempty "${!v#s3://$BUCKET/}" || die "${!v} is empty or not found"
    elif [ -n "${!v:-}" ]; then
      check_plugin_object "${!v}" "${!f:-}"
    fi
  done
  # The runner reads DRIVER_PLUGIN after the GPU setup, so check its scripts now.
  require_deployed run_alpasim.sh driver_plugin.sh driver_plugin.py
}
# RENDERER=omnidreams: the runner checks it only after the GPU starts, so check here the stages.py rules
# (renderer_errors) and the deployed files that renderer_code loads (tests/test_alpasim_traffic.py keeps this list
# equal to renderer_code). A scene from your drives also needs what renderer_own_scene loads (D8).
OMNIDREAMS_DEPLOYED=(run_alpasim.sh alpasim_renderer.sh omnidreams_renderer/Dockerfile omnidreams_renderer/guard_proxy.py
  omnidreams_renderer/fetch.py omnidreams_renderer/check.py omnidreams_renderer/scene.py map_check.py scene_edit_usdz.py
  desktop/lib/sim_auto_guard.py desktop/lib/sim_auto_fetch.py alpasim_prompts/omnidreams.txt pins.env)
OMNIDREAMS_OWN_SCENE_DEPLOYED=(own_scene.sh log_replay.sh ncore_clip.sh recorded_frames.py transfer_ncore/ncore_to_mp4.py
  transfer_ncore/ncore_plan.py)
# The session prompt of a world-model renderer: the runner's rule (stages.py prompt_file_errors) on the checkout's
# file (D48)
check_prompt_file() {   # <renderer>
  "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" prompt-file "$1" < "$SCRIPTS_DIR/alpasim_prompts/$1.txt" \
    || die "fix scripts/alpasim_prompts/$1.txt (above): the runner gives it to each session of RENDERER=$1"
}
check_omnidreams() {
  local on="${SCENE_IDS:-${SUITE:-the scene of the managed_flashdreams preset of AlpaSim}}" drv="${DRIVER:-}"
  check_alpasim_params "fix the RENDERER=omnidreams values above (the same rules as Step Functions and the runner)"
  check_prompt_file omnidreams
  require_deployed "${OMNIDREAMS_DEPLOYED[@]}"
  if [ -n "${NUREC_RUN:-}${SCENE_USDZ:-}${TRANSFER_AUTO_RUN:-}" ]; then
    require_deployed "${OMNIDREAMS_OWN_SCENE_DEPLOYED[@]}"
    on="a scene from your drives (its camera ${FRONT_CAMERA:-camera_front_wide_120fov}, converted on the instance)"
  fi
  [ -z "${TRANSFER_AUTO_RUN:-}" ] || on="the scene of Cosmos 3 (Nano Transfer-Auto) run $TRANSFER_AUTO_RUN (route b, built and converted on the instance)"
  # The runner stops a driver plugin whose config asks for other cameras than the one the renderer makes (D32)
  [ -z "${DRIVER_PLUGIN:-}" ] || drv="the driver plugin $DRIVER (its config must ask for exactly camera_front_wide_120fov)"
  echo "renderer: omnidreams (the OmniDreams world model through FlashDreams makes the front-wide camera of $drv" \
    "on $on, on $TYPES; Cosmos Guardrail checks the prompts of each session and blurs the faces of every frame, fail" \
    "closed; Built on NVIDIA Cosmos; NuRec stays the renderer of validation scores)"
}
# RENDERER=sim-auto: as check_omnidreams, with stages.py sim_auto_errors. tests/test_sim_auto_renderer.py keeps this
# list equal to its renderer_code (D36-D45).
SIM_AUTO_DEPLOYED=(run_alpasim.sh alpasim_renderer.sh sim_auto_renderer/sim_auto.sh sim_auto_renderer/Dockerfile
  sim_auto_renderer/fetch.py sim_auto_renderer/check.py sim_auto_renderer/attention.py sim_auto_renderer/sim_auto_proxy.py
  omnidreams_renderer/guard_proxy.py omnidreams_renderer/check.py omnidreams_renderer/scene.py map_check.py map_from_path.py
  scene_edit_usdz.py desktop/lib/sim_auto_guard.py desktop/lib/sim_auto_fetch.py alpasim_prompts/sim-auto.txt pins.env)
check_sim_auto() {
  local on="${SCENE_IDS:-${SUITE:-the scene of the managed_flashdreams preset of AlpaSim}}" params att tl=()
  params=$(env DRIVER="${DRIVER:-}" "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params alpasim) \
    || die "fix the RENDERER=sim-auto values above (the same rules as Step Functions and the runner)"
  # ATTENTION=flash4 stops on RTX PRO 6000 types alone (stages.py instance_types)
  read -r -a tl <<< "$TYPES"
  "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" types alpasim "$params" ${tl[@]+"${tl[@]}"} \
    || die "fix ATTENTION or TYPES above (the same rule as Step Functions)"
  check_prompt_file sim-auto
  require_deployed "${SIM_AUTO_DEPLOYED[@]}"
  if [ -n "${NUREC_RUN:-}${SCENE_USDZ:-}${TRANSFER_AUTO_RUN:-}" ]; then
    require_deployed "${OMNIDREAMS_OWN_SCENE_DEPLOYED[@]}"
    on="a scene from your drives (its camera ${FRONT_CAMERA:-camera_front_wide_120fov}, converted on the instance)"
  fi
  [ -z "${TRANSFER_AUTO_RUN:-}" ] || on="the scene of Cosmos 3 (Nano Transfer-Auto) run $TRANSFER_AUTO_RUN (route b, built and converted on the instance)"
  case "${ATTENTION:-auto}" in
    auto) att="FlexAttention on g7e, the released FlashAttention-4 config on the others" ;;
    flex) att="FlexAttention on every type" ;;
    *) att="the released FlashAttention-4 config" ;;
  esac
  echo "renderer: sim-auto (Cosmos 3 (Nano Sim-Auto) through AlpaSim's cosmos3_sim_auto adapter makes the front-wide camera of" \
    "${DRIVER:-vavam} on $on, on $TYPES, attention ${ATTENTION:-auto}: $att; Cosmos Guardrail checks the prompts of" \
    "each session and blurs the faces of every frame, fail closed; Built on NVIDIA Cosmos; NuRec stays the renderer of" \
    "validation scores)"
}
# The artifacts folder of another run, also when it holds no object yet, so that the next check names what it misses.
# Exit 2: no run of the stage.
run_folder() {   # <stage> <run ID>
  local p rc
  p=$(. "$SCRIPTS_DIR/run_paths.sh" && pai_find_run artifacts "$1" "$2" "$BUCKET"); rc=$?
  case "$rc" in
    0) printf '%s\n' "$p" ;;
    1) (. "$SCRIPTS_DIR/run_paths.sh" && pai_run_dir artifacts "$1" "$2") || return 2 ;;
    *) return 2 ;;
  esac
}
# RESUME_FROM: a saved state exists and matches the given values (stages.py resume-from). The runner compares the
# full identity.
check_resume_from() {   # <stage>
  local d
  [ -n "${RESUME_FROM:-}" ] || return 0
  d=$(run_folder "$1" "$RESUME_FROM") || die "RESUME_FROM=$RESUME_FROM is not a $1 run ID (above)"
  aws s3 cp "s3://$BUCKET/${d}resume/state.json" - 2>/dev/null \
    | "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" resume-from "$1" "$RESUME_FROM" \
    || die "RESUME_FROM=$RESUME_FROM cannot be continued (above)"
  echo "resume: continues the saved state of s3://$BUCKET/$d (its identity is checked on the instance)"
}
# SCENARIO_RUN: a finished preview with the files that the stage reads, kept for cosmos3-wsm (stages.py scenario-run)
check_scenario_run() {   # <stage>
  local d run verdict files f
  d=$(run_folder scenario "$SCENARIO_RUN") || die "SCENARIO_RUN=$SCENARIO_RUN is not a scenario run ID (above)"
  run=$(aws s3 cp "s3://$BUCKET/${d}run.json" - 2>/dev/null) || run=""
  verdict=$(aws s3 cp "s3://$BUCKET/${d}preview/verdict.json" - 2>/dev/null) || verdict=""
  files=$(printf '{"run": %s, "verdict": %s}' "${run:-null}" "${verdict:-null}" \
    | "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" scenario-run "$1") \
    || die "SCENARIO_RUN=$SCENARIO_RUN cannot be used (above)"
  for f in $files; do
    obj "s3://$BUCKET/$d$f" || die "s3://$BUCKET/$d$f not found (SCENARIO_RUN must be a finished $CLI scenario preview run)"
  done
  echo "input: scenario preview s3://$BUCKET/$d"
}
# TRANSFER_AUTO_RUN: a successful cosmos3-auto run whose WSM run renders the same scenario, with the files that
# route_b_scene reads (stages.py transfer-auto-run). ROUTE_B_SCENE_FILES is the one list of the converter's files.
check_transfer_auto_run() {
  local a w auto wsm files family id f d
  local -a rb
  read -ra rb <<< "$( . "$SCRIPTS_DIR/alpasim_renderer.sh" && echo "${ROUTE_B_SCENE_FILES[@]}" )"
  [ "${#rb[@]}" -gt 0 ] || die "scripts/alpasim_renderer.sh names no ROUTE_B_SCENE_FILES"
  require_deployed run_alpasim.sh alpasim_renderer.sh fetch_verified.sh "${rb[@]}"
  a=$(run_folder cosmos3 "$TRANSFER_AUTO_RUN") || die "TRANSFER_AUTO_RUN=$TRANSFER_AUTO_RUN is not a cosmos3 run ID (above)"
  auto=$(aws s3 cp "s3://$BUCKET/${a}run.json" - 2>/dev/null) || auto=""
  w=$(printf '%s' "${auto:-null}" | "${PYTHON:-python3}" -I -c 'import json, re, sys
d = json.load(sys.stdin)
w = str(((d or {}).get("params") or {}).get("wsm_run") or "") if isinstance(d, dict) else ""
print(w if re.fullmatch(r"[0-7][0-9a-hjkmnp-tv-z]{25}", w) else "")' 2>/dev/null) || w=""
  wsm=""
  if [ -n "$w" ]; then
    d=$(run_folder cosmos3 "$w") && wsm=$(aws s3 cp "s3://$BUCKET/${d}run.json" - 2>/dev/null) || wsm=""
  fi
  files=$(printf '{"auto": %s, "wsm": %s}' "${auto:-null}" "${wsm:-null}" \
    | "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" transfer-auto-run "$TRANSFER_AUTO_RUN") \
    || die "TRANSFER_AUTO_RUN=$TRANSFER_AUTO_RUN cannot be used (above)"
  while read -r family id f; do
    d=$(run_folder "$family" "$id") || die "$family run $id: no run folder (above)"
    obj "s3://$BUCKET/$d$f" || die "s3://$BUCKET/$d$f not found (TRANSFER_AUTO_RUN: a file of route b that the scene needs)"
  done <<< "$files"
  echo "input: Cosmos 3 (Nano Transfer-Auto) run s3://$BUCKET/$a (route b: the scene is built on the instance)"
}
# HARNESS: its candidate.json and the registry record of its version, not rejected (stages.py harness). Its
# overrides, only the allowlisted pins of its component for this stage (stages.py HARNESS_PINS), go into the user data
# as exported variables (HARNESS_ENV), the runners' pin overrides.
HARNESS_ENV=()
check_harness() {   # <stage>
  local d tmp key out rc line
  [ -n "${HARNESS:-}" ] || return 0
  d=$(run_folder flywheel-candidate "$HARNESS") || die "HARNESS=$HARNESS is not a flywheel-candidate run ID (above)"
  tmp=$(mktemp -d) || exit 1
  aws s3 cp "s3://$BUCKET/${d}candidate.json" "$tmp/c.json" --quiet 2>/dev/null \
    || { rm -rf "$tmp"; die "HARNESS=$HARNESS: no s3://$BUCKET/${d}candidate.json (\`$CLI flywheel candidate create\` makes it, in the home GPU region)"; }
  key=$("${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" harness-record "$HARNESS" < "$tmp/c.json") \
    || { rm -rf "$tmp"; die "HARNESS=$HARNESS: its candidate.json is not usable (above)"; }
  aws s3 cp "s3://$BUCKET/$key" "$tmp/r.json" --quiet 2>/dev/null || : > "$tmp/r.json"   # missing: refused below
  out=$("${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" harness "$1" "$HARNESS" "$tmp/c.json" "$tmp/r.json"); rc=$?
  rm -rf "$tmp"
  [ "$rc" = 0 ] || die "HARNESS=$HARNESS cannot run (above)"
  # An older alpasim_patches.sh runs the candidate's AlpaSim without its patches; an older run_manifest.py records no
  # harness.candidate.
  require_deployed alpasim_patches.sh lineage/run_manifest.py
  while IFS= read -r line; do [ -n "$line" ] && HARNESS_ENV+=("$line"); done <<< "$out"
  echo "harness candidate $HARNESS: ${HARNESS_ENV[*]} (the deployed scripts, with these pins)"
}
# Sets K to the key of the last.usdz of NUREC_RUN
nurec_scene() {
  local d
  d=$(run_folder nurec "$NUREC_RUN") || die "NUREC_RUN=$NUREC_RUN is not a nurec run ID (above)"
  K=$(aws s3 ls "s3://$BUCKET/${d}output/" --recursive | awk '/(artifacts|usd-out)\/last\.usdz$/ {print $4; exit}')
  [ -n "$K" ] || die "no artifacts/ or usd-out/last.usdz under s3://$BUCKET/${d}output/"
}
# SCENE_MAP: the rules of Validate (stages.py FORMATS / S3_PREFIX, handler.py)
check_scene_map() {   # <runner>
  ( . "$SCRIPTS_DIR/own_scene.sh" && own_scene_map_uri_ok "$BUCKET" "$SCENE_MAP" ) \
    || die "SCENE_MAP must be an .xodr under s3://$BUCKET/datasets/ or s3://$BUCKET/runs/ ([A-Za-z0-9._/-], no '..'), or the map.xodr of a dataset import (s3://$BUCKET/maps/source=<source>/drive_id=<drive>/run_id=<run>/map.xodr)"
  obj "$SCENE_MAP" || die "$SCENE_MAP not found"
  require_deployed "$1" own_scene.sh map_check.py scene_edit_usdz.py
}
# START_OFFSET_US and the wizard overrides that would set the start again: the runner's rules (own_scene.sh)
check_own_scene_start() {   # <runner> [<wizard override>…]
  local runner="$1"; shift
  ( . "$SCRIPTS_DIR/own_scene.sh" && own_scene_start_check "$@" ) \
    || die "fix the rollout start above: a scene of your own starts at START_OFFSET_US=<us after the first rig pose> only"
  [ -z "${START_OFFSET_US:-}" ] || require_deployed "$runner" own_scene.sh
  [ -z "${GROUND:-}" ] || require_deployed "$runner" own_scene.sh usdz_add_flat_ground.py
  [ -z "${FRONT_CAMERA:-}" ] || require_deployed "$runner" own_scene.sh
}
# The runner's OpenSCENARIO rules, before the GPU starts. The file is the operator's, not PhysicalAI-AV data. The
# scene, track and map rules run on the instance that has the scene.
check_openscenario() {
  local tmp rc
  ( . "$SCRIPTS_DIR/openscenario.sh" && OSC_TOOL="$SCRIPTS_DIR/openscenario.py" openscenario_env_check ) \
    || die "fix OPENSCENARIO above (docs/openscenario.md)"
  obj "$OPENSCENARIO" || die "$OPENSCENARIO not found"
  tmp=$(mktemp) || exit 1
  aws s3 cp "$OPENSCENARIO" "$tmp" --quiet || { rm -f "$tmp"; die "cannot read $OPENSCENARIO"; }
  ( . "$SCRIPTS_DIR/openscenario.sh" && OSC_TOOL="$SCRIPTS_DIR/openscenario.py" openscenario_check "$tmp" ); rc=$?
  rm -f "$tmp"
  [ "$rc" = 0 ] || die "fix the OpenSCENARIO file above (docs/design/openscenario.md, Subset)"
  require_deployed run_alpasim.sh own_scene.sh openscenario.sh openscenario.py map_check.py scene_edit_usdz.py
}

# RUNNER_JOB=1: an artifacts bucket runner (outputs and log in its run folder)
LOG_KEY=""; RUNNER_JOB=0
case "$JOB" in
  transfer|transfer-mv|alpasim|nurec|nurec-render|nurec-serve|alpagym|alpasim-env|curate|autolabel|annotation|autolabel-train|cosmos3|cosmos3-wsm|cosmos3-auto|cosmos3-caption|cosmos3-transfer|alpamayo-export|rollout-judge) RUNNER_JOB=1 ;;
  *) die "unknown job '$JOB' ($JOBS_USAGE)" ;;
esac
# The run folder family (stages.py runs_dir)
RUNS_DIR="$JOB"; [ "$JOB" = transfer-mv ] && RUNS_DIR=transfer; [[ "$JOB" == cosmos3-* ]] && RUNS_DIR=cosmos3

# If REGION has no PhysicalAiAutoBase, the GPU regions that the CLI's default region lists (a read; the launch stays
# in REGION)
gpu_regions_hint() {
  local home v
  home=$(aws configure get region 2>/dev/null) || home=""
  [ -n "$home" ] && [ "$home" != "$REGION" ] || return 0
  v=$(PAI_REGION="$home" pai_get base gpu-regions 2>/dev/null) || return 0
  printf '; deployed GPU regions: %s (REGION=<one of them>)' "$v"
}

# --- 1. Lookups (SSM contract) ---------------------------------------------------------------------
# Each `stages.py params <job>` runs the value rules of the Step Functions Validate, so a bad value starts no GPU.
GPU_REGION_LIST=""
if [ "$RUNNER_JOB" = 1 ]; then
  BUCKET=$(pai_get artifacts bucket) \
    || die "PhysicalAiAutoArtifacts not found in $REGION (check REGION / credentials)$(gpu_regions_hint)"
  GPU_REGION_LIST=$(pai_get base gpu-regions) \
    || die "PhysicalAiAutoBase not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase$(gpu_regions_hint)"
  # Set only with a -c dataLakeRead=true deploy: the GPU roles can read clips/ of the data lake.
  LAKE_BUCKET=$(pai_get base data-lake-clips-bucket) || LAKE_BUCKET=""
  # stages.py ngc_key
  case "$JOB" in nurec-render|curate|alpagym)
    SECRET_ARN=$(pai_get base ngc-secret-arn) \
      || die "NGC secret ARN not found (/pai-auto/base/ngc-secret-arn: deploy PhysicalAiAutoBase)" ;;
  esac
  if [ "$JOB" = transfer ]; then
    LT=$(pai_get transfer launch-template-id) \
      || die "PhysicalAiAutoTransfer not deployed in $REGION"
  elif [ "$JOB" = transfer-mv ]; then
    LT=$(pai_get transfer-mv launch-template-id) \
      || die "PhysicalAiAutoTransferMultiview not deployed in $REGION: $CLI infra deploy PhysicalAiAutoTransferMultiview"
  elif [ "$JOB" = nurec ]; then
    LT=$(pai_get nurec launch-template-id) \
      || die "PhysicalAiAutoNuRec not deployed in $REGION: $CLI infra deploy PhysicalAiAutoNuRec"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params nurec >/dev/null || die "fix the parameters above"
    if [ -n "${DATASET_S3:-}" ]; then
      [[ "$DATASET_S3" == "s3://$BUCKET/datasets/"* || "$DATASET_S3" == "s3://$BUCKET/ncore/"* ]] || die "DATASET_S3 must be under s3://$BUCKET/datasets/ or ncore/ (readable by the GPU role)"
      DS_LS=$(aws s3 ls "${DATASET_S3%/}/" 2>/dev/null) || die "$DATASET_S3 not found"
      check_ncore_names "$DS_LS" || die "rename the NCore sequence (e.g. x2.50 -> x2p50) and re-upload; names must match [A-Za-z0-9_-]+"
    fi
    if [ -n "${RESUME_FROM:-}" ] || [ "${RESUME_CKPT:-0}" = 1 ]; then
      require_deployed run_nurec.sh resume.sh resume.py
    fi
    if [ -n "${AUTOLABEL_RUN:-}" ]; then
      # Tracks from an auto-label run of the same sequence: the runner reads its run.json and cuboids.json
      # (docs/nurec-alpasim-extras.md)
      [ -n "${DATASET_S3:-}" ] || die "AUTOLABEL_RUN needs DATASET_S3 (the NCore sequence that the auto-label run read)"
      AL_DIR=$(run_folder autolabel "$AUTOLABEL_RUN") || die "AUTOLABEL_RUN=$AUTOLABEL_RUN is not an autolabel run ID (above)"
      for f in run.json cuboids.json; do
        obj "$AL_DIR$f" || die "s3://$BUCKET/$AL_DIR$f not found (AUTOLABEL_RUN must be a finished autolabel run)"
      done
      require_deployed run_nurec.sh nurec_tracks.py nurec_classes.json ncore_clip.sh
      echo "tracks: autolabel/$AUTOLABEL_RUN into the default cuboid group of the sequence"
    fi
    if [ -n "${NUREC_RUN:-}" ]; then
      # A harvest only: the scene that the run's run.json names, read as the runner reads it
      # (docs/nurec-alpasim-extras.md)
      NR_DIR=$(run_folder nurec "$NUREC_RUN") || die "NUREC_RUN=$NUREC_RUN is not a nurec run ID (above)"
      NR_SRC=$(aws s3 cp "s3://$BUCKET/${NR_DIR}run.json" - --quiet 2>/dev/null \
        | "${PYTHON:-python3}" -I "$SCRIPTS_DIR/scene_tracks.py" source /dev/stdin) \
        || die "NUREC_RUN=$NUREC_RUN: no scene to harvest (above; a finished nurec run with its s3://$BUCKET/${NR_DIR}run.json)"
      NR_USDZ=$(sed -n 's/^USDZ_S3=//p' <<< "$NR_SRC")
      obj "$NR_USDZ" || die "$NR_USDZ not found (the scene of nurec/$NUREC_RUN)"
      require_deployed run_nurec.sh scene_tracks.py
      echo "harvest only: the scene of nurec/$NUREC_RUN ($NR_USDZ), no training; its input: $(grep -E '^(CLIP_ID|DATASET_S3|AUTOLABEL_RUN)=' <<< "$NR_SRC" | tr '\n' ' ')"
    else
      echo "dataset: ${DATASET_S3:-PAI clip ${CLIP_ID:-runner default}}  cameras: ${CAMERAS:-runner default}  lidar: ${LIDAR:-runner default}  epochs: ${EPOCHS:-config default}"
    fi
    check_resume_from nurec
    [ "${INSTANT_NUREC:-0}${HARVEST:-0}" = 00 ] || echo "options: instant_nurec=${INSTANT_NUREC:-0} harvest=${HARVEST:-0}${HARVEST_MAX_SAMPLES:+ max_samples=$HARVEST_MAX_SAMPLES}${HARVEST_TRACKS:+ tracks=$HARVEST_TRACKS}"
  elif [ "$JOB" = nurec-render ]; then
    LT=$(pai_get nurec launch-template-id) \
      || die "PhysicalAiAutoNuRec not deployed in $REGION: $CLI infra deploy PhysicalAiAutoNuRec"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params nurec-render "$BUCKET" >/dev/null || die "fix the parameters above"
    if [ -n "${NUREC_RUN:-}" ]; then
      nurec_scene
      SC="nurec run $NUREC_RUN (s3://$BUCKET/$K)"
    else
      obj "$SCENE_USDZ" || die "$SCENE_USDZ not found"
      SC="$SCENE_USDZ"
    fi
    [ -z "${RIG_JSON:-}" ] || obj "$RIG_JSON" || die "$RIG_JSON not found"
    require_deployed run_nurec_render.sh nurec_render/render_tools.py nurec_render/fetch_models.py nurec_render/harmonize.py \
      nurec_render/harmonizer-requirements.txt nurec_render/harmonizer-build-requirements.txt hf_token.sh fetch_verified.sh \
      cache.sh nurec_images.sh
    echo "scene: $SC  rig: ${RIG_JSON:-the scene rig}  harmonize: ${HARMONIZE:-temporal}"
    echo "note: renders of a PhysicalAI-AV scene are confidential (dataset terms): they stay in s3://$BUCKET/runs/stage=nurec-render/"
  elif [ "$JOB" = nurec-serve ]; then
    # AlpaSimInstanceRole writes runs/stage=nurec-serve/
    LT=$(pai_get alpasim launch-template-id) \
      || die "PhysicalAiAutoAlpaSim not deployed in $REGION"
    # bin/pipeline-run.sh checked that each scene is operator data.
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params nurec-serve "$BUCKET" >/dev/null || die "fix the parameters above"
    SERVE_RUNS="${NUREC_RUN:-}"; [ -n "${NUREC_RUNS:-}" ] && SERVE_RUNS="${NUREC_RUNS//,/ }"
    for r in $SERVE_RUNS; do
      d=$(run_folder nurec "$r") || die "$r is not a nurec run ID (above)"
      K=$(aws s3 ls "s3://$BUCKET/${d}output/" --recursive | awk '!k && /(artifacts|usd-out)\/last\.usdz$/ {k = $4} END {if (k) print k}')
      [ -n "$K" ] || die "no artifacts/ or usd-out/last.usdz under s3://$BUCKET/${d}output/"
      echo "scene: nurec run $r (s3://$BUCKET/$K)"
    done
    require_deployed run_nurec_serve.sh nurec_serve/scenes.py lineage/sources.py own_scene.sh usdz_add_flat_ground.py \
      scene_edit_usdz.py nurec_images.sh
    echo "service: the renderer on 127.0.0.1 of the instance until ${IDLE_MINUTES:-30} minutes without a connection, $([ -n "${HOURS:-}" ] && echo "$HOURS hours after it is ready" || echo "10 minutes before its billing guard") or its billing guard (${UD_GUARD_MIN} minutes)"
  elif [ "$JOB" = curate ]; then
    LT=$(pai_get curate launch-template-id) \
      || die "PhysicalAiAutoCurate not deployed in $REGION: $CLI infra deploy PhysicalAiAutoCurate"
    if [ -n "${DRIVE:-}" ]; then CURATE_PREFIX="clips/"; else CURATE_PREFIX="$CLIPS_PREFIX_SET"; fi
    CURATE_PREFIX="${CURATE_PREFIX%/}/"
    case "$CURATE_PREFIX" in clips/*|datasets/*) ;; *) die "CLIPS_PREFIX must be under clips/ or datasets/ (the GPU role cannot read other prefixes)" ;; esac
    [[ "$CURATE_PREFIX" == *..* ]] && die "'..' not allowed in CLIPS_PREFIX"
    # the runner's conditions, before any GPU starts
    case "${SPLIT_ALGO:-transnetv2}" in transnetv2|fixed-stride) ;; *) die "SPLIT_ALGO must be transnetv2|fixed-stride" ;; esac
    case "${EMBED_ALGO:-cosmos-embed1-336p}" in cosmos-embed1-224p|cosmos-embed1-336p|cosmos-embed1-448p) ;;
      *) die "EMBED_ALGO must be cosmos-embed1-224p|336p|448p" ;; esac
    case "${CAPTION:-1}" in 0|1) ;; *) die "CAPTION must be 0 or 1" ;; esac
    [[ "${LIMIT:-0}" =~ ^[0-9]+$ ]] || die "LIMIT must be an integer"
    [ "${CAPTION:-1}" = 0 ] || [ "${CAPTION_ALGO:-cosmos_r2}" = cosmos_r2 ] || [ -n "${CURATE_MODELS:-}" ] \
      || die "CAPTION_ALGO=$CAPTION_ALGO needs CURATE_MODELS"
    # LAKE=1: read clips/ of the data lake directly (no data sync-clips)
    CURATE_BUCKET="$BUCKET"; CLIPS_BUCKET=""
    case "${LAKE:-0}" in
      0) ;;
      1) [ -n "$LAKE_BUCKET" ] || die "LAKE=1 needs PhysicalAiAutoBase / PhysicalAiAutoGpuBatch deployed with [storage] data_lake_read = true in pai.toml"
         [[ "$CURATE_PREFIX" == clips/* ]] || die "LAKE=1 reads the data lake clips/ only"
         CURATE_BUCKET="$LAKE_BUCKET"; CLIPS_BUCKET="$LAKE_BUCKET"
         echo "note: with [storage] pii_strict_reads = true (or [stages.anonymise] enabled = true and an unredacted clip) the GPU role gets AccessDenied on a clip tagged unredacted: $CLI data sync-clips --drive … --allow-unredacted copies it, or deploy with [storage] pii_strict_reads = false" ;;
      *) die "LAKE must be 0 or 1" ;;
    esac
    if [ -n "${DRIVE:-}" ]; then
      CURATE_PREFIX=$(. "$REPO_DIR/scripts/run_paths.sh" && pai_drive_clips "$CURATE_BUCKET" "$DRIVE") \
        || die "DRIVE=$DRIVE: no clips of that drive in s3://$CURATE_BUCKET/ (above)"
    fi
    # Not grep -q: its early exit gives aws a SIGPIPE, which pipefail reports as a failure.
    K=$(aws s3api list-objects-v2 --bucket "$CURATE_BUCKET" --prefix "$CURATE_PREFIX" \
      --query "Contents[?ends_with(Key,'.mp4') || ends_with(Key,'.mov') || ends_with(Key,'.MP4') || ends_with(Key,'.MOV')] | [0].Key" \
      --output text 2>/dev/null)
    [ -n "$K" ] && [ "$K" != None ] || die "no .mp4/.mov under s3://$CURATE_BUCKET/$CURATE_PREFIX — run: $CLI data sync-clips --drive …${LAKE_BUCKET:+ (or --lake)}"
    echo "input: s3://$CURATE_BUCKET/$CURATE_PREFIX  split: ${SPLIT_ALGO:-transnetv2}  embed: ${EMBED_ALGO:-cosmos-embed1-336p}  caption: $([ "${CAPTION:-1}" = 1 ] && echo "${CAPTION_ALGO:-cosmos_r2}" || echo off)  limit: ${LIMIT:-0}"
  elif [ "$JOB" = alpagym ]; then
    # AlpaSim's launch template and role (it pushes to the alpasim-base image cache)
    LT=$(pai_get alpasim launch-template-id) \
      || die "PhysicalAiAutoAlpaSim not deployed in $REGION"
    # NUREC_RUN: run_alpagym.sh prepares the USDZ; check it here as the runner and handler.py check_inputs do.
    SC="${SCENE_IDS:-experiment default}"
    if [ -n "${NUREC_RUN:-}" ]; then
      [[ "$NUREC_RUN" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || die "NUREC_RUN must be a run ID (the RUN_ID= of a nurec run)"
      [ -z "${LOCAL_USDZ_DIR:-}" ] || die "set only one of NUREC_RUN, LOCAL_USDZ_DIR"
      nurec_scene
      pai_alpagym_own_scene_check "$BUCKET" "$NUREC_RUN" || die "launch alpagym: refused (above): nothing started"
      SC="a scene of your own (s3://$BUCKET/$K)"
    fi
    if [ -n "${SCENE_MAP:-}" ]; then
      [ -n "${NUREC_RUN:-}" ] || die "SCENE_MAP needs a scene of your own (NUREC_RUN=): NVIDIA scenes carry their own map"
      check_scene_map run_alpagym.sh
      SC+=" with map $SCENE_MAP"
    fi
    if [ -n "${NUREC_RUNS:-}" ]; then
      IFS=',' read -ra GYM_RUNS <<< "$NUREC_RUNS"
      NR0="${NUREC_RUN:-}"   # stages.py params below refuses NUREC_RUN with NUREC_RUNS
      for NUREC_RUN in "${GYM_RUNS[@]}"; do nurec_scene; done
      pai_alpagym_own_scene_check "$BUCKET" "${GYM_RUNS[@]}" || die "launch alpagym: refused (above): nothing started"
      NUREC_RUN="$NR0"
      SC="${#GYM_RUNS[@]} scenes of your own (NUREC_RUNS)"
    fi
    # as handler.py check_inputs
    if [ -n "${INIT_ALPAGYM_RUN:-}" ]; then
      G_DIR=$(run_folder alpagym "$INIT_ALPAGYM_RUN") || die "INIT_ALPAGYM_RUN=$INIT_ALPAGYM_RUN is not an alpagym run ID (above)"
      s3_nonempty "${G_DIR}driver/" \
        || die "no AlpaGym driver under s3://$BUCKET/${G_DIR}driver/ (INIT_ALPAGYM_RUN must be a finished alpagym run)"
    fi
    [ -z "${REWARD_FILE:-}" ] || obj "$REWARD_FILE" || die "$REWARD_FILE not found"
    [ -z "${REWARD_FILE:-}${INIT_ALPAGYM_RUN:-}${ALPAGYM_OVERRIDES:-}${NUREC_RUNS:-}" ] \
      || require_deployed run_alpagym.sh flywheel/reward.py flywheel/metric_contract.json
    [ "${RESUME_CKPT:-0}" = 0 ] || require_deployed run_alpagym.sh resume.sh resume.py
    check_resume_from alpagym
    # also LOCAL_USDZ_DIR: it goes into the wizard's Hydra overrides
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params alpagym "$BUCKET" >/dev/null || die "fix the parameters above"
    # The experiment and steps as the runner resolves them (the smoke experiment warns)
    pai_alpagym_training "the run" || die "cannot read the default experiment of scripts/run_alpagym.sh (above)"
    echo "scenes: $SC  reward: ${REWARD_FILE:-${REWARD:-progress_safety}}${ALPAGYM_OVERRIDES:+  overrides: $ALPAGYM_OVERRIDES}${INIT_ALPAGYM_RUN:+  starts from: alpagym $INIT_ALPAGYM_RUN}$([ "${RESUME_CKPT:-0}" = 1 ] && echo "  resume: checkpoints${RESUME_FROM:+, continues $RESUME_FROM}")"
  elif [ "$JOB" = alpasim-env ]; then
    LT=$(pai_get alpasim launch-template-id) \
      || die "PhysicalAiAutoAlpaSim not deployed in $REGION"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params alpasim-env "$BUCKET" >/dev/null || die "fix the parameters above"
    # Operator data only: the frames go to a trainer outside the account. The runner checks again
    # (docs/design/byo-models.md D1).
    IFS=',' read -ra ENV_RUNS <<< "$NUREC_RUNS"
    NR0="${NUREC_RUN:-}"
    for NUREC_RUN in "${ENV_RUNS[@]}"; do nurec_scene; done
    NUREC_RUN="$NR0"
    "${PYTHON:-python3}" -I "$SCRIPTS_DIR/alpasim_env/prepare.py" scene-check "$REPO_DIR/stacks/layout.py" "$BUCKET" "${ENV_RUNS[@]}" \
      || die "the environment takes scenes from your drives only (above)"
    [ -z "${SCENE_MAP:-}" ] || check_scene_map run_alpasim_env.sh
    # The reward file's sha256 and terms, with the runner's rule (no distance_to_gt term)
    if [ -n "${REWARD_FILE:-}" ]; then
      RW_TMP=$(mktemp -d) || exit 1
      aws s3 cp "$REWARD_FILE" "$RW_TMP/terms.in" --quiet || { rm -rf "$RW_TMP"; die "cannot read $REWARD_FILE"; }
      "${PYTHON:-python3}" -I "$SCRIPTS_DIR/alpasim_env/prepare.py" reward "$RW_TMP/terms.in" "$REWARD_FILE_SHA256" "$RW_TMP/terms.json" >/dev/null
      RW_RC=$?; rm -rf "$RW_TMP"
      [ "$RW_RC" = 0 ] || die "fix REWARD_FILE (above)"
    fi
    require_deployed run_alpasim_env.sh alpasim_env/core.py alpasim_env/server.py alpasim_env/prepare.py own_scene.sh \
      lineage/sources.py flywheel/reward.py flywheel/metric_contract.py flywheel/metric_contract.json flywheel/mini_yaml.py \
      nurec_images.sh
    echo "scenes: ${#ENV_RUNS[@]} scene(s) from your drives  cameras: ${CAMERAS:-camera_front_wide_120fov}  reward: ${REWARD_FILE:-none (the trainer computes its own from the metrics)}  idle stop: ${IDLE_MINUTES:-30} min  episodes: up to ${MAX_EPISODES:-1000}"
    echo "port forward, when the log says READY: $CLI runs forward alpasim-env/<run-id> (it finds the run's instance and runs a line of this form: aws ssm start-session --target <instance-id> --document-name AWS-StartPortForwardingSession --parameters portNumber=8765,localPortNumber=8765 --region $REGION)"
  elif [ "$JOB" = autolabel ]; then
    LT=$(pai_get autolabel launch-template-id) \
      || die "PhysicalAiAutoAutolabel not deployed in $REGION: $CLI infra deploy PhysicalAiAutoAutolabel"
    N=0; for v in "${CLIP_ID:-}" "${DATASET_S3:-}" "${POINTS_S3:-}"; do [ -n "$v" ] && N=$((N + 1)); done
    [ "$N" -le 1 ] || die "set only one of CLIP_ID, DATASET_S3, POINTS_S3"
    # The runner's format check, here and not on the GPU after the env setup
    "${PYTHON:-python3}" -I "$SCRIPTS_DIR/autolabel/params.py" || die "fix the parameters above"
    { [ -z "${INPUT_Z_OFFSET:-}" ] && { [ -z "${INTENSITY_SCALE:-}" ] || [ -n "${POINTS_S3:-}" ]; }; } \
      || require_deployed run_autolabel.sh autolabel/autolabel_infer.py autolabel/params.py
    # The GPU role can read these inputs, and other GPU jobs cannot write them.
    [ -z "${DATASET_S3:-}" ] || [[ "$DATASET_S3" == "s3://$BUCKET/datasets/"* || "$DATASET_S3" == "s3://$BUCKET/ncore/"* ]] \
      || die "$DATASET_S3 must be under s3://$BUCKET/datasets/ or ncore/ (readable by the GPU role)"
    [ -z "${POINTS_S3:-}" ] || points_ok "$POINTS_S3" \
      || die "$POINTS_S3 must be under s3://$BUCKET/datasets/ or the points of a cosmos3-auto run (s3://$BUCKET/<its run folder>outputs/<preset>/<name>_points/)"
    for v in "${DATASET_S3:-}" "${POINTS_S3:-}"; do
      [ -z "$v" ] && continue
      v="${v%/}"   # a "/" end: datasets/foo must not match datasets/foobar/
      s3_nonempty "${v#s3://$BUCKET/}/" || die "$v is empty or not found"
    done
    check_model_inputs
    echo "input: ${DATASET_S3:-${POINTS_S3:-PAI clip ${CLIP_ID:-runner default}}}  checkpoint: $CKPT_S3  lidar: ${LIDAR_ID:-runner default}"
  elif [ "$JOB" = annotation ]; then
    LT=$(pai_get annotation launch-template-id) \
      || die "PhysicalAiAutoAnnotation not deployed in $REGION: $CLI infra deploy PhysicalAiAutoAnnotation"
    "${PYTHON:-python3}" -I "$SCRIPTS_DIR/annotation/params.py" || die "fix the parameters above"
    # The same 3 files as scripts/run_annotation.sh and handler.py check
    # (the input clip, the boxes to draw, the scores).
    AL_DIR=$(run_folder autolabel "$AUTOLABEL_RUN") || die "AUTOLABEL_RUN=$AUTOLABEL_RUN is not an autolabel run ID (above)"
    for f in manifest.json cuboids.json detections.jsonl; do
      obj "$AL_DIR$f" || die "s3://$BUCKET/$AL_DIR$f not found (AUTOLABEL_RUN must be a finished autolabel run)"
    done
    if [ -n "${DATASET_S3:-}" ]; then
      [[ "$DATASET_S3" == "s3://$BUCKET/datasets/"* || "$DATASET_S3" == "s3://$BUCKET/ncore/"* ]] || die "DATASET_S3 must be under s3://$BUCKET/datasets/ or ncore/ (readable by the annotation role)"
      v="${DATASET_S3%/}"
      s3_nonempty "${v#s3://$BUCKET/}/" || die "$DATASET_S3 is empty or not found"
    fi
    echo "autolabel run: $AUTOLABEL_RUN  clip: ${CLIP_ID:-${DATASET_S3:-from the run manifest}}  cameras: ${CAMERAS:-runner default}  source: ${SOURCE:-cuboids}"
  elif [ "$JOB" = autolabel-train ]; then
    LT=$(pai_get autolabel-train launch-template-id) \
      || die "PhysicalAiAutoAutolabelTrain not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase PhysicalAiAutoAutolabelTrain"
    "${PYTHON:-python3}" -I "$SCRIPTS_DIR/autolabel/params.py" train || die "fix the parameters above"
    if [ -n "${DATASET_S3:-}" ]; then
      [[ "$DATASET_S3" == "s3://$BUCKET/datasets/"* && "$DATASET_S3" != *..* ]] \
        || die "$DATASET_S3 must be under s3://$BUCKET/datasets/ (readable by the training role)"
      for sub in train eval; do   # <sub>/<seq>/ (prepare_training_data.py)
        s3_nonempty "$(echo "${DATASET_S3#s3://$BUCKET/}" | sed 's:/*$::')/$sub/" \
          || die "${DATASET_S3%/}/$sub/ is empty or not found (needs <seq>/ sub-directories)"
      done
    fi
    if [ -n "${LABELS_S3:-}" ]; then
      # A label set reviewed in CVAT
      [[ "$LABELS_S3" == "s3://$BUCKET/datasets/labels/"* && "$LABELS_S3" != *..* ]] \
        || die "LABELS_S3 must be under s3://$BUCKET/datasets/labels/ (copy the set there from runs/desktop/labels/<set>/)"
      obj "${LABELS_S3%/}/labels.json" || die "${LABELS_S3%/}/labels.json not found (pai-fiftyone labels-export, then copy the set)"
      require_deployed run_autolabel_train.sh autolabel/reviewed_labels.py autolabel/prepare_training_data.py autolabel/params.py
    fi
    check_model_inputs
    [ -z "${RESUME_FROM:-}" ] || require_deployed run_autolabel_train.sh resume.sh resume.py
    check_resume_from autolabel-train
    echo "input: ${LABELS_S3:-${DATASET_S3:-PhysicalAI-AV $([ -n "${TRAIN_CLIPS:-}" ] && echo "TRAIN_CLIPS / EVAL_CLIPS" || echo "default clip lists (10 train / 3 eval)")}}  initial checkpoint: $CKPT_S3  epochs: ${EPOCHS:-config default}"
    echo "note: outputs derived from PhysicalAI-AV are confidential (gated dataset terms): they stay in s3://$BUCKET/runs/stage=autolabel-train/"
  elif [ "$JOB" = cosmos3-wsm ]; then
    LT=$(pai_get cosmos3 launch-template-id) \
      || die "PhysicalAiAutoCosmos3 not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase PhysicalAiAutoCosmos3"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params cosmos3-wsm "$BUCKET" >/dev/null || die "fix the parameters above"
    require_deployed run_cosmos3.sh cosmos3/wsm-requirements.txt cosmos3/wsm_scene.py cosmos3/usdz_map.py \
      cosmos3/ncore_to_rds_hq.py cosmos3/rds_hq_write.py cosmos3/wsm_controls.py ncore_clip.sh transfer_ncore/ncore_plan.py \
      annotation/overlay.py annotation/ncore_frames.py
    if [ -n "${SCENARIO_RUN:-}" ]; then
      # Route b: the adapter and the files that it loads
      require_deployed cosmos3/scenario_rds_hq.py scenario/preview.py openscenario.py scene_edit_usdz.py \
        omnidreams_renderer/scene.py map_check.py
      check_scenario_run cosmos3-wsm
      echo "scenario: views: ${MV_VIEWS:-all 7}  window: around the videos' event time (verdict.json shown, scenario_rds_hq.py)"
    elif [ -n "${NCORE_S3:-}" ]; then
      # A sequence of your own drive on its map: stages.py SEQUENCE_WSM_FILES
      require_deployed cosmos3/sequence_rds_hq.py cosmos3/scenario_rds_hq.py scenario/preview.py openscenario.py \
        scene_edit_usdz.py omnidreams_renderer/scene.py map_check.py
      s3_nonempty "${NCORE_S3#s3://$BUCKET/}" || die "$NCORE_S3 is empty or not found"
      obj "$SCENE_MAP" || die "$SCENE_MAP not found"
      echo "sequence: $NCORE_S3  map: $SCENE_MAP  start: ${NCORE_START_S:-0}s  views: ${MV_VIEWS:-all 7} (the virtual Hyperion 8.1 rig on the sequence's rig poses)"
    else
      echo "clip: $CLIP_ID  start: ${NCORE_START_S:-0}s  views: ${MV_VIEWS:-all 7}  wsm_v3: ${WSM_V3:-0}"
      echo "note: controls rendered from PhysicalAI-AV and NVIDIA's NuRec map are confidential (dataset terms): they stay in s3://$BUCKET/runs/stage=cosmos3/"
    fi
  elif [ "$JOB" = cosmos3 ]; then
    LT=$(pai_get cosmos3 launch-template-id) \
      || die "PhysicalAiAutoCosmos3 not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase PhysicalAiAutoCosmos3"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params cosmos3 "$BUCKET" >/dev/null || die "fix the parameters above"
    for C in ${CLIPS:-}; do obj "$C" || die "$C not found"; done
    [ -z "${NCORE_S3:-}" ] || s3_nonempty "${NCORE_S3#s3://$BUCKET/}" || die "$NCORE_S3 is empty or not found"
    check_negative_prompt
    PRESETS=$("${PYTHON:-python3}" -I "$SCRIPTS_DIR/cosmos3/plan.py" presets "${PRESET:-}" --dir "$SCRIPTS_DIR/cosmos3_presets" \
      --mode predict) || die "invalid PRESET ($CLI launch presets cosmos3 lists them)"
    require_deployed run_cosmos3.sh cosmos3/plan.py cosmos3/guardrail_pass.py cosmos3/text_guard.py cosmos3/framework-interface.json \
      cosmos3/wsm_controls.py $(printf 'cosmos3_presets/%s.json ' ${PRESETS//,/ }) transfer_spec.py quality_gate.py \
      cache_manifest.json ncore_clip.sh transfer_ncore/ncore_plan.py transfer_ncore/ncore_to_mp4.py
    echo "input: ${CLIPS:-${CLIP_ID:+PhysicalAI-AV clip $CLIP_ID}${NCORE_S3:-}}  presets: $PRESETS  context: the second before ${CONTEXT_END_S:-2} s"
    echo "note: predictions from PhysicalAI-AV clips are confidential (dataset terms): they stay in s3://$BUCKET/runs/stage=cosmos3/"
  elif [ "$JOB" = cosmos3-auto ]; then
    LT=$(pai_get cosmos3 launch-template-id) \
      || die "PhysicalAiAutoCosmos3 not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase PhysicalAiAutoCosmos3"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params cosmos3-auto "$BUCKET" >/dev/null || die "fix the parameters above"
    # WSM_RUN: a successful cosmos3-wsm run (stages.py wsm-run)
    W_DIR=$(run_folder cosmos3 "$WSM_RUN") || die "WSM_RUN=$WSM_RUN is not a cosmos3 run ID (above)"
    W_JSON=$(aws s3 cp "s3://$BUCKET/${W_DIR}run.json" - 2>/dev/null) || W_JSON=""
    printf '%s' "$W_JSON" | "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" wsm-run \
      || die "WSM_RUN=$WSM_RUN cannot be used (above)"
    # One caption per view. The content is confidential, so the runner checks it, not this script. Without
    # CAPTIONS_S3, a scenario's WSM run gives the captions (transfer_spec.py scenario-prompt).
    W_VIEWS=$(printf '%s' "$W_JSON" | "${PYTHON:-python3}" -I -c 'import json, sys; print(json.load(sys.stdin)["params"]["views"])')
    if [ -n "${CAPTIONS_S3:-}" ]; then
      for CAM in $("${PYTHON:-python3}" -I "$SCRIPTS_DIR/transfer_ncore/ncore_plan.py" views --views "$W_VIEWS" | cut -f2); do
        obj "${CAPTIONS_S3%/}/$CAM.json" || die "${CAPTIONS_S3%/}/$CAM.json not found (CAPTIONS_S3 holds one <camera>.json per view of WSM_RUN)"
      done
    else
      obj "s3://$BUCKET/${W_DIR}scenario/scenario.json" \
        || die "s3://$BUCKET/${W_DIR}scenario/scenario.json not found (the captions of a scenario's WSM run)"
      require_deployed transfer_spec.py
    fi
    check_negative_prompt
    PRESETS=$("${PYTHON:-python3}" -I "$SCRIPTS_DIR/cosmos3/plan.py" presets "${PRESET:-}" --dir "$SCRIPTS_DIR/cosmos3_presets/auto" \
      --mode auto) || die "invalid PRESET ($CLI launch presets cosmos3 lists them)"
    require_deployed run_cosmos3.sh cosmos3/plan.py cosmos3/guardrail_pass.py cosmos3/text_guard.py cosmos3/lidar_points.py \
      cosmos3/framework-interface.json cosmos3/wsm-requirements.txt cosmos3/wsm_controls.py \
      $(printf 'cosmos3_presets/auto/%s.json ' ${PRESETS//,/ }) cache_manifest.json transfer_ncore/ncore_plan.py \
      transfer_ncore/ncore_to_mp4.py
    echo "input: controls of cosmos3-wsm run $WSM_RUN (views $W_VIEWS), captions ${CAPTIONS_S3:-of the scenario (its description and look, requested)}  presets: $PRESETS  lidar: ${LIDAR_OUT:-0}"
    echo "note: Cosmos 3 (Nano Transfer-Auto) outputs from PhysicalAI-AV clips are confidential (dataset terms): they stay in s3://$BUCKET/runs/stage=cosmos3/"
  elif [ "$JOB" = cosmos3-caption ]; then
    LT=$(pai_get cosmos3 launch-template-id) \
      || die "PhysicalAiAutoCosmos3 not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase PhysicalAiAutoCosmos3"
    env CLIPS_PREFIX="$CLIPS_PREFIX" CAMERA="$CAMERA" "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params cosmos3-caption "$BUCKET" \
      >/dev/null || die "fix the parameters above"
    obj "$CLIPS_PREFIX/clips.json" \
      || die "s3://$BUCKET/$CLIPS_PREFIX/clips.json not found (Stage 3a's clips in the artifacts bucket: $CLI data sync-clips --drive <drive> or [storage.replica] enabled = true in pai.toml)"
    echo "note: Stage 3b's $CAMERA.captions.json beside each clip goes side by side where it is there ($CLI data sync-clips --drive <drive> copies them with the clips)"
    require_deployed run_cosmos3.sh cosmos3/plan.py cosmos3/guardrail_pass.py cosmos3/text_guard.py cosmos3/framework-interface.json \
      cosmos3/wsm_controls.py cache_manifest.json
    echo "input: $CAMERA of the first ${MAX_CLIPS:-$("${PYTHON:-python3}" -I "$SCRIPTS_DIR/cosmos3/plan.py" caption-budget | cut -d' ' -f1)} windows of s3://$BUCKET/$CLIPS_PREFIX/clips.json, Stage 3b's prompt and settings, guardrails on"
    echo "note: captions of PhysicalAI-AV-derived clips are confidential (dataset terms): they stay in s3://$BUCKET/runs/stage=cosmos3/"
  elif [ "$JOB" = cosmos3-transfer ]; then
    LT=$(pai_get cosmos3 launch-template-id) \
      || die "PhysicalAiAutoCosmos3 not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase PhysicalAiAutoCosmos3"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params cosmos3-transfer "$BUCKET" >/dev/null || die "fix the parameters above"
    for C in ${CLIPS:-}; do obj "$C" || die "$C not found"; done
    [ -z "${NCORE_S3:-}" ] || s3_nonempty "${NCORE_S3#s3://$BUCKET/}" || die "$NCORE_S3 is empty or not found"
    PRESETS=$("${PYTHON:-python3}" -I "$SCRIPTS_DIR/cosmos3/transfer_map.py" presets "${PRESET:-}") \
      || die "invalid PRESET ($CLI launch presets transfer lists them)"
    # The runner's check that the presets map to Cosmos 3 (no keys that only Cosmos (Transfer 2.5) has)
    PTF=""
    if [ -n "${PROMPT_TEXT:-}" ]; then PTF=$(mktemp); trap 'rm -f "$PTF"' EXIT; printf '%s\n' "$PROMPT_TEXT" > "$PTF"; fi
    "${PYTHON:-python3}" -I "$SCRIPTS_DIR/cosmos3/transfer_map.py" check --dir "$SCRIPTS_DIR/transfer_presets" --presets "$PRESETS" \
      --input "${INPUT:-clips}" --ncore-control "${NCORE_CONTROL:-preset}" ${PTF:+--prompt-text-file "$PTF"} \
      ${SEED:+--seed "$SEED"} ${GUIDANCE:+--guidance "$GUIDANCE"} ${NUM_STEPS:+--num-steps "$NUM_STEPS"} \
      || die "the preset cannot run on Cosmos 3 (above; docs/design/cosmos3.md D4): nothing launched"
    [ -z "$PTF" ] || rm -f "$PTF"
    require_deployed run_cosmos3.sh cosmos3/plan.py cosmos3/transfer_map.py cosmos3/guardrail_pass.py cosmos3/text_guard.py \
      cosmos3/framework-interface.json cosmos3/wsm_controls.py $(printf 'transfer_presets/%s.json ' ${PRESETS//,/ }) \
      transfer_spec.py quality_gate.py cache_manifest.json ncore_clip.sh ncore_write.py transfer_ncore/ncore_plan.py \
      transfer_ncore/ncore_to_mp4.py transfer_ncore/ncore_lidar_render.py transfer_ncore/ncore_from_mp4.py
    echo "input: ${CLIPS:-${CLIP_ID:+PhysicalAI-AV clip $CLIP_ID}${NCORE_S3:-}}  presets: $PRESETS  model: Cosmos 3 (Nano) (TRANSFER_MODEL=cosmos3)  control: ${NCORE_CONTROL:-preset}  ncore_out: ${NCORE_OUT:-0}"
    echo "note: transfer outputs from PhysicalAI-AV clips are confidential (dataset terms): they stay in s3://$BUCKET/runs/stage=cosmos3/"
  elif [ "$JOB" = alpamayo-export ]; then
    LT=$(pai_get alpamayo-export launch-template-id) \
      || die "PhysicalAiAutoAlpamayoExport not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase PhysicalAiAutoAlpamayoExport"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params alpamayo-export "$BUCKET" >/dev/null || die "fix the parameters above"
    [ -z "${ALPAMAYO_CHECKPOINT:-}" ] || obj "${ALPAMAYO_CHECKPOINT}config.json" \
      || die "${ALPAMAYO_CHECKPOINT}config.json not found (a fine-tune in R1's Hugging Face layout)"
    require_deployed run_alpamayo_export.sh alpamayo_export/export-requirements.txt alpamayo_export/ckpt_check.py \
      alpamayo_export/tree_digest.py alpamayo_export/export_check.py alpamayo_export/accuracy.py \
      alpamayo_export/runtime_tree.py alpamayo_export/pai_action_loop.cpp alpamayo_export/CMakeLists.txt \
      alpamayo_export/NOTICE alpamayo_export/build_plugin.py alpamayo_export/plugin/pai_alpamayo_edge/__init__.py \
      alpamayo_export/plugin/pai_alpamayo_edge/libs.py alpamayo_export/plugin/pai_alpamayo_edge/loop.py \
      alpamayo_export/plugin/pai_alpamayo_edge/edge_request.py alpamayo_export/plugin/pai_alpamayo_edge/action_space.py \
      alpamayo_export/plugin/pai_alpamayo_edge/checks.py alpamayo_export/plugin/pai_alpamayo_edge/model.py \
      alpamayo_export/plugin/pai_alpamayo_edge/configs/driver/alpamayo_edge.yaml \
      alpamayo_export/plugin/pai_alpamayo_edge/configs/driver/alpamayo_edge_configs.yaml driver_plugin.py cache.sh \
      cache_manifest.json fetch_verified.sh hf_token.sh lineage/model_licence.py lineage/sources.py
    echo "checkpoint: ${ALPAMAYO_CHECKPOINT:-nvidia/Alpamayo-R1-10B at the scripts/cache_manifest.json alpamayo1 pin}  accuracy clips: ${EVAL_CLIPS:-none}"
    [ -z "${EVAL_CLIPS:-}" ] \
      || echo "note: accuracy results from PhysicalAI-AV clips are confidential (dataset terms): they stay in s3://$BUCKET/runs/stage=alpamayo-export/"
    [ "${WRITE_PLUGIN:-0}" != 1 ] \
      || echo "note: WRITE_PLUGIN=1 uploads runtime/, a private copy of NVIDIA's TensorRT and CUDA runtime libraries, and the AlpaSim plugin to s3://$BUCKET/runs/stage=alpamayo-export/ (docs/design/alpamayo-export.md D7, D10)"
    echo "WARNING: this sample is not for use in a vehicle (DISCLAIMER.md)" >&2
  elif [ "$JOB" = rollout-judge ]; then
    LT=$(pai_get rollout-judge launch-template-id) \
      || die "PhysicalAiAutoRolloutJudge not deployed in $REGION: $CLI infra deploy PhysicalAiAutoBase PhysicalAiAutoRolloutJudge"
    "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params rollout-judge "$BUCKET" >/dev/null || die "fix the parameters above"
    # The source run has ended (the Validate rule)
    SRC_DIR=$(run_folder "${SOURCE_RUN%%/*}" "${SOURCE_RUN#*/}") || die "SOURCE_RUN=$SOURCE_RUN: not a run of its stage (above)"
    obj "s3://$BUCKET/${SRC_DIR}run.json" || die "SOURCE_RUN=$SOURCE_RUN has no run.json (a run that has not ended?)"
    require_deployed run_rollout_judge.sh rollout_judge/core.py rollout_judge/frames.py rollout_judge/judge.py \
      rollout_judge/contract.json rollout_judge/requirements.txt cache.sh fetch_verified.sh cache_manifest.json pins.env \
      cosmos3/text_guard.py cosmos3/text_guard.sh
    echo "source: $SOURCE_RUN  votes: ${VOTES:-default}  milestones: ${MILESTONES:-auto}  order check: ${ORDER_CHECK:-0}  reuse: ${REUSE:-1}"
    echo "note: advisory only: an outcome never changes a verdict; a PASS of the agreement check is evidence only (docs/flywheel-ops.md)"
    echo "note: outcomes of rollouts on PhysicalAI-AV or NVIDIA scenes are confidential (dataset terms): they stay in s3://$BUCKET/runs/stage=rollout-judge/"
  else
    LT=$(pai_get alpasim launch-template-id) \
      || die "PhysicalAiAutoAlpaSim not deployed in $REGION"
    # before the scene lookups
    [ "${RENDERER:-}" != omnidreams ] || check_omnidreams
    [ "${RENDERER:-}" != sim-auto ] || check_sim_auto
    # The patch that logs a world model's camera calibration, for the plan overlay of the eval video
    case "${RENDERER:-}" in omnidreams|sim-auto)
      require_deployed alpasim_patches.sh "patches/$(. "$SCRIPTS_DIR/alpasim_patches.sh" && echo "$ALPASIM_WORLD_MODEL_PATCH")" ;;
    esac
    # The patch that asks NuRec for the Harmonizer on each frame
    [ "${HARMONIZER:-0}" != 1 ] \
      || require_deployed alpasim_patches.sh "patches/$(. "$SCRIPTS_DIR/alpasim_patches.sh" && echo "$ALPASIM_HARMONIZER_PATCH")"
    if [ -n "${NUREC_RUN:-}" ] && [ -z "${SCENE_USDZ:-}" ]; then
      nurec_scene
      SCENE_USDZ="s3://$BUCKET/$K"
    fi
    N=0; for v in "${SCENE_IDS:-}" "${SUITE:-}" "${SCENE_USDZ:-}" "${TRANSFER_AUTO_RUN:-}"; do [ -n "$v" ] && N=$((N + 1)); done
    [ "$N" -le 1 ] || die "set only one of SCENE_IDS, SUITE, NUREC_RUN / SCENE_USDZ, TRANSFER_AUTO_RUN"
    # A NuRec scene of this pipeline, or a route b scene that the runner builds
    OWN_SCENE="${SCENE_USDZ:-}${TRANSFER_AUTO_RUN:-}"
    if [ -n "${TRANSFER_AUTO_RUN:-}" ]; then
      check_alpasim_params "fix TRANSFER_AUTO_RUN above (the same rules as Step Functions)"
      check_transfer_auto_run
    fi
    if [ -n "${SCENE_USDZ:-}" ]; then
      [[ "$SCENE_USDZ" == "s3://$BUCKET/runs/"* ]] || die "SCENE_USDZ must be under s3://$BUCKET/runs/ (readable by the AlpaSim role)"
      aws s3 ls "$SCENE_USDZ" >/dev/null 2>&1 || die "$SCENE_USDZ not found"
    fi
    if [ -n "${SCENE_UUID:-}" ]; then
      check_alpasim_params "fix SCENE_UUID / SCENE_IDS above (the same rules as Step Functions)"
      require_deployed run_alpasim.sh alpasim_scenes.py
    fi
    # alpasim_scenes.py hashes an NVIDIA scene
    if [ -n "${SCENE_SHA256:-}" ]; then
      check_alpasim_params "fix SCENE_SHA256 / the scene above (the same rules as Step Functions)"
      if [ -n "${SCENE_USDZ:-}" ]; then require_deployed run_alpasim.sh own_scene.sh
      else require_deployed run_alpasim.sh alpasim_scenes.py; fi
    fi
    SC="${SCENE_IDS:-}${SCENE_UUID:+ (artifact $SCENE_UUID)}"; [ -z "$SC" ] && [ -n "${SUITE:-}" ] && SC="suite $SUITE"
    [ -z "$SC" ] && [ -n "${SCENE_USDZ:-}" ] && SC="a scene of your own ($SCENE_USDZ)"
    [ -z "$SC" ] && [ -n "${TRANSFER_AUTO_RUN:-}" ] && SC="the scene of Cosmos 3 (Nano Transfer-Auto) run $TRANSFER_AUTO_RUN (route b, built on the instance)"
    [ -z "${SCENE_SHA256:-}" ] || SC+=" (sha256 ${SCENE_SHA256:0:12})"
    if [ -n "${SCENE_MAP:-}" ]; then
      [ -n "${SCENE_USDZ:-}" ] || die "SCENE_MAP needs a scene of your own (NUREC_RUN= or SCENE_USDZ=): NVIDIA scenes carry their own map"
      check_scene_map run_alpasim.sh
      SC+=" with map $SCENE_MAP"
    fi
    if [ -n "$OWN_SCENE" ]; then
      IFS=';' read -ra OWN_WX <<< "${WIZ_EXTRA:-}"
      check_own_scene_start run_alpasim.sh ${OWN_WX[@]+"${OWN_WX[@]}"}
      [ -n "${START_OFFSET_US:-}" ] && SC+=" from $START_OFFSET_US us"
      # what the runner renders (own_scene_plan; a world model: renderer_own_scene)
      if [ "${RENDERER:-}" = omnidreams ] || [ "${RENDERER:-}" = sim-auto ]; then
        SC+=" (${FRONT_CAMERA:-camera_front_wide_120fov} as the world model's FTheta camera, its first frame at the start; AlpaSim and the driver get its own model and size)"
      else
        SC+=" ($( . "$SCRIPTS_DIR/own_scene.sh" && own_scene_plan "${DRIVER:-}" ${OWN_WX[@]+"${OWN_WX[@]}"} ))"
      fi
    elif [ -n "${START_OFFSET_US:-}" ]; then
      die "START_OFFSET_US needs a scene of your own (NUREC_RUN=, SCENE_USDZ= or TRANSFER_AUTO_RUN=): an NVIDIA scene's start is SCENE_START_US with SCENE_UUID (RENDERER=omnidreams and sim-auto start it from its first frame)"
    fi
    # SCENE_START_US: a row of the NVIDIA scene's suite file
    if [ -n "${SCENE_START_US:-}" ]; then
      check_alpasim_params "fix SCENE_START_US / SCENE_UUID above (the same rules as Step Functions)"
      ( . "$SCRIPTS_DIR/own_scene.sh" && scene_start_check ) || die "fix SCENE_START_US above"
      require_deployed run_alpasim.sh own_scene.sh
    fi
    if [ -n "${OPENSCENARIO:-}${OPENSCENARIO_TRACKS:-}" ]; then
      check_openscenario
      SC+=" with OpenSCENARIO $OPENSCENARIO ($OPENSCENARIO_TRACKS)"
    fi
    if [ -n "${DRIVER_PLUGIN:-}${DRIVER_PLUGIN_SHA256:-}${DRIVER_PLUGIN_REQUIREMENTS_SHA256:-}${DRIVER_WEIGHTS:-}${DRIVER_WEIGHTS_SHA256:-}${DRIVER_DATA:-}${DRIVER_DATA_SHA256:-}" ]; then
      check_driver_plugin
      echo "driver plugin: ${DRIVER_PLUGIN##*/} (sha256 ${DRIVER_PLUGIN_SHA256:0:12})  weights: ${DRIVER_WEIGHTS:-none}  data: ${DRIVER_DATA:-none}"
    fi
    # The runner builds the Alpamayo 2 Edge driver from these scripts. Here: the driver block at the top runs before
    # require_deployed is defined.
    if [[ "${DRIVER:-}" == alpamayo2_edge* ]]; then
      require_deployed run_alpasim.sh driver_plugin.sh driver_plugin.py alpasim_a2e_driver/a2e_driver.sh \
        alpasim_a2e_driver/build_wheel.py alpasim_a2e_driver/worker.py alpasim_a2e_driver/plugin/pai_alpamayo2_edge/model.py \
        alpasim_a2e_driver/plugin/pai_alpamayo2_edge/frames.py alpamayo2edge/samples.py
    fi
    # Edge for Robotics is built the same way: every file of its wheel and host side (tests/test_alpasim_a2er_driver.py)
    if [ "${DRIVER:-}" = a2e_robotics_1cam ]; then
      require_deployed run_alpasim.sh driver_plugin.sh driver_plugin.py own_scene.sh alpasim_a2e_driver/a2e_driver.sh \
        alpasim_a2e_driver/build_wheel.py alpasim_a2er_driver/a2er_driver.sh alpasim_a2er_driver/settings.py \
        alpasim_a2er_driver/worker.py alpasim_a2er_driver/plugin/pai_a2e_robotics/__init__.py \
        alpasim_a2er_driver/plugin/pai_a2e_robotics/model.py alpasim_a2er_driver/plugin/pai_a2e_robotics/steps.py \
        alpasim_a2er_driver/plugin/pai_a2e_robotics/protocol.py \
        alpasim_a2er_driver/plugin/pai_a2e_robotics/configs/__init__.py \
        alpasim_a2er_driver/plugin/pai_a2e_robotics/configs/driver/a2e_robotics_1cam.yaml \
        alpasim_a2er_driver/plugin/pai_a2e_robotics/configs/driver/a2e_robotics_1cam_configs.yaml
    fi
    if [ "${DRIVER:-}" = a2e_robotics_1cam ] || [ -n "${A2ER_MODE:-}${A2ER_INSTRUCTION:-}" ]; then
      check_alpasim_params "fix DRIVER / RENDERER / A2ER_MODE / A2ER_INSTRUCTION above (the same rules as Step Functions)"
    fi
    case "${HARMONIZER:-0}" in 0|1) ;; *) die "HARMONIZER must be 0 or 1" ;; esac
    case "${REASONING_OVERLAY:-0}" in 0|1) ;; *) die "REASONING_OVERLAY must be 0 or 1" ;; esac
    case "${KEEP_STEPS:-0}" in 0|1) ;; *) die "KEEP_STEPS must be 0 or 1" ;; esac
    case "${CPU_DECODE:-0}" in 0|1) ;; *) die "CPU_DECODE must be 0 or 1" ;; esac
    # The runner loads these for KEEP_STEPS (docs/design/byo-models.md D2)
    if [ "${KEEP_STEPS:-0}" = 1 ]; then
      require_deployed run_alpasim.sh flywheel/rollout_steps.py flywheel/rollout_facts.py flywheel/metric_contract.py \
        flywheel/metric_contract.json ego_motion.py
    fi
    case "${GROUND:-auto}" in auto|none) ;; *) die "GROUND must be auto or none" ;; esac
    [ -z "${GROUND:-}" ] || [ -n "${NUREC_RUN:-}$OWN_SCENE" ] || die "GROUND needs a scene of your own (NUREC_RUN=, SCENE_USDZ= or TRANSFER_AUTO_RUN=): NVIDIA scenes carry their own ground mesh"
    if [ -n "${A2E_REASONING_TOKENS:-}" ]; then
      [[ "$A2E_REASONING_TOKENS" =~ ^[1-9][0-9]{1,3}$ ]] && [ "$A2E_REASONING_TOKENS" -ge 64 ] && [ "$A2E_REASONING_TOKENS" -le 4096 ] \
        || die "A2E_REASONING_TOKENS must be 64 to 4096"
      [[ "${DRIVER:-}" == alpamayo2_edge* ]] || die "A2E_REASONING_TOKENS needs DRIVER=alpamayo2_edge or alpamayo2_edge_1cam"
      require_deployed run_alpasim.sh alpasim_a2e_driver/a2e_driver.sh
    fi
    # The runner loads the last model/checkpoint-<N>/ of that alpamayo2edgesft run
    if [ -n "${A2E_CHECKPOINT_RUN:-}" ]; then
      [[ "$A2E_CHECKPOINT_RUN" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] \
        || die "A2E_CHECKPOINT_RUN must be a run ID (the RUN_ID= of an alpamayo2edgesft run)"
      [[ "${DRIVER:-}" == alpamayo2_edge* ]] || die "A2E_CHECKPOINT_RUN needs DRIVER=alpamayo2_edge or alpamayo2_edge_1cam"
      [ -z "${DRIVER_CKPT_S3:-}" ] || die "set only one of DRIVER_CKPT_S3, A2E_CHECKPOINT_RUN"
      require_deployed run_alpasim.sh alpasim_a2e_driver/a2e_driver.sh
      CK_DIR=$(run_folder alpamayo2edgesft "$A2E_CHECKPOINT_RUN") \
        || die "A2E_CHECKPOINT_RUN=$A2E_CHECKPOINT_RUN is not an alpamayo2edgesft run ID (above)"
      s3_nonempty "${CK_DIR}model/" \
        || die "no model/ under s3://$BUCKET/$CK_DIR (A2E_CHECKPOINT_RUN must be a finished Tartan SFT run)"
      echo "driver checkpoint: the last model/checkpoint-<N>/ of s3://$BUCKET/$CK_DIR (alpamayo2edgesft run $A2E_CHECKPOINT_RUN)"
    fi
    if [ -n "${FRONT_CAMERA:-}" ]; then
      [[ "$FRONT_CAMERA" =~ ^[a-z0-9][a-z0-9_]{0,63}$ ]] || die "FRONT_CAMERA must be a camera name of the scene's rig ([a-z0-9_], up to 64)"
      { [ "${DRIVER:-}" = alpamayo2_edge_1cam ] || [ "${RENDERER:-}" = omnidreams ] || [ "${RENDERER:-}" = sim-auto ]; } \
          && [ -n "${NUREC_RUN:-}${SCENE_USDZ:-}" ] \
        || die "FRONT_CAMERA needs DRIVER=alpamayo2_edge_1cam, RENDERER=omnidreams or RENDERER=sim-auto, and a scene of your own (NUREC_RUN= or SCENE_USDZ=)"
    fi
    [[ "${PLANNER_DELAY_MS:-0}" =~ ^[0-9]{1,4}$ ]] || die "PLANNER_DELAY_MS must be whole milliseconds, 0 to 9999"
    # catk and track_idm need the deployed runner; catk on a scene of your own also needs own_scene.sh (its map
    # check). track_idm uses no weights: no licence warning.
    case "${TRAFFIC:-replay}" in
      replay) ;;
      catk)
        require_deployed run_alpasim.sh ${OWN_SCENE:+own_scene.sh}
        echo "WARNING: TRAFFIC=catk: for evaluation only; use it beyond that only when your legal team confirms that the terms allow it (THIRD_PARTY_LICENSES.md)" >&2 ;;
      track_idm) require_deployed run_alpasim.sh ;;
      *) die "TRAFFIC must be replay, catk or track_idm" ;;
    esac
    # RENDERER=recorded uses the patched AlpaSim and the NCore reader. EGO=logged with a driver that needs ego history
    # uses the logged-history patch.
    if [ -n "${REQUIREMENT:-}${EGO:-}${RENDERER:-}" ]; then
      # also WIZ_EXTRA for RENDERER=recorded (stages.py log_replay_errors)
      check_alpasim_params "fix REQUIREMENT / EGO / RENDERER / WIZ_EXTRA above (the same rules as Step Functions)"
      require_deployed run_alpasim.sh
      [ "${EGO:-closed}" = closed ] || require_deployed log_replay.sh
      if [ "${EGO:-closed}" = logged ] && ( . "$SCRIPTS_DIR/log_replay.sh" && logged_history_min "${DRIVER:-}" >/dev/null ); then
        require_deployed scene_edit.sh "patches/$(. "$SCRIPTS_DIR/scene_edit.sh" && echo "$SCENE_EDIT_PATCH_NAME")" \
          "patches/$(. "$SCRIPTS_DIR/log_replay.sh" && echo "$LOGGED_HISTORY_PATCH_NAME")"
      fi
      [ "${RENDERER:-nurec}" != recorded ] || require_deployed recorded_frames.py ncore_clip.sh scene_edit.sh \
        "patches/$(. "$SCRIPTS_DIR/scene_edit.sh" && echo "$SCENE_EDIT_PATCH_NAME")" transfer_ncore/ncore_to_mp4.py \
        transfer_ncore/ncore_plan.py
    fi
    # ALPASIM_DCGM_EXPORTER=1 installs NVIDIA DCGM / dcgm-exporter (only after the
    # operator's legal team confirms the DCGM terms: THIRD_PARTY_LICENSES.md, scripts/alpasim_dockerfile.py).
    case "${ALPASIM_DCGM_EXPORTER:-0}" in 0|1) ;; *) die "ALPASIM_DCGM_EXPORTER must be 0 or 1" ;; esac
    # the runner's scene-edit checks
    if [ "${SCENE_EDIT:-0}" != 0 ] || [ -n "${ASSET_SWAP:-}${ASSET_SWAP_SCALE:-}${EXCLUDE_OBJECTS:-}${NAV_TEXT:-}" ]; then
      ( . "$SCRIPTS_DIR/scene_edit.sh" && scene_edit_validate "$DRIVER" ) || die "fix the scene-edit settings above"
      echo "scene edit: swap=${ASSET_SWAP:--} exclude=${EXCLUDE_OBJECTS:--} nav_text=${NAV_TEXT:--}"
    fi
    if [ -n "${WIZ_EXTRA:-}${OPENSCENARIO:-}${OPENSCENARIO_TRACKS:-}${DRIVER_CKPT_S3:-}" ]; then
      check_alpasim_params "fix WIZ_EXTRA / OPENSCENARIO / DRIVER_CKPT_S3 above (the same rules as Step Functions)" "$BUCKET"
    fi
    # An empty prefix would sync no weights.
    if [ -n "${DRIVER_CKPT_S3:-}" ]; then
      CKP="${DRIVER_CKPT_S3#s3://$BUCKET/}"
      s3_nonempty "${CKP%/}/" || die "$DRIVER_CKPT_S3 is empty or not found (upload the driver checkpoint first)"
      echo "driver checkpoint: $DRIVER_CKPT_S3"
    fi
    # run_alpasim.sh reads driver/ of that run
    if [ -n "${ALPAGYM_RUN:-}" ]; then
      G_DIR=$(run_folder alpagym "$ALPAGYM_RUN") || die "ALPAGYM_RUN=$ALPAGYM_RUN is not an alpagym run ID (above)"
      s3_nonempty "${G_DIR}driver/" \
        || die "no AlpaGym driver checkpoint under s3://$BUCKET/${G_DIR}driver/ (ALPAGYM_RUN must be a finished alpagym run)"
    fi
    check_harness alpasim
    echo "driver: $DRIVER${ALPAGYM_RUN:+ (AlpaGym run $ALPAGYM_RUN)}  scenes: ${SC:-wizard default}${HARMONIZER:+  harmonizer: $HARMONIZER}${REASONING_OVERLAY:+  reasoning overlay: $REASONING_OVERLAY}${PLANNER_DELAY_MS:+  planner delay: $PLANNER_DELAY_MS ms}  traffic: ${TRAFFIC:-replay}  ego: ${EGO:-closed}  renderer: ${RENDERER:-nurec}${REQUIREMENT:+  requirement: $REQUIREMENT}"
  fi
  VPC=$(pai_get base vpc-id)
  SUBNET_IDS=$(pai_get base private-subnet-ids) || SUBNET_IDS=""
fi
[ -n "$VPC" ] || die "VPC not found in $REGION"
SNAZ=$(pai_private_subnets "$VPC" "$SUBNET_IDS")
[ -n "$SNAZ" ] || die "no private subnets found in $VPC"

# Stops on a deployed pin that differs from pins/ and that the deployed readers use (a note for the others).
# ALLOW_STALE_SCRIPTS=1 only warns.
STALE_OK="ALLOW_STALE_SCRIPTS=1 (--allow-stale-scripts)"
pai_require_pins "$BUCKET" code/scripts/pins.env PhysicalAiAutoBase "$STALE_OK" || exit 1

# These three checks stop the plan, as bin/pipeline-run.sh does: a NuRec image tag of the pinned commit that ECR
# lacks, a PhysicalAI-AV clip that the runner's NCore revision lacks, and an NCORE_S3 sequence with no LiDAR (or
# several and no NCORE_LIDAR).
if pai_nurec_image_needed "$JOB"; then NUREC_ERR=$(pai_nurec_image_check "$REGION" "$CLI" "$JOB") || die "$NUREC_ERR"; fi
CLIP_ERR=$(pai_clip_check_stage "$JOB" "$CLI") || die "$CLIP_ERR"
LIDAR_ERR=$(pai_ncore_lidar_check_stage "$JOB" "$CLI") || die "$LIDAR_ERR"

if [ "$JOB" = transfer ] || [ "$JOB" = transfer-mv ]; then
  # The Cosmos guardrail is always on (NVIDIA Open Model License; THIRD_PARTY_LICENSES.md).
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || die "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  PRESET_DIR="$SCRIPTS_DIR/transfer_presets"
  SPEC_PY="$SCRIPTS_DIR/transfer_spec.py"
  for v in "${MIN_PER_SAMPLE:-20}" "${MAX_SAMPLES:-24}"; do
    [[ "$v" =~ ^[1-9][0-9]*$ ]] || die "MIN_PER_SAMPLE / MAX_SAMPLES must be positive integers"
  done
  # --preset-file: the GPU host's checks, then a HeadObject with the operator's credentials (the CLI cannot read
  # code/): only a 404 (no deployed preset has its name) passes. PF_LINES: <name> TAB <sha256> TAB <path>
  P_GIVEN="${PRESET:-${VARIANT:-}}"
  if [ -n "${PRESET_FILE:-}" ]; then
    read -r -a PF_PATHS <<< "$PRESET_FILE"
    PF_LINES=$("${PYTHON:-python3}" -I "$SPEC_PY" preset-files --preset "$P_GIVEN" --presets-dir "$PRESET_DIR" "${PF_PATHS[@]}") \
      || die "fix PRESET_FILE (above): nothing launched"
    while IFS=$'\t' read -r n sha _; do
      if err=$(aws s3api head-object --bucket "$BUCKET" --key "code/scripts/transfer_presets/$n.json" 2>&1 >/dev/null); then
        die "preset file $n.json has the name of the deployed preset s3://$BUCKET/code/scripts/transfer_presets/$n.json (rename the file)"
      fi
      case "$err" in *"(404)"*|*"Not Found"*) ;; *) die "preset file $n: cannot check that no deployed preset has its name: $err" ;; esac
      P_GIVEN+="${P_GIVEN:+,}$n"; PRESET_FILES+="${PRESET_FILES:+,}$n=$sha"
    done <<< "$PF_LINES"
  fi
  # 'a, b,a' -> 'a,b' (no double run, no billing guard that counts too much)
  PRESET=$("${PYTHON:-python3}" -I "$SPEC_PY" presets "${P_GIVEN:-real2real_snow}") || die "invalid PRESET"
  [ "$JOB" = transfer-mv ] && INPUT=ncore
  INPUT="${INPUT:-clips}"
  case "$INPUT" in clips|ncore) ;; *) die "INPUT must be clips or ncore" ;; esac
  case "${QUALITY_GATE:-1}" in 0|1) ;; *) die "QUALITY_GATE must be 0 or 1" ;; esac
  DEPLOYED=(run_transfer.sh transfer_spec.py)
  [ "$INPUT" = ncore ] && DEPLOYED+=(transfer_ncore/ncore_plan.py transfer_ncore/ncore_to_mp4.py transfer_ncore/ncore_lidar_render.py)
  # The GPU host builds the scene around each data lake clip (CLIPS_SECONDS)
  [ "$INPUT" = ncore ] || [ -n "${SCENARIO_RUN:-}" ] || DEPLOYED+=(clip_window.py)
  if [ "${NCORE_OUT:-0}" != 0 ]; then
    [ "$JOB" = transfer ] || die "NCORE_OUT is single-view only: $CLI launch transfer --input ncore --ncore-s3 … --ncore-out"
    [ "$INPUT" = ncore ] || die "NCORE_OUT=1 needs INPUT=ncore NCORE_S3=… (an NCORE_S3 sequence of your own data)"
    DEPLOYED+=(transfer_ncore/ncore_from_mp4.py ncore_write.py)
  fi
  [ "${QUALITY_GATE:-1}" = 1 ] && DEPLOYED+=(quality_gate.py)
  if [ -n "${KEEP_CLASSES:-}" ]; then
    [ "$JOB" = transfer ] && [ "${QUALITY_GATE:-1}" = 1 ] \
      || die "KEEP_CLASSES is a check of the single-view quality gate: $CLI launch transfer --keep-classes … (not with --no-quality-gate)"
    KEEP_CLASSES=$("${PYTHON:-python3}" -I "$SPEC_PY" keep-classes "$KEEP_CLASSES") || die "invalid KEEP_CLASSES"
  fi
  require_deployed "${DEPLOYED[@]}"
  OVR=()
  [ -n "${GUIDANCE:-}" ] && OVR+=(--guidance "$GUIDANCE")
  [ -n "${SEED:-}" ] && OVR+=(--seed "$SEED")
  [ -n "${NUM_STEPS:-}" ] && OVR+=(--num-steps "$NUM_STEPS")
  PTF=""
  if [ -n "${PROMPT_TEXT:-}" ]; then
    # The trap removes it on die; delete it before the user data trap below replaces this one.
    PTF=$(mktemp); trap 'rm -f "$PTF"' EXIT
    printf '%s\n' "$PROMPT_TEXT" > "$PTF"; OVR+=(--prompt-file "$PTF")
  fi
  NPRE=0
  for P in ${PRESET//,/ }; do
    # A preset file is checked locally, a shared preset as the checkout's file and its deployed copy
    PF=$(awk -F'\t' -v n="$P" '$1 == n {print $3}' <<< "$PF_LINES")
    [ -n "$PF" ] || [ -f "$PRESET_DIR/$P.json" ] \
      || die "unknown PRESET '$P' (available: $(cd "$PRESET_DIR" && ls *.json | sed 's/\.json$//' | tr '\n' ' '))"
    # the GPU side's build, with the overrides
    "${PYTHON:-python3}" -I "$SPEC_PY" build --preset "${PF:-$PRESET_DIR/$P.json}" --name check --video input.mp4 --out /dev/null \
      ${OVR[@]+"${OVR[@]}"} || die "invalid preset or override for $P"
    [ -n "$PF" ] || same_as_deployed "transfer_presets/$P.json" \
      || die "preset $P is missing or differs in s3://$BUCKET/code/scripts/transfer_presets/ — run: $CLI infra deploy PhysicalAiAutoBase"
    NPRE=$((NPRE + 1))
  done
  [ -z "$PTF" ] || rm -f "$PTF"
  if [ "$INPUT" = ncore ]; then
    [ -z "${CLIPS:-}${CLIP_S3:-}" ] || die "INPUT=ncore reads CLIP_ID / NCORE_S3, not CLIPS / CLIP_S3"
    INPUT=ncore "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params "$JOB" >/dev/null \
      || die "fix the parameters above"
    if [ -n "${NCORE_S3:-}" ]; then
      [[ "$NCORE_S3" == "s3://$BUCKET/datasets/"* || "$NCORE_S3" == "s3://$BUCKET/ncore/"* ]] || die "$NCORE_S3 must be under s3://$BUCKET/datasets/ or ncore/ (readable by the GPU role)"
      s3_nonempty "${NCORE_S3#s3://$BUCKET/}" || die "$NCORE_S3 is empty or not found"
    fi
    if [ "$JOB" = transfer-mv ] && [ -n "${MV_CONTROL_S3:-}" ]; then
      # datasets/, or the controls of a cosmos3-wsm --wsm-v3 run with the same clip, start, views and length
      # (stages.py mv-control)
      W_DIR=""
      [[ "${MV_CONTROL_S3#s3://$BUCKET/}" =~ ${C3_RUN_RE}controls/wsm3/?$ ]] && W_DIR="${BASH_REMATCH[1]}"
      { [ -z "$W_DIR" ] || aws s3 cp "s3://$BUCKET/${W_DIR}run.json" - 2>/dev/null || true; } \
        | "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" mv-control "$BUCKET" \
        || die "MV_CONTROL_S3=$MV_CONTROL_S3 cannot be used (above)"
      s3_nonempty "${MV_CONTROL_S3#s3://$BUCKET/}" || die "$MV_CONTROL_S3 is empty or not found"
    fi
    # The runner's guard formula (ncore_plan.py budget). User data +10, follow +10.
    MODE=sv; [ "$JOB" = transfer-mv ] && MODE=mv
    read -r INFER_MIN GUARD_MIN < <("${PYTHON:-python3}" -I "$SCRIPTS_DIR/transfer_ncore/ncore_plan.py" budget --mode "$MODE" \
      --presets "$NPRE" --chunks "${MV_CHUNKS:-3}" --ncore-out "${NCORE_OUT:-0}" --seconds "${NCORE_SECONDS:-}")
    [ -n "${GUARD_MIN:-}" ] || die "invalid PRESET / MV_CHUNKS for $JOB"
    # guard_min moves the inference time too (stages.py transfer_guard)
    INFER_MIN=$(( INFER_MIN + GUARD_EXTRA_MIN )); GUARD_MIN=$(( GUARD_MIN + GUARD_EXTRA_MIN ))
    UD_GUARD_MIN=$(( GUARD_MIN + 10 ))
    WAIT_MIN=$(( UD_GUARD_MIN + 10 ))
    CLIP_LIST=""
    echo "input: ${CLIP_ID:+PhysicalAI-AV clip $CLIP_ID}${NCORE_S3:-}  presets: $PRESET  $([ "$JOB" = transfer-mv ] \
      && echo "multiview views=${MV_VIEWS:-all} chunks=${MV_CHUNKS:-3} control=${MV_CONTROL:-lidar}" \
      || echo "camera=${NCORE_CAMERA:-camera_front_wide_120fov} control=${NCORE_CONTROL:-preset} ncore_out=${NCORE_OUT:-0}")  (guard ${UD_GUARD_MIN}m)"
    echo "note: outputs derived from the PhysicalAI-AV dataset are confidential (gate agreement): keep them in the artifacts bucket"
  else
    [ -z "${CLIP_ID:-}${NCORE_S3:-}" ] || die "CLIP_ID / NCORE_S3 need INPUT=ncore ($CLI launch transfer --input ncore --clip-id …)"
    [ -z "${CLIPS_SECONDS:-}" ] || [[ "$CLIPS_SECONDS" =~ ^([4-9]|1[0-9]|20)$ ]] || die "CLIPS_SECONDS must be 4-20 (seconds)"
    # Input: the artifacts bucket, or clips/ of the data lake with a -c dataLakeRead=true deploy
    [ -z "${CLIPS:-}" ] || [ -z "${CLIP_S3:-}" ] || die "set only one of CLIP_S3 and CLIPS"
    CLIP_LIST="${CLIPS:-${CLIP_S3:-}}"
    if [ -n "${SCENARIO_RUN:-}" ]; then
      [ -z "$CLIP_LIST" ] || die "SCENARIO_RUN is the one input: no CLIPS / CLIP_S3"
      "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" params transfer "$BUCKET" >/dev/null \
        || die "fix the parameters above"
      check_scenario_run transfer
      NCLIP=1
    else
      [ -z "${SCENARIO_CONTROL:-}" ] || die "SCENARIO_CONTROL needs SCENARIO_RUN ($CLI launch transfer --scenario-run …)"
      if [ -z "$CLIP_LIST" ]; then
        K=$(aws s3 ls "s3://$BUCKET/clips/" --recursive 2>/dev/null | awk '/\.mp4$/ {print $4; exit}')
        if [ -n "$K" ]; then
          CLIP_LIST="s3://$BUCKET/$K"
        elif [ -n "$LAKE_BUCKET" ]; then
          K=$(aws s3 ls "s3://$LAKE_BUCKET/clips/" --recursive 2>/dev/null | awk '/\.mp4$/ {print $4; exit}')
          [ -n "$K" ] || die "no clips in s3://$BUCKET/clips/ or s3://$LAKE_BUCKET/clips/"
          CLIP_LIST="s3://$LAKE_BUCKET/$K"
        else
          die "no clips in s3://$BUCKET/clips/ — run: $CLI data sync-clips (or deploy with [storage] data_lake_read = true or [storage.replica] enabled = true in pai.toml)"
        fi
      fi
      # A duplicate URI counts once (the runner's rule)
      UNIQ=$(printf '%s\n' "$CLIP_LIST" | "${PYTHON:-python3}" -I "$SPEC_PY" clip-ids | cut -f1) || die "cannot parse CLIPS"
      NCLIP=0
      while read -r C; do
        [ -n "$C" ] || continue
        [[ "$C" == "s3://$BUCKET/"* ]] || { [ -n "$LAKE_BUCKET" ] && [[ "$C" == "s3://$LAKE_BUCKET/clips/"* ]]; } \
          || die "$C must be in the artifacts bucket s3://$BUCKET/${LAKE_BUCKET:+ or under s3://$LAKE_BUCKET/clips/} (the GPU role cannot read other locations; [storage] data_lake_read = true in pai.toml adds the data lake clips/)"
        aws s3 ls "$C" >/dev/null 2>&1 < /dev/null || die "$C not found"
        NCLIP=$((NCLIP + 1))
      done <<< "$UNIQ"
      [ "$NCLIP" -gt 0 ] || die "no input clips"
      CLIP_LIST="$UNIQ"
    fi
    # The sample limit per instance bounds the loss after a Spot interruption and the billing guard length.
    NSAMP=$((NCLIP * NPRE))
    [ "$NSAMP" -le "${MAX_SAMPLES:-24}" ] \
      || die "$NCLIP clip(s) x $NPRE preset(s) = $NSAMP samples on one instance (max ${MAX_SAMPLES:-24}); use $CLI launch transfer --clips-prefix"
    # Minutes: one sample = inference 100 + setup 70; a model reload of 10 for each further preset. The quality gate
    # time counts also with QUALITY_GATE=0: the guard is a cap. User data, runner and follow each add 10.
    LEN_MIN=0
    if [ -z "${SCENARIO_RUN:-}" ]; then
      LEN_MIN=$("${PYTHON:-python3}" -I "$SCRIPTS_DIR/transfer_ncore/ncore_plan.py" length-min --seconds "${CLIPS_SECONDS:-}") \
        || die "invalid CLIPS_SECONDS"
    fi
    INFER_MIN=$(( 100 + (NSAMP - 1) * ${MIN_PER_SAMPLE:-20} + (NPRE - 1) * 10 + NSAMP * LEN_MIN + GUARD_EXTRA_MIN ))
    QG_MIN=15 QG_MIN_PER_VIDEO=2   # as ncore_plan.py
    GUARD_MIN=$(( INFER_MIN + 70 + QG_MIN + QG_MIN_PER_VIDEO * NSAMP ))
    UD_GUARD_MIN=$(( GUARD_MIN + 10 ))
    WAIT_MIN=$(( UD_GUARD_MIN + 10 ))
    echo "input clips: $NCLIP  presets: $PRESET  samples: $NSAMP  (guard ${UD_GUARD_MIN}m)"
    [ "$NCLIP" -eq 1 ] && [ -n "$CLIP_LIST" ] && echo "input clip: $CLIP_LIST"
    [ -n "${SCENARIO_RUN:-}" ] || echo "scene: ${CLIPS_SECONDS:-the default length}${CLIPS_SECONDS:+ s} around each clip of the data lake, inside its drive (a clip with a window that long or longer, and any other key, as it is; run.json clips_window)"
    [ -z "${SCENARIO_RUN:-}" ] || echo "scenario: controls ${SCENARIO_CONTROL:-both}, prompt $([ -n "${PROMPT_TEXT:-}" ] \
      && echo "PROMPT_TEXT" || echo "the scenario's description and look (requested, not measured)")"
  fi
fi

# RESERVATION: one try in that capacity reservation, with its type and AZ, no Spot and no wait for capacity (the
# runner Lambda's rules). The pai.toml default steps aside when the caller gives types.
pai_reservation || exit 1
MARKETS="spot on-demand" RES_ARGS=()
if [ -n "$RES_ID" ] && [ -n "$TYPES_SET" ]; then
  pai_reservation_off "TYPES is given" || die "--reservation sets the instance type (the reservation's): give no --types"
fi
if [ -n "$RES_ID" ]; then
  pai_reservation_check "$JOB" - "$WAIT_MIN" "$SNAZ" || exit 1
  TYPES="$RES_TYPE" MARKETS="$RES_MARKET"
  SNAZ=$(awk -v az="$RES_AZ" '$2 == az' <<<"$SNAZ")
  RES_ARGS=(--capacity-reservation-specification "CapacityReservationTarget={CapacityReservationId=$RES_ID}")
fi

# Double-launch guard
RUNNING=$(aws ec2 describe-instances \
  --filters "Name=tag:aws:ec2launchtemplate:id,Values=$LT" \
            "Name=instance-state-name,Values=pending,running" \
  --query "Reservations[].Instances[].InstanceId" --output text) \
  || die "cannot list the instances of $LT for the double-launch guard (check the credentials and the region)"
if [ -n "$RUNNING" ] && [ "${FORCE:-0}" != 1 ]; then
  die "instance(s) from $LT already running: $RUNNING (wait for them, or FORCE=1)"
fi

echo "job=$JOB region=$REGION bucket=$BUCKET lt=$LT (gpu regions: $GPU_REGION_LIST)"
echo "subnets: $(echo $SNAZ | tr "\n" " ")"

# --- user data ------------------------------------------------------------------------------------
UD_ARGS=()
# Each job's user data replaces the launch template's default. An empty or unset value gets the runner's default.
if [ "$JOB" = transfer ] || [ "$JOB" = transfer-mv ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'CL=%q\n' "$CLIP_LIST"
    printf 'PR=%q\n' "$PRESET"
    printf 'GM=%q\n' "$GUARD_MIN"
    printf 'IM=%q\n' "$INFER_MIN"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'GD=%q\n' "${GUIDANCE:-}"
    printf 'SD=%q\n' "${SEED:-}"
    printf 'NS=%q\n' "${NUM_STEPS:-}"
    printf 'OG=%q\n' "${OFFLOAD_GUARDRAIL:-0}"
    printf 'PT=%q\n' "${PROMPT_TEXT:-}"
    printf 'NCE=(' ; for v in INPUT CLIP_ID NCORE_S3 NCORE_CAMERA NCORE_SECONDS NCORE_START_S NCORE_CONTROL \
        NCORE_LIDAR NCORE_OUT QUALITY_GATE \
        KEEP_CLASSES MV_VIEWS MV_CHUNKS MV_CONTROL MV_CONTROL_S3 MV_CONTROL_WEIGHT HF_DATASET_REV SCENARIO_RUN SCENARIO_CONTROL \
        PRESET_FILES CLIPS_SECONDS; do
      [ -n "${!v:-}" ] && printf '%q ' "$v=${!v}"
    done
    [ "$JOB" = transfer-mv ] && printf '%q ' "MULTIVIEW=1"
    echo ')'
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_transfer.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_transfer.sh" /opt/run_transfer.sh || { shutdown -h +2; exit 1; }
# An empty value uses the runner's default (pass only set values).
ARGS=(BUCKET="$B" CLIPS="$CL" PRESET="$PR" GUARD_MIN="$GM" INFER_MIN="$IM" UD_GUARD_MIN="$UGM" OFFLOAD_GUARDRAIL="$OG" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION")
[ -n "$GD" ] && ARGS+=(GUIDANCE="$GD"); [ -n "$SD" ] && ARGS+=(SEED="$SD"); [ -n "$NS" ] && ARGS+=(NUM_STEPS="$NS")
[ -n "$PT" ] && ARGS+=(PROMPT_TEXT="$PT")
ARGS+=(${NCE[@]+"${NCE[@]}"})
setsid nohup env "${ARGS[@]}" bash /opt/run_transfer.sh > /var/log/transfer.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = alpasim ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'DRV=%q\n' "$DRIVER"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'AGR=%q\n' "${ALPAGYM_RUN:-}"
    printf 'SIDS=%q\n' "${SCENE_IDS:-}"
    printf 'STE=%q\n' "${SUITE:-}"
    printf 'SUU=%q\n' "${SCENE_UUID:-}"
    printf 'SSHA=%q\n' "${SCENE_SHA256:-}"
    printf 'SUSDZ=%q\n' "${SCENE_USDZ:-}"
    printf 'TAR=%q\n' "${TRANSFER_AUTO_RUN:-}"
    printf 'SMAP=%q\n' "${SCENE_MAP:-}"
    printf 'SOU=%q\n' "${START_OFFSET_US:-}"
    printf 'SSU=%q\n' "${SCENE_START_US:-}"
    printf 'GRD=%q\n' "${GROUND:-}"
    printf 'FCAM=%q\n' "${FRONT_CAMERA:-}"
    printf 'A2RT=%q\n' "${A2E_REASONING_TOKENS:-}"
    printf 'A2CK=%q\n' "${A2E_CHECKPOINT_RUN:-}"
    printf 'A2RM=%q\n' "${A2ER_MODE:-}"
    printf 'A2RI=%q\n' "${A2ER_INSTRUCTION:-}"
    printf 'WEX=%q\n' "${WIZ_EXTRA:-}"
    printf 'DCK=%q\n' "${DRIVER_CKPT_S3:-}"
    printf 'HMZ=%q\n' "${HARMONIZER:-0}"
    printf 'RSO=%q\n' "${REASONING_OVERLAY:-0}"
    printf 'PDM=%q\n' "${PLANNER_DELAY_MS:-0}"
    printf 'KST=%q\n' "${KEEP_STEPS:-0}"
    printf 'CPD=%q\n' "${CPU_DECODE:-0}"
    printf 'TRF=%q\n' "${TRAFFIC:-replay}"
    printf 'REQ=%q\n' "${REQUIREMENT:-}"
    printf 'EGM=%q\n' "${EGO:-closed}"
    printf 'RND=%q\n' "${RENDERER:-nurec}"
    printf 'ATN=%q\n' "${ATTENTION:-}"
    printf 'DCGMX=%q\n' "${ALPASIM_DCGM_EXPORTER:-0}"
    printf 'OSC=%q\n' "${OPENSCENARIO:-}"
    printf 'OSCT=%q\n' "${OPENSCENARIO_TRACKS:-}"
    printf 'SE=%q\n' "${SCENE_EDIT:-0}"
    printf 'SESW=%q\n' "${ASSET_SWAP:-}"
    printf 'SEEX=%q\n' "${EXCLUDE_OBJECTS:-}"
    printf 'SENT=%q\n' "${NAV_TEXT:-}"
    printf 'SESC=%q\n' "${ASSET_SWAP_SCALE:-}"
    printf 'DPL=%q\n' "${DRIVER_PLUGIN:-}"
    printf 'DPS=%q\n' "${DRIVER_PLUGIN_SHA256:-}"
    printf 'DPRS=%q\n' "${DRIVER_PLUGIN_REQUIREMENTS_SHA256:-}"
    printf 'DWT=%q\n' "${DRIVER_WEIGHTS:-}"
    printf 'DWS=%q\n' "${DRIVER_WEIGHTS_SHA256:-}"
    printf 'DDT=%q\n' "${DRIVER_DATA:-}"
    printf 'DDS=%q\n' "${DRIVER_DATA_SHA256:-}"
    # The runner records the request; attempt_ud exports the overrides (HARNESS_ENV)
    printf 'HNS=%q\n' "${HARNESS:-}"
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_alpasim.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_alpasim.sh" /opt/run_alpasim.sh || { shutdown -h +2; exit 1; }
setsid nohup env BUCKET="$B" UD_GUARD_MIN="$UGM" DRIVER="$DRV" ALPAGYM_RUN="$AGR" SCENE_IDS="$SIDS" SUITE="$STE" SCENE_UUID="$SUU" SCENE_SHA256="$SSHA" SCENE_USDZ="$SUSDZ" \
  TRANSFER_AUTO_RUN="$TAR" SCENE_MAP="$SMAP" START_OFFSET_US="$SOU" SCENE_START_US="$SSU" GROUND="$GRD" FRONT_CAMERA="$FCAM" A2E_REASONING_TOKENS="$A2RT" A2E_CHECKPOINT_RUN="$A2CK" A2ER_MODE="$A2RM" A2ER_INSTRUCTION="$A2RI" WIZ_EXTRA="$WEX" HARMONIZER="$HMZ" REASONING_OVERLAY="$RSO" PLANNER_DELAY_MS="$PDM" KEEP_STEPS="$KST" CPU_DECODE="$CPD" TRAFFIC="$TRF" REQUIREMENT="$REQ" EGO="$EGM" RENDERER="$RND" ATTENTION="$ATN" ALPASIM_DCGM_EXPORTER="$DCGMX" SCENE_EDIT="$SE" ASSET_SWAP="$SESW" EXCLUDE_OBJECTS="$SEEX" \
  NAV_TEXT="$SENT" ASSET_SWAP_SCALE="$SESC" DRIVER_PLUGIN="$DPL" DRIVER_PLUGIN_SHA256="$DPS" \
  DRIVER_PLUGIN_REQUIREMENTS_SHA256="$DPRS" DRIVER_WEIGHTS="$DWT" DRIVER_WEIGHTS_SHA256="$DWS" \
  DRIVER_DATA="$DDT" DRIVER_DATA_SHA256="$DDS" DRIVER_CKPT_S3="$DCK" OPENSCENARIO="$OSC" OPENSCENARIO_TRACKS="$OSCT" \
  HARNESS="$HNS" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_alpasim.sh > /var/log/alpasim.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = nurec ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'CID=%q\n' "${CLIP_ID:-}"
    printf 'CAMS=%q\n' "${CAMERAS:-}"
    printf 'EP=%q\n' "${EPOCHS:-}"
    printf 'DS3=%q\n' "${DATASET_S3:-}"
    printf 'LID=%q\n' "${LIDAR:-}"
    printf 'AUXA=%q\n' "${AUX_ARGS:-}"
    printf 'CFG=%q\n' "${NRE_CONFIG:-}"
    printf 'OVR=%q\n' "${NRE_OVERRIDES:-}"
    printf 'AUXS=%q\n' "${AUX_S3:-}"
    printf 'AUXR=%q\n' "${AUX_REUSE:-}"
    printf 'INR=%q\n' "${INSTANT_NUREC:-}"
    printf 'INRM=%q\n' "${INSTANT_NUREC_MODEL:-}"
    printf 'HV=%q\n' "${HARVEST:-}"
    printf 'HVN=%q\n' "${HARVEST_MAX_SAMPLES:-}"
    printf 'HVT=%q\n' "${HARVEST_TIMEOUT:-}"
    printf 'HVC=%q\n' "${HARVEST_CAMERAS:-}"
    printf 'HVK=%q\n' "${HARVEST_TRACKS:-}"
    printf 'NRN=%q\n' "${NUREC_RUN:-}"
    printf 'RSM=%q\n' "${RESUME:-}"
    printf 'RSC=%q\n' "${RESUME_CKPT:-}"
    printf 'RSF=%q\n' "${RESUME_FROM:-}"
    printf 'HDR=%q\n' "${HF_DATASET_REV:-}"
    printf 'ALR=%q\n' "${AUTOLABEL_RUN:-}"
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_nurec.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_nurec.sh" /opt/run_nurec.sh || { shutdown -h +2; exit 1; }
# An empty value uses the runner's default. Pass only set values: an empty string in env turns the default off.
ARGS=(BUCKET="$B" UD_GUARD_MIN="$UGM" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" HOME=/root)
[ -n "$CID" ] && ARGS+=(CLIP_ID="$CID"); [ -n "$CAMS" ] && ARGS+=(CAMERAS="$CAMS"); [ -n "$EP" ] && ARGS+=(EPOCHS="$EP")
[ -n "$DS3" ] && ARGS+=(DATASET_S3="$DS3"); [ -n "$LID" ] && ARGS+=(LIDAR="$LID"); [ -n "$AUXA" ] && ARGS+=(AUX_ARGS="$AUXA")
[ -n "$CFG" ] && ARGS+=(NRE_CONFIG="$CFG"); [ -n "$OVR" ] && ARGS+=(NRE_OVERRIDES="$OVR"); [ -n "$AUXS" ] && ARGS+=(AUX_S3="$AUXS")
[ -n "$AUXR" ] && ARGS+=(AUX_REUSE="$AUXR")
[ -n "$INR" ] && ARGS+=(INSTANT_NUREC="$INR"); [ -n "$INRM" ] && ARGS+=(INSTANT_NUREC_MODEL="$INRM"); [ -n "$HV" ] && ARGS+=(HARVEST="$HV")
[ -n "$HVN" ] && ARGS+=(HARVEST_MAX_SAMPLES="$HVN"); [ -n "$HVT" ] && ARGS+=(HARVEST_TIMEOUT="$HVT")
[ -n "$HVC" ] && ARGS+=(HARVEST_CAMERAS="$HVC"); [ -n "$HVK" ] && ARGS+=(HARVEST_TRACKS="$HVK")
[ -n "$NRN" ] && ARGS+=(NUREC_RUN="$NRN")
[ -n "$RSM" ] && ARGS+=(RESUME="$RSM"); [ -n "$RSC" ] && ARGS+=(RESUME_CKPT="$RSC"); [ -n "$RSF" ] && ARGS+=(RESUME_FROM="$RSF")
[ -n "$HDR" ] && ARGS+=(HF_DATASET_REV="$HDR")
[ -n "$ALR" ] && ARGS+=(AUTOLABEL_RUN="$ALR")
setsid nohup env "${ARGS[@]}" bash /opt/run_nurec.sh > /var/log/nurec.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = nurec-render ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'SA=%q\n' "$SECRET_ARN"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=()\n'
    for v in NUREC_RUN SCENE_USDZ RIG_JSON HARMONIZE; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_nurec_render.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_nurec_render.sh" /opt/run_nurec_render.sh || { shutdown -h +2; exit 1; }
setsid nohup env BUCKET="$B" SECRET_ARN="$SA" UD_GUARD_MIN="$UGM" HOME=/root ${ARGS[@]+"${ARGS[@]}"} AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" \
  bash /opt/run_nurec_render.sh > /var/log/nurec-render.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = nurec-serve ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=()\n'
    for v in NUREC_RUN NUREC_RUNS IDLE_MINUTES HOURS; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_nurec_serve.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_nurec_serve.sh" /opt/run_nurec_serve.sh || { shutdown -h +2; exit 1; }
setsid nohup env BUCKET="$B" UD_GUARD_MIN="$UGM" HOME=/root ${ARGS[@]+"${ARGS[@]}"} AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" \
  bash /opt/run_nurec_serve.sh > /var/log/nurec-serve.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = alpagym ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'SA=%q\n' "$SECRET_ARN"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'SIDS=%q\n' "${SCENE_IDS:-}"
    printf 'ST=%q\n' "${STEPS:-}"
    printf 'EXP=%q\n' "${EXPERIMENT:-}"
    printf 'USDZ=%q\n' "${LOCAL_USDZ_DIR:-}"
    printf 'NRR=%q\n' "${NUREC_RUN:-}"
    printf 'SMAP=%q\n' "${SCENE_MAP:-}"
    printf 'DCGMX=%q\n' "${ALPASIM_DCGM_EXPORTER:-0}"
    printf 'RSC=%q\n' "${RESUME_CKPT:-}"
    printf 'RSF=%q\n' "${RESUME_FROM:-}"
    printf 'NRS=%q\n' "${NUREC_RUNS:-}"
    printf 'RWD=%q\n' "${REWARD:-}"
    printf 'RWF=%q\n' "${REWARD_FILE:-}"
    printf 'RWS=%q\n' "${REWARD_FILE_SHA256:-}"
    printf 'GOV=%q\n' "${ALPAGYM_OVERRIDES:-}"
    printf 'IGR=%q\n' "${INIT_ALPAGYM_RUN:-}"
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_alpagym.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_alpagym.sh" /opt/run_alpagym.sh || { shutdown -h +2; exit 1; }
# An empty value uses the runner's default (pass only set values).
ARGS=(BUCKET="$B" SECRET_ARN="$SA" UD_GUARD_MIN="$UGM" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" HOME=/root)
[ -n "$SIDS" ] && ARGS+=(SCENE_IDS="$SIDS"); [ -n "$ST" ] && ARGS+=(STEPS="$ST")
[ -n "$EXP" ] && ARGS+=(EXPERIMENT="$EXP"); [ -n "$USDZ" ] && ARGS+=(LOCAL_USDZ_DIR="$USDZ")
[ -n "$NRR" ] && ARGS+=(NUREC_RUN="$NRR")   # a NuRec scene of this pipeline (the runner finds the USDZ)
[ -n "$SMAP" ] && ARGS+=(SCENE_MAP="$SMAP")   # the map of that scene
[ "$DCGMX" = 1 ] && ARGS+=(ALPASIM_DCGM_EXPORTER=1)   # only after a check of the DCGM terms
[ -n "$RSC" ] && ARGS+=(RESUME_CKPT="$RSC"); [ -n "$RSF" ] && ARGS+=(RESUME_FROM="$RSF")   # Spot resume
[ -n "$NRS" ] && ARGS+=(NUREC_RUNS="$NRS")   # many NuRec scenes of this pipeline
[ -n "$RWD" ] && ARGS+=(REWARD="$RWD"); [ -n "$RWF" ] && ARGS+=(REWARD_FILE="$RWF")   # the reward
[ -n "$RWS" ] && ARGS+=(REWARD_FILE_SHA256="$RWS"); [ -n "$GOV" ] && ARGS+=(ALPAGYM_OVERRIDES="$GOV")
[ -n "$IGR" ] && ARGS+=(INIT_ALPAGYM_RUN="$IGR")   # the starting weights
setsid nohup env "${ARGS[@]}" bash /opt/run_alpagym.sh > /var/log/alpagym.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = alpasim-env ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=()\n'
    for v in NUREC_RUNS SCENE_MAP CAMERAS REWARD_FILE REWARD_FILE_SHA256 IDLE_MINUTES MAX_EPISODES; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_alpasim_env.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_alpasim_env.sh" /opt/run_alpasim_env.sh || { shutdown -h +2; exit 1; }
setsid nohup env BUCKET="$B" UD_GUARD_MIN="$UGM" ${ARGS[@]+"${ARGS[@]}"} AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" \
  bash /opt/run_alpasim_env.sh > /var/log/alpasim-env.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = curate ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'SA=%q\n' "$SECRET_ARN"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'CP=%q\n' "$CURATE_PREFIX"
    printf 'SPL=%q\n' "${SPLIT_ALGO:-}"
    printf 'EMB=%q\n' "${EMBED_ALGO:-}"
    printf 'CAPA=%q\n' "${CAPTION_ALGO:-}"
    printf 'CAP=%q\n' "${CAPTION:-}"
    printf 'LIM=%q\n' "${LIMIT:-}"
    printf 'MOD=%q\n' "${CURATE_MODELS:-}"
    printf 'XARGS=%q\n' "${CURATE_ARGS:-}"
    printf 'REF=%q\n' "${CURATOR_REF:-}"
    printf 'CB=%q\n' "${CLIPS_BUCKET:-}"
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_curate.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_curate.sh" /opt/run_curate.sh || { shutdown -h +2; exit 1; }
# An empty value uses the runner's default (pass only set values).
ARGS=(BUCKET="$B" SECRET_ARN="$SA" UD_GUARD_MIN="$UGM" CLIPS_PREFIX="$CP" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" HOME=/root)
[ -n "$SPL" ] && ARGS+=(SPLIT_ALGO="$SPL"); [ -n "$EMB" ] && ARGS+=(EMBED_ALGO="$EMB"); [ -n "$CAPA" ] && ARGS+=(CAPTION_ALGO="$CAPA")
[ -n "$CAP" ] && ARGS+=(CAPTION="$CAP"); [ -n "$LIM" ] && ARGS+=(LIMIT="$LIM"); [ -n "$MOD" ] && ARGS+=(CURATE_MODELS="$MOD")
[ -n "$XARGS" ] && ARGS+=(CURATE_ARGS="$XARGS"); [ -n "$REF" ] && ARGS+=(CURATOR_REF="$REF")
[ -n "$CB" ] && ARGS+=(CLIPS_BUCKET="$CB")
setsid nohup env "${ARGS[@]}" bash /opt/run_curate.sh > /var/log/curate.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = autolabel ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root UD_GUARD_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN"
    for v in CLIP_ID DATASET_S3 POINTS_S3 CHECKPOINT_S3 CHECKPOINT_SHA256 MODEL_CONFIG_S3 LIDAR_ID SCORE_THRESH \
             FRAME_STEP MAX_FRAMES MIN_TRACK_LEN CLASS_MAP POINT_DIMS FRAME_ID INTENSITY_SCALE INPUT_Z_OFFSET ALLOW_PICKLE \
             ALLOW_UNPINNED HF_REVISION OPENPCDET_BUILD_CACHE; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_autolabel.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_autolabel.sh" /opt/run_autolabel.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_autolabel.sh > /var/log/autolabel.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = annotation ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root UD_GUARD_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN"
    for v in AUTOLABEL_RUN CLIP_ID DATASET_S3 CAMERAS SOURCE MIN_SCORE FRAME_STEP MAX_FRAMES \
             FPS ALLOW_UNPINNED HF_REVISION; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_annotation.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_annotation.sh" /opt/run_annotation.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_annotation.sh > /var/log/annotation.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = autolabel-train ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root UD_GUARD_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN"
    for v in TRAIN_CLIPS EVAL_CLIPS DATASET_S3 LABELS_S3 CHECKPOINT_S3 CHECKPOINT_SHA256 MODEL_CONFIG_S3 LIDAR_ID EPOCHS BATCH_SIZE \
             LR FRAME_STEP MAX_FRAMES EVAL_MAX_FRAMES TRAIN_CLASS_MAP POINTS_MODE INTENSITY_SCALE WORKERS ALLOW_PICKLE \
             ALLOW_UNPINNED HF_REVISION OPENPCDET_BUILD_CACHE RESUME RESUME_FROM; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_autolabel_train.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_autolabel_train.sh" /opt/run_autolabel_train.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_autolabel_train.sh > /var/log/autolabel-train.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = cosmos3-wsm ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root MODE=wsm UD_GUARD_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN"
    for v in CLIP_ID SCENARIO_RUN NCORE_S3 SCENE_MAP HF_DATASET_REV NCORE_START_S MV_VIEWS WSM_V3; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_cosmos3.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_cosmos3.sh" /opt/run_cosmos3.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_cosmos3.sh > /var/log/cosmos3-wsm.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = cosmos3 ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root MODE=predict UD_GUARD_MIN=%q GUARD_EXTRA_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN" "$GUARD_EXTRA_MIN"
    for v in CLIPS CLIP_ID NCORE_S3 HF_DATASET_REV NCORE_CAMERA CONTEXT_END_S PRESET SEED NUM_STEPS GUIDANCE \
             OFFLOAD_GUARDRAIL QUALITY_GATE NEGATIVE_PROMPT_S3; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_cosmos3.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_cosmos3.sh" /opt/run_cosmos3.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_cosmos3.sh > /var/log/cosmos3.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = cosmos3-auto ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root MODE=auto UD_GUARD_MIN=%q GUARD_EXTRA_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN" "$GUARD_EXTRA_MIN"
    for v in WSM_RUN CAPTIONS_S3 PRESET SEED GUIDANCE OFFLOAD_GUARDRAIL LIDAR_OUT NEGATIVE_PROMPT_S3; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_cosmos3.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_cosmos3.sh" /opt/run_cosmos3.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_cosmos3.sh > /var/log/cosmos3-auto.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = cosmos3-transfer ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root MODE=transfer UD_GUARD_MIN=%q GUARD_EXTRA_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN" "$GUARD_EXTRA_MIN"
    for v in CLIPS PRESET GUIDANCE SEED NUM_STEPS OFFLOAD_GUARDRAIL PROMPT_TEXT INPUT CLIP_ID NCORE_S3 NCORE_CAMERA \
             NCORE_SECONDS NCORE_START_S NCORE_CONTROL NCORE_LIDAR HF_DATASET_REV QUALITY_GATE NCORE_OUT; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_cosmos3.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_cosmos3.sh" /opt/run_cosmos3.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_cosmos3.sh > /var/log/cosmos3-transfer.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = cosmos3-caption ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root MODE=caption UD_GUARD_MIN=%q GUARD_EXTRA_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN" "$GUARD_EXTRA_MIN"
    for v in CLIPS_PREFIX CAMERA MAX_CLIPS OFFLOAD_GUARDRAIL; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_cosmos3.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_cosmos3.sh" /opt/run_cosmos3.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_cosmos3.sh > /var/log/cosmos3-caption.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi

if [ "$JOB" = rollout-judge ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root UD_GUARD_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN"
    for v in SOURCE_RUN VOTES MILESTONES ORDER_CHECK REUSE MAX_ROLLOUTS; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_rollout_judge.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_rollout_judge.sh" /opt/run_rollout_judge.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_rollout_judge.sh > /var/log/rollout-judge.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi
if [ "$JOB" = alpamayo-export ]; then
  UD=$(mktemp)
  trap 'rm -f "$UD"' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\n' "$BUCKET"
    printf 'UGM=%q\n' "$UD_GUARD_MIN"
    printf 'ARGS=(BUCKET=%q HOME=/root UD_GUARD_MIN=%q)\n' "$BUCKET" "$UD_GUARD_MIN"
    for v in ALPAMAYO_CHECKPOINT ALPAMAYO_CHECKPOINT_SHA256 EVAL_CLIPS HF_DATASET_REV SEED WRITE_PLUGIN; do
      [ -n "${!v:-}" ] && printf 'ARGS+=(%q)\n' "$v=${!v}"
    done
    cat <<'EOF'
set -uo pipefail
shutdown -h +"$UGM"   # billing guard (the trap of run_alpamayo_export.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/run_alpamayo_export.sh" /opt/run_alpamayo_export.sh || { shutdown -h +2; exit 1; }
setsid nohup env "${ARGS[@]}" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_alpamayo_export.sh > /var/log/alpamayo-export.launch.log 2>&1 &
EOF
  } > "$UD"
  UD_ARGS=(--user-data "file://$UD")
fi
# The NVMe instance-store step goes right after each billing guard, as in Step Functions.
if [ ${#UD_ARGS[@]} -gt 0 ]; then pai_instance_store_ud "$UD" || die "user data: the instance-store step (above)"; fi

# --- Cost allocation tags (instance, volume, Spot request) ---
# run-instances sets all keys: Component is the job name, not the launch template's stack name (docs/cost-model.md).
case "$JOB" in
  transfer|transfer-mv|cosmos3|cosmos3-wsm|cosmos3-auto|cosmos3-caption|cosmos3-transfer) STAGE=5 ;;
  nurec|nurec-render|nurec-serve) STAGE=6 ;;
  alpagym|alpamayo-export) STAGE=7 ;;
  alpasim|alpasim-env|rollout-judge)  STAGE=8 ;;
  curate|autolabel|annotation|autolabel-train) STAGE=3 ;;
esac
# --run-tag is the run's label (the register record's label, the RunLabel tag); the RunId tag is the run ID.
pai_run_label
# The stage machines' capacity backoff, read before the run ID so that a failed read allocates nothing
read -ra BACKOFF <<< "$("${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" capacity-backoff)"
[ "${#BACKOFF[@]}" -gt 0 ] || die "no capacity schedule (stacks/sfn_runner/stages.py capacity-backoff): nothing launched"

# --- Before billing (runners only, not in the plan): the stage's HF token, NGC key and GPU subnets' network ---
# RENDERER=omnidreams and sim-auto read NVIDIA scenes (by default the preset's) with the driver set above: the check
# gets both and the renderer (stages.py HF_REPOS_SOME_INPUTS; a route b scene's default renderer is not exported),
# so that a missing licence of the default driver, the scenes or the guardrail stops here and not on the instance.
if [ "$RUNNER_JOB" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
  if [ "$JOB" = alpasim ] && [ "${RENDERER:-}" = omnidreams ]; then
    OMNI_SCENES="${SCENE_IDS:-${SUITE:-preset}}"; [ -z "${NUREC_RUN:-}${SCENE_USDZ:-}${TRANSFER_AUTO_RUN:-}" ] || OMNI_SCENES=""
    RENDERER=omnidreams DRIVER="${DRIVER:-}" SCENE_IDS="$OMNI_SCENES" pai_launch_check "$CLI launch $JOB" "$JOB" || exit 1
  elif [ "$JOB" = alpasim ] && [ "${RENDERER:-}" = sim-auto ]; then   # with the same defaults as omnidreams
    SIM_SCENES="${SCENE_IDS:-${SUITE:-preset}}"; [ -z "${NUREC_RUN:-}${SCENE_USDZ:-}${TRANSFER_AUTO_RUN:-}" ] || SIM_SCENES=""
    RENDERER=sim-auto DRIVER="${DRIVER:-}" SCENE_IDS="$SIM_SCENES" pai_launch_check "$CLI launch $JOB" "$JOB" || exit 1
  else
    pai_launch_check "$CLI launch $JOB" "$JOB" || exit 1
  fi
fi

# --- The run ID, once per run: every attempt writes to the run's folder ---
# allocate checks the clock against S3 (CLOCK_SKEW_S) and writes the register and status records. A failure (also on a
# desktop without -c desktopTrigger=true) refuses the start before anything bills. The plan's ID is a preview.
catalog() { "${PYTHON:-python3}" -I "$SCRIPTS_DIR/run_catalog.py" "$@"; }
# Inputs worked out here replace the caller's values in the register record and the run's request.
WORKED=()
case "$JOB" in
  transfer|transfer-mv) [ -n "${CLIP_LIST:-}" ] && WORKED+=("CLIPS=$CLIP_LIST")
    # PRESET_FILES is set here, not exported
    [ -z "${PRESET_FILES:-}" ] || WORKED+=("PRESET=$PRESET" "PRESET_FILES=$PRESET_FILES") ;;
  curate) WORKED+=("CLIPS_PREFIX=$CURATE_PREFIX") ;;
  cosmos3-caption) WORKED+=("CLIPS_PREFIX=$CLIPS_PREFIX") ;;
esac
# run.json hashes the request (checked launch values, the stage's fixed values) into the run's identity; without it
# the run still starts (docs/orchestration.md).
RUN_REQUEST=$(env ${WORKED[@]+"${WORKED[@]}"} "${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" request "$JOB") \
  || { echo "WARNING: no run request (above): the identity in run.json will be incomplete" >&2; RUN_REQUEST=""; }
RUN=""
if [ "${DRY_RUN:-0}" != 1 ]; then
  REG_REGION="${SRC_REGION:-$REGION}"
  REG_BUCKET=$(PAI_REGION="$REG_REGION" pai_get datalake bucket) \
    || die "no PhysicalAiAutoDataLake in $REG_REGION (SRC_REGION, the data lake's region): a start needs its register record ($CLI infra deploy PhysicalAiAutoDataLake): nothing launched"
  CAT=(--params-from-env)
  for kv in ${WORKED[@]+"${WORKED[@]}"}; do CAT+=(--param "$kv"); done
  # A child of a pipeline without an execution (bin/transfer-fanout.sh)
  [ -z "${PAI_PIPELINE_ID:-}" ] || CAT+=(--pipeline-id "$PAI_PIPELINE_ID" ${PAI_PIPELINE_STEP:+--step "$PAI_PIPELINE_STEP"} \
    ${PAI_PIPELINE_ITERATION:+--iteration "$PAI_PIPELINE_ITERATION"})
  RUN=$(catalog allocate --bucket "$REG_BUCKET" --lake-region "$REG_REGION" --region "$REGION" --job "$JOB" \
    --wait-min "$WAIT_MIN" --launcher bin/run-gpu.sh --command "launch $JOB" --backend ec2 --require-register \
    ${RUN_LABEL:+--label "$RUN_LABEL"} "${CAT[@]}") || die "no run ID (above): nothing launched"
else
  RUN=$(catalog new) || die "no run ID: scripts/run_catalog.py new failed"
  echo "run ID: $RUN (a preview without a register record; the start gets its own)"
fi
[[ "$RUN" =~ ^[A-Za-z0-9_-]{1,80}$ ]] || die "scripts/run_catalog.py gave no run ID: nothing launched"   # RUN_ID_RE of stages.py
# The run's folder is in the artifacts bucket, the only one that its role writes
RB=artifacts RD="$RUNS_DIR"
# Cancels a run that no instance started, so that no list waits for it; no change once an attempt claimed it.
unstarted() {   # <reason>
  [ -n "${REG_BUCKET:-}" ] && [ "${DRY_RUN:-0}" != 1 ] || return 0
  catalog cancel-unstarted --bucket "$REG_BUCKET" --lake-region "$REG_REGION" --run "$RD/$RUN" --job "$JOB" \
    --reason "$1" >&2 || echo "WARNING: $RD/$RUN stays allocated: $CLI runs cancel $RD/$RUN closes it" >&2
}
RUN_PREFIX=$(. "$SCRIPTS_DIR/run_paths.sh" && pai_run_dir "$RB" "$RD" "$RUN") \
  || { unstarted "never started: no run folder"; die "no run folder for $RUN (above): nothing launched"; }
RUN_TAG="$RUN"
pai_cost_tags "$PAI_PROJECT" "$STAGE" "$JOB" "$RUN_TAG" "$LT" "${RUN_LABEL:-}" \
  || { unstarted "never started: invalid cost-allocation tag value"; die "invalid cost-allocation tag value"; }
# --preset-file: a private copy of each checked file goes to the run's presets/ once (a relaunch reuses it), and the
# runner takes only these keys, by the checked sha256. Class none: a preset holds prompts and settings, no PII.
if [ -n "$PF_LINES" ] && [ "${DRY_RUN:-0}" = 1 ]; then
  while IFS=$'\t' read -r n sha p; do
    echo "[dry-run] preset file $n (sha256 $sha) $p -> s3://$BUCKET/${RUN_PREFIX}presets/$n.json, at the start (scripts/s3_put.py, before the launch)"
  done <<< "$PF_LINES"
elif [ -n "$PF_LINES" ]; then
  PF_TMP=$(mktemp -d "${TMPDIR:-/tmp}/pai-presets.XXXXXX") \
    || { unstarted "never started: no folder for the preset files"; die "no temporary folder for the preset files: nothing launched"; }
  PF_COPY=$("${PYTHON:-python3}" -I "$SPEC_PY" preset-files --copy-to "$PF_TMP" "${PF_PATHS[@]}") \
    && [ "$(cut -f1,2 <<< "$PF_COPY")" = "$(cut -f1,2 <<< "$PF_LINES")" ] \
    || { rm -rf "$PF_TMP"; unstarted "never started: a preset file changed after its check"; die "a preset file changed after its check (above): launch again"; }
  while IFS=$'\t' read -r n _ p; do
    "${PYTHON:-python3}" -I "$SCRIPTS_DIR/s3_put.py" cp "$p" "s3://$BUCKET/${RUN_PREFIX}presets/$n.json" --pii none \
      --run "$RUN" --content-type application/json \
      || { rm -rf "$PF_TMP"; unstarted "never started: the preset files were not uploaded"; die "preset file $n was not uploaded (above; it takes the operator's credentials, the desktop's role writes no run folder): nothing launched"; }
    echo "preset file $n: s3://$BUCKET/${RUN_PREFIX}presets/$n.json"
  done <<< "$PF_COPY"
  rm -rf "$PF_TMP"
fi
# The run's exports go right after the shebang: the runners read them first, and the setsid … env lines inherit them.
UD_BASE=$(cat "${UD:-/dev/null}")
attempt_ud() {   # <attempt>
  { printf '%s\n' "${UD_BASE%%$'\n'*}"; printf 'export RUN_ID=%q RUN_ATTEMPT=%q\n' "$RUN" "$1"
    printf 'export RUN_REQUEST=%q\n' "$RUN_REQUEST"
    [ "${#HARNESS_ENV[@]}" = 0 ] || printf 'export %q\n' "${HARNESS_ENV[@]}"
    printf '%s\n' "${UD_BASE#*$'\n'}"; } > "$UD"
}
[ -z "$UD_BASE" ] || attempt_ud 1

# --- 2. Try Spot, then On-Demand ---
# Only a sweep with capacity errors waits and sweeps again (BACKOFF), as the stage machines do. Nothing bills meanwhile.
DRY=(); [ "${DRY_RUN:-0}" = 1 ] && DRY=(--dry-run)
[ "${DRY_RUN:-0}" != 1 ] || echo "capacity: a sweep without capacity waits and sweeps again after ${BACKOFF[*]} s (stages.py CAPACITY_BACKOFF_S)"
capacity_wait() {   # <seconds> <retry>: Ctrl-C or a hangup closes the allocated run
  local old
  old=$(trap -p INT)
  echo "no capacity: next sweep in $1 s (attempt $2 of ${#BACKOFF[@]}); Ctrl-C stops, nothing is billed while it waits"
  trap 'echo; unstarted "never started: stopped while it waited for capacity"; echo "ERROR: stopped while it waited for capacity for: $TYPES" >&2; exit 130' INT TERM HUP
  sleep "$1"
  trap - TERM HUP
  if [ -n "$old" ]; then eval "$old"; else trap - INT; fi
}
launch() {
  local retry=0
  while :; do
    # 60 s allow for clock skew. Only files written after T0 belong to this attempt (fresh).
    T0=$(( $(date +%s) - 60 ))
    pai_launch_first "$MARKETS" "$TYPES" "$SNAZ" "$(pai_offerings "$TYPES")" "$LT" -- \
      ${DRY[@]+"${DRY[@]}"} ${UD_ARGS[@]+"${UD_ARGS[@]}"} ${RES_ARGS[@]+"${RES_ARGS[@]}"} && return 0
    # A full reservation does not wait: the operator decides (stages.py RESERVATION_OUTSIDE)
    if [ -n "$RES_ID" ]; then
      unstarted "never started: reservation $RES_ID took no instance"
      die "reservation $RES_ID took no instance (last error: $LAST_ERR). To run without it (Spot, then On-Demand, in every AZ), give --reservation none. WARNING: an unused reservation still bills"
    fi
    # No try reached EC2 (no type offered in these AZs: LAST_ERR is empty), the plan, or the last retry: stop
    [ -n "$LAST_ERR" ] && [ "${DRY_RUN:-0}" != 1 ] && [ "$retry" -lt "${#BACKOFF[@]}" ] || break
    retry=$((retry + 1))
    capacity_wait "${BACKOFF[$((retry - 1))]}" "$retry"
  done
  unstarted "never started: no capacity for $TYPES"
  die "no capacity for: $TYPES (last error: $LAST_ERR). Retry later."
}
launch
echo "launched $IID ($t, $market) RunId=$RUN_TAG"
ATTEMPT=1
LOG_KEY="${RUN_PREFIX}$RUNS_DIR.log"
# A contract: callers, also other repositories, read these lines. bin/pipeline-run.sh prints the same, and a relaunch
# changes neither (tests/test_run_id_line.py).
echo "RUN_ID=$RUN"
echo "RUN_URI=s3://$BUCKET/$RUN_PREFIX"
# The port forward of this instance; a relaunch prints the line of its new instance
serve_forward() {
  [ "$JOB" != nurec-serve ] \
    || echo "port forward, when the log says serving: $CLI runs forward nurec-serve/$RUN (or: $("${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" serve-forward "$REGION" "$IID"))"
  # Its run.json exists only at the end, so this line names the instance
  [ "$JOB" != alpasim-env ] \
    || echo "port forward, when the log says READY: $CLI runs forward alpasim-env/$RUN (or: aws ssm start-session --target $IID --document-name AWS-StartPortForwardingSession --parameters portNumber=8765,localPortNumber=8765 --region $REGION)"
}
serve_forward

# --- 3. Follow -> wait for the self-terminate -> check the outputs -----------------
# Only this process relaunches: after Ctrl-C, a run that Spot reclaims is not relaunched.
trap 'echo; echo "stopped following. instance $IID keeps running and self-terminates; if Spot reclaims it, it is not relaunched."; exit 130' INT
cut_tail() {  # <file>: the bytes after its last \n or \r, the line that a snapshot cut (0 when one ends it)
  # The last byte in hex: od -c prints a space as blanks only, so a line cut after a space would pass for a whole one
  case "$(tail -c 1 "$1" | od -An -tx1 | LC_ALL=C tr -dc '0-9a-f')" in
    0a|0d|'') echo 0 ;;
    *) LC_ALL=C tr '\r' '\n' < "$1" | tail -n 1 | LC_ALL=C wc -c | tr -d ' ' ;;
  esac
}
log_mark() { local f=$(( $2 > 512 ? $2 - 511 : 1 )); tail -c +"$f" "$1" | head -c "$(( $2 - f + 1 ))" | od -An -tx1 | LC_ALL=C tr -dc '0-9a-f'; }   # <file> <offset>: its bytes before the offset (at most 512), in hex
follow() {   # [<bytes already shown>]: shows this attempt's part of $LOG_KEY until $IID ends
  local tmp n=0 cut
  echo "following s3://$BUCKET/$LOG_KEY (Ctrl-C stops following; the instance self-terminates)"
  tmp=$(mktemp); SEEN="${1:-0}"; DEADLINE=$(( $(date +%s) + WAIT_MIN * 60 ))
  while :; do
    if fresh "$LOG_KEY" && aws s3 cp "s3://$BUCKET/$LOG_KEY" "$tmp" --quiet 2>/dev/null; then
      # tqdm rewrites its line with \r: print only the last of a run of progress lines.
      n=$(wc -c < "$tmp")
      [ "$n" -lt "$SEEN" ] && SEEN=0   # a relaunched attempt's log replaced it
      # A relaunch's log can be longer and start with the same lines: other bytes before the last offset shown mean a
      # new log, shown from its start
      [ -n "${LOG_MARK:-}" ] && [ "$SEEN" -gt 0 ] \
        && { [ "$n" -lt "$LOG_MARK_AT" ] || [ "$(log_mark "$tmp" "$LOG_MARK_AT")" != "$LOG_MARK" ]; } && SEEN=0
      # Whole lines only, as lib.follow.Lines, so a filter of whole lines (alpasim-batch result lines, R-CONF) never
      # gets half of one.
      cut=$((n - $(cut_tail "$tmp")))
      [ "$cut" -gt "$SEEN" ] && tail -c +"$((SEEN + 1))" "$tmp" | head -c "$((cut - SEEN))" | tr '\r' '\n' \
        | remote_text | grep -Ev '^\++ |WARNING: Running pip|^$' \
        | awk '/%\|/ {p = $0; next} {if (p != "") {print p; p = ""} print} END {if (p != "") print p}'
      [ "$cut" -gt "$SEEN" ] && SEEN=$cut
      [ "$SEEN" -gt 0 ] && [ "$n" -ge "$SEEN" ] && LOG_MARK_AT=$SEEN && LOG_MARK=$(log_mark "$tmp" "$SEEN")
    fi
    STATE=$(aws ec2 describe-instances --instance-ids "$IID" \
      --query "Reservations[0].Instances[0].State.Name" --output text 2>/dev/null)
    case "$STATE" in shutting-down|terminated|stopped) break ;; esac
    [ "$(date +%s)" -lt "$DEADLINE" ] || die "timeout after ${WAIT_MIN}m; instance $IID is $STATE"
    sleep 20
  done
  # the instance ended: the last line of its log, when no line end closed it
  [ "$n" -gt "$SEEN" ] && tail -c +"$((SEEN + 1))" "$tmp" | tr '\r' '\n' | remote_text \
    | grep -Ev '^\++ |WARNING: Running pip|^$'
  [ "$n" -gt "$SEEN" ] && SEEN=$n
  [ "$SEEN" -gt 0 ] && [ "$n" -ge "$SEEN" ] && LOG_MARK_AT=$SEEN && LOG_MARK=$(log_mark "$tmp" "$SEEN")
  rm -f "$tmp"
  echo "instance $IID: $STATE"
}
reason_code() { aws ec2 describe-instances --instance-ids "$IID" \
  --query "Reservations[0].Instances[0].StateReason.Code" --output text 2>/dev/null; }
follow

if [ "$RUNNER_JOB" = 1 ]; then
  # A lost instance starts again with the same run ID, up to SPOT_RELAUNCHES times as in Step Functions; the runner
  # continues from what the earlier attempt saved (scripts/resume.sh).
  while :; do
    sleep 30   # waits for the last log sync of the EXIT trap
    ST=$(runner_status "$RUN_PREFIX" "$LOG_KEY")
    [ "$ST" = SUCCEEDED ] && break
    CODE=$(reason_code)
    [ -n "$UD_BASE" ] && WHY=$("${PYTHON:-python3}" -I "$REPO_DIR/stacks/sfn_runner/stages.py" relaunch "$CODE" "${ST:--}" "$ATTEMPT") \
      || break
    ATTEMPT=$((ATTEMPT + 1))
    echo "$IID was lost ($WHY, $CODE): relaunching run $RUN (attempt $ATTEMPT)"
    attempt_ud "$ATTEMPT"
    # The earlier attempt's log is already shown: follow from its length.
    OLD=$(aws s3api head-object --bucket "$BUCKET" --key "$LOG_KEY" --query ContentLength --output text 2>/dev/null)
    [[ "$OLD" =~ ^[0-9]+$ ]] || OLD=0
    launch
    echo "relaunch: $IID (attempt $ATTEMPT)"
    serve_forward
    follow "$OLD"
  done
  if [ "$ST" = SUCCEEDED ]; then
    echo "OK: s3://$BUCKET/$RUN_PREFIX"
    if [ "$JOB" = curate ]; then
      # There can be thousands of clips, so print the manifest summary, not the list.
      aws s3 cp "s3://$BUCKET/${RUN_PREFIX}manifest.json" - 2>/dev/null \
        | python3 -c 'import json,sys; m=json.load(sys.stdin); print(json.dumps({k: m.get(k) for k in ("status","outputs","models")}, indent=1))' \
        2>/dev/null | remote_text || echo "(manifest.json not readable — see s3://$BUCKET/$RUN_PREFIX)"
      exit 0
    fi
    if [ "$JOB" = autolabel-train ]; then
      aws s3 cp "s3://$BUCKET/${RUN_PREFIX}metrics.json" - 2>/dev/null \
        | python3 -c 'import json,sys; m=json.load(sys.stdin); print(json.dumps({"eval_frames": m.get("eval_frames"), "delta_mAP": m.get("delta_mAP"), "baseline_mAP": {k: v["mAP"] for k, v in m["baseline"]["per_iou"].items()}, "finetuned_mAP": {k: v["mAP"] for k, v in m["finetuned"]["per_iou"].items()}}, indent=1))' \
        2>/dev/null | remote_text || echo "(metrics.json not readable — see s3://$BUCKET/$RUN_PREFIX)"
      echo "use it: $CLI launch autolabel --checkpoint-s3 s3://$BUCKET/${RUN_PREFIX}checkpoint.pth"
      exit 0
    fi
    if [ "$JOB" = nurec-render ]; then
      # There can be thousands of frames, so print only the videos and the Harmonizer record.
      aws s3 ls "s3://$BUCKET/${RUN_PREFIX}video/" | remote_text
      aws s3 cp "s3://$BUCKET/${RUN_PREFIX}harmonize.json" - 2>/dev/null | head -c 1500 | remote_text; echo
      exit 0
    fi
    if [ "$JOB" = nurec-serve ]; then
      aws s3 cp "s3://$BUCKET/${RUN_PREFIX}serve.json" - 2>/dev/null | head -c 3000 | remote_text; echo
      exit 0
    fi
    aws s3 ls "s3://$BUCKET/$RUN_PREFIX" --recursive | grep -Ev 'txt-logs/|\.log$|/resume/' | remote_text
    exit 0
  fi
  # No attempts left: a reclaimed run of a job that saves its progress can continue in a new run.
  case "$JOB" in nurec|autolabel-train) SAVED="${RESUME:-1}" ;; alpagym) SAVED="${RESUME_CKPT:-0}" ;; *) SAVED=0 ;; esac
  if [ "$SAVED" = 1 ] && [ "${CODE:-}" = Server.SpotInstanceTermination ]; then
    echo "Spot reclaimed $IID. Continue from what it saved: $CLI launch $JOB <the same options> --resume-from $RUN" >&2
  fi
  die "$JOB did not succeed — see s3://$BUCKET/$LOG_KEY"
fi
