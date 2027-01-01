#!/bin/bash
# =============================================================================
# alpamayo15_bench.sh: SFT training benchmark of Alpamayo (`nvidia/Alpamayo-1.5-10B`).
#
# Usage: RUN_ID=<run-id> alpamayo15_bench.sh <TAG> [z2off]
#   RUN_ID from the starter (bin/launch-alpamayo.sh). TAG: the run's label. z2off: ZeRO-2 with the optimizer offloaded
#   to the CPU, required on p4d (8x A100 40GB). Needs the HF token (secrets set hf).
#   SAVE_STEPS=<N>: a checkpoint every N steps, so RESUME_FROM=<run ID> continues after Spot (docs/components.md).
# =============================================================================
set -uo pipefail
TAG=${1:-a15}
MODE=${2:-}
BUCKET="${BUCKET:?}"
RUN_ID="${RUN_ID:-}"
RESUME_FROM="${RESUME_FROM:-}"
LOG=/home/ubuntu/bench.log
exec > >(tee -a "$LOG") 2>&1
echo "=== alpamayo15 bench start $(date -u) run=$RUN_ID tag=$TAG mode=$MODE ==="

# Billing guard
guard_shutdown() { sudo shutdown -h "$1" 2>/dev/null || true; }
guard_shutdown +240
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpamayo-bench)"; guard_shutdown +2; exit 1; }
# TAG and MODE come from the tag AlpamayoArgs, which any principal with ec2:CreateTags can set: one word each
[[ "$TAG" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { echo "FAIL: TAG must be 1-64 characters of [A-Za-z0-9_-] (got '$TAG')"; guard_shutdown +2; exit 1; }
case "$MODE" in ""|z2off) ;; *) echo "FAIL: MODE must be z2off (got '$MODE')"; guard_shutdown +2; exit 1 ;; esac
# The only folder that the role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts alpamayo15 "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; guard_shutdown +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
# The status record (scripts/lineage/run_manifest.sh): claimed before the work. The EXIT trap makes it final and shuts
# down in 2 minutes, so a stop after the claim bills 2 minutes, not the guard.
RUN_MANIFEST_EVIDENCE=result.json
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpamayo15 "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
trap 'RC_EXIT=$?; run_manifest_finish "$RC_EXIT"; aws s3 cp "$LOG" "$S3/bench.log" --quiet; guard_shutdown +2' EXIT
# Pinned values from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
# The weights' commit, never the branch main
A15_REV="${A15_REV:-$PIN_A15_REV}"
[[ "$A15_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] || { echo "FAIL: A15_REV must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }

T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s $(date -u +%H:%M:%S)] $1"; aws s3 cp "$LOG" "$S3/bench.log" --quiet || true; }
# The licence of the weights that the bench trains, in result.json (this bench writes no run.json)
LICENCE_NOTE="Alpamayo-1.5-10B: weights OpenMDW-1.1, code Apache-2.0 (licence notes: THIRD_PARTY_LICENSES.md)"

export HOME=/home/ubuntu
cd "$HOME"
# The HF token (Secrets Manager, scripts/hf_token.sh) and the licence of the gated PhysicalAI-AV dataset.
# Check them before the clone and uv sync, so that a missing licence stops the run early.
# The Alpamayo model is not gated.
aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" "$HOME/hf_token.sh" --quiet && . "$HOME/hf_token.sh" && hf_token_export \
  && hf_token_check nvidia/PhysicalAI-Autonomous-Vehicles || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; guard_shutdown +2; exit 1; }
export PATH="$HOME/.local/bin:$PATH"

# The checkpoint (22 GB) and the dataset (over 100 GB) fill the 300 GB root volume. PAI_SCRATCH:
# stacks/sfn_runner/instance_store.sh.
WORK=$HOME
if [ -n "${PAI_SCRATCH:-}" ] && [ -d "$PAI_SCRATCH" ] && [ -w "$PAI_SCRATCH" ]; then
  WORK=$PAI_SCRATCH
  echo "WORK=$WORK (NVMe)"
elif [ -d /scratch ]; then
  sudo mkdir -p /scratch/work && sudo chown ubuntu:ubuntu /scratch/work
  WORK=/scratch/work
  echo "WORK=/scratch/work (NVMe)"
else
  echo "WARNING: no /scratch — large downloads go to root EBS. watch df."
fi

# The save time is part of s/step. Without SAVE_STEPS the training command does not change (docs/design/spot-resume.md)
SAVE_STEPS="${SAVE_STEPS:-}"
[ -z "$RESUME_FROM" ] || [ -n "$SAVE_STEPS" ] \
  || { phase "FAIL: RESUME_FROM=$RESUME_FROM needs SAVE_STEPS (only a saving run continues a checkpoint)"; guard_shutdown +2; exit 1; }
if [ -n "$SAVE_STEPS" ]; then
  [[ "$SAVE_STEPS" =~ ^[1-9][0-9]{0,5}$ ]] && [ "$WORK" != "$HOME" ] \
    || { phase "FAIL: SAVE_STEPS=<steps> needs a step count and /scratch (the checkpoints do not fit the root volume)"; guard_shutdown +2; exit 1; }
  RESUME_DIR=$WORK/resume
  aws s3 cp "s3://$BUCKET/code/scripts/resume.sh" "$HOME/resume.sh" --quiet && . "$HOME/resume.sh" \
    && resume_begin alpamayo15 "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts" \
    && aws s3 cp "s3://$BUCKET/code/scripts/hf_resume.py" "$RESUME_DIR/hf_resume.py" --quiet \
    || { phase "FAIL: SAVE_STEPS needs scripts/resume.sh, resume.py and hf_resume.py (pai infra deploy PhysicalAiAutoBase)"; guard_shutdown +2; exit 1; }
fi

# The offload keeps the optimizer state in host RAM: without swap the host runs out of memory (exit -9). Only z2off
# swaps: p5 has 2 TB of RAM.
if [ "$MODE" = "z2off" ]; then
  SWAP=/swapfile; [ "$WORK" = "$HOME" ] || SWAP=$WORK/swapfile   # on the NVMe if any: 128 GB fills the root volume
  sudo fallocate -l 128G "$SWAP" && sudo chmod 600 "$SWAP" && sudo mkswap "$SWAP" >/dev/null && sudo swapon "$SWAP" \
    && echo "swap 128G on ($SWAP)"
fi

phase "setup"
T_A=$(date +%s)
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$HOME/fetch_verified.sh" --quiet && . "$HOME/fetch_verified.sh" && install_uv \
  || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; guard_shutdown +2; exit 1; }
RECIPES_REF="${RECIPES_REF:-$PIN_RECIPES_REF}"
[[ "$RECIPES_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || { phase "FAIL: RECIPES_REF must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; guard_shutdown +2; exit 1; }
[ -d alpamayo-recipes ] || git clone -q https://github.com/NVlabs/alpamayo-recipes.git
# A shallow clone may not hold the pinned commit: fetch it by name, else the whole history
git -C alpamayo-recipes fetch -q origin "$RECIPES_REF" 2>/dev/null || git -C alpamayo-recipes fetch -q --unshallow origin 2>/dev/null || git -C alpamayo-recipes fetch -q origin 2>/dev/null || true
git -C alpamayo-recipes checkout -q "$RECIPES_REF" \
  || { phase "FAIL: cannot check out alpamayo-recipes $RECIPES_REF"; guard_shutdown +2; exit 1; }
cd alpamayo-recipes/recipes/alpamayo1_5_sft
# Python 3.12 for upstream's lock
uv python install 3.12 >/dev/null 2>&1 || true
[ -d venv15 ] || uv venv venv15 --python 3.12
source venv15/bin/activate
uv sync --active || { phase "FAIL: uv sync"; guard_shutdown +2; exit 1; }
T_SETUP=$(( $(date +%s) - T_A ))
phase "setup done ${T_SETUP}s"

# A heartbeat every 2 minutes shows a hang of the download
( while true; do
    echo "[HB $(date -u +%H:%M:%S)] $(df -h / | tail -1 | awk '{print $5" used"}') cache=$(du -sh $HOME/.cache 2>/dev/null | cut -f1) ckpt=$(du -sh $WORK/ckpt 2>/dev/null | cut -f1)"
    aws s3 cp "$LOG" "$S3/bench.log" --quiet || true
    sleep 120
  done ) & HB_PID=$!

phase "download ckpt+dataset"
T_A=$(date +%s)
# typer 0.27+ does not install click
pip install -q "huggingface_hub[cli]==$PIN_HF_HUB_VERSION" "click==$PIN_HF_CLI_CLICK_VERSION"
hf download nvidia/Alpamayo-1.5-10B --revision "$A15_REV" --local-dir "$WORK/ckpt/a15raw" --quiet \
  || { phase "FAIL: ckpt dl"; guard_shutdown +2; exit 1; }
# --chunk-ids takes one space-separated argument. It must hold every chunk of nav_demo_samples.json, or the DataLoader
# fails with FileNotFoundError.
CHUNKS_ARGS="214 224 276 317 420 727 728 968 982 1519 1657 1984 2277 2368 2372 2447 2599 2634 2868"
cd "$HOME/alpamayo-recipes"
python scripts/download_pai.py --chunk-ids "$CHUNKS_ARGS" \
  --camera camera_front_wide_120fov camera_cross_left_120fov camera_cross_right_120fov camera_front_tele_30fov \
  --calibration camera_intrinsics sensor_extrinsics --labels egomotion \
  --output-dir "$WORK/pai15" || { phase "FAIL: dataset"; guard_shutdown +2; exit 1; }
# The annotations: NVlabs/alpamayo1.5 (Apache-2.0) at a pinned commit
A15_NOTEBOOK_REF="${A15_NOTEBOOK_REF:-$PIN_A15_NOTEBOOK_REF}"
[[ "$A15_NOTEBOOK_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || { phase "FAIL: A15_NOTEBOOK_REF must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; guard_shutdown +2; exit 1; }
curl -sfL -o "$HOME/nav_demo_samples.json" \
  "https://raw.githubusercontent.com/NVlabs/alpamayo1.5/$A15_NOTEBOOK_REF/notebooks/nav_demo_samples.json" \
  || { phase "FAIL: nav_demo_samples.json @ $A15_NOTEBOOK_REF"; guard_shutdown +2; exit 1; }
T_DL=$(( $(date +%s) - T_A ))
du -sh "$WORK/ckpt/a15raw" "$WORK/pai15"
phase "download done ${T_DL}s"

# The training reads the A1 format only
kill $HB_PID 2>/dev/null || true
phase "convert checkpoint to A1 format"
T_A=$(date +%s)
python scripts/convert_checkpoint.py to-a1 --input "$WORK/ckpt/a15raw" --output "$WORK/ckpt/a15" || { phase "FAIL: convert"; guard_shutdown +2; exit 1; }
T_CONV=$(( $(date +%s) - T_A ))
phase "convert done ${T_CONV}s"

# Less memory: ZeRO-2 with CPU offload, not ZeRO-3
DS_OVERRIDE=""
if [ "$MODE" = "z2off" ]; then
  cat > "$HOME/z2off.json" << 'DSEOF'
{"train_micro_batch_size_per_gpu": "auto", "gradient_accumulation_steps": "auto",
 "bf16": {"enabled": true},
 "zero_optimization": {"stage": 2, "offload_optimizer": {"device": "cpu", "pin_memory": true},
   "allgather_partitions": true, "reduce_scatter": true, "overlap_comm": true, "contiguous_gradients": true}}
DSEOF
  DS_OVERRIDE="trainer.deepspeed=$HOME/z2off.json"
fi

# The DLAMI's CUDA 13 and torch cu128 differ: DeepSpeed would raise CUDAMismatchException
export DS_SKIP_CUDA_CHECK=1

NGPU=$(nvidia-smi -L | wc -l)
TRAIN_MOD=(-m alpamayo1_5_sft.train_hf) SAVE_ARGS=(+trainer.save_strategy=no)
if [ -n "$SAVE_STEPS" ]; then
  # What RESUME_FROM must match: the GPU count too, as DeepSpeed keeps one state per GPU. Unpinned: no resume and no
  # checkpoints.
  pin() { [[ "$1" =~ ^[0-9a-f]{40}$ ]] && echo "$1"; }
  resume_identity request "MODE=$MODE"; resume_identity config "ngpu=$NGPU"
  resume_identity code "$(sha256sum < "$0" | cut -d' ' -f1)"; resume_identity code "$(pin "$RECIPES_REF")"
  resume_identity models "$(pin "$A15_REV")"; resume_identity models "$(pin "$A15_NOTEBOOK_REF")"
  resume_identity inputs "$(cd "$WORK/pai15" && find . -type f -printf '%P %s\n' | sort | sha256sum | cut -d' ' -f1)"
  resume_check "$RESUME_FROM" || { phase "FAIL: $RESUME_ERROR"; guard_shutdown +2; exit 1; }
  resume_restore set "$WORK/restored" && export PAI_RESUME_FROM="$WORK/restored/$RESUME_SET_FILE"
  TRAIN_MOD=("$RESUME_DIR/hf_resume.py" alpamayo1_5_sft.train_hf)
  SAVE_ARGS=("++trainer.save_strategy=steps" "++trainer.save_steps=$SAVE_STEPS" "++trainer.save_total_limit=2"
             "++trainer.output_dir=$WORK/hf-ckpt")
  # transformers writes trainer_state.json last
  resume_saver_start "$WORK/hf-ckpt" 'checkpoint-*' '' trainer_state.json
fi
phase "train stage1_nav ngpu=$NGPU"
T_A=$(date +%s)
cd "$HOME/alpamayo-recipes/recipes/alpamayo1_5_sft"
# Hydra: `+` sets a key that does not exist
HYDRA_FULL_ERROR=1 timeout 60m torchrun --nproc_per_node "$NGPU" "${TRAIN_MOD[@]}" \
  --config-path pkg://alpamayo1_5_sft/configs --config-name sft_stage1_nav \
  model.checkpoint_path="$WORK/ckpt/a15" \
  data.train_dataset.local_dir="$WORK/pai15" \
  data.val_dataset.local_dir="$WORK/pai15" \
  data.train_dataset.annotations_path="$HOME/nav_demo_samples.json" \
  data.val_dataset.annotations_path="$HOME/nav_demo_samples.json" \
  trainer.logging_steps=1 +trainer.max_steps=40 "${SAVE_ARGS[@]}" $DS_OVERRIDE \
  2>&1 | tee "$HOME/train.log"
RC=$?
T_TRAIN=$(( $(date +%s) - T_A ))
echo "train rc=$RC train_elapsed=${T_TRAIN}s"
# Release the resume state only after a success
RESUMED=None
if [ -n "$SAVE_STEPS" ]; then
  grep -q '^\[pai-resume\]' "$HOME/train.log" && RESUMED=$(sed -n 's/.*checkpoint-\([0-9]*\)$/\1/p' <<< "$RESUME_SET_FILE")
  RESUMED="${RESUMED:-None}"
  resume_stop; [ "$RC" = 0 ] && resume_release
fi

# s/step: the mean from step 20 (the first step includes the compile time), and from 3 steps after a resume. Values go
# in through the environment, never into the Python text.
TAG="$TAG" MODE="$MODE" NGPU="$NGPU" RC="$RC" T_SETUP="$T_SETUP" T_DL="$T_DL" T_CONV="$T_CONV" T_TRAIN="$T_TRAIN" \
  SAVE_STEPS="$SAVE_STEPS" RESUMED="$RESUMED" LICENCE_NOTE="$LICENCE_NOTE" python3 - << 'PYEOF' > "$HOME/result.json" || true
import json, os, re
e = os.environ
num = lambda k: None if e[k] in ('', 'None') else int(e[k])
txt = open('/home/ubuntu/train.log', errors='ignore').read()
its = [(int(n), float(s)) for n, s in re.findall(r'(\d+)/40 \[[0-9:<]+, ([\d.]+)s/it\]', txt)]
resumed = num('RESUMED')
steady = [s for n, s in its if n >= 20 and (resumed is None or n > resumed + 3)]
res = {'tag': e['TAG'], 'mode': e['MODE'], 'ngpu': num('NGPU'), 'rc': num('RC'),
       'setup_s': num('T_SETUP'), 'download_s': num('T_DL'), 'convert_s': num('T_CONV'), 'train_s': num('T_TRAIN'),
       'samples': len(its), 'save_steps': num('SAVE_STEPS'), 'resumed_from_step': resumed,
       'licence_note': e['LICENCE_NOTE']}
if steady: res['sec_per_step'] = round(sum(steady)/len(steady), 2)
elif its: res['sec_per_step_partial'] = round(its[-1][1], 2)
res['oom'] = 'OutOfMemory' in txt
print(json.dumps(res))
PYEOF
cat "$HOME/result.json"
aws s3 cp "$HOME/train.log" "$S3/train.log" --quiet || true
aws s3 cp "$HOME/result.json" "$S3/result.json" --quiet || true
phase "ALL DONE total=$(( $(date +%s) - T0 ))s"
guard_shutdown +2
exit "$RC"   # the run's final status (EXIT trap)
