#!/bin/bash
# =============================================================================
# alpamayo2super_sft.sh: the official SFT recipe of Alpamayo 2 Super (34B), unchanged, on one node.
#
# One node (8x H100) runs only the *_single_node_debug configs (full training: 4 nodes for Stage 1, ZeRO-3). This
# script changes only their step count, to measure s/step: not for production training. The weights,
# nvidia/Alpamayo2-Super, are under OpenMDW-1.1.
#
# Usage: RUN_ID=<run-id> alpamayo2super_sft.sh <TAG> [STAGE] [STEPS] [EVAL]   (AlpamayoVersion=2sft)
#   STAGE: 1 | 2 (default 1). Stage 2 keeps the debug config and trains the expert only, without a Stage 1 checkpoint.
#   STEPS: default 20, in place of the debug config's 2. EVAL: eval = the zero-shot minADE of the release weights on
#   1 GPU (the 100 clips of chunk 99). SAVE_STEPS=<N>: a checkpoint every N steps, so RESUME_FROM=<run ID> continues
#   after Spot (docs/components.md).
# =============================================================================
set -uo pipefail
TAG=${1:-a2sft}
STAGE=${2:-1}
STEPS=${3:-20}
EVAL=${4:-}
BUCKET="${BUCKET:?}"
RUN_ID="${RUN_ID:-}"
RESUME_FROM="${RESUME_FROM:-}"
LOG=/home/ubuntu/bench.log
exec > >(tee -a "$LOG") 2>&1
echo "=== alpamayo2super sft start $(date -u) run=$RUN_ID tag=$TAG stage=$STAGE steps=$STEPS eval=$EVAL ==="

# Billing guard
guard_shutdown() { sudo shutdown -h "$1" 2>/dev/null || true; }
guard_shutdown +300
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpamayo-bench)"; guard_shutdown +2; exit 1; }
# The only folder that AlpamayoInstanceRole writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts alpamayo2super "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; guard_shutdown +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
# The status record (scripts/lineage/run_manifest.sh): claimed before the work. The EXIT trap makes it final and shuts
# down in 2 minutes, so a stop after the claim bills 2 minutes, not the guard.
RUN_MANIFEST_EVIDENCE=result.json
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpamayo2super "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
trap 'RC_EXIT=$?; run_manifest_finish "$RC_EXIT"; aws s3 cp "$LOG" "$S3/bench.log" --quiet; guard_shutdown +2' EXIT

T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s $(date -u +%H:%M:%S)] $1"; aws s3 cp "$LOG" "$S3/bench.log" --quiet || true; }
die() { phase "FAIL: $1"; guard_shutdown +2; exit 1; }
# Pinned values from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || die "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
# The recipes have their own pin, apart from the 1 and 1.5 benches
RECIPES_REF="${RECIPES_REF:-$PIN_A2S_SFT_RECIPES_REF}"
A2S_REV="${A2S_REV:-$PIN_A2S_REV}"
[[ "$RECIPES_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] || { echo "FAIL: RECIPES_REF must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }
[[ "$A2S_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] || { echo "FAIL: A2S_REV must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }

export HOME=/home/ubuntu
cd "$HOME"
# The HF token (Secrets Manager, scripts/hf_token.sh) and the licence of the gated PhysicalAI-AV dataset.
# Check them before the clone and uv sync, so that a missing licence stops the run early.
# The Alpamayo model is not gated.
aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" "$HOME/hf_token.sh" --quiet && . "$HOME/hf_token.sh" && hf_token_export \
  && hf_token_check nvidia/PhysicalAI-Autonomous-Vehicles || die "Hugging Face token or licence (the hf lines above)"
export PATH="$HOME/.local/bin:$PATH"

# The 72 GB of weights and the 7-camera data fill the root EBS volume
WORK=$HOME
if [ -d /scratch ]; then
  sudo mkdir -p /scratch/work && sudo chown ubuntu:ubuntu /scratch/work
  WORK=/scratch/work
  echo "WORK=/scratch/work (NVMe)"
else
  echo "WARNING: no /scratch — 72GB ckpt + PAI go to root EBS. watch df."
fi
export HF_HOME="$WORK/hf"

# The save time is part of s/step. Without SAVE_STEPS the training command does not change (docs/design/spot-resume.md)
SAVE_STEPS="${SAVE_STEPS:-}"
[ -z "$RESUME_FROM" ] || [ -n "$SAVE_STEPS" ] \
  || die "RESUME_FROM=$RESUME_FROM needs SAVE_STEPS (only a saving run continues a checkpoint)"
if [ -n "$SAVE_STEPS" ]; then
  [[ "$SAVE_STEPS" =~ ^[1-9][0-9]{0,5}$ ]] && [ "$WORK" != "$HOME" ] \
    || die "SAVE_STEPS=<steps> needs a step count and /scratch (the checkpoints do not fit the root volume)"
  RESUME_DIR=$WORK/resume
  aws s3 cp "s3://$BUCKET/code/scripts/resume.sh" "$HOME/resume.sh" --quiet && . "$HOME/resume.sh" \
    && resume_begin alpamayo2super "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts" \
    && aws s3 cp "s3://$BUCKET/code/scripts/hf_resume.py" "$RESUME_DIR/hf_resume.py" --quiet \
    || die "SAVE_STEPS needs scripts/resume.sh, resume.py and hf_resume.py (pai infra deploy PhysicalAiAutoBase)"
fi

NGPU=$(nvidia-smi -L | wc -l)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
[ "$NGPU" -ge 8 ] || die "official recipe needs 8 GPUs on one node (found $NGPU)"
echo "$GPU_NAME" | grep -qiE "H100|H200" || echo "WARNING: recipe validated on H100 80GB only ($GPU_NAME)"

phase "setup"
T_A=$(date +%s)
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$HOME/fetch_verified.sh" --quiet && . "$HOME/fetch_verified.sh" && install_uv \
  || die "uv install (scripts/fetch_verified.sh)"
[ -d alpamayo-recipes ] || git clone -q https://github.com/NVlabs/alpamayo-recipes.git
# A shallow clone may not hold the pinned commit: fetch it by name, else the whole history
git -C alpamayo-recipes fetch -q origin "$RECIPES_REF" 2>/dev/null || git -C alpamayo-recipes fetch -q --unshallow origin 2>/dev/null || git -C alpamayo-recipes fetch -q origin 2>/dev/null || true
git -C alpamayo-recipes checkout -q "$RECIPES_REF" || die "cannot check out alpamayo-recipes $RECIPES_REF"
cd alpamayo-recipes/recipes/alpamayo2_sft || die "recipes/alpamayo2_sft not found at $RECIPES_REF"
# Python 3.12 for upstream's lock
uv python install 3.12 >/dev/null 2>&1 || true
[ -d .venv ] || uv venv .venv --python 3.12
source .venv/bin/activate
# uv sync gets NVlabs/alpamayo2 through pyproject: it needs the network
uv sync --active || die "uv sync"
# Over the lock: pins/pip/alpamayo2super-sft gives the reason
read -ra SFT_PIP <<< "$PIN_ALPAMAYO2SUPER_SFT_PIP"
uv pip install --quiet "${SFT_PIP[@]}" || die "uv pip install (pins/pip/alpamayo2super-sft)"
# typer 0.27+ does not install click
pip install -q "huggingface_hub[cli]==$PIN_HF_HUB_VERSION" "click==$PIN_HF_CLI_CLICK_VERSION"
T_SETUP=$(( $(date +%s) - T_A ))
phase "setup done ${T_SETUP}s"

# Heartbeat: the download is long
( while true; do
    echo "[HB $(date -u +%H:%M:%S)] $(df -h / | tail -1 | awk '{print $5" used"}') ckpt=$(du -sh $WORK/ckpt 2>/dev/null | cut -f1) pai=$(du -sh $WORK/pai2 2>/dev/null | cut -f1)"
    aws s3 cp "$LOG" "$S3/bench.log" --quiet || true
    sleep 120
  done ) & HB_PID=$!

phase "download ckpt+dataset"
T_A=$(date +%s)
export MODEL_ID="$WORK/ckpt/alpamayo2-super"
hf download nvidia/Alpamayo2-Super --revision "$A2S_REV" --local-dir "$MODEL_ID" --quiet || die "ckpt download"
# Only the chunks that the debug config and eval read: the full 7-camera set is hundreds of GB
export PAI_DIR="$WORK/pai2"
cd "$HOME/alpamayo-recipes"
pai_chunks() {   # <chunk range> <camera> …
  local range=$1; shift
  python scripts/download_pai.py --chunk-ids "$range" --camera "$@" \
    --calibration camera_intrinsics sensor_extrinsics --labels egomotion --output-dir "$PAI_DIR"
}
pai_chunks 0-1 camera_front_wide_120fov || die "dataset download"
if [ "$EVAL" = "eval" ]; then
  pai_chunks 99-100 camera_cross_left_120fov camera_front_wide_120fov camera_cross_right_120fov camera_rear_left_70fov \
    camera_rear_tele_30fov camera_rear_right_70fov camera_front_tele_30fov || die "dataset download of the eval chunk"
fi
T_DL=$(( $(date +%s) - T_A ))
du -sh "$MODEL_ID" "$PAI_DIR"
kill $HB_PID 2>/dev/null || true
phase "download done ${T_DL}s"

# The DLAMI's CUDA 13 and torch cu128 fail the DeepSpeed version check
export DS_SKIP_CUDA_CHECK=1
export HYDRA_FULL_ERROR=1
cd "$HOME/alpamayo-recipes/recipes/alpamayo2_sft"

CFG="sft_stage${STAGE}_single_node_debug"
TRAIN_MOD=(-m alpamayo2_sft.train_hf) SAVE_ARGS=(trainer.save_strategy=no)
if [ -n "$SAVE_STEPS" ]; then
  # What RESUME_FROM must match: the GPU count too, as DeepSpeed keeps one state per GPU. Unpinned: no resume and no
  # checkpoints.
  pin() { [[ "$1" =~ ^[0-9a-f]{40}$ ]] && echo "$1"; }
  resume_identity request "STAGE=$STAGE"; resume_identity request "STEPS=$STEPS"; resume_identity config "ngpu=$NGPU"
  resume_identity code "$(sha256sum < "$0" | cut -d' ' -f1)"; resume_identity code "$(pin "$RECIPES_REF")"
  resume_identity models "$(pin "$A2S_REV")"
  resume_identity inputs "$(cd "$PAI_DIR" && find . -type f -printf '%P %s\n' | sort | sha256sum | cut -d' ' -f1)"
  resume_check "$RESUME_FROM" || die "$RESUME_ERROR"
  resume_restore set "$WORK/restored" && export PAI_RESUME_FROM="$WORK/restored/$RESUME_SET_FILE"
  TRAIN_MOD=("$RESUME_DIR/hf_resume.py" alpamayo2_sft.train_hf)
  SAVE_ARGS=("++trainer.save_strategy=steps" "++trainer.save_steps=$SAVE_STEPS" "++trainer.save_total_limit=2"
             "++trainer.output_dir=$WORK/hf-ckpt")
  # transformers writes trainer_state.json last
  resume_saver_start "$WORK/hf-ckpt" 'checkpoint-*' '' trainer_state.json
fi
phase "train $CFG ngpu=$NGPU steps=$STEPS"
T_A=$(date +%s)
timeout 150m torchrun --nproc_per_node "$NGPU" "${TRAIN_MOD[@]}" \
  --config-path pkg://alpamayo2_sft/configs --config-name "$CFG" \
  model.pretrained_model_name_or_path="$MODEL_ID" \
  data.train_dataset.local_dir="$PAI_DIR" \
  data.val_dataset.local_dir="$PAI_DIR" \
  trainer.max_steps="$STEPS" trainer.logging_steps=1 "${SAVE_ARGS[@]}" \
  paths.output_dir="$WORK/outputs/$TAG-stage$STAGE" \
  2>&1 | tee "$HOME/train.log"
RC=${PIPESTATUS[0]}
T_TRAIN=$(( $(date +%s) - T_A ))
echo "train rc=$RC train_elapsed=${T_TRAIN}s"
# Release the resume state only after a success
RESUMED=""
if [ -n "$SAVE_STEPS" ]; then
  grep -q '^\[pai-resume\]' "$HOME/train.log" && RESUMED=$(sed -n 's/.*checkpoint-\([0-9]*\)$/\1/p' <<< "$RESUME_SET_FILE")
  resume_stop; [ "$RC" = 0 ] && resume_release
fi

# Zero-shot minADE: 1 GPU, one process only
EVAL_ADE=""
if [ "$EVAL" = "eval" ]; then
  phase "eval zero-shot minADE (chunk 99, 1 GPU)"
  T_A=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 timeout 90m python -m alpamayo2_sft.evaluate_hf \
    --config-path pkg://alpamayo2_sft/configs --config-name sft_eval_trajectory \
    evaluate.eval_ckpt="$MODEL_ID" evaluate.max_eval_steps=100 \
    data.val_dataset.local_dir="$PAI_DIR" data.val_dataset.chunk_ids="99-100" \
    2>&1 | tee "$HOME/eval.log"
  EVAL_RC=${PIPESTATUS[0]}
  EVAL_ADE=$(grep -oE "Evaluation minADE: [0-9.]+" "$HOME/eval.log" | tail -1 | awk '{print $3}')
  phase "eval done $(( $(date +%s) - T_A ))s minADE=${EVAL_ADE:-?}"
  { [ "$EVAL_RC" = 0 ] && [ -n "$EVAL_ADE" ]; } || { phase "FAIL: eval rc=$EVAL_RC (eval.log)"; [ "$RC" != 0 ] || RC=1; }
fi

# The steady s/step from the HF Trainer's tqdm lines: skip the first steps, they include the compile time
python3 - "$TAG" "$STAGE" "$NGPU" "$RC" "$T_SETUP" "$T_DL" "$T_TRAIN" "$STEPS" "$EVAL_ADE" "$GPU_NAME" "$SAVE_STEPS" "$RESUMED" << 'PYEOF' > "$HOME/result.json" || true
import re, json, sys
tag, stage, ngpu, rc, t_setup, t_dl, t_train, steps, ade, gpu, save_steps, resumed = sys.argv[1:]
txt = open('/home/ubuntu/train.log', errors='ignore').read()
its = [(int(n), float(s)) for n, s in re.findall(r'(\d+)/%s \[[0-9:<]+, ([\d.]+)s/it\]' % steps, txt)]
warm = max(3, int(steps) // 4)
# A resumed run counts from 3 steps after the step it continued from (it loads and compiles again)
steady = [s for n, s in its if n > warm and (not resumed or n > int(resumed) + 3)]
losses = [float(x) for x in re.findall(r"'loss': ([\d.]+)", txt)]
res = {'tag': tag, 'recipe': 'alpamayo2_sft', 'config': f'sft_stage{stage}_single_node_debug',
       'gpu': gpu, 'ngpu': int(ngpu), 'rc': int(rc), 'steps': int(steps),
       'setup_s': int(t_setup), 'download_s': int(t_dl), 'train_s': int(t_train), 'samples': len(its),
       'loss_first': losses[0] if losses else None, 'loss_last': losses[-1] if losses else None,
       'oom': 'OutOfMemory' in txt, 'save_steps': int(save_steps) if save_steps else None,
       'resumed_from_step': int(resumed) if resumed else None}
if steady: res['sec_per_step'] = round(sum(steady) / len(steady), 2)
elif its: res['sec_per_step_partial'] = round(its[-1][1], 2)
if ade: res['zero_shot_min_ade_m'] = float(ade)
print(json.dumps(res))
PYEOF
cat "$HOME/result.json"
aws s3 cp "$HOME/train.log" "$S3/train.log" --quiet || true
[ -f "$HOME/eval.log" ] && aws s3 cp "$HOME/eval.log" "$S3/eval.log" --quiet || true
aws s3 cp "$HOME/result.json" "$S3/result.json" --quiet || true
phase "ALL DONE total=$(( $(date +%s) - T0 ))s"
guard_shutdown +2
exit "$RC"   # the run's final status (EXIT trap)
