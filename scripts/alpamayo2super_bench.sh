#!/bin/bash
# =============================================================================
# alpamayo2super_bench.sh: training cost (s/step on synthetic batches, bench2super.py) and inference throughput of
# Alpamayo 2 Super (34B). The official SFT recipe is alpamayo2super_sft.sh.
#
# Usage: RUN_ID=<run-id> alpamayo2super_bench.sh <TAG>   (RUN_ID from the starter, bin/launch-alpamayo.sh)
# =============================================================================
set -uo pipefail
TAG=${1:-a2s}
BUCKET="${BUCKET:?}"
RUN_ID="${RUN_ID:-}"
LOG=/home/ubuntu/bench.log
exec > >(tee -a "$LOG") 2>&1
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; aws s3 cp "$LOG" "$S3/bench.log" --quiet || true; }
echo "=== alpamayo2super bench start $(date -u) run=$RUN_ID tag=$TAG ==="

# Billing guard
sudo shutdown -h +240 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpamayo-bench)"; sudo shutdown -h +2; exit 1; }
# The only folder that the role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts alpamayo2super "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
# The status record (scripts/lineage/run_manifest.sh): claimed before the work. The EXIT trap makes it final and shuts
# down in 2 minutes, so a stop after the claim bills 2 minutes, not the guard.
RUN_MANIFEST_EVIDENCE=timing.json
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpamayo2super "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
trap 'RC_EXIT=$?; run_manifest_finish "$RC_EXIT"; aws s3 cp "$LOG" "$S3/bench.log" --quiet; sudo shutdown -h +2' EXIT
# Pinned values from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
# The weights' commit, never the branch main
A2S_REV="${A2S_REV:-$PIN_A2S_REV}"
[[ "$A2S_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] || { echo "FAIL: A2S_REV must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }
# The PhysicalAI-AV commit that the inference reads
HF_DATASET_REV="${HF_DATASET_REV:-$PIN_PAI_HF_DATASET_REV}"
[[ "$HF_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] || { echo "FAIL: HF_DATASET_REV must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }

export HOME=/home/ubuntu
cd "$HOME"
# The HF token (Secrets Manager, scripts/hf_token.sh) and the licence of the gated PhysicalAI-AV dataset.
# Check them before the clone and uv sync, so that a missing licence stops the run early.
# The Alpamayo model is not gated.
aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" "$HOME/hf_token.sh" --quiet && . "$HOME/hf_token.sh" && hf_token_export \
  && hf_token_check nvidia/PhysicalAI-Autonomous-Vehicles || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; sudo shutdown -h +2; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
# The AdamW state of 35.8B parameters is about 286 GB (2 × fp32): the offload needs swap
sudo fallocate -l 200G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile && echo "swap 200G on"

phase "setup"
T_A=$(date +%s)
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$HOME/fetch_verified.sh" --quiet && . "$HOME/fetch_verified.sh" && install_uv \
  || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; sudo shutdown -h +2; exit 1; }
A2_REF="${A2_REF:-$PIN_A2_REF}"
[[ "$A2_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || { phase "FAIL: A2_REF must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; sudo shutdown -h +2; exit 1; }
[ -d alpamayo2 ] || git clone -q https://github.com/NVlabs/alpamayo2.git
# A shallow clone may not hold the pinned commit: fetch it by name, else the whole history
git -C alpamayo2 fetch -q origin "$A2_REF" 2>/dev/null || git -C alpamayo2 fetch -q --unshallow origin 2>/dev/null || git -C alpamayo2 fetch -q origin 2>/dev/null || true
git -C alpamayo2 checkout -q "$A2_REF" || { phase "FAIL: cannot check out alpamayo2 $A2_REF"; sudo shutdown -h +2; exit 1; }
cd alpamayo2
# Python 3.12 for upstream's lock
uv python install 3.12 >/dev/null 2>&1 || true
[ -d venv2 ] || uv venv venv2 --python 3.12
source venv2/bin/activate
uv sync --active || { phase "FAIL: uv sync"; sudo shutdown -h +2; exit 1; }
# peft over the alpamayo2 lock, whose versions satisfy all its dependencies (pins/pip/alpamayo2super-bench)
read -ra A2S_PIP <<< "$PIN_ALPAMAYO2SUPER_BENCH_PIP"
uv pip install --quiet "${A2S_PIP[@]}" || pip install -q "${A2S_PIP[@]}"
T_SETUP=$(( $(date +%s) - T_A ))
phase "setup done ${T_SETUP}s"

phase "download 2 Super weights (~70GB)"
T_A=$(date +%s)
# typer 0.27+ does not install click
pip install -q "huggingface_hub[cli]==$PIN_HF_HUB_VERSION" "click==$PIN_HF_CLI_CLICK_VERSION"
hf download nvidia/Alpamayo2-Super --revision "$A2S_REV" --local-dir "$HOME/ckpt/a2s" --quiet \
  || { phase "FAIL: ckpt dl"; sudo shutdown -h +2; exit 1; }
T_DL=$(( $(date +%s) - T_A ))
du -sh "$HOME/ckpt/a2s"
phase "download done ${T_DL}s"

aws s3 cp "s3://$BUCKET/code/scripts/bench2super.py" "$HOME/bench2super.py"
export PYTHONPATH="$HOME/alpamayo2/src:${PYTHONPATH:-}"

# --- Training cost: each mode in turn (an OOM goes on to the next mode) ---
# trainable_params in result2-<mode>.json records what each mode trains (bench2super.py)
FAILED_MODES=""
for MODE in lora; do   # the one mode that trains at A2_REF
  phase "train bench mode=$MODE"
  rm -f /home/ubuntu/result2.json   # never the result of the mode before
  timeout 45m python "$HOME/bench2super.py" --mode "$MODE" --steps 10 --ckpt "$HOME/ckpt/a2s" \
    > "$HOME/train2-$MODE.log" 2>&1
  cp /home/ubuntu/result2.json "$HOME/result2-$MODE.json" 2>/dev/null || true
  aws s3 cp "$HOME/train2-$MODE.log" "$S3/train2-$MODE.log" --quiet || true
  aws s3 cp "$HOME/result2-$MODE.json" "$S3/result2-$MODE.json" --quiet || true
  tail -3 "$HOME/train2-$MODE.log"
  # An OOM is a result (the mode needs more memory). Any other error fails the run.
  grep -q '"ok": true' "$HOME/result2-$MODE.json" 2>/dev/null || grep -q OutOfMemoryError "$HOME/train2-$MODE.log" \
    || FAILED_MODES+=" $MODE"
done

# --- Inference throughput (the basis of the auto-labelling unit cost) ---
# A2S_INFER makes HF_DATASET_REV the default dataset revision
read -r -d '' A2S_INFER <<'PY' || true
import os

import physical_ai_av


class PinnedInterface(physical_ai_av.PhysicalAIAVDatasetInterface):
    def __init__(self, revision=None, **kw):
        revision = revision or os.environ["HF_DATASET_REV"]
        print(f"physical_ai_av revision={revision}", flush=True)
        super().__init__(revision=revision, **kw)


physical_ai_av.PhysicalAIAVDatasetInterface = PinnedInterface
from alpamayo2_super import inference_smoke  # noqa: E402

raise SystemExit(inference_smoke.main())
PY
phase "inference throughput"
T_A=$(date +%s)
HF_DATASET_REV="$HF_DATASET_REV" timeout 30m \
  python -c "$A2S_INFER" --model-id "$HOME/ckpt/a2s" > "$HOME/infer.log" 2>&1
T_INF=$(( $(date +%s) - T_A ))
echo "inference_wall_s=$T_INF"
grep -iE 'time|sec|traj|reason' "$HOME/infer.log" | tail -8
aws s3 cp "$HOME/infer.log" "$S3/infer.log" --quiet || true
TAG="$TAG" A2S_REV="$A2S_REV" HF_DATASET_REV="$HF_DATASET_REV" python3 -c "
import json, os
json.dump({'tag': os.environ['TAG'], 'setup_s': $T_SETUP, 'download_s': $T_DL, 'inference_wall_s': $T_INF,
           'a2s_rev': os.environ['A2S_REV'], 'hf_dataset_rev': os.environ['HF_DATASET_REV']}, open('$HOME/timing.json','w'))"
aws s3 cp "$HOME/timing.json" "$S3/timing.json" --quiet || true

[ -z "$FAILED_MODES" ] || { phase "FAIL: the training bench gave no result in:$FAILED_MODES (train2-<mode>.log)"; exit 1; }
phase "ALL DONE total=$(( $(date +%s) - T0 ))s"
sudo shutdown -h +2
