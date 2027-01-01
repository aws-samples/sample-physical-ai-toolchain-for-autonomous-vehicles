#!/bin/bash
# =============================================================================
# alpamayo2edge_sft.sh: NVIDIA's SFT recipe of Alpamayo 2 Edge (2B) on one node, at A2E_SFT_RECIPES_REF.
#
# Default: the single-node debug config with upstream's keys only, for s/step, the loss and the peak GPU memory (D11).
# Tartan mode (D14): A2E_RECIPE=<name>/<digest> and A2E_RECIPE_VAL=<YYYY-MM-DD>[,…] train sft_joint_tartan on the
#       recipe data of pai data samples. Recordings that start on the val days are val. Without STEPS it is the full
#       training, then the recipe evaluates the base model and each checkpoint. The last
#       checkpoint's model files (no optimizer state) go to model/ of the run folder, with the licence of the weights
#       (LICENSE.OpenMDW-1.1, the snapshot's LICENSE) and a NOTICE (scripts/lineage/model_licence.py; the licence
#       block of run.json). No PhysicalAI-AV data is read.
# Full mode: A2E_FULL=1 trains sft_joint on its PhysicalAI-AV chunks (about 195 GB, 8 GPUs), then as in Tartan mode.
# Output: the results and checkpoints of a PhysicalAI-AV run are NVIDIA Confidential: keep them in the artifacts
#       bucket and on the desktop. Those of a Tartan run derive from unredacted drive data: the artifacts bucket only.
#
# Usage: RUN_ID=<run-id> alpamayo2edge_sft.sh <TAG> [STEPS]   (AlpamayoVersion=2edgesft. STEPS 1-999, default 20)
# =============================================================================
set -uo pipefail
export HOME=/home/ubuntu
TAG=${1:-a2esft}
STEPS=${2:-}
GPUS=${GPUS:-8}
SAVE_STEPS="${SAVE_STEPS:-}"
RESUME_FROM="${RESUME_FROM:-}"
A2E_RECIPE="${A2E_RECIPE:-}"
A2E_RECIPE_VAL="${A2E_RECIPE_VAL:-}"
A2E_FULL="${A2E_FULL:-}"
BUCKET="${BUCKET:?}"
RUN_ID="${RUN_ID:-}"
LOG="$HOME/alpamayo2edgesft.log"
exec > >(tee -a "$LOG") 2>&1
# Billing guard: more than the sum of the step timeouts and uploads (tests/test_alpamayo2_edge.py)
sudo shutdown -h +780 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpamayo-bench)"; sudo shutdown -h +2; exit 1; }
stop() { echo "FAIL: $1"; sudo shutdown -h +2; exit 1; }   # before the EXIT trap: nothing to upload yet
[ $# -le 2 ] || stop "the words after the tag can only be the step count (got '${*:2}')"
[[ "$TAG" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || stop "TAG must be 1-64 characters of [A-Za-z0-9_-] (got '$TAG')"
RECIPE_NAME="" RECIPE_DIGEST=""
if [ -n "$A2E_RECIPE" ]; then
  [[ "$A2E_RECIPE" =~ ^([A-Za-z0-9_-]{1,64})/([0-9a-f]{64})$ ]] \
    || stop "A2E_RECIPE (the tag AlpamayoRecipe) must be <name>/<sha256> (got '${A2E_RECIPE:0:140}')"
  RECIPE_NAME="${BASH_REMATCH[1]}" RECIPE_DIGEST="${BASH_REMATCH[2]}"
fi
{ [ -z "$A2E_RECIPE" ] && [ -z "$A2E_RECIPE_VAL" ]; } \
  || [[ -n "$A2E_RECIPE" && "$A2E_RECIPE_VAL" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}(,[0-9]{4}-[0-9]{2}-[0-9]{2}){0,15}$ ]] \
  || stop "A2E_RECIPE needs A2E_RECIPE_VAL (the tag AlpamayoRecipeVal), the val days YYYY-MM-DD[,…], and only with it (got '${A2E_RECIPE_VAL:0:140}')"
[[ "$A2E_FULL" =~ ^1?$ ]] || stop "A2E_FULL (the tag AlpamayoFull) must be 1 or empty (got '${A2E_FULL:0:20}')"
[ -z "$A2E_FULL" ] || [ -z "$A2E_RECIPE" ] || stop "A2E_FULL trains on PhysicalAI-AV, A2E_RECIPE on recipe data: set one"
[ -n "$STEPS" ] || [ -n "$A2E_RECIPE$A2E_FULL" ] || STEPS=20
[ -z "$STEPS" ] || [[ "$STEPS" =~ ^[1-9][0-9]{0,2}$ ]] || stop "STEPS must be 1-999 (got '$STEPS')"
[[ "$GPUS" =~ ^[148]$ ]] || stop "GPUS (the tag AlpamayoGpus) must be 1, 4 or 8 (got '$GPUS')"
[ -z "$A2E_FULL" ] || [ "$GPUS" = 8 ] || stop "A2E_FULL runs on 8 GPUs, the recipe's count (got '$GPUS')"
[ -z "$SAVE_STEPS" ] || [[ "$SAVE_STEPS" =~ ^[1-9][0-9]{0,5}$ ]] || stop "SAVE_STEPS must be a step count (got '$SAVE_STEPS')"
[ -z "$RESUME_FROM" ] || [ -n "$SAVE_STEPS" ] || stop "RESUME_FROM=$RESUME_FROM needs SAVE_STEPS (only a saving run continues a checkpoint)"
# The only folder that the role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && timeout 1m aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet \
  && RUN_DIR=$(timeout 1m bash -c '. "$1/run_paths.sh" && pai_layout_fetch "$2" && pai_run_dir artifacts alpamayo2edgesft "$3"' \
    _ "$RP" "s3://$BUCKET/code/scripts" "$RUN_ID") \
  || stop "no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"
S3="s3://$BUCKET/${RUN_DIR%/}"
T0=$(date +%s)
OUT="$HOME/out"   # the EXIT trap uploads it
mkdir -p "$OUT/outputs"
# run.json (scripts/lineage/run_manifest.sh). The UI opens <folder>.log.
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpamayo2edgesft "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
phase() {
  echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"
  timeout 1m aws s3 cp "$LOG" "$S3/alpamayo2edgesft.log" --quiet || true
}
finish() {
  local rc=$?
  [ -n "${HB_PID:-}" ] && kill "$HB_PID" 2>/dev/null
  declare -F resume_stop >/dev/null && resume_stop
  timeout 5m aws s3 cp "$OUT/" "$S3/" --recursive --quiet || echo "WARNING: upload of $OUT failed"
  phase "EXIT rc=$rc"
  run_manifest_finish "$rc"
  sudo shutdown -h +2
}
trap finish EXIT
echo "=== alpamayo2edge sft start $(date -u) run=$RUN_ID tag=$TAG steps=$STEPS gpus=$GPUS save_steps=${SAVE_STEPS:-none}${RESUME_FROM:+ resume_from=$RESUME_FROM} ==="

# The GPU count, before any download. A larger host from a path other than the launcher runs on its first GPUS GPUs.
NGPU=$(timeout 2m nvidia-smi -L 2>/dev/null | grep -c '^GPU ')
[ "${NGPU:-0}" -ge "$GPUS" ] || { phase "FAIL: the run uses $GPUS GPUs and this host has ${NGPU:-0} (set the tag AlpamayoGpus)"; exit 1; }
if [ "$NGPU" -gt "$GPUS" ]; then
  CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((GPUS - 1))); export CUDA_VISIBLE_DEVICES
  echo "WARNING: $NGPU GPUs on this host: the run uses GPUs $CUDA_VISIBLE_DEVICES only"
fi
GPU_NAME=$(timeout 2m nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
[ "$GPUS" = 8 ] || echo "WARNING: $GPUS GPUs: upstream trains on eight (try, not supported; docs/design/alpamayo2-edge.md D11)"

# Pinned values from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
# Every pin below must be a commit: a branch or tag moves, and the run has no unpinned mode
A2E_SFT_RECIPES_REF="${A2E_SFT_RECIPES_REF:-$PIN_A2E_SFT_RECIPES_REF}"
[[ "$A2E_SFT_RECIPES_REF" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: A2E_SFT_RECIPES_REF must be a 40-hex commit"; exit 1; }
A2E_REV="${A2E_REV:-$PIN_A2E_REV}"
[[ "$A2E_REV" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: A2E_REV must be a 40-hex commit"; exit 1; }
# The recipe's uv.lock must install the inference code at the 2 Edge bench's commit (checked below)
A2E_REF="${A2E_REF:-$PIN_A2E_REF}"
[[ "$A2E_REF" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: A2E_REF must be a 40-hex commit"; exit 1; }
HF_DATASET_REV="${HF_DATASET_REV:-$PIN_PAI_HF_DATASET_REV}"
[[ "$HF_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: HF_DATASET_REV must be a 40-hex commit"; exit 1; }
# The recipe asks for the CUDA 12.8 toolkit (DeepSpeed needs it): from NVIDIA's apt repository when the AMI has none
CUDA_TOOLKIT_APT_VER="${CUDA_TOOLKIT_APT_VER:-$PIN_CUDA_TOOLKIT_APT_VER}"
CUDA_KEYRING_SHA256="$PIN_CUDA_KEYRING_SHA256"
RECIPES_REPO=https://github.com/NVlabs/alpamayo-recipes.git
CONFIG=sft_joint_single_node_debug EVAL_CONFIG=""
LICENCES=(nvidia/PhysicalAI-Autonomous-Vehicles)
if [ -n "$A2E_RECIPE" ]; then
  # Tartan reads nothing from PhysicalAI-AV: the token check only
  CONFIG=sft_joint_tartan EVAL_CONFIG=sft_eval_trajectory_tartan LICENCES=()
elif [ -n "$A2E_FULL" ]; then
  CONFIG=sft_joint EVAL_CONFIG=sft_eval_trajectory
fi
run_record param tag "$TAG"; run_record param steps "$STEPS"; run_record param gpus "$GPUS"
run_record param save_steps "$SAVE_STEPS"; run_record param config "$CONFIG"
run_record param recipe "$A2E_RECIPE"; run_record param recipe_val_days "$A2E_RECIPE_VAL"
run_record model nvidia/Alpamayo2-Edge "$A2E_REV" hf
run_record code alpamayo-recipes "$RECIPES_REPO" "$A2E_SFT_RECIPES_REF"
[ -n "$A2E_RECIPE" ] \
  || run_record input hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles physicalai_av "$HF_DATASET_REV"

cd "$HOME"
# The HF token (Secrets Manager, scripts/hf_token.sh) and the licence of the gated PhysicalAI-AV dataset, before the
# clone, the environment and the downloads. The model is not gated (THIRD_PARTY_LICENSES.md).
# hf_token_check has its own timeout (120 s)
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" "$HOME/hf_token.sh" --quiet && . "$HOME/hf_token.sh" && hf_token_export \
  && hf_token_check ${LICENCES[@]+"${LICENCES[@]}"} || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; exit 1; }
run_record hf_account "$HF_ACCOUNT"   # the account name only, never the token

# On the NVMe instance store: a checkpoint is about 35-40 GB
WORK=$HOME
if [ -d /scratch ] && mkdir -p /scratch/work; then WORK=/scratch/work; else echo "WARNING: no /scratch: the work goes to the root volume"; fi
export HF_HOME="$WORK/hf"
OUTDIR="$WORK/outputs/$TAG"
# RESUME_FROM continues through the recipe's own trainer.resume_from_checkpoint (docs/design/spot-resume.md)
if [ -n "$SAVE_STEPS" ]; then
  [ "$WORK" != "$HOME" ] || { phase "FAIL: SAVE_STEPS needs /scratch (the checkpoints do not fit the root volume)"; exit 1; }
  RESUME_DIR=$WORK/resume
  timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/resume.sh" "$HOME/resume.sh" --quiet && . "$HOME/resume.sh" \
    && resume_begin alpamayo2edgesft "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts" \
    || { phase "FAIL: SAVE_STEPS needs scripts/resume.sh and resume.py (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
fi

phase "setup"
T_A=$(date +%s)
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$HOME/fetch_verified.sh" --quiet \
  && timeout 10m bash -c '. "$HOME/fetch_verified.sh" && install_uv' \
  || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
CUDA_HOME=/usr/local/cuda-12.8 CUDA_FROM=ami
if [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
  phase "setup: cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER (the AMI has no CUDA 12.8)"
  # The DLAMI is Ubuntu 22.04. Only the pinned version installs: without it in the signed index (exit 3), the run
  # stops before the clone and names the pin to move
  CUDA_KEYRING_SHA256="$CUDA_KEYRING_SHA256" CUDA_TOOLKIT_APT_VER="$CUDA_TOOLKIT_APT_VER" timeout 30m bash -c '
    . "$HOME/fetch_verified.sh" || exit 1
    grep -rqs developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64 /etc/apt/sources.list /etc/apt/sources.list.d/ \
      || { fetch_verified https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb "$CUDA_KEYRING_SHA256" /tmp/cuda-keyring.deb \
           && sudo dpkg -i /tmp/cuda-keyring.deb; } || exit 1
    sudo apt-get -o DPkg::Lock::Timeout=600 update -q || exit 1
    apt-cache show "cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER" >/dev/null 2>&1 || exit 3
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q "cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER"'
  RC=$?
  [ "$RC" != 3 ] || { phase "FAIL: NVIDIA's apt repository has no cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER: move the pin CUDA_TOOLKIT_APT_VER in pins/pins.toml (pai pins show CUDA_TOOLKIT_APT_VER), then deploy PhysicalAiAutoBase"; exit 1; }
  [ "$RC" = 0 ] || { phase "FAIL: cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER from NVIDIA's apt repository (rc=$RC)"; exit 1; }
  CUDA_FROM="apt $CUDA_TOOLKIT_APT_VER"
fi
"$CUDA_HOME/bin/nvcc" --version | grep -q "release 12.8," || { phase "FAIL: $CUDA_HOME/bin/nvcc is not CUDA 12.8"; exit 1; }
run_record param cuda_toolkit "12.8 ($CUDA_FROM)"
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
RECIPES="$WORK/alpamayo-recipes"
RECIPE="$RECIPES/recipes/alpamayo2edge_sft"
rm -rf "$RECIPES"
{ git init -q "$RECIPES" && git -C "$RECIPES" remote add origin "$RECIPES_REPO" \
    && timeout 10m git -C "$RECIPES" fetch -q --depth 1 origin "$A2E_SFT_RECIPES_REF" \
    && git -C "$RECIPES" -c advice.detachedHead=false checkout -q FETCH_HEAD \
    && [ "$(git -C "$RECIPES" rev-parse HEAD)" = "$A2E_SFT_RECIPES_REF" ] && [ -d "$RECIPE" ]; } \
  || { phase "FAIL: cannot check out recipes/alpamayo2edge_sft of $RECIPES_REPO at $A2E_SFT_RECIPES_REF"; exit 1; }
# A recipe commit that moves alpamayo2-edge off A2E_REF needs its own review and pin
A2E_LOCK_SRC=$(awk '/^\[\[package\]\]$/ { top = 1; name = ""; next }
  /^\[/ { top = 0; next }
  top && /^name = / { name = $0; next }
  top && name == "name = \"alpamayo2-edge\"" && /^source = / { print }' "$RECIPE/uv.lock")
[ "$A2E_LOCK_SRC" = "source = { git = \"https://github.com/NVlabs/alpamayo2-edge.git?rev=$A2E_REF#$A2E_REF\" }" ] \
  || { phase "FAIL: the alpamayo2-edge package of the recipe's uv.lock is not at A2E_REF $A2E_REF (${A2E_LOCK_SRC:-no source})"; exit 1; }
run_record code alpamayo2-edge https://github.com/NVlabs/alpamayo2-edge.git "$A2E_REF"
# The recipe's uv.lock with hashes. All that builds uses the hash-pinned tools of sft-build-requirements.txt with
# --no-build-isolation, so no unpinned backend runs (D11). --inexact keeps those tools during the sync. No step here
# gets the HF token.
export UV_PROJECT_ENVIRONMENT="$WORK/venv-a2esft"
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
BUILD_REQ="$HOME/alpamayo2edge-sft-build-requirements.txt"
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/alpamayo2edge/sft-build-requirements.txt" "$BUILD_REQ" --quiet \
  || { phase "FAIL: no scripts/alpamayo2edge/sft-build-requirements.txt (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
cd "$RECIPE"
{ env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 5m uv venv -q --python 3.12 "$UV_PROJECT_ENVIRONMENT" \
    && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 5m uv pip install -q --python "$PY" --require-hashes --no-deps \
      --only-binary=:all: -r "$BUILD_REQ" \
    && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 30m uv sync --locked --no-dev --inexact --no-build-isolation \
      --python 3.12; } \
  || { phase "FAIL: the environment (the pinned build tools, then the locked sync of recipes/alpamayo2edge_sft)"; exit 1; }
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
timeout 5m "$PY" -c 'import sys, torch, transformers, deepspeed
ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "transformers",
      transformers.__version__, "deepspeed", deepspeed.__version__, "gpus", torch.cuda.device_count(), "bf16", ok)
sys.exit(0 if ok else 1)' || { phase "FAIL: the environment has no CUDA GPU with BF16 (the recipe needs BF16-capable GPUs)"; exit 1; }
T_SETUP=$(( $(date +%s) - T_A ))
phase "setup done ${T_SETUP}s"

if [ -n "$A2E_RECIPE" ]; then phase "download Alpamayo2-Edge and the recipe data $RECIPE_NAME"
elif [ -n "$A2E_FULL" ]; then phase "download Alpamayo2-Edge and the PhysicalAI-AV chunks of the recipe"
else phase "download Alpamayo2-Edge and PhysicalAI-AV chunk 0"; fi
T_A=$(date +%s)
MODEL_DIR="$WORK/ckpt/alpamayo2-edge"
PAI_DIR="$WORK/pai"
DATA_DIR="$WORK/tartan"
SPLIT="$OUT/outputs/split.json"
LIC_INPUTS=(--input hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles)   # recipe data replaces it below
timeout 15m "$PY" -I -c 'import sys
from huggingface_hub import snapshot_download
snapshot_download("nvidia/Alpamayo2-Edge", revision=sys.argv[1], local_dir=sys.argv[2])' "$A2E_REV" "$MODEL_DIR" \
  || { phase "FAIL: Alpamayo2-Edge download at $A2E_REV"; exit 1; }
if [ -n "$A2E_RECIPE" ]; then
  # The recipe.json files must give the plan's digest: a set that changed after the plan stops here, before the data
  RJ="$WORK/recipe-json" RS="$HOME/recipe_split.py"
  mkdir -p "$RJ" "$DATA_DIR"
  timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/alpamayo2edge/recipe_split.py" "$RS" --quiet \
    || { phase "FAIL: no scripts/alpamayo2edge/recipe_split.py (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  KEYS=$(timeout 5m aws s3api list-objects-v2 --bucket "$BUCKET" --prefix ncore/ \
    --query "Contents[?ends_with(Key, '/recipe/$RECIPE_NAME/recipe.json')].Key" --output text) \
    || { phase "FAIL: cannot list ncore/ of s3://$BUCKET"; exit 1; }
  KEYS=$(tr '\t' '\n' <<< "$KEYS" | grep -v -e '^None$' -e '^$' | sort)
  [ -n "$KEYS" ] || { phase "FAIL: no ncore/…/recipe/$RECIPE_NAME/recipe.json in s3://$BUCKET (pai data samples --format recipe --name $RECIPE_NAME)"; exit 1; }
  n=0; : > "$WORK/recipe-json.list"
  while read -r k; do n=$((n + 1)); printf 's3://%s/%s %s/%03d.json\n' "$BUCKET" "$k" "$RJ" "$n" >> "$WORK/recipe-json.list"; done <<< "$KEYS"
  timeout 10m bash -c 'while read -r src dst; do timeout 2m aws s3 cp "$src" "$dst" --quiet || exit 1; done' < "$WORK/recipe-json.list" \
    || { phase "FAIL: cannot download the recipe.json files of $RECIPE_NAME"; exit 1; }
  GOT=$(sha256sum "$RJ"/*.json | cut -c1-64 | sort | sha256sum | cut -c1-64)
  [ "$GOT" = "$RECIPE_DIGEST" ] \
    || { phase "FAIL: the recipe.json files of $RECIPE_NAME have the digest $GOT, the plan saw $RECIPE_DIGEST: plan and start again"; exit 1; }
  # The split before the data, so a bad split costs no download
  timeout 2m python3 -I "$RS" "$SPLIT" --val-day "$A2E_RECIPE_VAL" "$RJ"/*.json \
    || { phase "FAIL: the split of $RECIPE_NAME with val days $A2E_RECIPE_VAL (above)"; exit 1; }
  # Only the paths that recipe_split.py files allows, each checked against the sha256 of its recipe.json
  : > "$WORK/recipe-data.list"; : > "$DATA_DIR/files.sha256"
  n=0 LIC_INPUTS=()
  while read -r k; do
    n=$((n + 1)); j=$(printf '%s/%03d.json' "$RJ" "$n")
    L=$(timeout 1m python3 -I "$RS" files "$j") || { phase "FAIL: the files of s3://$BUCKET/$k (above)"; exit 1; }
    printf '%s\n' "$L" >> "$DATA_DIR/files.sha256"
    while read -r _ rel; do printf 's3://%s/%s %s/%s\n' "$BUCKET" "${k%recipe.json}$rel" "$DATA_DIR" "$rel" >> "$WORK/recipe-data.list"; done <<< "$L"
    run_record input "s3://$BUCKET/${k%recipe.json}" recipe "$(sha256sum < "$j" | cut -c1-64)"
    LIC_INPUTS+=(--input "s3://$BUCKET/${k%recipe.json}")
  done <<< "$KEYS"
  timeout 30m bash -c 'while read -r src dst; do timeout 5m aws s3 cp "$src" "$dst" --quiet || exit 1; done' < "$WORK/recipe-data.list" \
    || { phase "FAIL: cannot download the recipe data of $RECIPE_NAME"; exit 1; }
  (cd "$DATA_DIR" && timeout 10m sha256sum -c --quiet files.sha256) \
    || { phase "FAIL: a file of the recipe data of $RECIPE_NAME does not match its recipe.json"; exit 1; }
  rm -f "$DATA_DIR/files.sha256"
  du -sh "$MODEL_DIR" "$DATA_DIR"
elif [ -n "$A2E_FULL" ]; then
  # The README's chunks of sft_base.yaml (half open), with its six cameras. Each call has its own time limit.
  cd "$RECIPES"
  for c in 729-744 1134-1145; do
    timeout 45m "$PY" scripts/download_pai.py --revision "$HF_DATASET_REV" --profile edge --chunk-ids "$c" \
      --camera camera_cross_left_120fov camera_front_wide_120fov camera_cross_right_120fov camera_rear_left_70fov \
        camera_rear_right_70fov camera_front_tele_30fov --labels egomotion --output-dir "$PAI_DIR" \
      || { phase "FAIL: PhysicalAI-AV download of the chunks $c at $HF_DATASET_REV"; exit 1; }
  done
  du -sh "$MODEL_DIR" "$PAI_DIR"
else
  cd "$RECIPES"
  timeout 30m "$PY" scripts/download_pai.py --revision "$HF_DATASET_REV" --profile edge --chunk-ids 0-1 \
    --camera camera_front_wide_120fov --labels egomotion --output-dir "$PAI_DIR" \
    || { phase "FAIL: PhysicalAI-AV download at $HF_DATASET_REV"; exit 1; }
  du -sh "$MODEL_DIR" "$PAI_DIR"
fi
if [ -n "$EVAL_CONFIG" ]; then
  # The licence of the weights and their notices, before the training (scripts/lineage/model_licence.py, with
  # sources.py next to it): the LICENSE and the card of the snapshot at A2E_REV, and the source of each recording.
  # LICENSE.OpenMDW-1.1 and NOTICE go into the model files of model/ below; run.json gets the licence block after their
  # upload
  LIC="$WORK/licence"
  mkdir -p "$HOME/lineage" \
    && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/lineage/model_licence.py" "$HOME/lineage/model_licence.py" --quiet \
    && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/lineage/sources.py" "$HOME/lineage/sources.py" --quiet \
    && timeout 1m python3 -I "$HOME/lineage/model_licence.py" write --snapshot "$MODEL_DIR" --model nvidia/Alpamayo2-Edge \
      --revision "$A2E_REV" --run "alpamayo2edgesft/$RUN_ID" ${LIC_INPUTS[@]+"${LIC_INPUTS[@]}"} --out "$LIC" \
      --made "the model files of the last checkpoint of the Alpamayo 2 Edge SFT recipe (recipes/alpamayo2edge_sft of NVlabs/alpamayo-recipes, $CONFIG)" \
    || { phase "FAIL: the licence of nvidia/Alpamayo2-Edge at $A2E_REV (above; scripts/lineage/model_licence.py)"; exit 1; }
fi
T_DL=$(( $(date +%s) - T_A ))
phase "download done ${T_DL}s"

# The recipe's keys only. Debug mode adds ZeRO-3, else each GPU holds the whole FP32 state (D11), and the fixed sample
# time: with one camera, a random time can put the history before the clip (ValueError). Tartan runs the temporal-only
# audit with its default buffers (24 h, the 250 m bound not checked).
if [ -n "$A2E_RECIPE" ]; then
  DATA_ARGS=("driving.data_root=$DATA_DIR" "driving.split_manifest=$SPLIT" driving.split_audit.temporal_only=true
             driving.split_audit.min_time_gap_seconds=86400 driving.split_audit.min_location_gap_m=250)
  TRAIN_ARGS=("model.pretrained_model_name_or_path=$MODEL_DIR" "${DATA_ARGS[@]}" "paths.output_dir=$OUTDIR"
              trainer.report_to=none)
  [ -z "$STEPS" ] || TRAIN_ARGS+=("trainer.max_steps=$STEPS")
  INPUT_ID=$(printf '%s %s' "$A2E_RECIPE" "$A2E_RECIPE_VAL" | sha256sum | cut -d' ' -f1)
  # The split audit, as the README runs it before the training
  cd "$RECIPE"
  timeout 10m "$PY" -m alpamayo2edge_sft.prepare_driving_splits --dataset tartan --manifest "$SPLIT" \
    --min-time-gap-seconds 86400 --min-location-gap-m 250 --temporal-only --output "$OUT/outputs/split_audit.json" \
    || { phase "FAIL: the recipe's audit of the split (prepare_driving_splits; outputs/split_audit.json)"; exit 1; }
else
  DATA_ARGS=("data.train_dataset.local_dir=$PAI_DIR" "data.val_dataset.local_dir=$PAI_DIR")
  TRAIN_ARGS=("model.pretrained_model_name_or_path=$MODEL_DIR" "${DATA_ARGS[@]}" "paths.output_dir=$OUTDIR"
              trainer.report_to=none)
  [ -z "$STEPS" ] || TRAIN_ARGS+=("trainer.max_steps=$STEPS")
  # The release at HF_DATASET_REV has no split column for the recipe's filter. Its chunk ranges keep training and
  # validation apart by drive session (assets/pai_driving_disjoint_chunks.json). The evaluation gets the same keys.
  if [ -n "$A2E_FULL" ]; then
    SPLIT_ARGS=(data.train_dataset.split=null data.val_dataset.split=null)
    DATA_ARGS+=("${SPLIT_ARGS[@]}"); TRAIN_ARGS+=("${SPLIT_ARGS[@]}")
  fi
  [ -n "$A2E_FULL" ] || TRAIN_ARGS+=(trainer.deepspeed=configs/deepspeed/zero3.json
    data.train_dataset.random_keyframes=false data.train_dataset.use_default_keyframe=true)
  # the downloaded data: names and sizes, without the downloader's manifest and cache (they hold times)
  INPUT_ID=$(cd "$PAI_DIR" && find . -path ./.cache -prune -o -type f ! -name download_manifest.json -printf '%P %s\n' | sort | sha256sum | cut -d' ' -f1)
fi
RESUMED=""
if [ -n "$SAVE_STEPS" ]; then
  # What RESUME_FROM must match: the GPU count too, as DeepSpeed keeps one state per GPU
  resume_identity request "STEPS=$STEPS"; resume_identity config "ngpu=$GPUS"
  resume_identity code "$(sha256sum < "$0" | cut -d' ' -f1)"; resume_identity code "$A2E_SFT_RECIPES_REF"
  resume_identity models "$A2E_REV"
  resume_identity inputs "$INPUT_ID"
  resume_check "$RESUME_FROM" || { phase "FAIL: $RESUME_ERROR"; exit 1; }
  [ "$RESUME_SOURCE" = from ] && run_record parent alpamayo2edgesft "$RESUME_FROM" "$RESUME_FROM_URI"   # its folder
  # Past the restore's time limit, the run starts from step 0
  if RESUME_PY_TIMEOUT=30m resume_restore set "$WORK/restored"; then
    RESUMED=$(sed -n 's/.*checkpoint-\([0-9]*\)$/\1/p' <<< "$RESUME_SET_FILE")
    TRAIN_ARGS+=("trainer.resume_from_checkpoint=$WORK/restored/$RESUME_SET_FILE")
  fi
  TRAIN_ARGS+=(trainer.save_strategy=steps "trainer.save_steps=$SAVE_STEPS")
  # transformers writes trainer_state.json last
  resume_saver_start "$OUTDIR" 'checkpoint-*' '' trainer_state.json
fi
# No metric leaves the account: the results are confidential. The rendezvous and the NCCL and Gloo bootstrap stay on
# loopback (one node, and GpuSg has no ingress).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 \
  WANDB_MODE=disabled NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
( while sleep 120; do timeout 1m aws s3 cp "$LOG" "$S3/alpamayo2edgesft.log" --quiet || true; done ) & HB_PID=$!
phase "train $CONFIG gpus=$GPUS steps=${STEPS:-all epochs}${RESUMED:+ resumed from step $RESUMED}"
cd "$RECIPE"
T_A=$(date +%s)
# A Traceback and no log growth for TRAIN_STALL_S seconds stop the training
: > "$OUT/train.log"
( last=-1 since=$(date +%s)
  while sleep "${TRAIN_POLL_S:-20}"; do
    n=$(wc -c < "$OUT/train.log"); now=$(date +%s)
    [ "$n" = "$last" ] || { last=$n; since=$now; }
    [ $((now - since)) -ge "${TRAIN_STALL_S:-300}" ] && grep -q 'Traceback (most recent call last)' "$OUT/train.log" || continue
    echo "train: a process raised an error and the training stopped: the runner ends it"
    pkill -TERM -f 'alpamayo2edge_sft.train_hf'; break
  done ) & TRAIN_WATCH=$!
timeout 180m torchrun --standalone --nproc_per_node "$GPUS" -m alpamayo2edge_sft.train_hf \
  --config-path pkg://alpamayo2edge_sft/configs --config-name "$CONFIG" "${TRAIN_ARGS[@]}" 2>&1 | tee "$OUT/train.log"
RC=${PIPESTATUS[0]}
kill "$TRAIN_WATCH" 2>/dev/null
T_TRAIN=$(( $(date +%s) - T_A ))
kill "$HB_PID" 2>/dev/null; HB_PID=""
if [ -n "$SAVE_STEPS" ]; then resume_stop; [ "$RC" = 0 ] && resume_release; fi
# The small outputs only (with SAVE_STEPS, resume/ holds the checkpoints)
find "$OUTDIR" -maxdepth 1 -type f \( -name '*.json' -o -name '*.yaml' \) -exec cp {} "$OUT/outputs/" \; 2>/dev/null

# Tartan and Full mode, after a good training: the evaluation, then the last checkpoint's model files in model/
T_EVAL=0
if [ -n "$EVAL_CONFIG" ] && [ "$RC" = 0 ]; then
  phase "evaluate $EVAL_CONFIG: the base model and each checkpoint"
  T_A=$(date +%s)
  timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/alpamayo2edge/sft_eval.sh" "$HOME/sft_eval.sh" --quiet \
    || { phase "FAIL: no scripts/alpamayo2edge/sft_eval.sh (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  timeout 150m bash "$HOME/sft_eval.sh" "$PY" "$EVAL_CONFIG" "$GPUS" "$MODEL_DIR" "$OUTDIR" "$WORK/eval" \
    "$OUT/outputs" "${DATA_ARGS[@]}" || { RC=$?; phase "FAIL: the evaluation rc=$RC (outputs/eval/)"; }
  T_EVAL=$(( $(date +%s) - T_A ))
  LAST=$(find "$OUTDIR" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' | sort -t- -k2 -n | tail -n 1)
  if [ -n "$LAST" ]; then
    LAST="$OUTDIR/$LAST"
    MODEL_OUT="$WORK/model-out/$(basename "$LAST")"
    mkdir -p "$MODEL_OUT"
    find "$LAST" -maxdepth 1 -type f ! -name 'optimizer*' ! -name 'scheduler*' ! -name 'rng_state*' \
      ! -name 'training_args.bin' ! -name 'zero_to_fp32.py' ! -name latest -exec cp {} "$MODEL_OUT/" \;
    # The licence of the weights and their notices go with the model files (written before the training, above)
    if cp "$LIC"/LICENSE.* "$LIC/NOTICE" "$MODEL_OUT/"; then
      phase "upload the model files of $(basename "$LAST") with the licence files"
      if timeout 20m aws s3 cp "$WORK/model-out/" "$S3/model/" --recursive --quiet; then
        run_record licence "$(timeout 1m python3 -I "$HOME/lineage/model_licence.py" record --out "$LIC" \
          --at "model/$(basename "$LAST")/")"
      else
        RC=1; phase "FAIL: the upload of the model files to $S3/model/"
      fi
    else
      RC=1; phase "FAIL: no licence files in $LIC: the model files are not uploaded"
    fi
  fi
fi

# The steady s/step skips the first steps: they include the compile and load
python3 -I - "$TAG" "$GPUS" "$RC" "$T_SETUP" "$T_DL" "$T_TRAIN" "$STEPS" "$GPU_NAME" "$SAVE_STEPS" "$RESUMED" \
  "$A2E_SFT_RECIPES_REF" "$A2E_REV" "$HF_DATASET_REV" "$OUT/train.log" "$OUT/outputs/train_results.json" \
  "$CONFIG" "$A2E_RECIPE" "$A2E_RECIPE_VAL" "$T_EVAL" "$OUT/outputs/comparison.json" << 'PYEOF' > "$OUT/result.json"
import json, os, re, sys
(tag, gpus, rc, t_setup, t_dl, t_train, steps, gpu, save_steps, resumed, recipes_ref, a2e_rev, dataset_rev, log,
 results, config, recipe, val_days, t_eval, comparison) = sys.argv[1:]
txt = open(log, errors="ignore").read()
total = steps or r"\d+"  # the full training's progress bar counts the recipe's own update total
its = [(int(n), float(v) if unit == "s/it" else 1 / float(v))
       for n, v, unit in re.findall(r"(\d+)/%s \[[0-9:<]+, *([\d.]+)(s/it|it/s)\]" % total, txt) if float(v) > 0]
warm = max(3, (int(steps) if steps else len(its)) // 4)
steady = [s for n, s in its if n > warm and (not resumed or n > int(resumed) + 3)]
losses = [float(x) for x in re.findall(r"'loss': '?([\d.]+)", txt)]
try:
    train = json.load(open(results))
except (OSError, ValueError):
    train = {}
res = {"tag": tag, "recipe": "alpamayo2edge_sft", "config": config, "deepspeed": "zero3",
       "recipes_ref": recipes_ref, "a2e_rev": a2e_rev, "gpu": gpu, "ngpu": int(gpus),
       "rc": int(rc), "steps": int(steps) if steps else None, "setup_s": int(t_setup), "download_s": int(t_dl),
       "train_s": int(t_train), "samples": len(its), "loss_first": losses[0] if losses else None,
       "loss_last": losses[-1] if losses else None,
       "oom": "OutOfMemory" in txt, "save_steps": int(save_steps) if save_steps else None,
       "resumed_from_step": int(resumed) if resumed else None,
       "peak_memory_allocated_gib": train.get("train_peak_cuda_memory_allocated_gib"),
       "peak_memory_reserved_gib": train.get("train_peak_cuda_memory_reserved_gib")}
if recipe:
    res.update(recipe_data=recipe, val_days=val_days.split(","))
if recipe or config == "sft_joint":
    res.update(eval_s=int(t_eval), comparison="outputs/comparison.json" if os.path.isfile(comparison) else None)
if not recipe:
    res["dataset_rev"] = dataset_rev
if steady:
    res["sec_per_step"] = round(sum(steady) / len(steady), 2)
elif its:
    res["sec_per_step_partial"] = round(its[-1][1], 2)
print(json.dumps(res))
PYEOF
cat "$OUT/result.json"
[ "$RC" = 0 ] || { phase "FAIL: training or evaluation rc=$RC (train.log, outputs/eval/)"; exit 1; }
phase "ALL DONE total=$(( $(date +%s) - T0 ))s"
