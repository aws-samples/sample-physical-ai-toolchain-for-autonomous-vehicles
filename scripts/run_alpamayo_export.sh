#!/bin/bash
# =============================================================================
# run_alpamayo_export.sh — export Alpamayo (1) to TensorRT Edge-LLM ONNX, build the engines and the loop for an AWS
# GPU, and measure the accuracy against the PyTorch reference (launch alpamayo-export; docs/design/alpamayo-export.md)
#
# Inputs: ALPAMAYO_CHECKPOINT=s3://<bucket>/datasets/alpamayo/<name>/ (an R1 fine-tune, empty = the pinned R1) and its
#   ckpt_check.py digest, EVAL_CLIPS (the clips of the accuracy check), SEED (the reference uses SEED and SEED+1),
#   WRITE_PLUGIN=1 (also upload runtime/ and the plugin wheel; needs EVAL_CLIPS, D7)
# Steps (bad input stops the run before the GPU time): the inputs -> the HF token and licence if EVAL_CLIPS is set ->
#   the shared cache (read-only) -> download and check the checkpoint (scripts/alpamayo_export/ckpt_check.py: only
#   allowlisted files; no pickle, .py, auto_map, ${…} or a _target_ that the pinned R1 does not have; before any
#   third-party code reads it) -> the export -> the native build -> the comparison. Each section below (--- N. … ---)
#   is one step.
# The run writes only to its run folder (AlpamayoExportInstanceRole, stacks/alpamayo_export_stack.py). runtime/ and the
#   wheel stay on the instance without WRITE_PLUGIN=1 (D10).
# Licence: the R1 weights are under OpenMDW-1.1 and the code under Apache-2.0; the exported ONNX and engines are made
#    from those weights (THIRD_PARTY_LICENSES.md "Licence notes for operators", design D10). onnx/ and engines/sm120/
#    each hold LICENSE.OpenMDW-1.1 (the LICENSE of R1 at A1_REV) and a NOTICE, listed in their SHA256SUMS
#    (scripts/lineage/model_licence.py; the licence block of run.json). This sample is not for use in a vehicle
#    (DISCLAIMER.md)
# WARNING: the values made from PhysicalAI-AV (the trajectories, reasoning text and metrics in accuracy/) are
#    confidential under the dataset licence. Keep them in the artifacts bucket (private) and on the desktop only. Do not put
#    measured values in the params of run.json (the lineage copies the params out of the artifacts bucket)
# Spot interruption: start again with the same RUN_ID, as no partial state is saved (docs/design/spot-resume.md D1)
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
# Only from the starter of the run: without it, the runner stops after its billing guard
RUN_ID="${RUN_ID:-}"
W=/home/ubuntu/alpamayo-export
mkdir -p "$W/out"
LOG=$W/alpamayo-export.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard: 10 minutes before the user data's shutdown -h +UD_GUARD_MIN (from the starter of the run)
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch alpamayo-export)"; sudo shutdown -h +2; exit 1; }
sudo shutdown -h +$(( UD_GUARD_MIN - 10 )) 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpamayo-export)"; sudo shutdown -h +2; exit 1; }
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts alpamayo-export "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpamayo-export "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/alpamayo-export.log" --quiet || true; }
trap 'RC_EXIT=$?; phase "EXIT trap"; run_manifest_finish "$RC_EXIT"; aws s3 cp "$LOG" "$S3/alpamayo-export.log" --quiet; sudo shutdown -h +2' EXIT
fail() { phase "FAIL: $*"; exit 1; }
retry3() { local i; for i in 1 2 3; do "$@" && return 0; sleep 15; done; return 1; }
# Pinned values, generated from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
ALPAMAYO_CHECKPOINT="${ALPAMAYO_CHECKPOINT:-}"
ALPAMAYO_CHECKPOINT_SHA256="${ALPAMAYO_CHECKPOINT_SHA256:-}"
EVAL_CLIPS="${EVAL_CLIPS:-}"
SEED="${SEED:-0}"
WRITE_PLUGIN="${WRITE_PLUGIN:-0}"
# The revision of the accuracy check clips (a gated dataset)
HF_DATASET_REV="${HF_DATASET_REV:-$PIN_PAI_HF_DATASET_REV}"
PAI_HF_DATASET=nvidia/PhysicalAI-Autonomous-Vehicles
# The PyTorch R1 of the reference, with its uv.lock
ALPAMAYO_R1_REPO=https://github.com/NVlabs/alpamayo.git
ALPAMAYO_R1_REF="${ALPAMAYO_R1_REF:-$PIN_ALPAMAYO_R1_REF}"
# The pin step makes export-requirements.txt for this version
EDGE_LLM_REPO=https://github.com/NVIDIA/TensorRT-Edge-LLM
EDGE_LLM_VERSION="$PIN_EDGE_LLM_VERSION"
EDGE_LLM_REF="${EDGE_LLM_REF:-$PIN_EDGE_LLM_REF}"   # the commit of the tag v$PIN_EDGE_LLM_VERSION
# The AlpaSim commit that the plugin builds on: the same as run_alpasim.sh ALPASIM_REF (D7)
ALPASIM_REF="${ALPASIM_REF:-$PIN_ALPASIM_REF}"
# The SM120 x86 set of the Edge-LLM tag (packaging/variants.toml), at pinned versions of NVIDIA's ubuntu2204 apt
# repository (D5). A missing version stops the run.
CUDA_CTK_VERSION="${CUDA_CTK_VERSION:-$PIN_CUDA_CTK_VERSION}"
CUDA_APT_VERSION="${CUDA_APT_VERSION:-$PIN_CUDA_APT_VERSION}"
CURAND_APT_VERSION="${CURAND_APT_VERSION:-$PIN_CURAND_APT_VERSION}"
TENSORRT_VERSION="${TENSORRT_VERSION:-$PIN_TENSORRT_VERSION}"
TENSORRT_APT_VERSION="${TENSORRT_APT_VERSION:-$PIN_TENSORRT_APT_VERSION}"
# Not cuda-toolkit-13-2: it adds tools such as nsight and unused libraries
CUDA_APT_PACKAGES=(cuda-nvcc-13-2 cuda-crt-13-2 libnvvm-13-2 libnvptxcompiler-13-2 cuda-cudart-13-2 cuda-cudart-dev-13-2
  cuda-nvrtc-13-2 cuda-nvrtc-dev-13-2 cuda-cccl-13-2 cuda-driver-dev-13-2 cuda-culibos-dev-13-2 cuda-toolkit-13-2-config-common)
CURAND_APT_PACKAGES=(libcurand-13-2 libcurand-dev-13-2)
TENSORRT_APT_PACKAGES=(libnvinfer11 libnvinfer-dev libnvinfer-headers-dev libnvinfer-safe-headers-dev
  libnvinfer-headers-plugin-dev libnvonnxparsers11 libnvonnxparsers-dev)
# The tag's prebuilt CuTe DSL artefact: CMake selects it by the major of CUDA_CTK_VERSION
CUTE_DSL_ARTIFACT=cutedsl_x86_64_sm_120_cuda13.tar.gz
CUTE_DSL_SHA256="${CUTE_DSL_SHA256:-$PIN_CUTE_DSL_SHA256}"
# The base model files other than the weights
QWEN3_VL_REPO=Qwen/Qwen3-VL-8B-Instruct
QWEN3_VL_REV="${QWEN3_VL_REV:-$PIN_QWEN3_VL_REV}"
# The preprocessor and tokenizer of the reference preprocessing (EVAL_CLIPS only)
QWEN3_VL_2B_REPO=Qwen/Qwen3-VL-2B-Instruct
QWEN3_VL_2B_REV="${QWEN3_VL_2B_REV:-$PIN_QWEN3_VL_2B_REV}"
# As Edge-LLM's Alpamayo example, FP16 only. No launcher can change them.
EXPORT_OPTS=(--max-kv-cache-capacity 4096)
EXPORT_TIMEOUT_MIN=90      # the export (run.json phase times show the real time)
REFERENCE_TIMEOUT_MIN=60   # the reference (the maximum clip count × 2 seeds)
NATIVE_TIMEOUT_MIN=60      # each of apt, the checkout, the cmake configure and the build
ENGINE_TIMEOUT_MIN=90      # one engine builder
EXPORTED_TIMEOUT_MIN=60    # the exported side (the engine load and the maximum clip count)
# The tag's SM120 x86 settings (packaging/variants.toml, wheellib/payload.py). EDGELLM_WHEEL_PAYLOAD_DIR only keeps
# CMake from its default architecture list. ENABLE_CUTE_DSL=ALL (upstream's advice for customer builds) has the fmha
# that the attention plugin needs.
CMAKE_OPTS=(-DCMAKE_BUILD_TYPE=Release -DTRT_PACKAGE_DIR=/usr "-DCUDA_CTK_VERSION=$CUDA_CTK_VERSION" -DCMAKE_CUDA_ARCHITECTURES=120
  -DEDGELLM_WHEEL_PAYLOAD_DIR=payload -DCUTE_DSL_ARTIFACT_TAG=sm_120 -DENABLE_CUTE_DSL=ALL)
NATIVE_TARGETS=(NvInfer_edgellm_plugin llm_build visual_build action_build pai_action_loop)
# As the upstream Alpamayo example. export.json engine_build records them for an engine build from onnx/.
LLM_BUILD_OPTS=(--max-input-len 3424 --max-kv-cache-capacity 4096 --max-batch-size 6)
VISUAL_BUILD_OPTS=(--min-image-tokens 160 --max-image-tokens 18432 --max-image-tokens-per-image 192)
ACTION_BUILD_OPTS=(--max-batch-size 6)
# The packages that can be copied into runtime/: the same names as runtime_tree.py RUNTIME_PACKAGES
RUNTIME_PACKAGE_ARGS=(--package "libnvinfer11=$TENSORRT_APT_VERSION" --package "libnvonnxparsers11=$TENSORRT_APT_VERSION"
  --package "cuda-cudart-13-2=$CUDA_APT_VERSION" --package "cuda-nvrtc-13-2=$CUDA_APT_VERSION"
  --package "libcurand-13-2=$CURAND_APT_VERSION")
# cuda-keyring_1.1-1_all.deb: the sha256 that NVIDIA's Packages index lists for it
CUDA_KEYRING_SHA256="$PIN_CUDA_KEYRING_SHA256"
LICENCE_NOTE="Alpamayo-R1-10B: weights OpenMDW-1.1, code Apache-2.0 (licence notes: THIRD_PARTY_LICENSES.md); the exported ONNX is made from those weights"

# --- 0. Inputs (the same value rules as stages.py) ---
CK_NAME=""
if [ -n "$ALPAMAYO_CHECKPOINT" ]; then
  CK_NAME="${ALPAMAYO_CHECKPOINT#s3://$BUCKET/datasets/alpamayo/}"
  [[ "$ALPAMAYO_CHECKPOINT" == "s3://$BUCKET/datasets/alpamayo/"* ]] && [[ "$CK_NAME" =~ ^[A-Za-z0-9._-]{1,128}/$ ]] \
    && [ "$CK_NAME" != ./ ] && [ "$CK_NAME" != ../ ] \
    || fail "ALPAMAYO_CHECKPOINT must be s3://$BUCKET/datasets/alpamayo/<name>/ (what AlpamayoExportInstanceRole reads)"
  CK_NAME="${CK_NAME%/}"
fi
[ -z "$ALPAMAYO_CHECKPOINT_SHA256" ] || { [ -n "$ALPAMAYO_CHECKPOINT" ] && [[ "$ALPAMAYO_CHECKPOINT_SHA256" =~ ^[0-9a-f]{64}$ ]]; } \
  || fail "ALPAMAYO_CHECKPOINT_SHA256 must be 64 hex characters and needs ALPAMAYO_CHECKPOINT"
# EVAL_CLIPS: spaces or commas, no duplicates (the launcher checks the maximum)
CLIPS=$(printf '%s' "$EVAL_CLIPS" | tr -s ', \t' '\n' | awk 'NF && !seen[$0]++')
for c in $CLIPS; do
  [[ "$c" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] || fail "EVAL_CLIPS: $c is not a PhysicalAI-AV clip UUID"
done
[[ "$HF_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || fail "HF_DATASET_REV='$HF_DATASET_REV' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"
{ [[ "$SEED" =~ ^[0-9]{1,10}$ ]] && [ "$SEED" -le 2147483647 ]; } || fail "SEED must be an integer 0-2147483647"
[[ "$WRITE_PLUGIN" =~ ^[01]$ ]] || fail "WRITE_PLUGIN must be 0 or 1"
# The exported side of the accuracy check runs the same wheel and runtime/ (D7)
[ "$WRITE_PLUGIN" = 0 ] || [ -n "$CLIPS" ] \
  || fail "WRITE_PLUGIN=1 needs EVAL_CLIPS: runtime/ and the plugin are uploaded only after their loop ran the accuracy check"
[[ "$ALPASIM_REF" =~ ^[0-9a-f]{40}$ ]] || fail "ALPASIM_REF='$ALPASIM_REF' must be a 40-hex commit"
[[ "$EDGE_LLM_REF" =~ ^[0-9a-f]{40}$ ]] || fail "EDGE_LLM_REF='$EDGE_LLM_REF' must be a 40-hex commit"
[[ "$ALPAMAYO_R1_REF" =~ ^[0-9a-f]{40}$ ]] || fail "ALPAMAYO_R1_REF='$ALPAMAYO_R1_REF' must be a 40-hex commit"
[[ "$QWEN3_VL_REV" =~ ^[0-9a-f]{40}$ ]] || fail "QWEN3_VL_REV='$QWEN3_VL_REV' must be a 40-hex commit"
[[ "$QWEN3_VL_2B_REV" =~ ^[0-9a-f]{40}$ ]] || fail "QWEN3_VL_2B_REV='$QWEN3_VL_2B_REV' must be a 40-hex commit"
{ [[ "$CUDA_CTK_VERSION" =~ ^13\.[0-9]$ ]] && [[ "$CUDA_APT_VERSION" == "$CUDA_CTK_VERSION".*-1 ]] \
    && [[ "$CURAND_APT_VERSION" =~ ^[0-9.]+-1$ ]] && [[ "$TENSORRT_VERSION" =~ ^11\.[0-9]+\.[0-9]+\.[0-9]+$ ]] \
    && [ "$TENSORRT_APT_VERSION" = "$TENSORRT_VERSION-1+cuda$CUDA_CTK_VERSION" ] && [[ "$CUTE_DSL_SHA256" =~ ^[0-9a-f]{64}$ ]]; } \
  || fail "the CUDA / TensorRT apt pins and the CuTe DSL sha256 do not fit together (pins/pins.toml CUDA_* / TENSORRT_* / CUTE_DSL_SHA256)"
# A blocker that the pin step left: the text of stages.py ALPAMAYO_EXPORT_BLOCKED / ALPAMAYO_REFERENCE_BLOCKED (D10)
EXPORT_BLOCKED=""
REFERENCE_BLOCKED=""
[ -z "$EXPORT_BLOCKED" ] || fail "the export waits on the pin step: $EXPORT_BLOCKED (docs/design/alpamayo-export.md D10)"
[ -z "$CLIPS" ] || [ -z "$REFERENCE_BLOCKED" ] \
  || fail "EVAL_CLIPS waits on the pin step: $REFERENCE_BLOCKED (docs/design/alpamayo-export.md D10)"
TOOLS=$W/tools
mkdir -p "$TOOLS"
for p in alpamayo_export/ cache.sh fetch_verified.sh hf_token.sh driver_plugin.py lineage/model_licence.py lineage/sources.py; do
  if [[ "$p" == */ ]]; then aws s3 cp "s3://$BUCKET/code/scripts/$p" "$TOOLS/$p" --recursive --quiet
  else aws s3 cp "s3://$BUCKET/code/scripts/$p" "$TOOLS/$p" --quiet; fi || fail "cannot download scripts/${p%/} (pai infra deploy PhysicalAiAutoBase)"
done
# Without the export's hash-pinned lock, stop before the checkpoint download
LOCK="$TOOLS/alpamayo_export/export-requirements.txt"
[ -f "$LOCK" ] \
  || fail "s3://$BUCKET/code/scripts/alpamayo_export/export-requirements.txt is missing: the exporter's lock comes from the pin step (docs/design/alpamayo-export.md D10)"
CC=("$TOOLS/alpamayo_export/ckpt_check.py")
phase "WARNING: this sample is not for use in a vehicle (DISCLAIMER.md)"
# Settings and IDs only: the lineage copies the params out of the artifacts bucket
run_record param export_precision fp16
run_record param export_options "${EXPORT_OPTS[*]}"
run_record param edge_llm_version "$EDGE_LLM_VERSION"
run_record param checkpoint_source "$([ -n "$ALPAMAYO_CHECKPOINT" ] && echo s3 || echo hf)"
run_record param licence_note "$LICENCE_NOTE"
run_record param write_plugin "$WRITE_PLUGIN"
run_record param alpasim_ref "$ALPASIM_REF"
ACC=("$TOOLS/alpamayo_export/accuracy.py")
if [ -n "$CLIPS" ]; then
  printf '%s\n' $CLIPS > "$W/clips.txt"
  run_record param seed "$SEED"
  run_record param eval_settings "$(python3 -I "${ACC[@]}" settings)"
  run_record param data_licence "NVIDIA AV dataset licence: accuracy/ (trajectories, reasoning text, metrics) is confidential, keep it in the private bucket"
fi

# --- 1. uv and the shared cache, read-only (the role has only ClientMount), so that the export code cannot write to
#     what other stages read ---
export HOME="${HOME:-/root}"
. "$TOOLS/fetch_verified.sh" && install_uv || fail "uv install (scripts/fetch_verified.sh)"
# The HF token and licence are needed only for the accuracy check clips (PhysicalAI-AV is gated). Check them before
# the downloads
if [ -n "$CLIPS" ]; then
  . "$TOOLS/hf_token.sh" && hf_token_export \
    && hf_token_check "$PAI_HF_DATASET" \
    || fail "Hugging Face token or licence (the hf lines above)"
  run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account whose licence the download used (name only, no token)
fi
export PAI_CACHE_MODE=read-only
. "$TOOLS/cache.sh"
HUB="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
apt_need() {   # <package>… (Ubuntu apt; waits for another apt to end)
  sudo apt-get -o DPkg::Lock::Timeout=600 update -q >/dev/null
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q "$@" >/dev/null \
    || fail "apt-get install $*"
}
# The hf CLI at the version of run_alpasim.sh
hf_dl() {   # <repo> <revision> <timeout> [<file>…] [--cache-dir DIR]
  local repo=$1 rev=$2 t=$3 log=$W/hf-download.log; shift 3
  timeout "$t" uvx --with "click==$PIN_HF_CLI_CLICK_VERSION" "hf==$PIN_HF_HUB_VERSION" download "$repo" "$@" --revision "$rev" > /dev/null 2> "$log" && return 0
  tail -5 "$log"
  return 1
}

# --- 2. The checkpoint, checked before any third-party code reads it (D2) ---
A1_REV=$(pinned_rev nvidia/Alpamayo-R1-10B) || fail "nvidia/Alpamayo-R1-10B is not pinned (code/scripts/cache_manifest.json alpamayo1)"
A1_SNAP="$HUB/models--nvidia--Alpamayo-R1-10B/snapshots/$A1_REV"
CK=$W/ckpt
mkdir -p "$CK"
if [ -z "$ALPAMAYO_CHECKPOINT" ]; then
  # The shared cache if cache.sh mounted or linked the filled model, else the HF Hub
  if mountpoint -q "$HUB/models--nvidia--Alpamayo-R1-10B" || [ -L "$HUB/models--nvidia--Alpamayo-R1-10B" ]; then
    CK_FROM="shared cache, read-only"
  else CK_FROM="Hugging Face Hub, to this instance"; fi
  phase "checkpoint: nvidia/Alpamayo-R1-10B@${A1_REV:0:12} ($CK_FROM)"
  hf_dl nvidia/Alpamayo-R1-10B "$A1_REV" 40m || fail "Alpamayo-R1-10B download (above)"
  python3 -I "${CC[@]}" stage --src "$A1_SNAP" --dst "$CK" || fail "the R1 checkpoint at $A1_REV (above)"
else
  # The config.json of the pinned R1 (the set of allowed _target_ values), its LICENSE and its card (the licence files)
  hf_dl nvidia/Alpamayo-R1-10B "$A1_REV" 10m config.json LICENSE README.md || fail "the pinned R1 config.json (above)"
  phase "checkpoint: $ALPAMAYO_CHECKPOINT (listing first, then only the allowlisted files)"
  KEY="${ALPAMAYO_CHECKPOINT#s3://$BUCKET/}"
  retry3 aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$KEY" --output json > "$W/ckpt-listing.json" \
    || fail "cannot list $ALPAMAYO_CHECKPOINT"
  python3 -I "${CC[@]}" plan --listing "$W/ckpt-listing.json" --prefix "$KEY" > "$W/ckpt-files.txt" \
    || fail "$ALPAMAYO_CHECKPOINT (above): nothing downloaded"
  while IFS= read -r f; do
    retry3 aws s3 cp "$ALPAMAYO_CHECKPOINT$f" "$CK/$f" --quiet < /dev/null || fail "cannot download $ALPAMAYO_CHECKPOINT$f"
  done < "$W/ckpt-files.txt"
fi
CK_SHA=$(python3 -I "${CC[@]}" check --dir "$CK" --base-config "$A1_SNAP/config.json" --sums "$W/out/checkpoint.SHA256SUMS" \
  ${ALPAMAYO_CHECKPOINT_SHA256:+--sha256 "$ALPAMAYO_CHECKPOINT_SHA256"}) \
  || fail "checkpoint check (above): no third-party code has read it"
echo "checkpoint sha256=$CK_SHA"
run_record param checkpoint_sha256 "$CK_SHA"
if [ -z "$ALPAMAYO_CHECKPOINT" ]; then
  run_record model nvidia/Alpamayo-R1-10B "$A1_REV" hf
else
  run_record input "$ALPAMAYO_CHECKPOINT" checkpoint "sha256:$CK_SHA"
  run_record model "alpamayo-r1-finetune:$CK_NAME" "sha256:$CK_SHA" s3
fi
# The licence of the weights and their notices (scripts/lineage/model_licence.py, with sources.py next to it), before
# the GPU work: the LICENSE and the card of nvidia/Alpamayo-R1-10B at A1_REV. LICENSE.OpenMDW-1.1 and NOTICE go into
# onnx/ and engines/sm120/ below, before their SHA256SUMS; run.json gets the licence block after their upload. The
# export trains nothing. A fine-tune's checkpoint is an input whose training data the NOTICE does not know, so it
# counts as confidential unless the lineage shows otherwise
LIC=$W/licence
python3 -I "$TOOLS/lineage/model_licence.py" write --snapshot "$A1_SNAP" --model nvidia/Alpamayo-R1-10B --revision "$A1_REV" \
  --run "alpamayo-export/$RUN_ID" --out "$LIC" ${ALPAMAYO_CHECKPOINT:+--input "$ALPAMAYO_CHECKPOINT"} \
  --made "TensorRT Edge-LLM ONNX (FP16) and SM120 TensorRT engines of ${ALPAMAYO_CHECKPOINT:+the R1 fine-tune $ALPAMAYO_CHECKPOINT (sha256 $CK_SHA) of }the base model" \
  || fail "the licence of nvidia/Alpamayo-R1-10B at $A1_REV (above; scripts/lineage/model_licence.py)"
# The licence block of run.json with the folders that were uploaded with the licence files (the last record wins)
LIC_AT=()
licence_record() {   # <folder of the run>
  LIC_AT+=(--at "$1")
  run_record licence "$(python3 -I "$TOOLS/lineage/model_licence.py" record --out "$LIC" "${LIC_AT[@]}")"
}

# --- 3. The accuracy check setup (EVAL_CLIPS, D6): the reference env without flash-attn (sdist only: the reference
#     uses sdpa) and the clips, on the instance only. The HF token ends here ---
if [ -n "$CLIPS" ]; then
  RV=$W/alpamayo
  phase "reference environment: NVlabs/alpamayo@${ALPAMAYO_R1_REF:0:12} (uv sync --locked, without flash-attn and the dev group)"
  { git init -q "$RV" && git -C "$RV" remote add origin "$ALPAMAYO_R1_REPO" \
      && retry3 git -C "$RV" fetch -q --depth 1 origin "$ALPAMAYO_R1_REF" \
      && git -C "$RV" -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && [ "$(git -C "$RV" rev-parse HEAD)" = "$ALPAMAYO_R1_REF" ]; } \
    || fail "cannot check out $ALPAMAYO_R1_REPO at $ALPAMAYO_R1_REF"
  # antlr4-python3-runtime is sdist only, and hatchling builds the project: the build tools are not pinned (D6), so
  # that build code does not get the HF token
  ( cd "$RV" && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN UV_CACHE_DIR="$W/uv-cache" \
      timeout 40m uv sync --locked --no-dev --no-install-package flash-attn ) \
    || fail "uv sync --locked of NVlabs/alpamayo (above)"
  run_record code alpamayo "$ALPAMAYO_R1_REPO" "$ALPAMAYO_R1_REF"
  RPY=("$RV/.venv/bin/python" -I "${ACC[@]}")
  phase "prepare: $(grep -c . "$W/clips.txt") clip(s) of $PAI_HF_DATASET@${HF_DATASET_REV:0:12}"
  "${RPY[@]}" prepare --clips "$W/clips.txt" --revision "$HF_DATASET_REV" --out "$W/eval" || fail "clip preparation (above)"
  while IFS= read -r c; do
    run_record input "hf://datasets/$PAI_HF_DATASET#clip=$c" "eval:$c" "$HF_DATASET_REV"
  done < "$W/clips.txt"
fi
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

# --- 4. The base model files other than the weights, in an instance-local HF cache, then HF_HUB_OFFLINE=1 (D4) ---
QH=$W/hf-local
stage_base() {   # <repo> <rev>: only the file list of ckpt_check.py (no weights)
  local repo=$1 rev=$2 files
  readarray -t files < <(python3 -I "${CC[@]}" base-files --repo "$repo")
  [ "${#files[@]}" -gt 0 ] || fail "no file list for $repo (ckpt_check.py base-files): the weights are never fetched"
  phase "base model files: $repo@${rev:0:12} (no weights) -> instance-local HF cache"
  hf_dl "$repo" "$rev" 10m "${files[@]}" --cache-dir "$QH/hub" || fail "$repo download (above)"
  python3 -I "${CC[@]}" base --hub "$QH/hub" --repo "$repo" --rev "$rev" || fail "$repo files (above)"
  run_record model "$repo" "$rev" hf
}
stage_base "$QWEN3_VL_REPO" "$QWEN3_VL_REV"
[ -z "$CLIPS" ] || stage_base "$QWEN3_VL_2B_REPO" "$QWEN3_VL_2B_REV"
QWEN_CONFIG="$QH/hub/models--${QWEN3_VL_REPO//\//--}/snapshots/$QWEN3_VL_REV/config.json"
hf_cache_env "$QH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# --- 5. The export env (Python 3.12, hash-pinned dependencies only, wheels only) and the export ---
# 3.12: export-requirements.txt is compiled for the cp312 tensorrt-edgellm wheel
phase "export environment: tensorrt-edgellm $EDGE_LLM_VERSION (export-requirements.txt, --require-hashes --only-binary :all:)"
EV=$W/export-venv
{ uv venv -q --seed --python 3.12 "$EV" \
    && timeout 30m "$EV/bin/python" -m pip install -q --require-hashes --only-binary=:all: -r "$LOCK"; } \
  || fail "export environment (scripts/alpamayo_export/export-requirements.txt with --require-hashes)"
V=$("$EV/bin/python" -I -c 'import importlib.metadata as m; print(m.version("tensorrt-edgellm"))') \
  && [ "$V" = "$EDGE_LLM_VERSION" ] || fail "tensorrt-edgellm in the venv is '${V:-missing}', expected $EDGE_LLM_VERSION"
[ -x "$EV/bin/trtedge" ] || fail "no trtedge in the export environment"
run_record code tensorrt-edgellm "$EDGE_LLM_REPO" "$EDGE_LLM_REF"
[ -x /usr/bin/time ] || apt_need time   # export.json max_rss_kb
phase "export: trtedge export ${EXPORT_OPTS[*]} (FP16, offline, at most ${EXPORT_TIMEOUT_MIN}m)"
( cd "$W" && exec env HF_HUB_OFFLINE=1 timeout "${EXPORT_TIMEOUT_MIN}m" \
    /usr/bin/time -v -o "$W/export.time" "$EV/bin/trtedge" export "$CK" "$W/out/onnx" "${EXPORT_OPTS[@]}" ) \
  > "$W/out/export.log" 2>&1
RC=$?
tail -40 "$W/out/export.log"
phase "export done rc=$RC"
if [ "$RC" != 0 ]; then
  retry3 aws s3 cp "$W/out/export.log" "$S3/export.log" --quiet
  fail "trtedge export (exit $RC, export.log)"
fi

# --- 6. The export checks and export.json. If they fail, onnx/ is not uploaded (only a tree that passed the checks
#     is uploaded; design D3, D11). The licence files go in first, so onnx/SHA256SUMS lists them ---
cp "$LIC"/LICENSE.* "$LIC/NOTICE" "$W/out/onnx/" || fail "cannot copy the licence files into onnx/"
META=$(python3 -I -c 'import json, sys
a = sys.argv[1:]
print(json.dumps({"edge_llm": {"version": a[0], "commit": a[1]},
                  "checkpoint": {"source": a[2], "uri": a[3] or None, "revision": a[4] or None, "sha256": a[5]},
                  "base_model": {"repo": a[6], "revision": a[7]}, "licence_note": a[8]}))' \
  "$EDGE_LLM_VERSION" "$EDGE_LLM_REF" "$([ -n "$ALPAMAYO_CHECKPOINT" ] && echo s3 || echo hf)" \
  "${ALPAMAYO_CHECKPOINT:-nvidia/Alpamayo-R1-10B}" "$([ -n "$ALPAMAYO_CHECKPOINT" ] || echo "$A1_REV")" "$CK_SHA" \
  "$QWEN3_VL_REPO" "$QWEN3_VL_REV" "$LICENCE_NOTE")
phase "export checks: parts, visual config, tokenizer, external data; onnx/SHA256SUMS"
ONNX_SHA=$("$EV/bin/python" -I "$TOOLS/alpamayo_export/export_check.py" check --onnx "$W/out/onnx" --log "$W/out/export.log" \
  --time "$W/export.time" --checkpoint-config "$CK/config.json" --base-config "$QWEN_CONFIG" \
  --options "${EXPORT_OPTS[*]}" --meta "$META" --out "$W/out/export.json")
CHECK_RC=$?
if [ "$CHECK_RC" != 0 ]; then
  for v in export.json export.log; do retry3 aws s3 cp "$W/out/$v" "$S3/$v" --quiet; done
  fail "the export failed its checks (export.json errors, above): onnx/ is not uploaded"
fi
echo "onnx sha256=$ONNX_SHA"

# --- 7. Upload the export before the reference, so that a stopped reference does not lose it ---
UP_OK=1
if retry3 aws s3 sync "$W/out/onnx/" "$S3/onnx/" --only-show-errors; then licence_record onnx/
else UP_OK=0; phase "WARN: onnx/ upload failed"; fi
for v in export.json export.log checkpoint.SHA256SUMS; do
  retry3 aws s3 cp "$W/out/$v" "$S3/$v" --quiet || { UP_OK=0; phase "WARN: $v upload failed"; }
done

# --- 8. The native build (D5, D7, D11): an SM120-only build -> engines/sm120/ -> runtime/. A failure skips only the
#     rest of this step: the reference still runs, and summary.json is INCOMPLETE ---
NATIVE_ERR=""
native_fail() { NATIVE_ERR="$1"; phase "WARN: native build: $1 (engines, runtime/ and the exported side are skipped)"; return 1; }
EL=$W/edge-llm
BUILD=$EL/build
NATIVE_LOG=$W/out/native.log
CUDA_DIR=/usr/local/cuda-$CUDA_CTK_VERSION
ENG=$W/out/engines/sm120
RT=$W/out/runtime
ENG_SHA="" RT_SHA="" CUTE_GROUPS=""
native_build() {
  local p a=() got
  phase "native build: CUDA $CUDA_CTK_VERSION ($CUDA_APT_VERSION) and TensorRT $TENSORRT_APT_VERSION from NVIDIA's ubuntu2204 apt repository"
  got=$(. /etc/os-release && echo "${VERSION_ID:-}")
  [ "$got" = 22.04 ] || { native_fail "Ubuntu ${got:-?}: the apt pins are ubuntu2204's"; return 1; }
  # The same repository twice stops apt
  if ! grep -rqs 'developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64' /etc/apt/sources.list /etc/apt/sources.list.d/; then
    fetch_verified https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb "$CUDA_KEYRING_SHA256" "$W/cuda-keyring.deb" \
      && sudo dpkg -i "$W/cuda-keyring.deb" >> "$NATIVE_LOG" 2>&1 \
      || { native_fail "NVIDIA's apt repository key (cuda-keyring)"; return 1; }
  fi
  for p in "${CUDA_APT_PACKAGES[@]}"; do a+=("$p=$CUDA_APT_VERSION"); done
  for p in "${CURAND_APT_PACKAGES[@]}"; do a+=("$p=$CURAND_APT_VERSION"); done
  for p in "${TENSORRT_APT_PACKAGES[@]}"; do a+=("$p=$TENSORRT_APT_VERSION"); done
  # apt_cached checks the cached .deb files against the signed index. This runner is read-only: nothing goes back.
  { sudo apt-get -o DPkg::Lock::Timeout=600 update -q \
      && APT_TIMEOUT="${NATIVE_TIMEOUT_MIN}m" apt_cached --no-install-recommends --allow-downgrades "${a[@]}" cmake; } \
      >> "$NATIVE_LOG" 2>&1 \
    || { tail -20 "$NATIVE_LOG"; native_fail "apt-get install of the pinned CUDA and TensorRT packages (a pin the repository does not offer stops here)"; return 1; }
  for p in "${a[@]}"; do
    got=$(dpkg-query -W -f='${Version}' "${p%%=*}" 2>/dev/null)
    [ "$got" = "${p#*=}" ] || { native_fail "${p%%=*} is ${got:-not installed}, not ${p#*=}"; return 1; }
  done
  "$CUDA_DIR/bin/nvcc" --version | grep -q "release $CUDA_CTK_VERSION," || { native_fail "$CUDA_DIR/bin/nvcc is not CUDA $CUDA_CTK_VERSION"; return 1; }
  phase "native build: TensorRT Edge-LLM $EDGE_LLM_VERSION at ${EDGE_LLM_REF:0:12} with its submodules"
  rm -rf "$EL"
  { git init -q "$EL" && git -C "$EL" remote add origin "$EDGE_LLM_REPO" \
      && retry3 git -C "$EL" fetch -q --depth 1 origin "$EDGE_LLM_REF" \
      && git -C "$EL" -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && [ "$(git -C "$EL" rev-parse HEAD)" = "$EDGE_LLM_REF" ] \
      && retry3 timeout "${NATIVE_TIMEOUT_MIN}m" git -C "$EL" submodule update --init --recursive -q; } >> "$NATIVE_LOG" 2>&1 \
    || { native_fail "cannot check out $EDGE_LLM_REPO at $EDGE_LLM_REF with its submodules"; return 1; }
  CUTE_GROUPS=$(python3 -I "$TOOLS/alpamayo_export/runtime_tree.py" cute-dsl --sha256 "$CUTE_DSL_SHA256" --cuda "$CUDA_CTK_VERSION" \
      --sm 120 --artifact "$EL/kernelSrcs/cuteDSLPrebuilt/$CUTE_DSL_ARTIFACT") \
    || { native_fail "the prebuilt CuTe DSL artefact $CUTE_DSL_ARTIFACT (above)"; return 1; }
  # pai_action_loop is ported from the upstream action_inference (D7)
  { mkdir -p "$EL/examples/pai_action_loop" \
      && cp "$TOOLS/alpamayo_export/pai_action_loop.cpp" "$TOOLS/alpamayo_export/CMakeLists.txt" "$EL/examples/pai_action_loop/" \
      && printf '\nadd_subdirectory(pai_action_loop)\n' >> "$EL/examples/CMakeLists.txt"; } \
    || { native_fail "cannot add pai_action_loop to the checkout"; return 1; }
  phase "native build: cmake ${CMAKE_OPTS[*]} (CuTe DSL groups: $CUTE_GROUPS)"
  ( export PATH="$CUDA_DIR/bin:$PATH" CUDACXX="$CUDA_DIR/bin/nvcc"
    timeout "${NATIVE_TIMEOUT_MIN}m" cmake -S "$EL" -B "$BUILD" "${CMAKE_OPTS[@]}" \
      && timeout "${NATIVE_TIMEOUT_MIN}m" cmake --build "$BUILD" --parallel "$(nproc)" --target "${NATIVE_TARGETS[@]}" ) \
    >> "$NATIVE_LOG" 2>&1 || { tail -40 "$NATIVE_LOG"; native_fail "cmake (native.log)"; return 1; }
}
engines_build() {
  local p
  phase "engines: llm_build, visual_build, action_build for SM120 (the options of Edge-LLM's Alpamayo example, at most ${ENGINE_TIMEOUT_MIN}m each)"
  rm -rf "$ENG" && mkdir -p "$ENG"
  ( cd "$W" && export EDGELLM_PLUGIN_PATH="$BUILD/libNvInfer_edgellm_plugin.so"
    timeout "${ENGINE_TIMEOUT_MIN}m" "$BUILD/examples/llm/llm_build" --onnx-dir "$W/out/onnx/llm" --engine-dir "$ENG/llm" "${LLM_BUILD_OPTS[@]}" \
      && timeout "${ENGINE_TIMEOUT_MIN}m" "$BUILD/examples/multimodal/visual_build" --onnx-dir "$W/out/onnx/visual" \
           --engine-dir "$ENG" "${VISUAL_BUILD_OPTS[@]}" \
      && timeout "${ENGINE_TIMEOUT_MIN}m" "$BUILD/examples/multimodal/action_build" --onnx-dir "$W/out/onnx/action" \
           --engine-dir "$ENG" "${ACTION_BUILD_OPTS[@]}" ) > "$W/out/engines.log" 2>&1 \
    || { tail -40 "$W/out/engines.log"; native_fail "engine build (engines.log)"; return 1; }
  for p in llm visual action; do
    [ -n "$(ls -A "$ENG/$p" 2>/dev/null)" ] || { native_fail "engines/sm120/$p/ is empty"; return 1; }
  done
  # The licence files of the weights, before SHA256SUMS: the tree digest of export.json and the plugin's check cover them
  cp "$LIC"/LICENSE.* "$LIC/NOTICE" "$ENG/" || { native_fail "cannot copy the licence files into engines/sm120/"; return 1; }
  ENG_SHA=$(python3 -I "$TOOLS/alpamayo_export/runtime_tree.py" sums "$ENG") || { native_fail "engines/sm120/SHA256SUMS (above)"; return 1; }
  echo "engines sha256=$ENG_SHA"
}
runtime_build() {
  phase "runtime/: pai_action_loop, Edge-LLM's plugin and the TensorRT and CUDA libraries they load, copied unmodified from the pinned apt packages"
  rm -rf "$RT"
  RT_SHA=$(python3 -I "$TOOLS/alpamayo_export/runtime_tree.py" assemble --checkout "$EL" --build "$BUILD" --out "$RT" \
      --notice "$TOOLS/alpamayo_export/NOTICE" --cuda "$CUDA_CTK_VERSION" --cuda-lib "$CUDA_DIR/targets/x86_64-linux/lib" \
      "${RUNTIME_PACKAGE_ARGS[@]}") || { native_fail "runtime/ (above)"; return 1; }
  echo "runtime sha256=$RT_SHA ($(du -sh "$RT" | cut -f1))"
}
native_build && engines_build && runtime_build
phase "native build done: ${NATIVE_ERR:-built}"
# export.json: the device build settings, the x86 set and the tree digests (D3, D5, D11)
NATIVE_META=$(python3 -I -c 'import json, sys
a = sys.argv[1:]
print(json.dumps({
    "engine_build": {"llm": a[0].split(), "visual": a[1].split(), "action": a[2].split()},
    "x86": {"cuda": a[3], "cuda_apt": a[4], "curand_apt": a[5], "tensorrt": a[6], "tensorrt_apt": a[7], "sm": 120,
            "cmake": a[8].split(), "targets": a[9].split(),
            "cute_dsl": {"artifact": a[10], "sha256": a[11], "groups": [g for g in a[12].split(",") if g]}},
    "trees": {"engines/sm120": a[13] or None, "runtime": a[14] or None},
    "native": {"status": "failed" if a[15] else "built", "error": a[15] or None}}))' \
  "${LLM_BUILD_OPTS[*]}" "${VISUAL_BUILD_OPTS[*]}" "${ACTION_BUILD_OPTS[*]}" "$CUDA_CTK_VERSION" "$CUDA_APT_VERSION" \
  "$CURAND_APT_VERSION" "$TENSORRT_VERSION" "$TENSORRT_APT_VERSION" "${CMAKE_OPTS[*]}" "${NATIVE_TARGETS[*]}" \
  "$CUTE_DSL_ARTIFACT" "$CUTE_DSL_SHA256" "$CUTE_GROUPS" "$ENG_SHA" "$RT_SHA" "$NATIVE_ERR")
python3 -I "$TOOLS/alpamayo_export/export_check.py" extend --export "$W/out/export.json" --meta "$NATIVE_META" \
  || { UP_OK=0; phase "WARN: export.json was not extended"; }
# The wheel embeds export.json, so its sha256 pins export.json too. It must pass the AlpaSim runner's driver_plugin.py
# checks (D7).
WHL="" WHL_SHA=""
plugin_build() {
  local spec meta
  phase "plugin: pai_alpamayo_edge wheel (alpasim.models alpamayo_edge, export.json embedded)"
  spec=$(python3 -I "$TOOLS/alpamayo_export/export_check.py" action-space --config "$CK/config.json") \
    || { native_fail "the checkpoint's action space (above)"; return 1; }
  meta=$(python3 -I -c 'import json, sys
print(json.dumps({"action_space": json.loads(sys.argv[1]), "alpasim_ref": sys.argv[2],
                  "loop": {"noise_seed": int(sys.argv[3]), "binary": "bin/pai_action_loop", "llm_engine": "llm"}}))' \
    "$spec" "$ALPASIM_REF" "$SEED") \
    && python3 -I "$TOOLS/alpamayo_export/export_check.py" extend --export "$W/out/export.json" --meta "$meta" \
    || { native_fail "export.json for the plugin"; return 1; }
  read -r WHL WHL_SHA < <(python3 -I "$TOOLS/alpamayo_export/build_plugin.py" --src "$TOOLS/alpamayo_export/plugin" \
      --export "$W/out/export.json" --tree-digest "$TOOLS/alpamayo_export/tree_digest.py" --out "$W/out/plugin")
  [ -f "$WHL" ] && [[ "$WHL_SHA" =~ ^[0-9a-f]{64}$ ]] || { WHL=""; native_fail "the plugin wheel (above)"; return 1; }
  mkdir -p "$W/plugin-pinned/driver"
  "$EV/bin/python" -I "$TOOLS/driver_plugin.py" inspect "$WHL" --out "$W/plugin-info.json" \
    && "$EV/bin/python" -I "$TOOLS/driver_plugin.py" configs "$WHL" --info "$W/plugin-info.json" --dest "$W/plugin-configs" \
         --driver alpamayo_edge --pinned-configs "$W/plugin-pinned" > /dev/null \
    || { WHL=""; native_fail "the plugin wheel fails driver_plugin.py (above)"; return 1; }
  echo "plugin ${WHL##*/} sha256=$WHL_SHA"
}
[ -n "$NATIVE_ERR" ] || plugin_build
for v in export.json native.log engines.log; do
  [ ! -f "$W/out/$v" ] || retry3 aws s3 cp "$W/out/$v" "$S3/$v" --quiet || { UP_OK=0; phase "WARN: $v upload failed"; }
done
if [ -n "$ENG_SHA" ]; then
  if retry3 aws s3 sync "$ENG/" "$S3/engines/sm120/" --only-show-errors; then licence_record engines/sm120/
  else UP_OK=0; phase "WARN: engines/sm120/ upload failed"; fi
  run_record output "$S3/engines/sm120/" engines
fi

# --- 9. The reference (PyTorch BF16, sdpa, offline, SEED and SEED+1) and the comparison (D6). The metrics go only
#     into accuracy/ (confidential, not into run.json) ---
ACC_OPT=()
if [ -n "$CLIPS" ]; then
  mkdir -p "$W/out/accuracy"
  phase "reference: R1 in PyTorch on $(grep -c . "$W/clips.txt") clip(s), seeds $SEED and $((SEED + 1)) (offline)"
  timeout "${REFERENCE_TIMEOUT_MIN}m" "${RPY[@]}" reference --checkpoint "$CK" --data "$W/eval" --clips "$W/clips.txt" \
    --seed "$SEED" --out "$W/out/accuracy/per_clip.jsonl" || phase "WARN: the reference stopped early (per_clip.jsonl has what ran)"
  # The exported side runs through the plugin's loop.py and edge_request.py, with LD_LIBRARY_PATH=runtime/lib only. It
  # checks the TensorRT and SM of the ready line, and /proc/<pid>/maps for libraries outside runtime/ (D6).
  if [ -n "$WHL" ]; then
    phase "exported: runtime/bin/pai_action_loop with the SM120 engines on $(grep -c . "$W/clips.txt") clip(s), noise seed $SEED (the wheel's loop client)"
    timeout "${EXPORTED_TIMEOUT_MIN}m" "${RPY[@]}" exported --wheel "$WHL" --runtime "$RT" --engines "$ENG" --data "$W/eval" \
      --clips "$W/clips.txt" --seed "$SEED" --out "$W/out/accuracy/per_clip.jsonl" --loop-out "$W/out/accuracy/loop.json" \
      --log "$W/out/accuracy/loop.log" || phase "WARN: the exported side stopped early (per_clip.jsonl, accuracy/loop.log)"
  fi
  read -r ACC_ST ACC_N ACC_TOTAL EXP_ST < <(python3 -I "${ACC[@]}" compare --per-clip "$W/out/accuracy/per_clip.jsonl" \
    --clips "$W/clips.txt" --loop "$W/out/accuracy/loop.json" --out "$W/out/accuracy/summary.json")
  phase "accuracy: ${ACC_ST:-failed}, ${ACC_N:-0} of ${ACC_TOTAL:-?} clip(s) measured, exported side ${EXP_ST:-not_run} (accuracy/summary.json, confidential)"
  retry3 aws s3 sync "$W/out/accuracy/" "$S3/accuracy/" --only-show-errors || { UP_OK=0; phase "WARN: accuracy/ upload failed"; }
  run_record output "$S3/accuracy/summary.json" accuracy
  ACC_OPT=(--accuracy "$W/out/accuracy/summary.json")
fi
# runtime/ and the plugin only if their loop measured the exported side (D7, D10)
PLUGIN_UP=0
if [ "$WRITE_PLUGIN" = 1 ]; then
  if [ -n "$WHL" ] && [ "${EXP_ST:-}" = measured ]; then
    phase "WRITE_PLUGIN=1: runtime/ (a private copy of NVIDIA's runtime libraries, design D10) and plugin/${WHL##*/}"
    retry3 aws s3 sync "$RT/" "$S3/runtime/" --only-show-errors \
      && retry3 aws s3 cp "$WHL" "$S3/plugin/${WHL##*/}" --quiet && PLUGIN_UP=1 \
      || { UP_OK=0; phase "WARN: runtime/ or plugin/ upload failed"; }
    [ "$PLUGIN_UP" = 0 ] || { run_record output "$S3/runtime/" runtime; run_record output "$S3/plugin/${WHL##*/}" plugin; }
  else
    phase "WARN: WRITE_PLUGIN=1, but runtime/ and the plugin are not uploaded: the exported side is ${EXP_ST:-not_run} (native: ${NATIVE_ERR:-built})"
  fi
fi
ST=$(python3 -I "$TOOLS/alpamayo_export/export_check.py" summary --run-id "$RUN_ID" --s3 "$S3" --export "$W/out/export.json" \
  --upload-ok "$UP_OK" --out "$W/out/summary.json" --write-plugin "$WRITE_PLUGIN" --plugin-uploaded "$PLUGIN_UP" \
  ${WHL:+--wheel "$WHL" --wheel-sha256 "$WHL_SHA"} ${ACC_OPT[@]+"${ACC_OPT[@]}"})
retry3 aws s3 cp "$W/out/summary.json" "$S3/summary.json" --quiet || { UP_OK=0; ST=INCOMPLETE; }
run_record output "$S3/onnx/" onnx; run_record output "$S3/export.json" export; run_record output "$S3/summary.json" summary
if [ "$ST" = SUCCEEDED ] && [ "$UP_OK" = 1 ]; then
  phase "SUCCESS: ONNX (FP16) in $S3/onnx/ (SHA256SUMS sha256 $ONNX_SHA), SM120 engines in $S3/engines/sm120/; an engine build from onnx/ needs Edge-LLM $EDGE_LLM_VERSION and export.json engine_build"
  [ "$PLUGIN_UP" = 0 ] || phase "plugin: ${WHL##*/} sha256 $WHL_SHA in $S3/plugin/; the promotion (\`data promote-export $RUN_ID\`, operator credentials) and the \`launch alpasim\` line are in summary.json"
else
  phase "INCOMPLETE: upload_ok=$UP_OK native=${NATIVE_ERR:-built} accuracy=${ACC_ST:-not asked} (summary.json)"
  exit 1
fi
