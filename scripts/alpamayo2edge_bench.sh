#!/bin/bash
# =============================================================================
# alpamayo2edge_bench.sh: open-loop inference benchmark of Alpamayo 2 Edge (2B), its AlpaSim driver, on one GPU
# (docs/design/alpamayo2-edge.md).
#
# Usage: RUN_ID=<run-id> [A2E_SAMPLES=<name>/<sha256>] [A2E_CHECKPOINT=<key>] alpamayo2edge_bench.sh <TAG> [any-gpu]
#   [no-video] [judge]   (AlpamayoVersion=2edge)
# The results of the events derive from PhysicalAI-AV and are NVIDIA Confidential: keep them in the artifacts bucket
# and on the desktop. The results of a sample set are operator data, private: the artifacts bucket only.
# =============================================================================
set -uo pipefail
export HOME=/home/ubuntu
TAG=${1:-a2e}
BUCKET="${BUCKET:?}"
RUN_ID="${RUN_ID:-}"
LOG="$HOME/alpamayo2edge.log"
exec > >(tee -a "$LOG") 2>&1
# Billing guard, in place of the user data's (a host has one pending shutdown). It must exceed the sum of the step
# timeouts and uploads, so a run that hits every timeout still uploads its log (tests/test_alpamayo2_edge.py)
sudo shutdown -h +360 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch alpamayo-bench)"; sudo shutdown -h +2; exit 1; }
[[ "$TAG" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { echo "FAIL: TAG must be 1-64 characters of [A-Za-z0-9_-] (got '$TAG')"; sudo shutdown -h +2; exit 1; }
# The same rule as samples.py parse_ref (D10)
SAMPLES="${A2E_SAMPLES:-}"
[ -z "$SAMPLES" ] || [[ "$SAMPLES" =~ ^[A-Za-z0-9_-]{1,64}/[0-9a-f]{64}$ ]] \
  || { echo "FAIL: A2E_SAMPLES must be <name>/<sha256> (got '${SAMPLES:0:140}')"; sudo shutdown -h +2; exit 1; }
# A 2edgesft run's model folder in this bucket: only the launcher's key form passes (D15)
CHECKPOINT="${A2E_CHECKPOINT:-}" CHECKPOINT_RUN=""
if [ -n "$CHECKPOINT" ]; then
  [[ "$CHECKPOINT" =~ ^runs/stage=alpamayo2edgesft/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/run_id=([0-9a-z]{26})/model/checkpoint-[0-9]{1,6}$ ]] \
    || { echo "FAIL: A2E_CHECKPOINT must be runs/stage=alpamayo2edgesft/dt=<dt>/run_id=<run>/model/checkpoint-<N> (got '${CHECKPOINT:0:160}')"; sudo shutdown -h +2; exit 1; }
  CHECKPOINT_RUN="${BASH_REMATCH[1]}"
fi
# One folder per run, so a sample set's private outputs never share one with the events' confidential outputs
RP=$(mktemp -d) && timeout 1m aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet \
  && RUN_DIR=$(timeout 1m bash -c '. "$1/run_paths.sh" && pai_layout_fetch "$2" && pai_run_dir artifacts alpamayo2edge "$3"' \
    _ "$RP" "s3://$BUCKET/code/scripts" "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
T0=$(date +%s)
OUT="$HOME/out"   # result.json, samples.jsonl, bench2edge.log
# run.json (scripts/lineage/run_manifest.sh). The log is <folder>.log: the UI opens that name. Without the helper, the
# run goes on without run.json
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpamayo2edge "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
# First: run.json names the source of a run that stops early (the UI's label)
[ -z "$SAMPLES" ] || run_record param samples "$SAMPLES"
phase() {
  echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"
  timeout 1m aws s3 cp "$LOG" "$S3/alpamayo2edge.log" --quiet || true
}
finish() {
  local rc=$? v
  if [ -d "$OUT" ]; then
    if timeout 5m aws s3 cp "$OUT/" "$S3/" --recursive --quiet; then
      # run.json names each video (pai runs show)
      for v in "$OUT"/videos/*.mp4; do
        [ -f "$v" ] && run_record output "$S3/videos/${v##*/}" "video:${v##*/}" "sha256:$(sha256sum "$v" | cut -c1-64)"
      done
      [ -f "$OUT/judge.jsonl" ] && run_record output "$S3/judge.jsonl" judge "sha256:$(sha256sum "$OUT/judge.jsonl" | cut -c1-64)"
    else
      echo "WARNING: upload of $OUT failed"
    fi
  fi
  phase "EXIT rc=$rc"
  run_manifest_finish "$rc"
  sudo shutdown -h +2
}
trap finish EXIT
echo "=== alpamayo2edge bench start $(date -u) tag=$TAG run=$RUN_ID ==="
# The bench uses GPU 0 only: more GPUs bill idle. any-gpu runs it there anyway (D3)
gpu_check() {   # [any-gpu]
  local n
  case "${1:-}" in ""|any-gpu) ;; *) echo "FAIL: the second argument can only be any-gpu (got '$1')"; return 1 ;; esac
  n=$(timeout 2m nvidia-smi -L 2>/dev/null | grep -c '^GPU ')
  [ "${n:-0}" -ge 1 ] || { echo "FAIL: nvidia-smi finds no GPU"; return 1; }
  if [ "$n" -gt 1 ]; then
    [ "${1:-}" = any-gpu ] || { echo "FAIL: this host has $n GPUs and the bench uses one: launch a type with one GPU (pai launch alpamayo-bench --alpamayo-version 2edge), or add any-gpu to AlpamayoArgs"; return 1; }
    export CUDA_VISIBLE_DEVICES=0
    echo "WARNING: $n GPUs (any-gpu): the bench uses GPU 0 only"
  fi
}
# judge: a step after the bench, inside the billing guard (D12)
ANY_GPU="" VIDEO=1 JUDGE=0
for a in "${@:2}"; do
  case "$a" in
    any-gpu) ANY_GPU=any-gpu ;;
    no-video) VIDEO=0 ;;
    judge) JUDGE=1 ;;
    *) echo "FAIL: the words after the tag can only be any-gpu, no-video and judge (got '$a')"; exit 1 ;;
  esac
done
gpu_check "$ANY_GPU" || exit 1
# Pinned values from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
# Every pin below must be a commit: a branch or tag moves, and the bench has no unpinned mode
A2E_REV="${A2E_REV:-$PIN_A2E_REV}"
[[ "$A2E_REV" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: A2E_REV must be a 40-hex commit"; exit 1; }
A2E_REF="${A2E_REF:-$PIN_A2E_REF}"
[[ "$A2E_REF" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: A2E_REF must be a 40-hex commit"; exit 1; }
A15_NOTEBOOK_REF="${A15_NOTEBOOK_REF:-$PIN_A15_NOTEBOOK_REF}"
[[ "$A15_NOTEBOOK_REF" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: A15_NOTEBOOK_REF must be a 40-hex commit"; exit 1; }
HF_DATASET_REV="${HF_DATASET_REV:-$PIN_PAI_HF_DATASET_REV}"
[[ "$HF_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: HF_DATASET_REV must be a 40-hex commit"; exit 1; }
# Only with judge (D12)
ALPAJUDGE_REF="${ALPAJUDGE_REF:-$PIN_ALPAJUDGE_REF}" ALPAJUDGE_REV="${ALPAJUDGE_REV:-$PIN_ALPAJUDGE_REV}"
if [ "$JUDGE" = 1 ]; then
  [[ "$ALPAJUDGE_REF" =~ ^[0-9a-f]{40}$ && "$ALPAJUDGE_REV" =~ ^[0-9a-f]{40}$ ]] \
    || { echo "FAIL: ALPAJUDGE_REF and ALPAJUDGE_REV must be 40-hex commits"; exit 1; }
fi
A2E_REPO=https://github.com/NVlabs/alpamayo2-edge.git
ALPAJUDGE_REPO=https://github.com/NVlabs/alpajudge.git
EVENTS_URL="https://raw.githubusercontent.com/NVlabs/alpamayo1.5/$A15_NOTEBOOK_REF/notebooks/nav_demo_samples.json"
SAMPLES_S3="s3://$BUCKET/datasets/alpamayo2edge/samples/$SAMPLES/"
run_record param tag "$TAG"; run_record param any_gpu "$ANY_GPU"; run_record param video "$VIDEO"
run_record param judge "$JUDGE"
run_record model nvidia/Alpamayo2-Edge "$A2E_REV" hf
if [ -n "$CHECKPOINT" ]; then
  run_record param checkpoint "$CHECKPOINT"
  run_record parent alpamayo2edgesft "$CHECKPOINT_RUN" "s3://$BUCKET/${CHECKPOINT%/model/*}/"
fi
run_record code alpamayo2-edge "$A2E_REPO" "$A2E_REF"
if [ "$JUDGE" = 1 ]; then
  run_record model nvidia/alpajudge "$ALPAJUDGE_REV" hf
  run_record code alpajudge "$ALPAJUDGE_REPO" "$ALPAJUDGE_REF"
fi
if [ -n "$SAMPLES" ]; then
  # The key is the sha256 of the manifest, which names every file by its sha256
  run_record input "${SAMPLES_S3}manifest.json" samples "sha256:${SAMPLES##*/}"
else
  # The dataset terms ask to track each copy: the event list names every clip read
  run_record input "$EVENTS_URL" events "$A15_NOTEBOOK_REF"
  run_record input hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles physicalai_av "$HF_DATASET_REV"
fi

cd "$HOME"
# The HF token (Secrets Manager, scripts/hf_token.sh) and the licence of the gated PhysicalAI-AV dataset, before the
# clone, the environment and the download. The model is not gated (THIRD_PARTY_LICENSES.md). A sample set reads
# nothing from PhysicalAI-AV, so it checks the token only. hf_token_check has its own timeout
LICENCES=(nvidia/PhysicalAI-Autonomous-Vehicles)
[ -z "$SAMPLES" ] || LICENCES=()
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" "$HOME/hf_token.sh" --quiet && . "$HOME/hf_token.sh" && hf_token_export \
  && hf_token_check ${LICENCES[@]+"${LICENCES[@]}"} || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; exit 1; }
run_record hf_account "$HF_ACCOUNT"   # the account name only, never the token
# Before the set-up, so a missing or refused set bills no environment build. fetch reads only manifest.json and the
# keys that it names, never a listing. samples.py sits next to bench2edge.py, as in the repository.
SAMPLES_DIR="$HOME/samples"
if [ -n "$SAMPLES" ]; then
  mkdir -p "$HOME/alpamayo2edge" \
    && timeout 1m aws s3 cp "s3://$BUCKET/code/scripts/alpamayo2edge/samples.py" "$HOME/alpamayo2edge/samples.py" --quiet \
    || { phase "FAIL: no scripts/alpamayo2edge/samples.py (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
  rm -rf "$SAMPLES_DIR"
  timeout 8m python3 -I "$HOME/alpamayo2edge/samples.py" fetch "$SAMPLES_DIR" --s3 "$SAMPLES_S3" --sha256 "${SAMPLES##*/}" \
    || { phase "FAIL: the sample set $SAMPLES_S3 did not download or is refused (the FAIL line above)"; exit 1; }
fi

phase "setup"
T_A=$(date +%s)
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$HOME/fetch_verified.sh" --quiet \
  && timeout 10m bash -c '. "$HOME/fetch_verified.sh" && install_uv' \
  || { phase "FAIL: uv install (scripts/fetch_verified.sh)"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
CODE="$HOME/alpamayo2-edge"
rm -rf "$CODE"
{ git init -q "$CODE" && git -C "$CODE" remote add origin "$A2E_REPO" \
    && timeout 10m git -C "$CODE" fetch -q --depth 1 origin "$A2E_REF" \
    && git -C "$CODE" -c advice.detachedHead=false checkout -q FETCH_HEAD \
    && [ "$(git -C "$CODE" rev-parse HEAD)" = "$A2E_REF" ]; } \
  || { phase "FAIL: cannot check out $A2E_REPO at $A2E_REF"; exit 1; }
cd "$CODE"
# Upstream's uv.lock with hashes, the project not built (src/ on PYTHONPATH), no FlashAttention (D5). The one sdist
# builds with the hash-pinned tools of build-requirements.txt, so no unpinned backend runs. The build never gets the
# HF token. --no-config: a [tool.uv] constraint not pinned with == would make --require-hashes refuse the install.
export UV_PROJECT_ENVIRONMENT="$CODE/.venv"
BUILD_REQ="$HOME/alpamayo2edge-build-requirements.txt" BUILD_TOOLS="$HOME/alpamayo2edge-build-tools.txt"
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/alpamayo2edge/build-requirements.txt" "$BUILD_REQ" --quiet \
  && awk '/^(setuptools|wheel)==/ { p = 1 } p { print; if (!/\\$/) p = 0 }' "$BUILD_REQ" > "$BUILD_TOOLS" \
  && grep -q '^setuptools==' "$BUILD_TOOLS" && grep -q '^wheel==' "$BUILD_TOOLS" \
  || { phase "FAIL: no scripts/alpamayo2edge/build-requirements.txt (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
{ env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 25m uv sync --locked --no-dev --extra dataset --no-install-project \
      --no-install-package antlr4-python3-runtime --python 3.12 \
    && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 5m uv --no-config pip install -q --python "$PY" --require-hashes --no-deps \
      --only-binary=:all: -r "$BUILD_TOOLS" \
    && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 10m uv --no-config pip install -q --python "$PY" --require-hashes --no-deps \
      --no-build-isolation --only-binary=:all: --no-binary=antlr4-python3-runtime -r "$BUILD_REQ"; } \
  || { phase "FAIL: the environment (upstream's uv.lock at $A2E_REF, then antlr4 with the pinned build tools)"; exit 1; }
export PYTHONPATH="$CODE/src"
timeout 5m "$PY" -c 'import sys, torch, transformers; print("python", sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "cuda", torch.cuda.is_available(), "bf16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())' \
  || { phase "FAIL: the environment does not import torch / transformers"; exit 1; }
T_SETUP=$(( $(date +%s) - T_A ))
phase "setup done ${T_SETUP}s"

# The events (D4) or the sample set (D10), and the weights (about 5.3 GB)
INPUT_ARGS=(--samples "$SAMPLES_DIR" --samples-ref "$SAMPLES")
if [ -z "$SAMPLES" ]; then
  curl -sfL --max-time 120 -o "$HOME/nav_demo_samples.json" "$EVENTS_URL" \
    || { phase "FAIL: nav_demo_samples.json @ $A15_NOTEBOOK_REF"; exit 1; }
  INPUT_ARGS=(--events "$HOME/nav_demo_samples.json" --dataset-revision "$HF_DATASET_REV"
              --record "a15_notebook_ref=$A15_NOTEBOOK_REF")
fi
timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/bench2edge.py" "$HOME/bench2edge.py" --quiet || { phase "FAIL: no scripts/bench2edge.py (pai infra deploy PhysicalAiAutoBase)"; exit 1; }
# The event videos use the environment above, so nothing more installs. Without the files, no videos (D9).
VIDEO_ARGS=()
if [ "$VIDEO" = 1 ]; then
  VID="$HOME/a2e_video"
  { mkdir -p "$VID/alpamayo2edge" "$VID/annotation" \
      && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/alpamayo2edge/render_video.py" "$VID/alpamayo2edge/render_video.py" --quiet \
      && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/annotation/overlay.py" "$VID/annotation/overlay.py" --quiet \
      && VIDEO_ARGS=(--video "$VID/alpamayo2edge/render_video.py"); } \
    || phase "WARNING: no scripts/alpamayo2edge/render_video.py or scripts/annotation/overlay.py (pai infra deploy PhysicalAiAutoBase): no videos"
fi
T_A=$(date +%s)
CKPT_RECORD=()
if [ -n "$CHECKPOINT" ]; then
  # The checkpoint, then the small base files that it lacks: the weights and config stay the checkpoint's (D15)
  phase "download the checkpoint $CHECKPOINT"
  timeout 20m aws s3 cp "s3://$BUCKET/$CHECKPOINT/" "$HOME/ckpt/a2e/" --recursive --quiet \
    && [ -s "$HOME/ckpt/a2e/config.json" ] && ls "$HOME/ckpt/a2e/"*.safetensors >/dev/null 2>&1 \
    && grep -q '"Alpamayo2Edge"' "$HOME/ckpt/a2e/config.json" \
    || { phase "FAIL: no Alpamayo2Edge checkpoint (config.json, *.safetensors) at s3://$BUCKET/$CHECKPOINT/"; exit 1; }
  timeout 5m "$PY" -I "$HOME/bench2edge.py" download --revision "$A2E_REV" --out "$HOME/ckpt/a2e" \
    --only generation_config.json \
    || { phase "FAIL: the base files of Alpamayo2-Edge at $A2E_REV"; exit 1; }
  CKPT_SHA=$(cat "$HOME/ckpt/a2e/"*.safetensors | sha256sum | cut -c1-64)
  run_record model "s3://$BUCKET/$CHECKPOINT/" "sha256:$CKPT_SHA" s3
  CKPT_RECORD=(--record "checkpoint=$CHECKPOINT" --record "checkpoint_sha256=$CKPT_SHA")
else
  phase "download Alpamayo2-Edge"
  timeout 20m "$PY" -I "$HOME/bench2edge.py" download --revision "$A2E_REV" --out "$HOME/ckpt/a2e" \
    || { phase "FAIL: Alpamayo2-Edge download at $A2E_REV"; exit 1; }
fi
T_DL=$(( $(date +%s) - T_A ))
du -sh "$HOME/ckpt/a2e"
phase "download done ${T_DL}s"

phase "bench"
mkdir -p "$OUT"
# -P: not the script's directory on sys.path. The timeout covers the videos too (5 to 20 s per event).
timeout 75m "$PY" -P "$HOME/bench2edge.py" run --ckpt "$HOME/ckpt/a2e" "${INPUT_ARGS[@]}" --out "$OUT" \
  --record "tag=$TAG" --record "a2e_rev=$A2E_REV" --record "a2e_ref=$A2E_REF" \
  --record "setup_s=$T_SETUP" --record "download_s=$T_DL" ${CKPT_RECORD[@]+"${CKPT_RECORD[@]}"} \
  ${VIDEO_ARGS[@]+"${VIDEO_ARGS[@]}"} > "$OUT/bench2edge.log" 2>&1
RC=$?
tail -5 "$OUT/bench2edge.log"
[ "$RC" = 0 ] || { phase "FAIL: bench2edge.py rc=$RC (bench2edge.log)"; exit 1; }

# AlpaJudge scores the reasoning texts in its own environment: its lock needs transformers 4.57.6, the bench 5.17.0
# (D12). A failed judge leaves the bench's results. judge_failed records the failed step, unless judge.py did.
JUDGE_STEP=""
judge_failed() {
  timeout 1m python3 -I - "$OUT/result.json" "${JUDGE_STEP}Failed" "$ALPAJUDGE_REF" "$ALPAJUDGE_REV" <<'PY' || true
import json, os, sys
path, error, ref, rev = sys.argv[1:5]
try:
    with open(path) as f:
        doc = json.load(f)
except (OSError, ValueError):
    doc = {}
doc = doc if isinstance(doc, dict) else {}
if not (isinstance(doc.get("judge"), dict) and doc["judge"].get("status") == "failed"):
    doc["judge"] = {"status": "failed", "error": error, "alpajudge_ref": ref, "alpajudge_rev": rev}
    with open(path + ".tmp", "w") as f:
        f.write(json.dumps(doc, indent=1) + "\n")
    os.replace(path + ".tmp", path)
PY
}
judge() {
  local jcode="$HOME/alpajudge-code" jpy
  phase "judge setup"
  JUDGE_STEP=Script
  mkdir -p "$HOME/alpajudge" \
    && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/alpajudge/judge.py" "$HOME/alpajudge/judge.py" --quiet \
    || { phase "FAIL: no scripts/alpajudge/judge.py (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  rm -rf "$jcode"
  JUDGE_STEP=Checkout
  { git init -q "$jcode" && git -C "$jcode" remote add origin "$ALPAJUDGE_REPO" \
      && timeout 10m git -C "$jcode" fetch -q --depth 1 origin "$ALPAJUDGE_REF" \
      && git -C "$jcode" -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && [ "$(git -C "$jcode" rev-parse HEAD)" = "$ALPAJUDGE_REF" ]; } \
    || { phase "FAIL: cannot check out $ALPAJUDGE_REPO at $ALPAJUDGE_REF"; return 1; }
  JUDGE_STEP=Environment
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN UV_PROJECT_ENVIRONMENT="$jcode/.venv" timeout 25m uv sync \
      --directory "$jcode" --locked --no-dev --no-install-project --python 3.12 \
    || { phase "FAIL: the AlpaJudge environment (its uv.lock at $ALPAJUDGE_REF)"; return 1; }
  jpy="$jcode/.venv/bin/python"
  # nvidia/alpajudge is not gated: no HF token for the download or the bench
  phase "download AlpaJudge"
  JUDGE_STEP=Download
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 15m "$jpy" -I "$HOME/alpajudge/judge.py" download \
      --revision "$ALPAJUDGE_REV" --out "$HOME/ckpt/alpajudge" \
    || { phase "FAIL: AlpaJudge download at $ALPAJUDGE_REV"; return 1; }
  phase "judge"
  JUDGE_STEP=Judge
  local input=(--events "$HOME/nav_demo_samples.json")
  [ -z "$SAMPLES" ] || input=(--samples "$SAMPLES_DIR" --samples-ref "$SAMPLES")
  # -P: not the script's folder on sys.path. The project is not installed.
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN PYTHONPATH="$jcode/src" timeout 30m "$jpy" -P "$HOME/alpajudge/judge.py" \
    bench --ckpt "$HOME/ckpt/alpajudge" --out "$OUT" "${input[@]}" --record "alpajudge_ref=$ALPAJUDGE_REF" --record "alpajudge_rev=$ALPAJUDGE_REV" \
    > "$OUT/judge.log" 2>&1
  local rc=$?
  tail -3 "$OUT/judge.log"
  [ "$rc" = 0 ] || { phase "FAIL: judge.py rc=$rc (judge.log)"; return 1; }
}
if [ "$JUDGE" = 1 ]; then
  judge || { judge_failed; phase "WARNING: AlpaJudge did not score the texts (the line above, judge.log); the bench's results stand"; }
  # The score contracts as run.json params, so the benchmarks never compare scores of two contracts (D12)
  while IFS=$'\t' read -r k v; do run_record param "$k" "$v"; done \
    < <(timeout 1m python3 -I "$HOME/alpajudge/judge.py" contract --out "$OUT" 2>/dev/null)
fi
phase "ALL DONE total=$(( $(date +%s) - T0 ))s"
