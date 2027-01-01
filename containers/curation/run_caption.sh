#!/bin/bash
# Stage 3b wrapper: the GPU Batch job of pai-auto-caption (PhysicalAiAutoIngest), whose job timeout limits its life,
# or HyperPod (sbatch_curator.sh, PAI_NO_SHUTDOWN=1: a shared node). Started by hand on EC2, it shuts down at the end.
# A clips.json event gives PAI_EVENT_TIME and PAI_EVENT_ID: the run ID derives from them, so a Batch retry and a
# second delivery keep it. Without a run ID or its records, the script stops.
# The Cosmos text guardrail checks every caption and tag text before caption.py stores it. Each chunk of CHUNK_WINDOWS
# windows runs generate, the check and store, so a stopped job keeps the chunks before. When the check cannot run,
# the job stores nothing more and exits 3 (docs/design/cache-fill.md D9, D10).
# Usage: BUCKET=<data lake> CLIPS_INDEX=clips/source=<s>/drive_id=<id>/window=4s/clips.json [MAX_CLIPS=<n>] \
#   [FORCE=1] [TAGS_ONLY=1] ./run_caption.sh
#   FORCE=1 captions every planned window again. TAGS_ONLY=1 (with TAGS=1) writes only the tags again, from the
#   stored captions.
# Exit codes, over the whole run: 0 one caption or more stored, or no failed clip and every caption withheld (a
# WARNING) or done, 1 none, 2 a refused index, drive or setting, 3 no text check. TAGS_ONLY=1: 0 one tags entry or
# more tagged or unchanged.
set -uo pipefail
BUCKET="${BUCKET:?}"
CLIPS_INDEX="${CLIPS_INDEX:?}"
mkdir -p /home/ubuntu
LOG=/home/ubuntu/caption.log
exec > >(tee -a "$LOG") 2>&1
ON_BATCH=0; [ -n "${AWS_BATCH_JOB_ID:-}" ] && ON_BATCH=1
# Billing guard, EC2 only: Batch has the job timeout, HyperPod the --time of sbatch_curator.sh.
PAI_NO_SHUTDOWN="${PAI_NO_SHUTDOWN:-0}"
guard_shutdown() { [ "$ON_BATCH" = 1 ] || [ "$PAI_NO_SHUTDOWN" = 1 ] || sudo shutdown -h "$1" 2>/dev/null || true; }
guard_shutdown +120
RUN_ID="${RUN_ID:-}"
if [ -z "$RUN_ID" ] && [ "$ON_BATCH" = 1 ] && [ -n "${PAI_EVENT_TIME:-}" ] && [ -n "${PAI_EVENT_ID:-}" ]; then
  # The allocator's --wait-min is the job timeout.
  CAT=$(mktemp -d)
  for f in run_catalog.py layout.py stages.py; do aws s3 cp "s3://$BUCKET/pipeline/ingest/$f" "$CAT/$f" --quiet; done
  RUN_ID=$(python3 -I "$CAT/run_catalog.py" derive --time "$PAI_EVENT_TIME" --seed "$PAI_EVENT_ID") \
    && python3 -I "$CAT/run_catalog.py" allocate --run-id "$RUN_ID" --bucket "$BUCKET" \
      --lake-region "$AWS_DEFAULT_REGION" --region "$AWS_DEFAULT_REGION" --job caption \
      --wait-min "${CAPTION_TIMEOUT_MIN:-120}" \
      --launcher containers/curation/run_caption.sh --command caption-auto --backend batch --params-from-env \
      --require-register > /dev/null || RUN_ID=""
fi
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch caption)"; guard_shutdown +2; exit 1; }
# The only folder that the run's role writes
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/pipeline/ingest/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/pipeline/ingest" && RUN_DIR=$(pai_run_dir datalake caption "$RUN_ID") \
  || { echo "FAIL: no run folder (run_paths.sh and layout.py of pipeline/ingest/: pai infra deploy PhysicalAiAutoIngest)"; guard_shutdown +2; exit 1; }
S3OUT="s3://$BUCKET/${RUN_DIR%/}"
TAGS_ONLY="${TAGS_ONLY:-0}"
OUT_FILE=captions.json; [ "$TAGS_ONLY" != 1 ] || OUT_FILE=tags.json
echo "run_id=$RUN_ID output=s3://$BUCKET/${CLIPS_INDEX%clips.json}clip=*/<camera>.$OUT_FILE log=$S3OUT/"

aws s3 cp "s3://$BUCKET/pipeline/ingest/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin caption "$RUN_ID" "$S3OUT" "s3://$BUCKET/pipeline/ingest"
run_record input "s3://$BUCKET/$CLIPS_INDEX" clips_index
run_record param trigger "$([ -n "${PAI_EVENT_ID:-}" ] && echo event || echo manual)"
VENV=""   # set only if a venv is made below
# The text check's folders, made below with mktemp -d (0700): environment (TG), word lists (LISTS), texts (TEXTS)
TG="" LISTS="" TEXTS=""
# The CLI follows the log in the run folder
( while sleep 60; do aws s3 cp "$LOG" "$S3OUT/caption.log" --quiet; done ) >/dev/null 2>&1 &
LOG_SYNC=$!
caption_records() {   # <file> [<params file>]: record caption.py's run.json lines (a param value may hold spaces).
  # The params file gets the param lines instead: the run's counts so far (on_exit records the last)
  local kind uri name
  [ -z "${2:-}" ] || : > "$2"
  while read -r kind uri name; do
    case "$kind" in
      input|output) run_record "$kind" "$uri" "$name" ;;
      param) if [ -n "${2:-}" ]; then printf 'param %s %s\n' "$uri" "$name" >> "$2"; else run_record "$kind" "$uri" "$name"; fi ;;
    esac
  done < "$1"
}
GUARD_OUT=0   # 1: a chunk uploaded text-guardrail.json
on_exit() {
  local rc=$? d
  kill "$LOG_SYNC" 2>/dev/null
  [ -z "$TEXTS" ] || [ ! -s "$TEXTS/params" ] || caption_records "$TEXTS/params"
  [ "$GUARD_OUT" != 1 ] || run_record output "$S3OUT/text-guardrail.json" text_guardrail
  run_manifest_finish "$rc"
  aws s3 cp "$LOG" "$S3OUT/caption.log" --quiet
  # A HyperPod node runs the next job too: remove this run's folders (the venv is several GB)
  for d in "$VENV" "$TG" "$LISTS" "$TEXTS"; do [ -z "$d" ] || rm -rf "$d"; done
  guard_shutdown +2
}
trap on_exit EXIT
# Refused before the setup. Another value too: caption.py would take it as 0 and caption the drive again
case "$TAGS_ONLY" in 0|1) ;; *) echo "FAIL: TAGS_ONLY must be 0 or 1"; exit 2 ;; esac
if [ "$TAGS_ONLY" = 1 ] && [ "${TAGS:-0}" != 1 ]; then
  echo "FAIL: TAGS_ONLY=1 needs TAGS=1 ([stages.captions] tags = true in pai.toml, then pai infra deploy PhysicalAiAutoIngest)"
  exit 2
fi
# MAX_CLIPS 0 is every window: no --max-clips
MAX_CLIPS="${MAX_CLIPS:-${CAPTION_WINDOWS:-8}}" FORCE="${FORCE:-0}"
[[ "$MAX_CLIPS" =~ ^(0|[1-9][0-9]{0,5})$ ]] || { echo "FAIL: MAX_CLIPS (else CAPTION_WINDOWS) must be a whole number of windows, 0 (every window) or more"; exit 2; }
case "$FORCE" in 0|1) ;; *) echo "FAIL: FORCE must be 0 or 1"; exit 2 ;; esac
[ "$MAX_CLIPS" != 0 ] || MAX_CLIPS=""
run_record param max_clips "${MAX_CLIPS:-all}"
[ "$FORCE" != 1 ] || run_record param force 1

export HOME=/home/ubuntu
# Only ALLOW_UNPINNED=1, for tests, runs without a complete pins.env (HF main, the latest pip packages)
# (docs/pinned-dependencies.md).
UNPINNED="${ALLOW_UNPINNED:-0}"
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/pipeline/ingest/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || [ "$UNPINNED" = 1 ] \
  || { echo "FAIL: no complete pipeline/ingest/pins.env in s3://$BUCKET (redeploy PhysicalAiAutoIngest; ALLOW_UNPINNED=1 to override)" >&2; exit 1; }
rm -f "$PINS_ENV"
for v in PIN_TORCH_INDEX_URL PIN_TORCH_PIP PIN_CAPTION_PIP PIN_CAPTION_MODEL_ID PIN_CAPTION_MODEL_REVISION; do
  [ -n "${!v:-}" ] || [ "$UNPINNED" = 1 ] || { echo "FAIL: $v not set (pins.env; ALLOW_UNPINNED=1 to override)"; exit 1; }
done
# The text check's pins have no unpinned path, also not with ALLOW_UNPINNED=1
for v in PIN_COSMOS_FRAMEWORK_REF PIN_GUARDRAIL1_REV PIN_QWEN3GUARD_REV PIN_HF_HUB_VERSION; do
  [ -n "${!v:-}" ] || { echo "FAIL: $v not set (pins.env): no text check, so no caption is stored"; exit 3; }
done
# The pins are for the default model: another MODEL_ID needs its own MODEL_REVISION (caption.py checks it).
MODEL_ID="${MODEL_ID:-${PIN_CAPTION_MODEL_ID:-}}"
[ -n "$MODEL_ID" ] || { echo "FAIL: no PIN_CAPTION_MODEL_ID: set MODEL_ID (ALLOW_UNPINNED=1 without pins.env)"; exit 1; }
[ "$MODEL_ID" = "${PIN_CAPTION_MODEL_ID:-}" ] && MODEL_REVISION="${MODEL_REVISION:-${PIN_CAPTION_MODEL_REVISION:-}}"
MODEL_REVISION="${MODEL_REVISION:-}"
export MODEL_ID MODEL_REVISION ALLOW_UNPINNED="$UNPINNED"
echo "model: $MODEL_ID@${MODEL_REVISION:-UNPINNED}"
read -ra TORCH_PKGS <<< "${PIN_TORCH_PIP:-torch torchvision}"
read -ra CAPTION_PKGS <<< "${PIN_CAPTION_PIP:-transformers<5 accelerate qwen-vl-utils av boto3 huggingface_hub<1}"
# No HF token: the pinned model is not gated (a gated MODEL_ID stops with HTTP 401 / 403).
# fetch_verified.sh: install_uv for the venv and the text check's setup. The python3 of a DLAMI or HyperPod node is
# 3.10, under the repository's 3.12 floor, so uv makes a 3.12 venv. HyperPod jobs share HOME: a new venv each run.
aws s3 cp "s3://$BUCKET/pipeline/ingest/fetch_verified.sh" /tmp/fetch_verified.sh --quiet \
  || { echo "FAIL: no pipeline/ingest/fetch_verified.sh (redeploy PhysicalAiAutoIngest)"; exit 1; }
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
  { . /tmp/fetch_verified.sh && install_uv && VENV=$(mktemp -d "$HOME/caption-venv.XXXXXX") \
      && uv venv -q --clear --seed --python 3.12 "$VENV" && . "$VENV/bin/activate"; } \
    || { echo "FAIL: Python 3.12 venv (pipeline/ingest/fetch_verified.sh; redeploy PhysicalAiAutoIngest)"; exit 1; }
fi

# --- The text check, before the caption model loads. Each failure: exit 3 ---
# The word lists' fill runs in the data-lake region (LAKE_REGION on HyperPod)
LAKE_AT="${LAKE_REGION:-${AWS_DEFAULT_REGION:-${AWS_REGION:-}}}"
TG_HINT="pai cache fill --models cosmos_guardrail1_lists${LAKE_AT:+ --src-region $LAKE_AT}"
NO_CHECK="no text check, so no caption is stored"
TG=$(mktemp -d "$HOME/caption-tg.XXXXXX") && LISTS=$(mktemp -d "$HOME/caption-lists.XXXXXX") \
  && TEXTS=$(mktemp -d "$HOME/caption-texts.XXXXXX") \
  || { echo "FAIL: cannot make the folders of the text check in $HOME: $NO_CHECK"; exit 3; }
# 1. The check's code, and the word lists' tar key from the fill's list (its revision must be PIN_GUARDRAIL1_REV)
for f in text_guard.sh text_guard.py; do
  aws s3 cp "s3://$BUCKET/pipeline/ingest/$f" "/home/ubuntu/$f" --quiet \
    || { echo "FAIL: no pipeline/ingest/$f (pai infra deploy PhysicalAiAutoIngest): $NO_CHECK"; exit 3; }
done
TAR_KEY=$(aws s3 cp "s3://$BUCKET/pipeline/ingest/lake_cache_manifest.json" "$LISTS/list.json" --quiet \
  && python3 -I -c 'import json, re, sys
m = json.load(open(sys.argv[1]))["models"]["cosmos_guardrail1_lists"]
k = m["key"]
if m["revision"] != sys.argv[2] or not re.fullmatch(r"models/[A-Za-z0-9=._/-]+\.tar", k) or ".." in k.split("/"):
    sys.exit(1)
print(k)' "$LISTS/list.json" "$PIN_GUARDRAIL1_REV") && [ -n "$TAR_KEY" ] \
  || { echo "FAIL: no word lists at PIN_GUARDRAIL1_REV in pipeline/ingest/lake_cache_manifest.json (pai infra deploy PhysicalAiAutoIngest): $NO_CHECK"; exit 3; }
# 2. The word lists: only regular files and folders below blocklist/, extracted with tarfile's data filter
aws s3 cp "s3://$BUCKET/$TAR_KEY" "$LISTS/blocklist.tar" --quiet \
  || { echo "FAIL: no word lists at s3://$BUCKET/$TAR_KEY ($TG_HINT): $NO_CHECK"; exit 3; }
run_record input "s3://$BUCKET/$TAR_KEY" word_lists
python3 -I - "$LISTS/blocklist.tar" "$LISTS/copy" <<'PY' || { echo "FAIL: the word lists' tar (above): $NO_CHECK"; exit 3; }
import os, sys, tarfile
pack, dest = sys.argv[1:3]
if not hasattr(tarfile, "data_filter"):
    sys.exit("this python3 has no tarfile data filter (3.10.12, 3.11.4, 3.12 or later)")
with tarfile.open(pack) as t:
    members = t.getmembers()
    bad = [
        m.name
        for m in members
        if not (m.isreg() or m.isdir()) or m.name.startswith("/") or ".." in m.name.split("/")
        or m.name.split("/")[0] != "blocklist"
    ]
    if bad or not members:
        sys.exit(f"{len(bad)} member(s) are not a regular file or a folder below blocklist/ (first: {(bad or [''])[0]})")
    os.mkdir(dest, 0o700)
    t.extractall(dest, members=members, filter="data")
PY
rm -f "$LISTS/blocklist.tar"
# 3. The setup, under its own time limit. The caption image has it built in (TG_PREBUILT: the setup checks that the
#    NVIDIA driver runs its CUDA group). Its output holds no text
TG_PREBUILT="" SETUP_MIN=60 CHECK_MIN=20
if [ -f /opt/pai-caption/image.json ]; then TG_PREBUILT=/opt/pai-caption/text-guard SETUP_MIN=30; fi
T0=$(date +%s)
TG_PREBUILT="$TG_PREBUILT" TG_GUARDRAIL1_SNAPSHOT="$LISTS/copy" TG_FILL_HINT="$TG_HINT" \
  timeout -k 30 "${SETUP_MIN}m" bash -c '. "$1" && . "$2" && text_guard_setup "$3"' _ \
    /tmp/fetch_verified.sh /home/ubuntu/text_guard.sh "$TG" \
  || { echo "FAIL: text guardrail: the setup (above) did not write its launcher: $NO_CHECK"; exit 3; }
echo "text guardrail: set up in $(( $(date +%s) - T0 )) s"
. /home/ubuntu/text_guard.sh   # text_guard_record (sourcing checks no pin and never stops this shell)
text_guard_record "$TG"
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
run_record param nvidia_driver "${DRIVER:-unknown}"
if [ -n "$TG_PREBUILT" ]; then
  read -r IMAGE_TAG IMAGE_PY < <(python3 -I -c 'import json, sys
d = json.load(open(sys.argv[1])); print(d["tag"], d["python"])' /opt/pai-caption/image.json 2>/dev/null)
  run_record param caption_image_tag "${IMAGE_TAG:-unknown}"
  run_record param text_guardrail_python "${IMAGE_PY:-unknown}"
fi

# The Base DLAMI has no torch: the CUDA wheels take about 4 minutes on an L4 / g6.
pip install -q "${TORCH_PKGS[@]}" ${PIN_TORCH_INDEX_URL:+--index-url "$PIN_TORCH_INDEX_URL"} 2>&1 | tail -1
pip install -q "${CAPTION_PKGS[@]}" 2>&1 | tail -1
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || { echo "torch install failed"; exit 1; }

# PhysicalAiAutoIngest deploys the tag schema files only with [stages.captions] tags.
TAGS="${TAGS:-0}"
CODE=(caption.py drive_catalog.py run_catalog.py layout.py s3_put.py)
[ "$TAGS" != 1 ] || CODE+=(tag_schema.py tag_schema_v2.json prompt_v4.txt tag_extension.json)
for f in "${CODE[@]}"; do
  aws s3 cp "s3://$BUCKET/pipeline/ingest/$f" "/home/ubuntu/$f" --quiet \
    || { echo "$f download failed$([ "$TAGS" != 1 ] || echo " (TAGS=1: pai infra deploy PhysicalAiAutoIngest)")"; exit 1; }
done
export TAGS TAGS_ONLY FORCE
# With ALLOW_UNPINNED=1 and no revision, run.json reads refs/main of the HF cache
run_record model "$MODEL_ID" "$MODEL_REVISION" hf
# Only for a Cosmos model (not if MODEL_ID names another model; NVIDIA Open Model License 3.2, NOTICE)
case "$MODEL_ID" in nvidia/Cosmos-*) run_record attribution "Built on NVIDIA Cosmos" ;; esac
# 4. The plan, in chunks. Each chunk loads the model once. bin/lake_machine.py keeps a copy of CHUNK_WINDOWS
CHUNK_WINDOWS=32
PLAN=$(python3 /home/ubuntu/caption.py plan --bucket "$BUCKET" --index "$CLIPS_INDEX" ${MAX_CLIPS:+--max-clips "$MAX_CLIPS"})
RC=$?
[ "$RC" = 0 ] || { echo "rc=$RC"; exit "$RC"; }
read -r WINDOWS CLIPS <<< "$(printf '%s\n' "$PLAN" | tail -n 1)"
[[ "${WINDOWS:-}" =~ ^[1-9][0-9]*$ && "${CLIPS:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: caption.py plan gave no counts"; exit 1; }
CHUNKS=$(( (WINDOWS + CHUNK_WINDOWS - 1) / CHUNK_WINDOWS ))
echo "plan: $CLIPS clip(s) of $WINDOWS window(s), in $CHUNKS chunk(s) of up to $CHUNK_WINDOWS windows$([ "$FORCE" != 1 ] || echo ", FORCE=1: every one captioned again")"
REC=$(mktemp)
RC=1   # the last store's exit code covers the run so far (--totals)
for (( I = 0; I < CHUNKS; I++ )); do
  CT="$TEXTS/chunk-$I"   # 0700, in TEXTS
  mkdir -m 700 "$CT" || { echo "FAIL: cannot make $CT"; exit 1; }
  echo "chunk $(( I + 1 )) of $CHUNKS"
  # 5. generate writes CT only and frees the GPU at its end. run.json records the files that it lists: the folder
  #    holds this run's outputs too.
  : > "$REC"
  python3 /home/ubuntu/caption.py generate --bucket "$BUCKET" --index "$CLIPS_INDEX" --run-id "$RUN_ID" \
    ${MAX_CLIPS:+--max-clips "$MAX_CLIPS"} --offset $(( I * CHUNK_WINDOWS )) --windows "$CHUNK_WINDOWS" \
    --texts "$CT" --record "$REC"
  RC=$?
  caption_records "$REC"
  # 1 with its state (every clip failed) goes on to store, which counts them. 1 without it (no model, a crash) stops
  case "$RC" in 0|1) ;; *) echo "rc=$RC"; exit "$RC" ;; esac
  [ -f "$CT/generated.json" ] || { echo "FAIL: caption.py generate ended without its state (above)"; exit 1; }
  # 6. The check, under its own time limit. Its log can name a text: a 0600 file that the job never uploads
  if python3 -I -c 'import json, sys; sys.exit(json.load(open(sys.argv[1], encoding="utf-8")) != {})' "$CT/texts.json"; then
    echo '{}' > "$CT/verdicts.json"
    echo "text guardrail: no text to check"
  else
    T0=$(date +%s)
    ( umask 077; timeout -k 30 "${CHECK_MIN}m" "$TG/text-guard" check --texts "$CT/texts.json" \
        --out "$CT/verdicts.json" > "$CT/check.log" 2>&1 )
    RC=$?
    [ "$RC" = 0 ] || { echo "FAIL: text guardrail: the check ended with exit $RC: nothing is stored from this chunk on"; exit 3; }
    echo "text guardrail: checked in $(( $(date +%s) - T0 )) s"
  fi
  # 7. store, then the verdicts (keys only, no text) go to the run folder
  : > "$REC"
  python3 /home/ubuntu/caption.py store --bucket "$BUCKET" --index "$CLIPS_INDEX" --run-id "$RUN_ID" --texts "$CT" \
    --verdicts "$CT/verdicts.json" --guardrail-out "$TEXTS/text-guardrail.json" --totals "$TEXTS/totals.json" \
    --record "$REC"
  RC=$?
  caption_records "$REC" "$CT/params"
  if [ -f "$TEXTS/text-guardrail.json" ]; then
    aws s3 cp "$TEXTS/text-guardrail.json" "$S3OUT/text-guardrail.json" --quiet && GUARD_OUT=1
  fi
  # A store that crashed (exit 1 without its counts) keeps the counts of the chunk before
  case "$RC" in 0|1) [ ! -s "$CT/params" ] || mv "$CT/params" "$TEXTS/params" ;; *) echo "rc=$RC"; exit "$RC" ;; esac
done
echo "rc=$RC"
exit "$RC"
