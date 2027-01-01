#!/bin/bash
# =============================================================================
# run_rollout_judge.sh: an advisory Verifier of AlpaSim rollouts with Cosmos-Reason2-8B
# (docs/design/flywheel-ops.md D14)
#
# Advisory: an outcome never changes a verdict, and a PASS of the agreement check is evidence only. Outcomes on
#   PhysicalAI-AV or NVIDIA scenes are confidential under the dataset terms: they stay in the artifacts bucket and on
#   the desktop, and the logs hold counts only. The frames stay in memory, the videos on this instance.
# Spot interruption: start again with the same RUN_ID (no partial state is saved)
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
SOURCE_RUN="${SOURCE_RUN:-}"
VOTES="${VOTES:-}"
MILESTONES="${MILESTONES:-auto}"
ORDER_CHECK="${ORDER_CHECK:-0}"
REUSE="${REUSE:-1}"
MAX_ROLLOUTS="${MAX_ROLLOUTS:-}"   # at most MAX_ROLLOUTS of rollout_judge/core.py, which the billing guard covers
RUN_ID="${RUN_ID:-}"
# the NVMe instance store, else /opt
W="${PAI_SCRATCH:-/opt}/rollout-judge"
mkdir -p "$W/out" "$W/videos"
LOG=$W/rollout-judge.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard: stages.py judge_guard() at the most rollouts, or [stages.rollout-judge] guard_min of pai.toml
GUARD_T0=$(date +%s)
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch rollout-judge)"; sudo shutdown -h +2; exit 1; }
sudo shutdown -h +"$UD_GUARD_MIN" 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch rollout-judge)"; sudo shutdown -h +2; exit 1; }
# The only folder its role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts rollout-judge "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin rollout-judge "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/rollout-judge.log" --quiet || true; }
trap 'RC_EXIT=$?; phase "EXIT trap"; run_manifest_finish "$RC_EXIT"; aws s3 cp "$LOG" "$S3/rollout-judge.log" --quiet; sudo shutdown -h +2' EXIT
fail() { phase "FAIL: $*"; exit 1; }
retry3() { local i; for i in 1 2 3; do "$@" && return 0; sleep 15; done; return 1; }
# Pinned values from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
: "${PIN_ROLLOUT_JUDGE_MODEL_ID:?pins.env has no PIN_ROLLOUT_JUDGE_MODEL_ID (pai infra deploy PhysicalAiAutoBase)}"
JUDGE_MODEL="$PIN_ROLLOUT_JUDGE_MODEL_ID"
JUDGE_FAMILY="${PIN_ROLLOUT_JUDGE_FAMILY:-unknown}"

# --- 0. The inputs (stages.py checks them too: the runner trusts no caller) ---
[[ "$SOURCE_RUN" =~ ^(alpasim|alpasim-batch|flywheel-mine|flywheel-label-sample)/[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] \
  || fail "SOURCE_RUN=<alpasim|alpasim-batch|flywheel-mine|flywheel-label-sample>/<run-id> is required"
case "$MILESTONES" in auto|always|off) ;; *) fail "MILESTONES must be auto, always or off" ;; esac
case "$ORDER_CHECK" in 0|1) ;; *) fail "ORDER_CHECK must be 0 or 1" ;; esac
case "$REUSE" in 0|1) ;; *) fail "REUSE must be 0 or 1" ;; esac
[ -z "$VOTES" ] || [[ "$VOTES" =~ ^[135]$ ]] || fail "VOTES must be 1, 3 or 5"
[ -z "$MAX_ROLLOUTS" ] || [[ "$MAX_ROLLOUTS" =~ ^[1-9][0-9]{0,3}$ ]] || fail "MAX_ROLLOUTS must be a whole number"

TOOLS=$W/tools
mkdir -p "$TOOLS"
aws s3 cp "s3://$BUCKET/code/scripts/rollout_judge/" "$TOOLS/rollout_judge/" --recursive --quiet \
  && for p in layout.py cache.sh fetch_verified.sh cosmos3/text_guard.py cosmos3/text_guard.sh; do
       aws s3 cp "s3://$BUCKET/code/scripts/$p" "$TOOLS/$p" --quiet || exit 1; done \
  || fail "cannot download the judge's scripts (pai infra deploy PhysicalAiAutoBase)"
RJ=$TOOLS/rollout_judge
[ -f "$RJ/requirements.txt" ] \
  || fail "s3://$BUCKET/code/scripts/rollout_judge/requirements.txt is missing: the judge's lock (pai infra deploy PhysicalAiAutoBase)"
CONTRACT_SHA=$(sha256sum "$RJ/contract.json" | cut -c1-64)
# Params: settings, names and digests only (the lineage copies them out of the bucket)
run_record attribution "Built on NVIDIA Cosmos"   # Cosmos-Reason2-8B (NVIDIA Open Model License)
run_record param source_run "$SOURCE_RUN"
run_record param judge_model "$JUDGE_MODEL"
run_record param judge_family "$JUDGE_FAMILY"
run_record param rollout_judge_contract "$CONTRACT_SHA"
run_record param prompt_revision "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_revision"])' "$RJ/contract.json")"
run_record param rollout_judge_lock "$(sha256sum "$RJ/requirements.txt" | cut -c1-64)"
# Recorded as a number, so that a relaunch takes it
[ -n "$VOTES" ] || VOTES=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["votes"]["n"])' "$RJ/contract.json") \
  || fail "contract.json has no votes.n"
run_record param votes "$VOTES"
run_record param milestones "$MILESTONES"
run_record param order_check "$ORDER_CHECK"
run_record param reuse "$REUSE"
[ -z "$MAX_ROLLOUTS" ] || run_record param max_rollouts "$MAX_ROLLOUTS"
run_record param frames "$(python3 -I -c 'import json,sys; c=json.load(open(sys.argv[1])); print(json.dumps({"fps": c["frames"]["fps"], "max_frames": c["frames"]["max_frames"], "panels": sorted(c["layout"]["panels"]), "temperature": c["votes"]["temperature"]}, sort_keys=True))' "$RJ/contract.json")"
SRC_STAGE=${SOURCE_RUN%%/*} SRC_ID=${SOURCE_RUN#*/}
run_record parent "$SRC_STAGE" "$SRC_ID" "s3://$BUCKET/$(pai_run_dir artifacts "$SRC_STAGE" "$SRC_ID")"

# --- 1. The rollouts, and the rows of earlier judge runs ---
phase "rollouts of $SOURCE_RUN"
python3 -I "$RJ/core.py" items --bucket "$BUCKET" --source "$SOURCE_RUN" --families "${PIN_POLICY_FAMILIES:-}" \
  ${MAX_ROLLOUTS:+--max-rollouts "$MAX_ROLLOUTS"} --out "$W/out/items.json" || fail "the source run (above)"
run_record param policy_families "$(python3 -I -c 'import json,sys; print(" ".join(sorted({e["policy_family"] for e in json.load(open(sys.argv[1]))["items"]})))' "$W/out/items.json")"
if [ "$REUSE" = 1 ]; then
  python3 -I "$RJ/core.py" reuse --bucket "$BUCKET" --out "$W/reuse.jsonl" || fail "the rows of earlier judge runs (above)"
fi

# --- 2. The shared cache, read-only (this role has no HF token) ---
export HOME="${HOME:-/root}"
export PAI_CACHE_MODE=read-only
. "$TOOLS/cache.sh"
HUB="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
REV=$(pinned_rev "$JUDGE_MODEL") || fail "$JUDGE_MODEL is not pinned (pins/cache.json, deployed as code/scripts/cache_manifest.json)"
DIR="$HUB/models--${JUDGE_MODEL//\//--}"
{ mountpoint -q "$DIR" || [ -L "$DIR" ]; } && [ -d "$DIR/snapshots/$REV" ] \
  || fail "the shared cache does not hold $JUDGE_MODEL@${REV:0:12}: run pai cache fill (the default set) first; this instance has no HF token"
run_record model "$JUDGE_MODEL" "$REV" hf
run_record param judge_revision "$REV"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# --- 3. The static FFmpeg and the hash-locked venv ---
phase "tools: FFmpeg (the pinned imageio-ffmpeg wheel), uv and the judge venv (requirements.txt, --require-hashes)"
. "$TOOLS/fetch_verified.sh" && install_uv || fail "uv install (scripts/fetch_verified.sh)"
# The notes' text guardrail sets up in the background; only its own lines reach this log
TG=$W/tg TG_PID=""
if [ "$MILESTONES" != off ]; then
  . "$TOOLS/cosmos3/text_guard.sh" || fail "scripts/cosmos3/text_guard.sh (pai infra deploy PhysicalAiAutoBase)"
  ( export TG_GUARDRAIL1_SNAPSHOT="$HUB/models--nvidia--Cosmos-Guardrail1/snapshots/${PIN_GUARDRAIL1_REV:-none}"
    text_guard_setup "$TG" ) > "$W/tg-setup.log" 2>&1 &
  TG_PID=$!
fi
FF=$W/bin/ffmpeg
install_ffmpeg "$W/bin" || fail "the static FFmpeg (scripts/fetch_verified.sh install_ffmpeg)"
EV=$W/venv
{ uv venv -q --seed --python 3.12 "$EV" \
    && timeout 30m "$EV/bin/python" -m pip install -q --require-hashes --only-binary=:all: -r "$RJ/requirements.txt"; } \
  || fail "the judge venv (scripts/rollout_judge/requirements.txt with --require-hashes)"

# --- 4. The videos, checked against the sha256 of their launch's run.json ---
phase "videos"
N=0
while IFS=$'\t' read -r key sum label; do
  retry3 aws s3 cp "s3://$BUCKET/$key" "$W/videos/$key" --quiet < /dev/null || fail "cannot download a rollout video"
  [ "$(sha256sum "$W/videos/$key" | cut -c1-64)" = "$sum" ] || fail "a rollout video differs from the sha256 of its launch's run.json"
  run_record input "s3://$BUCKET/$key" "$label" "sha256:$sum"
  N=$((N + 1))
done < <(python3 -I -c 'import json,sys
for e in json.load(open(sys.argv[1]))["items"]:
    i = e["item"]; print(i["video"], i["video_sha256"], "video:%s/%d" % (i["launch"], i["rollout"]), sep="\t")' "$W/out/items.json")
phase "videos: $N downloaded and checked"

# --- 5. The judge (camera and map panels only: never the metrics table or the reasoning-overlay video) ---
phase "judge: $JUDGE_MODEL@${REV:0:12} (votes $VOTES, milestones $MILESTONES, order check $ORDER_CHECK, reuse $REUSE)"
# 10 minutes before the guard, so that a hang still leaves run.json and the logs
TG_RESERVE=0
[ "$MILESTONES" = off ] || TG_RESERVE=15
LEFT=$(( UD_GUARD_MIN - ($(date +%s) - GUARD_T0) / 60 - 10 - TG_RESERVE ))
[ "$LEFT" -ge 5 ] || fail "the setup used the billing guard's time (${UD_GUARD_MIN} min): no time left for judge.py"
TG_DEADLINE=$(( GUARD_T0 + (UD_GUARD_MIN - 10) * 60 ))
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout "${LEFT}m" "$EV/bin/python" -I "$RJ/judge.py" \
  --items "$W/out/items.json" --reuse "$W/reuse.jsonl" --videos "$W/videos" --out "$W/out" --ffmpeg "$FF" \
  --model "$JUDGE_MODEL" --revision "$REV" --judge-family "$JUDGE_FAMILY" --votes "$VOTES" \
  --milestones "$MILESTONES" --order-check "$ORDER_CHECK" --reuse-on "$REUSE" --run-id "$RUN_ID" \
  || fail "judge.py (judge.log above)"
rm -rf "$W/videos"

# --- 5b. Every milestone note through the text guardrail before upload; a note without a pass is emptied ---
# The run goes on: the outcomes are closed-list values.
tg_stop() {   # <pid>: TERM to it and its descendants (a timeout passes the TERM to its command)
  local ids=$1 more all=()
  kill -STOP "$1" 2>/dev/null   # no next step starts while the processes are listed
  while [ -n "$ids" ]; do
    IFS=, read -ra more <<< "$ids"
    all+=("${more[@]}")
    ids=$(pgrep -d, -P "$ids")
  done
  kill -TERM "${all[@]}" 2>/dev/null
  kill -CONT "$1" 2>/dev/null
}
tg_wait() {   # the setup's exit code; 1 (and stopped) when it still runs at TG_DEADLINE
  while kill -0 "$TG_PID" 2>/dev/null; do
    [ "$(date +%s)" -lt "$TG_DEADLINE" ] || { tg_stop "$TG_PID"; wait "$TG_PID" 2>/dev/null; return 1; }
    sleep 5
  done
  wait "$TG_PID"
}
tg_time() {   # the seconds to TG_DEADLINE, the start of the upload margin; 1 if under 60
  local left=$(( TG_DEADLINE - $(date +%s) ))
  [ "$left" -ge 60 ] || return 1
  echo "$left"
}
python3 -I "$RJ/core.py" notes --outcomes "$W/out/outcomes.jsonl" --out "$W/notes.json" || fail "the notes (above)"
rm -f "$W/note-verdicts.json" "$W/tg-check.log"
if python3 -I -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1])))' "$W/notes.json"; then
  phase "text guardrail: the milestone notes"
  if [ -n "$TG_PID" ] && tg_wait; then
    grep '^text guardrail:' "$W/tg-setup.log"
    text_guard_record "$TG"
    if T_LEFT=$(tg_time); then
      # umask 077: the check's log can name a checked text (never uploaded)
      ( umask 077; timeout -k 10 "$(( T_LEFT - 10 ))s" "$TG/text-guard" check --texts "$W/notes.json" \
        --out "$W/note-verdicts.json" > "$W/tg-check.log" 2>&1 ) \
        || echo "text guardrail: the check ended with exit $?: a note without a pass verdict is emptied"
    else
      echo "text guardrail: no time left before the upload margin: every milestone note is emptied"
    fi
  else
    [ ! -f "$W/tg-setup.log" ] || grep '^text guardrail:' "$W/tg-setup.log"
    echo "text guardrail: not set up (above): every milestone note is emptied"
  fi
fi
python3 -I "$RJ/core.py" apply-notes --outcomes "$W/out/outcomes.jsonl" --verdicts "$W/note-verdicts.json" \
  --summary "$W/out/summary.json" || fail "the notes check (above)"
rm -f "$W/notes.json"
read -r NOTES_CHECKED NOTES_WITHHELD < <(python3 -I -c 'import json,sys
n = json.load(open(sys.argv[1]))["notes"]; print(n["checked"], n["checked"] - n["pass"])' "$W/out/summary.json")
run_record param notes_checked "${NOTES_CHECKED:-0}"
run_record param notes_withheld "${NOTES_WITHHELD:-0}"
for f in judge.log items.json summary.json outcomes.jsonl; do
  retry3 aws s3 cp "$W/out/$f" "$S3/$f" --quiet || fail "upload $f"
  run_record output "$S3/$f" "$f"
done
phase "done"
