#!/bin/bash
# =============================================================================
# transfer-fanout.sh — run Stage 5, Cosmos (Transfer 2.5), on many clips in parallel, and aggregate the results
#
# Usage (usually through the CLI):
#   launch transfer --clips-prefix clips/drive001/ [--preset real2real_rain,real2real_fog] [--max-parallel 2] [--yes]
#   CLIPS_PREFIX=clips/drive001/camera_front bin/transfer-fanout.sh
#
# One bin/run-gpu.sh transfer per group of CLIPS_PER_INSTANCE clips, MAX_PARALLEL at a time (set it to the GPU vCPU
# quota and Spot capacity); with 2 or more clips per instance, the model loads once. The fan-out is one pipeline: each
# group's records name its ID, and its data lake record gets the plan and the summary at the end.
#
# env: REGION / CLIPS_PREFIX (required) / PRESET (comma separated; alias VARIANT) / MAX_PARALLEL=2 /
#      CLIPS_PER_INSTANCE=1 / MAX_CLIPS=20 (a limit against a large launch by mistake) / STAGGER_SEC=15 /
#      OUT_DIR / TYPES / GUIDANCE / SEED / NUM_STEPS / OFFLOAD_GUARDRAIL=1 / DRY_RUN=1 / FORCE=1 / SRC_REGION /
#      RUN_TAG / RESERVATION=none
# Ctrl-C only stops the following: a launched instance terminates itself through its billing guard and is not
# relaunched.
# =============================================================================
set -uo pipefail

BIN_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$BIN_DIR/lib/contract.sh"
. "$BIN_DIR/lib/cli.sh"
REGION=$(pai_region)
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
SPEC_PY="$BIN_DIR/../scripts/transfer_spec.py"
CLIPS_PREFIX="${CLIPS_PREFIX:?set CLIPS_PREFIX=clips/<drive>/… (artifacts bucket prefix)}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
CLIPS_PER_INSTANCE="${CLIPS_PER_INSTANCE:-1}"
MAX_CLIPS="${MAX_CLIPS:-20}"
STAGGER_SEC="${STAGGER_SEC:-15}"

die() { echo "ERROR: $*" >&2; exit 1; }
for v in "$MAX_PARALLEL" "$CLIPS_PER_INSTANCE" "$MAX_CLIPS"; do
  [[ "$v" =~ ^[1-9][0-9]*$ ]] || die "MAX_PARALLEL / CLIPS_PER_INSTANCE / MAX_CLIPS must be positive integers"
done
[[ "$STAGGER_SEC" =~ ^[0-9]+$ ]] || die "STAGGER_SEC must be a non-negative integer"
[ -z "${CLIP_S3:-}${CLIPS:-}" ] || die "CLIPS_PREFIX cannot be combined with CLIP_S3 / CLIPS"
# A preset file goes into the folder of one run, so the fan-out runs deployed presets only
[ -z "${PRESET_FILE:-}${PRESET_FILES:-}" ] \
  || die "CLIPS_PREFIX runs deployed presets only: PRESET_FILE is for one launch ($(pai_cli) launch transfer --clips … --preset-file …)"
# Never run a Cosmos 3 request as Cosmos (Transfer 2.5) without a word
case "${TRANSFER_MODEL:-}" in ""|transfer2.5) ;;
  *) die "the fan-out (CLIPS_PREFIX) runs Cosmos (Transfer 2.5) only; for TRANSFER_MODEL=${TRANSFER_MODEL} name the clips: $(pai_cli) launch cosmos3-transfer --clips s3://… [--clips …] (up to 4 samples per run)" ;;
esac
[ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
  || die "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
# A reservation takes one launch, and the groups start at once: the pai.toml default steps aside, RESERVATION is
# refused, and each group gets none
. "$BIN_DIR/lib/launch.sh"
pai_reservation || exit 1
[ -z "$RES_ID" ] || pai_reservation_off "CLIPS_PREFIX starts one instance per group" \
  || die "--reservation starts one instance, and CLIPS_PREFIX one per group at the same time: name the clips ($(pai_cli) launch transfer --clips … --reservation $RES_ID), or give --reservation none"
export RESERVATION=none
# 'a, b,a' → 'a,b', so that the aggregate and the runners use the same names
PRESET=$("${PYTHON:-python3}" -I "$SPEC_PY" presets "${PRESET:-${VARIANT:-real2real_snow}}") || die "invalid PRESET"
NPRE=0; for P in ${PRESET//,/ }; do NPRE=$((NPRE + 1)); done
[ $((CLIPS_PER_INSTANCE * NPRE)) -le "${MAX_SAMPLES:-24}" ] \
  || die "CLIPS_PER_INSTANCE=$CLIPS_PER_INSTANCE x $NPRE preset(s) exceeds MAX_SAMPLES=${MAX_SAMPLES:-24} per instance"

BUCKET=$(pai_get artifacts bucket) \
  || die "PhysicalAiAutoArtifacts not found in $REGION (check REGION / credentials)"
LT=$(pai_get transfer launch-template-id) \
  || die "PhysicalAiAutoTransfer not deployed in $REGION"

# -c dataLakeRead=true also allows s3://<data lake>/clips/…
SRC_BUCKET="$BUCKET"
LAKE_BUCKET=$(pai_get base data-lake-clips-bucket) || LAKE_BUCKET=""
if [ -n "$LAKE_BUCKET" ] && [[ "$CLIPS_PREFIX" == "s3://$LAKE_BUCKET/clips/"* ]]; then
  SRC_BUCKET="$LAKE_BUCKET"
fi
PFX="${CLIPS_PREFIX#s3://$SRC_BUCKET/}"
[[ "$PFX" == s3://* ]] && die "CLIPS_PREFIX must be in the artifacts bucket s3://$BUCKET/${LAKE_BUCKET:+ or under s3://$LAKE_BUCKET/clips/} (the GPU role cannot read other locations)"
case "$PFX" in
  clips/*|runs/*|datasets/*) ;;
  *) die "CLIPS_PREFIX must start with clips/, runs/ or datasets/ (GPU-readable prefixes): $PFX" ;;
esac
[[ "$PFX" == *..* ]] && die "'..' not allowed in CLIPS_PREFIX"
# Treat the prefix as a folder, so that clips/drive001/camera_front does not also match camera_front_wide/.
[[ "$PFX" == */ ]] || PFX="$PFX/"

# --- 1. List ---
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR="${OUT_DIR:-${TMPDIR:-/tmp}}"; OUT_DIR="${OUT_DIR%/}/transfer-fanout-$TS"
# Mode 0700: the job logs and summaries of the clips stay this user's, also in a shared /tmp
(umask 077 && mkdir -p "$OUT_DIR") || die "cannot create $OUT_DIR"
ALL="$OUT_DIR/clips.txt"
# JMESPath ends_with is case sensitive, so grep -i checks the extension.
LISTING=$(aws s3api list-objects-v2 --bucket "$SRC_BUCKET" --prefix "$PFX" --query "Contents[].Key" --output text 2>&1) \
  || die "cannot list s3://$SRC_BUCKET/$PFX: $LISTING"
printf '%s\n' "$LISTING" | tr '\t' '\n' | grep -i '\.mp4$' | sort -u > "$ALL.keys"
# Skip keys with whitespace: the runner splits its list on spaces and newlines.
SKIPPED=$(grep -c '[[:space:]]' "$ALL.keys" || true)
grep -v '[[:space:]]' "$ALL.keys" | sed "s|^|s3://$SRC_BUCKET/|" > "$ALL"
rm -f "$ALL.keys"
[ "${SKIPPED:-0}" -eq 0 ] || echo "WARN: skipped $SKIPPED key(s) containing whitespace"
N=$(wc -l < "$ALL" | tr -d ' ')
[ "$N" -gt 0 ] || die "no .mp4 under s3://$SRC_BUCKET/$PFX (run: $(pai_cli) data sync-clips)"
[ "$N" -le "$MAX_CLIPS" ] || die "$N clips under s3://$SRC_BUCKET/$PFX exceeds MAX_CLIPS=$MAX_CLIPS (raise it explicitly)"

# --- 2. Groups ---
split -l "$CLIPS_PER_INSTANCE" -a 3 "$ALL" "$OUT_DIR/group-"
GROUPS_=()
for g in "$OUT_DIR"/group-*; do GROUPS_+=("$g"); done
G=${#GROUPS_[@]}
echo "fan-out: $N clip(s) x $NPRE preset(s) [$PRESET] -> $G instance(s), max $MAX_PARALLEL in parallel"
echo "bucket=$BUCKET region=$REGION logs=$OUT_DIR"

if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN: plan only; validating the first group with run-gpu.sh DRY_RUN=1"
  for i in $(seq 0 $((G - 1))); do echo "  job $i: $(tr '\n' ' ' < "${GROUPS_[$i]}")"; done
  CLIPS="$(cat "${GROUPS_[0]}")" PRESET="$PRESET" DRY_RUN=1 FORCE=1 "$BIN_DIR/run-gpu.sh" transfer
  exit $?
fi

# The children get FORCE=1, so run-gpu.sh's second-launch guard runs once here
RUNNING=$(aws ec2 describe-instances \
  --filters "Name=tag:aws:ec2launchtemplate:id,Values=$LT" "Name=instance-state-name,Values=pending,running" \
  --query "Reservations[].Instances[].InstanceId" --output text)
if [ -n "$RUNNING" ] && [ "${FORCE:-0}" != 1 ]; then
  die "instance(s) from $LT already running: $RUNNING (wait for them, or FORCE=1)"
fi

# --- 3. Run in parallel (bash 3.2: no wait -n; count the PIDs that are alive) ---
# A background job of a non-interactive bash ignores SIGINT, so Ctrl-C stops run-gpu.sh with TERM.
PIDS=(); RCS=()
stop_all() {
  local p
  for p in ${PIDS[@]+"${PIDS[@]}"}; do
    [ -n "$p" ] || continue
    pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null
  done
}
trap 'echo; echo "interrupted: stopping followers; launched instances self-terminate and are not relaunched (see $OUT_DIR)"; \
  stop_all; exit 130' INT TERM
# Prints the finished jobs' exit codes; RUNNING_N gets the number still running
reap() {
  local i p
  RUNNING_N=0
  for i in "${!PIDS[@]}"; do
    p="${PIDS[$i]}"
    [ -n "$p" ] && [ -z "${RCS[$i]:-}" ] || continue
    if kill -0 "$p" 2>/dev/null; then RUNNING_N=$((RUNNING_N + 1)); continue; fi
    wait "$p"; RCS[$i]=$?
    echo "job $i finished rc=${RCS[$i]} $(grep -m1 '^launched ' "$OUT_DIR/job-$i.log" 2>/dev/null)"
  done
}
# No record has the pipeline ID until the end; each group's register record names it
catalog() { "${PYTHON:-python3}" -I "$BIN_DIR/../scripts/run_catalog.py" "$@"; }
PIPELINE_ID=$(catalog new) || die "no pipeline ID: scripts/run_catalog.py new failed"
echo "pipeline ID: $PIPELINE_ID"
for i in $(seq 0 $((G - 1))); do
  reap
  while [ "$RUNNING_N" -ge "$MAX_PARALLEL" ]; do sleep 15; reap; done
  echo "job $i start: $(tr '\n' ' ' < "${GROUPS_[$i]}")"
  CLIPS="$(cat "${GROUPS_[$i]}")" PRESET="$PRESET" FORCE=1 PAI_PIPELINE_ID="$PIPELINE_ID" PAI_PIPELINE_STEP=transfer \
    PAI_PIPELINE_ITERATION="$i" "$BIN_DIR/run-gpu.sh" transfer > "$OUT_DIR/job-$i.log" 2>&1 &
  PIDS[$i]=$!
  [ "$i" -lt $((G - 1)) ] && sleep "$STAGGER_SEC"   # do not send all run-instances calls at the same time
done
reap
while [ "$RUNNING_N" -gt 0 ]; do sleep 15; reap; done

# --- 4. Aggregate ---
JOBS="$OUT_DIR/jobs.tsv"; : > "$JOBS"
FAIL=0; STEPS=(); RJS=()
for i in $(seq 0 $((G - 1))); do
  RC="${RCS[$i]:-1}"
  [ "$RC" = 0 ] || FAIL=1
  # The first lines of each kind are run-gpu.sh's own: it prints them before it follows the runner's log
  IID=$(sed -n 's/^launched \(i-[0-9a-f]*\).*/\1/p' "$OUT_DIR/job-$i.log" | head -1)
  RID=$(sed -n 's/^RUN_ID=\([0-7][0-9a-hjkmnp-tv-z]\{25\}\)$/\1/p' "$OUT_DIR/job-$i.log" | head -1)
  URI=$(sed -n 's/^RUN_URI=\(s3:\/\/[^[:space:]]*\)$/\1/p' "$OUT_DIR/job-$i.log" | head -1)
  SUM=""
  if [ -n "$RID" ]; then
    STEPS+=(--step "transfer:$i:transfer:$RID")
    # The RUN_URI= line must name the run's folder in this bucket
    D=$(. "$BIN_DIR/../scripts/run_paths.sh" && pai_run_dir artifacts transfer "$RID") || D=""
    [ "$URI" = "s3://$BUCKET/$D" ] || D=""
    for t in 1 2 3; do
      aws s3 cp "s3://$BUCKET/${D}summary.json" "$OUT_DIR/summary-$i.json" --quiet 2>/dev/null \
        && { SUM="$OUT_DIR/summary-$i.json"; break; }
      sleep 5
    done
    aws s3 cp "s3://$BUCKET/${D}run.json" "$OUT_DIR/run-$i.json" --quiet 2>/dev/null \
      && RJS+=(--run-json "$RID=$OUT_DIR/run-$i.json")
  fi
  [ -n "$SUM" ] || FAIL=1   # without summary.json, the result cannot be confirmed, so count it as a failure
  printf '%s\t%s\t%s\t%s\t%s\n' "$i" "$RC" "$IID" "${GROUPS_[$i]}" "$SUM" >> "$JOBS"
done
"${PYTHON:-python3}" -I "$SPEC_PY" aggregate --jobs "$JOBS" --presets "$PRESET" --out "$OUT_DIR/summary.json" || FAIL=1
echo "samples: $OUT_DIR/summary.json"
# The pipeline record, once: the groups' run IDs and the summary
LAKE_REGION="${SRC_REGION:-$REGION}"
LAKE=$(PAI_REGION="$LAKE_REGION" pai_get datalake bucket) || LAKE=""
if [ -z "$LAKE" ]; then
  echo "WARNING: no PhysicalAiAutoDataLake in $LAKE_REGION (SRC_REGION): the pipeline $PIPELINE_ID has no record" >&2
elif [ "${#STEPS[@]}" = 0 ]; then
  echo "WARNING: no group printed its run ID: the pipeline $PIPELINE_ID has no record" >&2
elif catalog pipeline-summary --create --kind transfer-fanout --bucket "$LAKE" --lake-region "$LAKE_REGION" \
    --region "$REGION" --launcher bin/transfer-fanout.sh --command "launch transfer" ${RUN_TAG:+--label "$RUN_TAG"} \
    --pipeline-id "$PIPELINE_ID" --status "$([ "$FAIL" = 0 ] && echo succeeded || echo failed)" "${STEPS[@]}" \
    ${RJS[@]+"${RJS[@]}"} >/dev/null; then
  echo "pipeline record: s3://$LAKE/catalog/pipelines/ ($PIPELINE_ID)"
else
  echo "WARNING: the pipeline record of $PIPELINE_ID was not written (above)" >&2
fi
[ "$FAIL" = 0 ] || die "some transfer jobs failed — see $OUT_DIR/job-*.log"
echo "OK: all $G job(s) succeeded"
