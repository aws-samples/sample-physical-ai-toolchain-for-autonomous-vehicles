#!/bin/bash
# =============================================================================
# run_manifest.sh — shared helper that writes the lineage record of each run (run.json in the run's folder).
# Source this file.
#
#   aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet && . /tmp/run_manifest.sh
#   run_manifest_begin <stage> <run-id> <s3://…/the run folder> <s3://…/prefix of the helper>
#     (the run folder: pai_run_dir of run_paths.sh)
#   run_record input  <uri> [name] [revision] [region] [facts]   # S3: ETag / VersionId ('/' at the end: a prefix).
#                                                        # sha256:<hex> also sets "sha256". facts: one JSON line
#                                                        # with "resolved": true, used with no lookup
#   run_record output <uri> [name]                       # the run prefix itself is listed automatically
#   run_record model  <name> <revision> [source]         # for example nvidia/Cosmos-Reason1-7B <HF commit> hf
#   run_record image  <ref>                              # the digest comes at finish
#   run_record code   <name> <ref> [git-sha]             # an upstream repository (AlpaSim, cosmos-transfer2.5, …)
#   run_record param  <key> <value>
#   run_record parent <stage> <run-id> [run-uri]         # for example NUREC_RUN of AlpaSim
#   run_record mark   <phase>                            # called from phase() (timings)
#   run_record attribution "Built on NVIDIA Cosmos"      # "attribution" in run.json (NVIDIA Open Model License 3.2)
#   run_record licence "$(cat <dir>/licence.json)"       # "licence" in run.json: a model made from Alpamayo
#                                                        # weights (scripts/lineage/model_licence.py write)
#   run_record hf_account <name>                         # HF_ACCOUNT of scripts/hf_token.sh (empty: null)
#   run_record resume <key> <value>…                     # from scripts/resume.sh (Spot resume)
#   run_manifest_finish [exit-code]                      # from the EXIT trap. Returns 0 also on failure
#
# run_manifest_begin claims the status record (catalog/status/) for this attempt, and without the claim the runner
# stops before its work. run_manifest_finish writes run.json once (If-None-Match) and the final status. A run ID that is
# not a ULID claims nothing, and its run.json is still written (docs/design/s3-layout.md).
# A runner with no run.json (the Alpamayo benches) sets RUN_MANIFEST_EVIDENCE to its result file in the run folder.
# run_manifest.py reads RUN_REQUEST (set by the launcher) for the identity of run.json (docs/orchestration.md).
#
# The helper's prefix (code/scripts/lineage/ of PhysicalAiAutoBase or pipeline/ingest/ of PhysicalAiAutoIngest) holds
# run_manifest.py, sources.py and _build.json. Without run_manifest.py the helper warns and writes no run.json: the
# runner result does not change. A runner that cannot download this file defines run_record and run_manifest_finish
# as no-ops.
# =============================================================================

# Private: the helper runs code from it, so never a folder that another user of a shared host made at a guessable path
RUN_MANIFEST_DIR="${RUN_MANIFEST_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/run-manifest.XXXXXX")}"
# Seconds. The recorded peak is the largest sample, a lower bound of the true one.
RUN_MANIFEST_GPU_S="${RUN_MANIFEST_GPU_S:-1}"
# The order of GPU_QUERY of run_manifest.py
RUN_MANIFEST_GPU_QUERY="index,uuid,name,memory.total,memory.used"

run_manifest_begin() {
  RUN_MANIFEST_STAGE="$1" RUN_MANIFEST_ID="$2" RUN_MANIFEST_URI="${3%/}" RUN_MANIFEST_LIB="${4%/}"
  RUN_MANIFEST_STARTED="${RUN_MANIFEST_STARTED:-$(date -u +%Y-%m-%dT%H:%M:%SZ)}"
  RUN_MANIFEST_DONE=0 RUN_MANIFEST_ATTEMPT=""
  mkdir -p "$RUN_MANIFEST_DIR" 2>/dev/null || true
  if [ ! -O "$RUN_MANIFEST_DIR" ] || [ -L "$RUN_MANIFEST_DIR" ]; then
    echo "[run-manifest] WARN: ${RUN_MANIFEST_DIR:-(none)} is not a folder of this user: using a new private folder"
    # No folder, no claim: a start that needs one stops
    if ! RUN_MANIFEST_DIR=$(mktemp -d "${TMPDIR:-/tmp}/run-manifest.XXXXXX"); then
      RUN_MANIFEST_DIR=""
      [ -z "$RUN_MANIFEST_LIB" ] || run_manifest_stop "cannot make a private folder in ${TMPDIR:-/tmp}"
      return 0
    fi
  fi
  : > "$RUN_MANIFEST_DIR/records.tsv" 2>/dev/null || true
  if [ -n "$RUN_MANIFEST_LIB" ]; then
    aws s3 cp "$RUN_MANIFEST_LIB/run_manifest.py" "$RUN_MANIFEST_DIR/run_manifest.py" --quiet 2>/dev/null \
      || echo "[run-manifest] WARN: $RUN_MANIFEST_LIB/run_manifest.py not found (redeploy the stack); run.json will be skipped"
    aws s3 cp "$RUN_MANIFEST_LIB/sources.py" "$RUN_MANIFEST_DIR/sources.py" --quiet 2>/dev/null || true
    aws s3 cp "$RUN_MANIFEST_LIB/_build.json" "$RUN_MANIFEST_DIR/_build.json" --quiet 2>/dev/null || true
    run_manifest_claim   # first: a start without its claim stops here
  fi
  # A subshell: the sampler is no job of the runner, so a plain wait does not wait for it. run_manifest_finish stops it.
  if [ -f "$RUN_MANIFEST_DIR/run_manifest.py" ] && command -v nvidia-smi >/dev/null 2>&1; then
    ( nvidia-smi --query-gpu="$RUN_MANIFEST_GPU_QUERY" --format=csv,noheader,nounits -l "$RUN_MANIFEST_GPU_S" \
        > "$RUN_MANIFEST_DIR/gpu-samples.csv" 2>/dev/null &
      echo $! > "$RUN_MANIFEST_DIR/gpu-sampler.pid" )
  fi
  return 0
}

# scripts/run_catalog.py on this run (RUN_MANIFEST_CATALOG: --catalog-env, or the code prefix's bucket)
run_manifest_catalog() {
  python3 -I "$RUN_MANIFEST_DIR/catalog/run_catalog.py" "$1" --stage "$RUN_MANIFEST_STAGE" --run-id "$RUN_MANIFEST_ID" \
    "${RUN_MANIFEST_CATALOG[@]}" "${@:2}"
}

# Sets RUN_MANIFEST_ATTEMPT, or stops the runner
run_manifest_claim() {
  local code="$RUN_MANIFEST_LIB" d="$RUN_MANIFEST_DIR/catalog" b out why
  [[ "$RUN_MANIFEST_ID" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || return 0   # layout.RUN_ID_RE
  [[ "$code" == */lineage ]] && code="${code%/lineage}"
  mkdir -p "$d" 2>/dev/null || run_manifest_stop "cannot make $d"
  if ! { aws s3 cp "$code/run_catalog.py" "$d/run_catalog.py" --quiet 2>/dev/null \
         && aws s3 cp "$code/layout.py" "$d/layout.py" --quiet 2>/dev/null; }; then
    rm -f "$d/run_catalog.py"
    run_manifest_stop "no run_catalog.py and layout.py in $code (redeploy the stack)"
  fi
  b="${code#s3://}"
  RUN_MANIFEST_CATALOG=(--bucket "${b%%/*}")
  aws s3 cp "$code/catalog.env" "$d/catalog.env" --quiet 2>/dev/null \
    && RUN_MANIFEST_CATALOG=(--catalog-env "$d/catalog.env")
  b="${RUN_MANIFEST_URI#s3://}"
  # Its messages reach the log when it returns. The last one is the reason of a refusal.
  out=$(run_manifest_catalog claim --run-bucket "${b%%/*}" 2>"$d/claim.err") || out=""
  cat "$d/claim.err" >&2 2>/dev/null
  if [[ "$out" =~ ^[0-9]+$ ]]; then
    RUN_MANIFEST_ATTEMPT="$out"
    echo "[run-manifest] attempt $out of $RUN_MANIFEST_STAGE/$RUN_MANIFEST_ID (catalog/status/)"
  else
    why=$(tail -n 1 "$d/claim.err" 2>/dev/null) && why="${why#WARNING: }"
    run_manifest_stop "this attempt holds no claim of the status record of $RUN_MANIFEST_STAGE/$RUN_MANIFEST_ID (${why:-no message})"
  fi
}

# No work and no more writes: the billing guard's short shutdown on EC2 (a no-op on Batch, none on a shared HyperPod
# node), then exit 1 of the runner that sourced this file. Nothing goes to S3, so the FAIL line also goes to the serial
# console: aws ec2 get-console-output shows it after the instance ended. RUN_MANIFEST_CONSOLE replaces /dev/console
# (the tests).
run_manifest_stop() {   # <reason>
  local line="[run-manifest] FAIL: $1: the run stops before its work (every start needs its register and status records)"
  local con="${RUN_MANIFEST_CONSOLE:-}"
  echo "$line"
  RUN_MANIFEST_DONE=1
  if [ "${PAI_NO_SHUTDOWN:-0}" != 1 ]; then
    sudo shutdown -h +2 2>/dev/null || true
    [ -n "$con" ] || [ "${EUID:-1}" != 0 ] || con=/dev/console
    [ -z "$con" ] || [ ! -w "$con" ] || { printf '%s\n' "$line" > "$con"; } 2>/dev/null || true
  fi
  exit 1
}

# One TSV line per record. The Python side reads split('\t'), so a TAB or newline in a value becomes a space.
run_record() {
  [ -n "${RUN_MANIFEST_DIR:-}" ] && [ -n "${RUN_MANIFEST_ID:-}" ] || return 0
  local out="" v res
  # Resolve an S3 input right after the read: at finish the object can be overwritten. Finish retries a failed lookup.
  if [ "${1:-}" = input ] && [ -z "${6:-}" ] && [[ "${2:-}" == s3://* ]] && [ -f "$RUN_MANIFEST_DIR/run_manifest.py" ]; then
    res=$(python3 "$RUN_MANIFEST_DIR/run_manifest.py" resolve --uri "$2" ${5:+--region "$5"} 2>/dev/null) || res=""
    set -- "$1" "$2" "${3:-}" "${4:-}" "${5:-}" "$res"
  fi
  for v in "$@"; do
    v="${v//$'\t'/ }"; v="${v//$'\n'/ }"; v="${v//$'\r'/ }"
    out+="${out:+$'\t'}$v"
  done
  [ "${1:-}" = mark ] && out="mark"$'\t'"$(date -u +%Y-%m-%dT%H:%M:%SZ)"$'\t'"${out#mark$'\t'}"
  printf '%s\n' "$out" >> "$RUN_MANIFEST_DIR/records.tsv" 2>/dev/null || true
}

# Call from the EXIT trap. A second call does nothing (the trap can run twice).
run_manifest_finish() {
  local rc="${1:-0}"
  [ -n "${RUN_MANIFEST_ID:-}" ] && [ "${RUN_MANIFEST_DONE:-0}" = 0 ] || return 0
  RUN_MANIFEST_DONE=1
  # An ended sampler's PID can belong to another process: check the command line first.
  local pid
  pid=$(cat "$RUN_MANIFEST_DIR/gpu-sampler.pid" 2>/dev/null) || pid=""
  if [ -n "$pid" ] && grep -qaF -- "--query-gpu=$RUN_MANIFEST_GPU_QUERY" "/proc/$pid/cmdline" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
  fi
  # A stop from outside (Spot, Batch or Slurm): "interrupted", and the next attempt writes run.json
  local cat="$RUN_MANIFEST_DIR/catalog/run_catalog.py" why st=3
  if [ -f "$cat" ] && why=$(run_manifest_catalog interrupt --exit-code "$rc" \
        ${RUN_MANIFEST_ATTEMPT:+--attempt "$RUN_MANIFEST_ATTEMPT"}); then
    echo "[run-manifest] interrupted ($why): no run.json; the next attempt of $RUN_MANIFEST_ID writes it"
    return 0
  fi
  # The final status from the result file and the exit code
  if [ -n "${RUN_MANIFEST_EVIDENCE:-}" ]; then
    [ -f "$cat" ] && [ -n "$RUN_MANIFEST_ATTEMPT" ] && ! run_manifest_catalog finish --exit-code "$rc" \
        --attempt "$RUN_MANIFEST_ATTEMPT" --evidence "$RUN_MANIFEST_URI/$RUN_MANIFEST_EVIDENCE" \
      && echo "[run-manifest] WARN: the status record of $RUN_MANIFEST_STAGE/$RUN_MANIFEST_ID is not final (above)"
    return 0
  fi
  [ -f "$RUN_MANIFEST_DIR/run_manifest.py" ] || return 0
  local bi=() gpu=()
  [ -s "$RUN_MANIFEST_DIR/_build.json" ] && bi=(--build-info "$RUN_MANIFEST_DIR/_build.json")
  [ -f "$RUN_MANIFEST_DIR/gpu-samples.csv" ] \
    && gpu=(--gpu-samples "$RUN_MANIFEST_DIR/gpu-samples.csv" --gpu-interval "$RUN_MANIFEST_GPU_S")
  python3 "$RUN_MANIFEST_DIR/run_manifest.py" write --state "$RUN_MANIFEST_DIR/records.tsv" \
    --out "$RUN_MANIFEST_DIR/run.json" --stage "$RUN_MANIFEST_STAGE" --run-id "$RUN_MANIFEST_ID" \
    --run-uri "$RUN_MANIFEST_URI/" --started "$RUN_MANIFEST_STARTED" --exit-code "$rc" \
    ${RUN_STATUS:+--status "$RUN_STATUS"} ${bi[@]+"${bi[@]}"} ${gpu[@]+"${gpu[@]}"} 2>&1 | tail -5 || true
  [ -s "$RUN_MANIFEST_DIR/run.json" ] || { echo "[run-manifest] WARN: run.json not written"; return 0; }
  # 1: another attempt's run.json or a lost claim (nothing written). 3: no conditional writes, no catalogue or a run
  # ID that is not a ULID (a bench TAG): a plain aws s3 cp uploads run.json.
  [ -f "$cat" ] && { run_manifest_catalog finish --exit-code "$rc" --run-json "$RUN_MANIFEST_DIR/run.json" \
                       --run-uri "$RUN_MANIFEST_URI/" ${RUN_MANIFEST_ATTEMPT:+--attempt "$RUN_MANIFEST_ATTEMPT"}
                     st=$?; }
  case "$st" in
    0) echo "[run-manifest] $RUN_MANIFEST_URI/run.json" ;;
    1) echo "[run-manifest] WARN: run.json not written (above)" ;;
    *) aws s3 cp "$RUN_MANIFEST_DIR/run.json" "$RUN_MANIFEST_URI/run.json" --content-type application/json --quiet \
         && echo "[run-manifest] $RUN_MANIFEST_URI/run.json" \
         || echo "[run-manifest] WARN: upload to $RUN_MANIFEST_URI/run.json failed" ;;
  esac
  return 0
}
