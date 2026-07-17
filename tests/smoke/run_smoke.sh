#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# Top-level smoke harness runner.
#
# Iterates modules in canonical deploy order (oracle §7), dispatches each to
# `./deploy.sh smoke <m>` (D4 wrapper — NOT direct `.sh` invocation), aggregates
# per-module results into a JSON summary + ASCII table, and returns exit 0 if
# only passes/skips, exit 4 if any fail.
#
# Exit-code contract (from D4 deploy.sh):
#   0           -> pass
#   10          -> skip (alpasim quota L-DB2E81BA)
#   other !=0   -> fail
#
# NOTE: these smoke checks require a LIVE deployment — they invoke already
# deployed modules and do not run offline like the synth/unit tests.
# See: docs/DEPLOY.md and tests/smoke/.

# --- config ---------------------------------------------------------------
MODULES=(curate ncore nurec autolabelling transfer alpasim fiftyone)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPLOY_SH="$REPO_ROOT/deploy.sh"
LOG_DIR=""

usage() {
  cat >&2 <<USAGE
Usage: $0 [--log-dir <path>]

Runs ./deploy.sh smoke <m> for every IDP module in canonical deploy order.
Aggregates results to \$LOG_DIR/smoke-summary.json and prints an ASCII table.

Options:
  --log-dir <path>   Override log directory (default:
                     .deploy-logs/smoke-<UTC-timestamp>/ under repo root).
  -h | --help        Show this help and exit.

Exit codes:
  0  all modules passed or skipped (no failures)
  4  at least one module failed
  1  usage error
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; usage; exit 1 ;;
  esac
done

# Default $LOG_DIR mirrors D4 convention: .deploy-logs/<UTC-ts>/ under repo root.
if [[ -z "$LOG_DIR" ]]; then
  TS="$(date -u +%Y%m%dT%H%M%SZ)"
  LOG_DIR="$REPO_ROOT/.deploy-logs/smoke-$TS"
fi
mkdir -p "$LOG_DIR"

if [[ ! -x "$DEPLOY_SH" ]]; then
  # D4 deploy.sh may not yet be on disk during parallel authoring; warn, don't
  # abort — runner still records a fail row per module so the harness is
  # exercisable before D4 lands.
  echo "WARN: $DEPLOY_SH not found or not executable; every module will be recorded as fail (reason=deploy_sh_missing)." >&2
fi

# --- per-module execution ------------------------------------------------
# Parallel arrays (associative arrays require Bash 4+, which we already assume
# per D4 spec §4; plain arrays are simpler and keep order deterministic).
RESULT_MODULES=()
RESULT_STATUSES=()
RESULT_DURATIONS=()
RESULT_LOGS=()
RESULT_REASONS=()  # "" for pass, "quota:L-DB2E81BA" for skip, free-form for fail
ANY_FAIL=0

for m in "${MODULES[@]}"; do
  LOG_PATH="$LOG_DIR/$m.smoke.log"
  START_TS=$(date +%s)
  STATUS=""
  REASON=""

  if [[ -x "$DEPLOY_SH" ]]; then
    # Dispatch through D4 wrapper. `|| rc=$?` captures exit without tripping set -e.
    rc=0
    ( "$DEPLOY_SH" smoke "$m" ) >"$LOG_PATH" 2>&1 || rc=$?
  else
    rc=127
    echo "deploy.sh missing at $DEPLOY_SH" >"$LOG_PATH"
  fi

  END_TS=$(date +%s)
  DURATION=$((END_TS - START_TS))

  # Map exit code to status per contract above.
  case "$rc" in
    0)  STATUS=pass ;;
    10) STATUS=skip; REASON="quota:L-DB2E81BA" ;;
    *)  STATUS=fail; REASON="exit=$rc"; ANY_FAIL=1 ;;
  esac

  RESULT_MODULES+=("$m")
  RESULT_STATUSES+=("$STATUS")
  RESULT_DURATIONS+=("$DURATION")
  RESULT_LOGS+=("$LOG_PATH")
  RESULT_REASONS+=("$REASON")
done

# --- JSON summary --------------------------------------------------------
# Hand-rolled assembly (jq not assumed). Values are all controlled internally
# (module names, statuses, integers, absolute paths, short reason strings) so
# the only chars that could break JSON are double-quotes and backslashes in
# the log path — we escape both conservatively.
json_escape() {
  # Escape \ and " for JSON string content. Input via $1.
  local s="${1//\\/\\\\}"
  echo -n "${s//\"/\\\"}"
}

SUMMARY_JSON="$LOG_DIR/smoke-summary.json"
{
  echo "["
  COUNT=${#RESULT_MODULES[@]}
  for i in "${!RESULT_MODULES[@]}"; do
    SEP=","
    [[ $i -eq $((COUNT - 1)) ]] && SEP=""
    MOD="$(json_escape "${RESULT_MODULES[$i]}")"
    STS="$(json_escape "${RESULT_STATUSES[$i]}")"
    DUR="${RESULT_DURATIONS[$i]}"
    LP="$(json_escape "${RESULT_LOGS[$i]}")"
    RSN="${RESULT_REASONS[$i]}"
    if [[ -n "$RSN" ]]; then
      RSN_ESC="$(json_escape "$RSN")"
      printf '  {"module":"%s","status":"%s","duration_s":%d,"log_path":"%s","reason":"%s"}%s\n' \
        "$MOD" "$STS" "$DUR" "$LP" "$RSN_ESC" "$SEP"
    else
      printf '  {"module":"%s","status":"%s","duration_s":%d,"log_path":"%s"}%s\n' \
        "$MOD" "$STS" "$DUR" "$LP" "$SEP"
    fi
  done
  echo "]"
} >"$SUMMARY_JSON"

# --- ASCII table ---------------------------------------------------------
printf '\n%-14s | %-6s | %-10s | %s\n' "module" "status" "duration" "log"
printf -- '---------------+--------+------------+------------------------------------------\n'
for i in "${!RESULT_MODULES[@]}"; do
  printf '%-14s | %-6s | %8ss  | %s\n' \
    "${RESULT_MODULES[$i]}" \
    "${RESULT_STATUSES[$i]}" \
    "${RESULT_DURATIONS[$i]}" \
    "${RESULT_LOGS[$i]}"
done
echo
echo "Summary JSON: $SUMMARY_JSON"

# --- overall exit --------------------------------------------------------
# 0 iff only pass+skip rows; 4 iff any fail (matches D4 exit-code table: 4 = smoke failure).
if [[ $ANY_FAIL -ne 0 ]]; then
  exit 4
fi
exit 0
