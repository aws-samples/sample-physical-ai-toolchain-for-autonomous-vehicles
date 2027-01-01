#!/bin/bash
# =============================================================================
# track.sh — record run.json files in the MLflow index (track log), or open the MLflow UI (track ui)
#
#   track log [--run <stage>/<run-id>] [--region <gpu-region>] [--tracking-region <app-region>] [--yes]
#   track log --tracking-uri http://127.0.0.1:<port> [--results] [--run …] [--region …] [--yes]  # your MLflow server
#   track ui [--tracking-region <app-region>]   # prints a single-use UI URL to the terminal
#
# It runs on the operator's machine with the operator's credentials (sagemaker:CallMlflowAppApi and
# CreatePresignedMlflowAppUrl on the App, and the same S3 and SSM reads as runs lineage).
# See docs/optional-parts.md#experiment-tracking
#   log  scripts/track.py records the run.json of the alpagym, alpasim and alpamayo2edge run folders of the artifacts bucket (artifacts/bucket) in REGION.
#        The runs are the status records of catalog/status/ in the data lake (datalake/bucket in REGION; RUN=<stage>/<run-id>
#        needs no data lake).
#        The App is the contract key tracking/tracking-uri in TRACKING_REGION. Results (metrics) are
#        recorded only if the contract has tracking/results ([tools.tracking] results, the owner's decision) for the App,
#        or with RESULTS=true for your own server.
#        mlflow lives in .venv-tracking/ (TRACKING_PIP and TRACKING_NODEPS_PIP in stacks/pins.py; it is made again
#        when the pins change).
#   ui   the App's UI URL (it expires in 60 seconds and works once; the session lasts 1800 seconds). It goes to the
#        terminal only, never to a file or a log.
#
# env: REGION, TRACKING_REGION (default REGION), RUN, TRACKING_URI, RESULTS (the CLI passes only the options given).
#      Basic auth for your own server: MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD (environment variables,
#      never on the command line).
#      DRY_RUN=1 (log: checks the bucket and URI and prints the scripts/track.py arguments only; it does not make
#      .venv-tracking/ and sends nothing)
# Exit codes: 0 = done / 1 = a run was refused or failed, or a prerequisite is missing / 2 = bad usage or URI
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
. bin/lib/contract.sh   # pai_get, pai_region
. bin/lib/cli.sh

usage() { sed -n '2,/^# Exit codes/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[ $# -eq 1 ] || usage 2
REGION=$(pai_region)
TRACKING_REGION="${TRACKING_REGION:-$REGION}"
VENV=.venv-tracking

app_arn() {   # the ARN of the MLflow App in TRACKING_REGION
  [ -n "$TRACKING_REGION" ] || { echo "ERROR: no region: set REGION=… or TRACKING_REGION=…" >&2; exit 1; }
  PAI_REGION="$TRACKING_REGION" pai_get tracking tracking-uri || {
    echo "ERROR: no MLflow App in $TRACKING_REGION (/pai-auto/tracking/tracking-uri): pass" \
      "TRACKING_REGION=<app-region>, or set [tools.tracking] enabled = true in pai.toml and deploy PhysicalAiAutoTracking" >&2
    exit 1
  }
}

# Made again when the pins change or its Python is older than 3.12
venv() {
  local pins nodeps py="${PYTHON:-python3}"   # the CLI passes its own python (3.12 or newer) in PYTHON
  pins=$("$py" -I -c 'import sys; sys.path.insert(0, "."); from stacks import pins; print(" ".join(pins.TRACKING_PIP))')
  nodeps=$("$py" -I -c 'import sys; sys.path.insert(0, "."); from stacks import pins; print(" ".join(pins.TRACKING_NODEPS_PIP))')
  [ "$(cat "$VENV/.pai-pins" 2>/dev/null)" = "$pins $nodeps" ] \
    && "$VENV/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null && return 0
  "$py" -c 'import sys; sys.exit(sys.version_info < (3, 12))' \
    || { echo "ERROR: $VENV/ needs Python 3.12 or newer (the repository's floor; $py is $("$py" -V 2>&1))" >&2; exit 1; }
  echo "installing $pins $nodeps into $VENV/" >&2
  rm -rf "$VENV"
  "$py" -m venv "$VENV"
  # Wheels only (no sdist build); dependency versions resolve at install time. The plugins go in without their
  # dependencies, so that their mlflow requirement does not pull in an unpinned mlflow.
  # shellcheck disable=SC2086   # $pins / $nodeps are space-separated lists of pins
  { "$VENV/bin/python" -m pip install -q --only-binary=:all: $pins \
      && "$VENV/bin/python" -m pip install -q --only-binary=:all: --no-deps $nodeps; } || {
    rm -rf "$VENV"
    echo "ERROR: pip install into $VENV/ failed (check $py -V against mlflow-skinny's requirement)" >&2
    exit 1
  }
  printf '%s' "$pins $nodeps" > "$VENV/.pai-pins"
}

log() {
  local bucket uri
  case "${RESULTS:-}" in
    ""|true) ;;
    *) echo "ERROR: RESULTS=true or nothing" >&2; exit 2 ;;
  esac
  bucket=$(PAI_REGION="$REGION" pai_get artifacts bucket) \
    || { echo "ERROR: PhysicalAiAutoArtifacts not found${REGION:+ in $REGION}" >&2; exit 1; }
  uri="${TRACKING_URI:-}"
  [ -n "$uri" ] || uri=$(app_arn)
  local args=(log --bucket "$bucket" --tracking-uri "$uri") lake=""
  [ -z "$REGION" ] || args+=(--region "$REGION")
  # Any lookup error but a missing key stops here: a failed read must not look like an empty lake.
  lake=$(PAI_REGION="$REGION" pai_find datalake bucket) || {
    [ $? -eq 1 ] || { echo "ERROR: the data lake bucket could not be read" >&2; exit 1; }
    lake=""; }
  [ -z "$lake" ] || { args+=(--lake-bucket "$lake"); [ -z "$REGION" ] || args+=(--lake-region "$REGION"); }
  [ -n "$lake" ] || [ -n "${RUN:-}" ] || { echo "ERROR: PhysicalAiAutoDataLake not found${REGION:+ in $REGION}: its status records name the runs (or give RUN=<stage>/<run-id>)" >&2; exit 1; }
  [ -z "${RUN:-}" ] || args+=(--run "$RUN")
  [ "${RESULTS:-}" != true ] || args+=(--results)
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[dry-run] scripts/track.py ${args[*]} (nothing was installed or logged)"
    exit 0
  fi
  venv
  # Do not use an MLflow URI left in the environment (only --tracking-uri). Do not send MLflow usage statistics.
  exec env -u MLFLOW_TRACKING_URI -u MLFLOW_REGISTRY_URI MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true \
    "$VENV/bin/python" -I scripts/track.py "${args[@]}"
}

ui() {
  # The URL logs in as it is: print it to a terminal only, never to a pipe, a file or an agent's output.
  [ -t 1 ] || { echo "ERROR: $(pai_cli) track ui prints a login URL to a terminal only (stdout is not a TTY)" >&2; exit 1; }
  local arn
  arn=$(app_arn)
  aws sagemaker create-presigned-mlflow-app-url --region "$TRACKING_REGION" --arn "$arn" \
    --expires-in-seconds 60 --session-expiration-duration-in-seconds 1800 --query AuthorizedUrl --output text
}

case "$1" in
  log) log ;;
  ui) ui ;;
  -h|--help) usage 0 ;;
  *) usage 2 ;;
esac
