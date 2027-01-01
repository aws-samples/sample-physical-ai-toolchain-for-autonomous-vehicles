#!/bin/bash
# =============================================================================
# pipeline-run.sh — starts a Step Functions execution (PhysicalAiAutoOrchestration, -c orchestration=true)
#
#   pipeline run --clip-id <uuid> | --dataset-s3 s3://<artifacts-bucket>/datasets/<scene>/
#        [--epochs N] [--cameras cam1,…] [--driver vavam|alpamayo1_5|…]
#                                                     Stage 6 -> 8: NuRec, then AlpaSim on its USDZ
#   pipeline run --clips clips/source=<s>/drive_id=<drive>/window=4s/ [--preset real2real_snow,…] [--max-parallel 2]
#        [--limit N] [--clips-per-job 1] [--clips-seconds 4-20]
#                                                     Stage 5: Cosmos (Transfer 2.5) as a Map on the .mp4 files
#                                                     under the prefix
#   pipeline run --clips clips/source=<s>/drive_id=<drive>/window=4s/…/<clip>.mp4 [--clips …] [--preset …]
#        [--max-parallel 2] [--clips-per-job 1]
#                                                     The same Map on a list of clip keys, up to QUERY_K_MAX
#   pipeline run --clip-ids <uuid> [--clip-ids …] [--preset …] [--ncore-control preset|lidar|both] [--max-parallel 2]
#                                                     The same Map on PhysicalAI-AV NCore clips, one per job
#   QUERY="…" | QUERY_CLIP=clips/source=<s>/drive_id=<drive>/window=4s/clip=<NNNNNN>/<camera>.mp4 [K=5] [MODE=…]
#        [FILTER=…] [SYNC=0] bin/pipeline-run.sh run [SAME_DRIVE=1] [SRC_REGION=<data lake region>] [PRESET=…]
#        [MAX_PARALLEL=2] [CLIPS_PER_JOB=1] [CONFIRM=1]
#                                                     Stage 4 -> 5: Transfer on the top K clips of a search.
#                                                     Without CONFIRM=1, it prints only the plan.
#   pipeline run --search-run <run-id> [--k …] [--preset …] … [--yes]
#                                                     the same plan from a saved search
#   pipeline list | pipeline show <arn>               the recent executions / the status of one (read-only)
#   pipeline summary <name|arn>                       the summary of an ended pai-auto-transfer execution
#   bin/pipeline-run.sh stage <stage>                 the entry of launch <stage> (stage_sm lists the stages):
#        [BACKEND=ec2|batch|hyperpod] [ORCH=auto|1|0] [TYPES="g6e.4xlarge …"] [WAIT=0] [RUN_TAG=<label>] + the
#        variables of run-gpu.sh, with the same stages.py rules on every path.
#          ORCH=auto (default): Step Functions if PhysicalAiAutoOrchestration exists, else bin/run-gpu.sh (direct EC2)
#          ORCH=1: Step Functions is required / ORCH=0: always bin/run-gpu.sh
#   pipeline improve --clip-id <uuid> | --dataset-s3 s3://…/datasets/<scene>/ | --nurec-run <run ID>
#        | --mine-run <flywheel-mine run> | --search-run <search run ID>
#        [--scene-map s3://…/map.xodr] [--steps N] [--experiment …] [--scene-split <split.csv>]
#        [--reward <group> | --reward-file s3://…/datasets/….yaml --reward-file-sha256 <sha256>]
#        [--alpagym-overrides <key>=<value>,…] [--init-alpagym-run <alpagym run>]
#        [--baseline-driver alpamayo1_5] [--nurec-backend ec2|batch] [--alpagym-backend ec2|hyperpod] [--wait]
#        [--run-tag <label>] [--criteria <criteria.yaml> [--eval-library <library.yaml>]]
#                                                     AlpaSim -> AlpaGym -> AlpaSim (pai-auto-improve-loop)
#
# DRY_RUN=1 prints only the input JSON and the command, with no AWS writes. start-execution starts GPU jobs, and
# billing starts. The run and pipeline IDs come from scripts/run_catalog.py after the launch checks.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
. bin/lib/contract.sh
. bin/lib/secrets.sh
. bin/lib/cli.sh
. bin/lib/cost-tags.sh
# bin/run-gpu.sh runs the same checks on direct EC2
. bin/lib/alpagym.sh
. bin/lib/nurec_images.sh
. bin/lib/hf_clips.sh
. bin/lib/ncore_lidars.sh
. bin/lib/launch.sh
CLI=$(pai_cli)
die() { echo "ERROR: $*" >&2; exit 1; }
AWS_REGION=$(pai_region); export AWS_REGION
[ -n "$AWS_REGION" ] || die "set REGION"
PAI_REGION="$AWS_REGION"
catalog() { "${PYTHON:-python3}" -I scripts/run_catalog.py "$@"; }
command -v python3 >/dev/null || die "python3 is required (builds the input JSON)"
# The clips that a search gives to Transfer (the maximum = the default MAX_CLIPS of launch transfer --clips-prefix)
QUERY_K_DEFAULT=5
QUERY_K_MAX=20
# A lower-case ULID, as bin/search.sh
SEARCH_RUN_RE='^[0-7][0-9a-hjkmnp-tv-z]{25}$'
# No training scene in the validation or gold drives of SCENE_SPLIT. An operator-side check, not a security control: a
# direct StartExecution and bin/run-gpu.sh alpagym skip it. It follows run.json files to each scene's source drive, so a
# Transfer variant of a gold drive is held out too.
split_check() {   # <scene>… (alpagym:<run>: the scenes that the starting weights of that run trained on)
  [ -n "${SCENE_SPLIT:-}" ] || return 0
  local s own=0; for s in "$@"; do [[ "$s" == alpagym:* ]] || own=1; done
  [ "$own" = 1 ] || die "SCENE_SPLIT needs explicit training scenes (SCENE_IDS=, NUREC_RUN=, NUREC_RUNS=, CLIP_ID= or DATASET_S3=): an experiment's default scenes cannot be checked"
  local b=""
  if [ -n "${NUREC_RUN:-}" ] || [[ " $* " == *" nurec:"* || " $* " == *" alpagym:"* || " $* " == *"datasets/ncore/"* \
        || " $* " == *"ncore/source="* ]]; then
    b=$(pai_get artifacts bucket) || die "PhysicalAiAutoArtifacts not found in $AWS_REGION"
  fi
  "${PYTHON:-python3}" -I scripts/alpasim_library.py training ${b:+--bucket "$b"} --region "$AWS_REGION" "$SCENE_SPLIT" "$@" \
    || die "SCENE_SPLIT=$SCENE_SPLIT: do not train on validation or gold scenes (above)"
}

# PRESET_FILE: absolute paths without blanks, space-joined. Sets PF_PATHS and PF_LINES (<name> TAB <sha256> TAB
# <path>). A HeadObject checks that no deployed preset has the name (the CLI cannot read code/). bin/run-gpu.sh does
# the same
preset_files_check() {   # <presets> <bucket>
  local n err
  read -r -a PF_PATHS <<< "$PRESET_FILE"
  PF_LINES=$("${PYTHON:-python3}" -I scripts/transfer_spec.py preset-files --preset "$1" --presets-dir scripts/transfer_presets \
    "${PF_PATHS[@]}") || { echo "ERROR: fix PRESET_FILE (above): nothing started" >&2; return 1; }
  while IFS=$'\t' read -r n _; do
    if err=$(aws s3api head-object --bucket "$2" --key "code/scripts/transfer_presets/$n.json" 2>&1 >/dev/null); then
      echo "ERROR: preset file $n.json has the name of the deployed preset s3://$2/code/scripts/transfer_presets/$n.json (rename the file)" >&2
      return 1
    fi
    case "$err" in *"(404)"*|*"Not Found"*) ;;
      *) echo "ERROR: preset file $n: cannot check that no deployed preset has its name: $err" >&2; return 1 ;; esac
  done <<< "$PF_LINES"
}
# At the start only, after the run ID. Class none: a preset holds the operator's prompt and control settings, no
# personal data. The runner Lambda's Validate and the GPU host take only these keys, by their sha256
preset_files_put() {   # <bucket> <run folder> <run ID>
  local tmp lines n p rc=0
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/pai-presets.XXXXXX") || return 1
  lines=$("${PYTHON:-python3}" -I scripts/transfer_spec.py preset-files --copy-to "$tmp" "${PF_PATHS[@]}") \
    && [ "$(cut -f1,2 <<< "$lines")" = "$(cut -f1,2 <<< "$PF_LINES")" ] \
    || { echo "ERROR: a preset file changed after its check (above): launch again" >&2; rm -rf "$tmp"; return 1; }
  while IFS=$'\t' read -r n _ p; do
    "${PYTHON:-python3}" -I scripts/s3_put.py cp "$p" "s3://$1/${2}presets/$n.json" --pii none --run "$3" \
      --content-type application/json \
      || { echo "ERROR: preset file $n: the upload takes the operator's credentials (the desktop's role writes no run folder)" >&2
           rc=1; break; }
    echo "preset file $n: s3://$1/${2}presets/$n.json"
  done <<< "$lines"
  rm -rf "$tmp"
  return "$rc"
}

# Exit 3 when no JSON file names PhysicalAI-AV data, 0 when one does. An error is not 3, so a caller that copies only
# on 3 fails closed
names_no_av() {   # <JSON file>...
  "${PYTHON:-python3}" -I - scripts/lineage/sources.py "$@" <<'PY'
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("pai_sources", sys.argv[1])
src = importlib.util.module_from_spec(spec)
spec.loader.exec_module(src)
def named(o):
    if isinstance(o, dict):
        return any(named(k) or named(v) for k, v in o.items())
    if isinstance(o, list):
        return any(named(v) for v in o)
    return src.confidential_source(o)
sys.exit(0 if any(named(json.load(open(f))) for f in sys.argv[2:]) else 3)
PY
}

# The data lake bucket comes from the SSM contract, never from the input. With --yes, it writes only the pipeline
# record's summary: the metrics stay in the run folders (docs/search-tools.md)
transfer_summary() {   # <ARN of a pai-auto-transfer execution>
  local dir name st presets njobs srun sregion lake i s r rc pid step it stage rid stop out conf sargs=() rjs=() rids=()
  local nav=0
  dir=$(mktemp -d "${TMPDIR:-/tmp}/pai-summary.XXXXXX") || exit 1
  # The folder can hold PhysicalAI-AV data: every stop removes it, unless SUMMARY_DIR is emptied to keep it for a look
  SUMMARY_DIR=$dir
  trap '[ -z "${SUMMARY_DIR:-}" ] || rm -rf "$SUMMARY_DIR"' EXIT
  aws stepfunctions describe-execution --execution-arn "$1" --output json > "$dir/describe.json" \
    || die "describe-execution failed for $1"
  "${PYTHON:-python3}" -I bin/lib/search_generate.py execution --describe "$dir/describe.json" --out-dir "$dir" > "$dir/info" || exit 1
  { read -r name; read -r st; read -r presets; read -r njobs; read -r srun; read -r sregion; } < "$dir/info"
  [ "$st" != RUNNING ] || die "$name is still running: $CLI pipeline summary $name again after it ends"
  if [ -n "$srun" ]; then
    lake=$(PAI_REGION="$sregion" pai_get datalake bucket) || lake=""
    if [ -n "$lake" ] && (. scripts/run_paths.sh && pai_run_file datalake search-query "$srun" "$lake" result.json \
        "$dir/result.json" --region "$sregion") >/dev/null; then
      sargs=(--search "$dir/result.json")
    else
      echo "note: no result.json of search $srun in $sregion: the summary has no rank, score or drive" >&2
    fi
  fi
  # The pipeline ID, then <step> <iteration> <stage> <run ID> for each job (tabs), in job order
  catalog children --kind transfer --describe "$dir/describe.json" > "$dir/children" || exit 1
  { read -r pid; while IFS=$'\t' read -r step it stage rid; do rids+=("$rid"); done; } < "$dir/children"
  [ "${#rids[@]}" = "$njobs" ] || die "$name: ${#rids[@]} run IDs for $njobs jobs"
  : > "$dir/jobs.tsv"
  for ((i = 0; i < njobs; i++)); do
    s=""; r=""; rid="${rids[$i]}"
    (. scripts/run_paths.sh && pai_run_file artifacts transfer "$rid" "$BUCKET" summary.json "$dir/summary-$i.json") \
      >/dev/null && s="$dir/summary-$i.json"
    (. scripts/run_paths.sh && pai_run_file artifacts transfer "$rid" "$BUCKET" run.json "$dir/run-$i.json") \
      >/dev/null && { r="$dir/run-$i.json"; rjs+=(--run-json "$rid=$r"); }
    printf '%s\t\t\t%s\t%s\t%s\n' "$i" "$dir/clips-$i.txt" "$s" "$r" >> "$dir/jobs.tsv"
  done
  echo "execution $name: $st (pipeline $pid)"
  "${PYTHON:-python3}" -I scripts/transfer_spec.py aggregate --jobs "$dir/jobs.tsv" --presets "$presets" \
    --execution "$dir/execution.json" ${sargs[@]+"${sargs[@]}"} --out "$dir/summary.json"
  rc=$?
  if [ "$rc" != 0 ] && [ "$rc" != 3 ]; then
    # The inputs stay for a look only when none names PhysicalAI-AV data (3)
    names_no_av "$dir"/*.json || nav=$?
    [ "$nav" = 3 ] || die "transfer_spec.py aggregate failed (rc=$rc); its inputs name PhysicalAI-AV data (confidential) or could not be checked, and were removed"
    SUMMARY_DIR=""
    die "transfer_spec.py aggregate failed (rc=$rc); inputs in $dir"
  fi
  # The samples stay on this computer (mode 0600): the pipeline record holds IDs and statuses only. Samples of
  # PhysicalAI-AV clips (confidential) stay in the run folders
  out="${TMPDIR:-/tmp}/pai-summary-$name.json"
  rm -f "$out"; conf=0
  [ "${DRY_RUN:-0}" = 1 ] || { names_no_av "$dir/summary.json"; conf=$?; }
  if [ "${DRY_RUN:-0}" = 1 ]; then
    out=""
  elif [ "$conf" != 3 ]; then
    out=""
    echo "samples: PhysicalAI-AV data (confidential), not copied to this computer: the summary.json of each job's run folder holds them"
  else
    (umask 077 && cp "$dir/summary.json" "$out") && echo "samples: $out (transfer_spec.py aggregate, on this computer)"
  fi
  echo "consumers: use samples with verdict accept (quality_gate_enforced false = some job's gate only warned)"
  REG_REGION="${SRC_REGION:-$AWS_REGION}"
  lake=$(PAI_REGION="$REG_REGION" pai_get datalake bucket) || lake=""
  # The AWS CLI prints the stop in the time zone of this computer; the pipeline record takes UTC
  stop=$("${PYTHON:-python3}" -I -c 'import json,sys,datetime as d; v=json.load(open(sys.argv[1])).get("stopDate")
t=d.datetime.fromtimestamp(v, d.timezone.utc) if isinstance(v, (int, float)) else d.datetime.fromisoformat(v).astimezone(d.timezone.utc) if v else None
print(t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:23] + "Z" if t else "")' "$dir/describe.json")
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[dry-run] scripts/run_catalog.py pipeline-summary --pipeline-id $pid --status $st: the summary of its pipeline record catalog/pipelines/ in ${lake:-the data lake} ($REG_REGION)"
    rm -rf "$dir"
    return 0
  fi
  [ -n "$lake" ] || die "no PhysicalAiAutoDataLake in $REG_REGION (SRC_REGION), where the pipeline record of $pid is"
  if catalog pipeline-summary --bucket "$lake" --lake-region "$REG_REGION" --pipeline-id "$pid" --status "$st" \
      ${stop:+--ended-at "$stop"} ${rjs[@]+"${rjs[@]}"} >/dev/null; then
    echo "summary: in the pipeline record of $pid (s3://$lake/catalog/pipelines/)"
    rm -rf "$dir"
  else
    [ "$conf" = 3 ] || { rm -rf "$dir"; die "the pipeline record of $pid did not take the summary (above)"; }
    die "the pipeline record of $pid did not take the summary (above); the samples are in $out"
  fi
}

if [ "${1:-run}" = summary ]; then
  EX="${EXECUTION:?set EXECUTION=<name or ARN of a pai-auto-transfer execution>}"
  SM=$(pai_get orchestration transfer-state-machine-arn) \
    || die "pai-auto-transfer not deployed in $AWS_REGION ($CLI infra deploy PhysicalAiAutoOrchestration)"
  BUCKET=$(pai_get artifacts bucket) || die "PhysicalAiAutoArtifacts not found in $AWS_REGION"
  EXP="${SM/:stateMachine:/:execution:}:"
  [[ "$EX" =~ ^[A-Za-z0-9_-]{1,80}$ ]] && EX="$EXP$EX"
  [[ "$EX" == "$EXP"* ]] && [[ "${EX#"$EXP"}" =~ ^[A-Za-z0-9_-]{1,80}$ ]] \
    || die "EXECUTION must be an execution name or ARN of ${SM##*:} ($EXP<name>)"
  transfer_summary "$EX"
  exit 0
fi

if [ "${1:-run}" = status ]; then
  if [ -n "${EXECUTION:-}" ]; then
    aws stepfunctions describe-execution --execution-arn "$EXECUTION" \
      --query '{name:name,status:status,start:startDate,stop:stopDate,error:error,cause:cause}' --output table
    exit $?
  fi
  for k in loop-state-machine-arn transfer-state-machine-arn improve-loop-state-machine-arn \
           transfer-stage-state-machine-arn nurec-stage-state-machine-arn nurec-render-stage-state-machine-arn \
           nurec-serve-stage-state-machine-arn alpasim-stage-state-machine-arn \
           alpagym-stage-state-machine-arn alpasim-env-stage-state-machine-arn \
           curate-stage-state-machine-arn autolabel-stage-state-machine-arn \
           annotation-stage-state-machine-arn autolabel-train-stage-state-machine-arn transfer-mv-stage-state-machine-arn \
           cosmos3-stage-state-machine-arn cosmos3-wsm-stage-state-machine-arn cosmos3-auto-stage-state-machine-arn \
           cosmos3-caption-stage-state-machine-arn cosmos3-transfer-stage-state-machine-arn \
           alpamayo-export-stage-state-machine-arn rollout-judge-stage-state-machine-arn; do
    SM=$(pai_get orchestration "$k") || { echo "$k: not deployed ($CLI infra deploy PhysicalAiAutoOrchestration)"; continue; }
    echo "== ${SM##*:}"
    aws stepfunctions list-executions --state-machine-arn "$SM" --max-items 5 \
      --query 'executions[].[name,status,startDate,stopDate]' --output table
  done
  exit 0
fi

# The subcommand is CMD: MODE goes unchanged to bin/search.sh as the search mode
CMD="${1:-run}"
# A preset file goes into the folder of one run: a pipeline's Map runs deployed presets
[ "$CMD" = stage ] || [ -z "${PRESET_FILE:-}${PRESET_FILES:-}" ] \
  || die "$CMD runs deployed presets only: PRESET_FILE is for one launch ($CLI launch transfer --clips … --preset-file …)"
# Each key is written out, so that tests/test_ssm_contract.py can check it
stage_sm() {
  case "$1" in
    transfer)  pai_get orchestration transfer-stage-state-machine-arn ;;
    nurec)     pai_get orchestration nurec-stage-state-machine-arn ;;
    nurec-render) pai_get orchestration nurec-render-stage-state-machine-arn ;;
    nurec-serve) pai_get orchestration nurec-serve-stage-state-machine-arn ;;
    alpasim)   pai_get orchestration alpasim-stage-state-machine-arn ;;
    alpagym)   pai_get orchestration alpagym-stage-state-machine-arn ;;
    alpasim-env) pai_get orchestration alpasim-env-stage-state-machine-arn ;;
    curate)    pai_get orchestration curate-stage-state-machine-arn ;;
    autolabel) pai_get orchestration autolabel-stage-state-machine-arn ;;
    annotation) pai_get orchestration annotation-stage-state-machine-arn ;;
    autolabel-train) pai_get orchestration autolabel-train-stage-state-machine-arn ;;
    transfer-mv) pai_get orchestration transfer-mv-stage-state-machine-arn ;;
    cosmos3)   pai_get orchestration cosmos3-stage-state-machine-arn ;;
    cosmos3-wsm) pai_get orchestration cosmos3-wsm-stage-state-machine-arn ;;
    cosmos3-auto) pai_get orchestration cosmos3-auto-stage-state-machine-arn ;;
    cosmos3-caption) pai_get orchestration cosmos3-caption-stage-state-machine-arn ;;
    cosmos3-transfer) pai_get orchestration cosmos3-transfer-stage-state-machine-arn ;;
    alpamayo-export) pai_get orchestration alpamayo-export-stage-state-machine-arn ;;
    rollout-judge) pai_get orchestration rollout-judge-stage-state-machine-arn ;;
    *) return 1 ;;
  esac
}
# A runner Lambda of an older deploy can refuse a start that the plan passed, and the instance runs the deployed
# code/scripts/ and pins.env. Each difference or failed read gives a WARNING, never a refusal, so a start on the
# deployed harness stays possible.
harness_check() {   # <artifacts bucket>
  local got rc want build out
  got=$(pai_find orchestration runner-code-sha256); rc=$?
  want=$("${PYTHON:-python3}" -I stacks/sfn_runner/stages.py runner-sha256 2>/dev/null) || want=""
  if [ "$rc" = 1 ]; then
    echo "WARNING: PhysicalAiAutoOrchestration publishes no runner digest (no orchestration/runner-code-sha256), so its runner Lambda is not compared with this checkout: $CLI infra deploy PhysicalAiAutoOrchestration publishes it" >&2
  elif [ "$rc" != 0 ] || [ -z "$want" ]; then
    echo "WARNING: the runner Lambda of PhysicalAiAutoOrchestration is not compared with this checkout (its digest was not read)" >&2
  elif [ "$got" != "$want" ]; then
    echo "WARNING: the runner Lambda of PhysicalAiAutoOrchestration is not this checkout's: it checks the start again with the stage rules of its deploy and can refuse it (InvalidInput, nothing billed): $CLI infra deploy PhysicalAiAutoOrchestration" >&2
  fi
  build=$(aws s3 cp "s3://$1/code/scripts/lineage/_build.json" - 2>/dev/null) || build=""
  out=$(printf '%s' "$build" | "${PYTHON:-python3}" -I stacks/build_info.py compare 2>/dev/null) || out=""
  # An unknown digest is "not compared" for that digest only. Nothing to compare gives one line for both
  case "$out" in ""|*"scripts_sha256 unknown"*"pins_sha256 unknown"*)
    echo "WARNING: code/scripts/ and pins.env of PhysicalAiAutoBase are not compared with this checkout (s3://$1/code/scripts/lineage/_build.json was not read or has no digest; $CLI infra deploy PhysicalAiAutoBase writes it)" >&2
    return 0 ;;
  esac
  case "$out" in
    *"scripts_sha256 differs"*)
      echo "WARNING: code/scripts/ of PhysicalAiAutoBase is not this checkout's (scripts/ and the files that a deploy makes from pins/ and stacks/; the instance runs the deployed copy): $CLI infra deploy PhysicalAiAutoBase" >&2 ;;
    *"scripts_sha256 unknown"*)
      echo "WARNING: code/scripts/ of PhysicalAiAutoBase is not compared with this checkout (its lineage/_build.json has no scripts_sha256; $CLI infra deploy PhysicalAiAutoBase writes it)" >&2 ;;
  esac
  case "$out" in
    *"pins_sha256 differs"*)
      echo "WARNING: the pins changed since PhysicalAiAutoBase was deployed (the instance reads the deployed pins.env; $CLI pins deployed names them): $CLI infra deploy PhysicalAiAutoBase" >&2 ;;
    *"pins_sha256 unknown"*)
      echo "WARNING: pins.env of PhysicalAiAutoBase is not compared with this checkout (its lineage/_build.json has no pins_sha256; $CLI infra deploy PhysicalAiAutoBase writes it)" >&2 ;;
  esac
}
# CE_PAR: the worst-case parallel jobs (maxvCpus / the largest vCPU count; the Spot and On-Demand pair is the same).
# A failed read gives 1, which is true for every type.
transfer_ce() {
  local q ce maxv types v vmax=0
  CE_PAR=1; CE_TYPES="the Transfer compute environment (not read)"
  q=$(pai_get gpu-batch transfer-spot-job-queue-name) \
    || { echo "note: no Transfer job queue in the SSM contract (PhysicalAiAutoGpuBatch); planning one job at a time" >&2; return 0; }
  ce=$(aws batch describe-job-queues --job-queues "$q" \
    --query 'jobQueues[0].computeEnvironmentOrder[0].computeEnvironment' --output text 2>/dev/null)
  maxv=$(aws batch describe-compute-environments --compute-environments "$ce" \
    --query 'computeEnvironments[0].computeResources.maxvCpus' --output text 2>/dev/null)
  # Batch also lists "optimal" (CPU families that no GPU job gets), and EC2 refuses that word
  types=$(aws batch describe-compute-environments --compute-environments "$ce" \
    --query 'computeEnvironments[0].computeResources.instanceTypes' --output text 2>/dev/null | tr '\t' '\n' | grep '\.')
  # shellcheck disable=SC2086
  for v in $(aws ec2 describe-instance-types --instance-types $types \
      --query 'InstanceTypes[].VCpuInfo.DefaultVCpus' --output text 2>/dev/null); do
    [[ "$v" =~ ^[0-9]+$ ]] && [ "$v" -gt "$vmax" ] && vmax=$v
  done
  if [[ "$maxv" =~ ^[1-9][0-9]*$ ]] && [ "$vmax" -gt 0 ]; then
    CE_TYPES=$(echo $types); CE_PAR=$(( maxv / vmax )); [ "$CE_PAR" -ge 1 ] || CE_PAR=1
  else
    echo "note: cannot read the Transfer compute environment ($q: batch describe-job-queues / describe-compute-environments, ec2 describe-instance-types); planning one job at a time" >&2
  fi
}

# The Map's input from one clip per stdin line (an S3 URI or an NCore clip ID); the plan goes to stderr.
# $1 = the search key to add to the input (JSON, or empty), $2 = check: only the 72-hour check (prints nothing)
transfer_input() {
  # CLIPS_PER_JOB clips in one job load the model once (Batch has no shared cache). The job time limit is the budget
  # formula of run_transfer.sh and ncore_plan.py budget, which TransferRunIds computes too. The job keys are those of
  # the Map's item_selector.
  local extra len
  extra=$("${PYTHON:-python3}" -I stacks/config.py guard transfer | cut -d' ' -f3) && [ -n "$extra" ] \
    || die "no billing guard for transfer (above)"
  len=0
  [ "$NCORE" = 1 ] || len=$("${PYTHON:-python3}" -I scripts/transfer_ncore/ncore_plan.py length-min --seconds "${CLIPS_SECONDS:-}") \
    || die "invalid CLIPS_SECONDS"
  "${PYTHON:-python3}" -I -c 'import json,sys
clips=[l.strip() for l in sys.stdin if l.strip()]
per, preset, par, ncore = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
ce_par, ce_types, search, quiet = int(sys.argv[6]), sys.argv[7], sys.argv[8], sys.argv[9] == "check"
extra, length, clips_seconds = int(sys.argv[10]), int(sys.argv[11]), sys.argv[12]
npre = len([p for p in preset.split(",") if p]) or 1
QG_MIN = 15
QG_MIN_PER_VIDEO = 2
# retry_attempts of the job definition (one retry after a Spot reclaim). Same value as BATCH_ATTEMPTS in
# stacks/orchestration_stack.py.
BATCH_ATTEMPTS = 2
jobs = []
for i in range(0, len(clips), per):
    chunk = clips[i:i + per]
    nsamp = len(chunk) * npre
    minutes = (100 + (nsamp - 1) * 20 + (npre - 1) * 10 + length * nsamp + extra + 70 + (20 if ncore else 0) + QG_MIN
               + QG_MIN_PER_VIDEO * nsamp + 15)
    jobs.append({"clips": "" if ncore else " ".join(chunk), "input": "ncore" if ncore else "clips",
                 "clip_id": chunk[0] if ncore else "", "timeout_s": minutes * 60})
# The parallel jobs = the lower of MAX_PARALLEL (Map) and the worst case of the Transfer compute environment
eff = min(par, ce_par)
if par > eff and not quiet:
    print(f"note: MAX_PARALLEL={par}, but the Transfer compute environment runs at most {eff} jobs at once", file=sys.stderr)
rounds = -(-len(jobs) // eff)
job_h = max(j["timeout_s"] for j in jobs) / 3600
# rounds x job time, plus one full capacity fallback (CAPACITY_BUDGET, ~4.5 h: Spot wait + on-demand resubmits)
# and one Spot-reclaim retry of a job (BATCH_ATTEMPTS=2) in stacks/orchestration_stack.py
hours = rounds * job_h + 4.5 + job_h
if hours > 72:   # TRANSFER_EXECUTION_HOURS in stacks/orchestration_stack.py
    sys.exit(f"ERROR: {len(jobs)} job(s) at {eff} in parallel need up to ~{hours:.0f} h with one capacity fallback and "
             "one Spot retry, over the 72 h execution limit; "
             "raise CLIPS_PER_JOB or plan fewer clips (LIMIT= / K=) and run the rest in a second execution")
if not quiet:
    # A cap, not an estimate: Batch applies timeout_s (AttemptDurationSeconds) to each attempt and retries once after
    # a Spot reclaim, so a job runs at most BATCH_ATTEMPTS x timeout_s. The measured time is duration_s in the summary.
    job_s = sum(j["timeout_s"] for j in jobs)
    print(f"plan: {len(jobs)} job(s), {len(clips) * npre} sample(s) ({len(clips)} clip(s) x {npre} preset(s)), "
          f"{eff} job(s) at a time on {ce_types}", file=sys.stderr)
    print(f"plan: wall-time bound ~{hours:.1f} h of the 72 h execution limit (one capacity fallback and one Spot retry included)",
          file=sys.stderr)
    print(f"plan: job-hour cap {BATCH_ATTEMPTS * job_s / 3600:.1f} h = {BATCH_ATTEMPTS} attempts x {job_s / 3600:.1f} h of job "
          "timeouts; host start-up and idle scale-in come on top (rough costs: docs/cost-model.md)",
          file=sys.stderr)
out = {"jobs": jobs, "preset": preset, "max_parallel": par, "ncore_control": sys.argv[5]}
if clips_seconds:
    out["clips_seconds"] = clips_seconds
if search:
    out["search"] = json.loads(search)
print(json.dumps(out))' \
    "${CLIPS_PER_JOB:-1}" "$PRESET" "${MAX_PARALLEL:-2}" "$NCORE" "${NCORE_CONTROL:-preset}" "$CE_PAR" "$CE_TYPES" \
    "${1:-}" "${2:-plan}" "$extra" "$len" "${CLIPS_SECONDS:-}"
}

# The rules of the machine's first Lambda state, before the run IDs exist: an input that it refuses allocates no
# record. $1 = loop | transfer, $2 = the input JSON.
pipeline_check() {
  local hint=""
  [ "$1" = transfer ] && hint="; a job runs its clips x the presets as samples: lower --clips-per-job or the presets"
  printf '%s' "$2" | "${PYTHON:-python3}" -I stacks/sfn_runner/stages.py pipeline "$1" >/dev/null \
    || die "the first state of pai-auto-$1 refuses this input (above): nothing started$hint"
}

# run_transfer.sh gets the clips after its setup, so a missing clip would fail after billing starts. missing_drives:
# the drives of clips missing in the artifacts bucket; gone_keys: keys missing in the data lake.
head_clips() {
  local uri b key d
  missing_drives=""; gone_keys=""
  while read -r uri; do
    b="${uri#s3://}"; key="${b#*/}"; b="${b%%/*}"
    aws s3api head-object --bucket "$b" --key "$key" >/dev/null 2>&1 </dev/null && continue
    if [ "$b" = "$BUCKET" ]; then
      d="${key#clips/}"; [[ "$key" == */drive_id=* ]] && d="${key#*/drive_id=}"; missing_drives+="${d%%/*} "
    else gone_keys+=" $key"; fi
  done <<< "$LIST"
}
sync_hints() {   # [SRC_REGION]: the copy command for each drive in missing_drives
  local d
  # shellcheck disable=SC2086
  for d in $(printf '%s\n' $missing_drives | sort -u); do echo "  $CLI data sync-clips --drive $d${1:+ --src-region $1}" >&2; done
}

# The top K hits of a search -> LIST (in rank order) and SEARCH_JSON. QUERY / QUERY_CLIP first run bin/search.sh query.
search_clips() {
  local lake lake_read idf rc res plan_in readable=()
  lake=$(PAI_REGION="$SRC_REGION" pai_get datalake bucket) \
    || die "$(pai_lake_missing "$SRC_REGION") (SRC_REGION=…, the data lake region)"
  lake_read=$(pai_get base data-lake-clips-bucket) || lake_read=""
  [ -n "$lake_read" ] && [ "$lake_read" = "$lake" ] && readable=(--lake-readable)
  if [ -z "${SEARCH_RUN:-}" ]; then
    # Check K placeholder clips first: no search starts for a Transfer that cannot fit or that the machine refuses
    plan_in=$(seq 1 "$K" | sed 's|.*|s3://plan/clips/k/&.mp4|' | transfer_input "" check) || exit 1
    pipeline_check transfer "$plan_in"
    idf=$(mktemp "${TMPDIR:-/tmp}/pai-search.XXXXXX") || exit 1
    # Ctrl-C only stops the follow: the search instance ends on its own
    trap 'echo; echo "stopped following the search; its instance ends on its own. Continue from its result: $CLI pipeline run --search-run $(cat "$idf" 2>/dev/null) --k $K …" >&2; rm -f "$idf"; exit 130' INT
    # The output of pipeline run must not have the search's RUN_ID= or RUN_URI=
    REGION="$SRC_REGION" PAI_REGION="$SRC_REGION" K="$K" bin/search.sh query | while IFS= read -r line; do
      case "$line" in
        RUN_ID=*) printf '%s\n' "${line#RUN_ID=}" > "$idf"; echo "SEARCH_RUN=${line#RUN_ID=}" ;;
        RUN_URI=*) ;;
        *) printf '%s\n' "$line" ;;
      esac
    done
    rc=${PIPESTATUS[0]}
    trap - INT
    SEARCH_RUN=$(cat "$idf"); rm -f "$idf"
    if [ -z "$SEARCH_RUN" ]; then
      [ "${DRY_RUN:-0}" = 1 ] && [ "$rc" = 0 ] \
        && { echo "[dry-run] no search launched; $CLI pipeline run --search-run <RUN_ID> plans from a saved search"; exit 0; }
      die "the search did not start (see above)"
    fi
    [[ "$SEARCH_RUN" =~ $SEARCH_RUN_RE ]] || die "the search launcher printed an unexpected RUN_ID"
    [ "$rc" = 0 ] || die "the search did not finish (rc=$rc); its instance ends on its own. Continue from its result: $CLI pipeline run --search-run $SEARCH_RUN --k $K …"
  fi
  res=$(mktemp "${TMPDIR:-/tmp}/pai-result.XXXXXX") || exit 1
  (. scripts/run_paths.sh && pai_run_file datalake search-query "$SEARCH_RUN" "$lake" result.json "$res" \
      --region "$SRC_REGION") >/dev/null \
    || { rm -f "$res"; die "no result.json of search $SEARCH_RUN in s3://$lake/ in $SRC_REGION ($CLI search show $SEARCH_RUN)"; }
  LIST=$("${PYTHON:-python3}" -I bin/lib/search_generate.py plan --result "$res" --k "$K" --lake-bucket "$lake" --gpu-bucket "$BUCKET" \
    ${readable[@]+"${readable[@]}"}) || { rm -f "$res"; exit 1; }
  rm -f "$res"
  head_clips
  [ -z "$gone_keys" ] || die "not in the data lake any more (moved or deleted since search $SEARCH_RUN):$gone_keys. Search again"
  if [ -n "$missing_drives" ]; then
    echo "clips of search $SEARCH_RUN are missing in s3://$BUCKET/clips/ (no [storage] data_lake_read = true here). Copy them:" >&2
    sync_hints "$SRC_REGION"
    die "then: $CLI pipeline run --search-run $SEARCH_RUN --k $K …"
  fi
  SEARCH_JSON=$("${PYTHON:-python3}" -I -c 'import json,sys; print(json.dumps({"run": sys.argv[1], "region": sys.argv[2]}))' \
    "$SEARCH_RUN" "$SRC_REGION")
}

if [ "$CMD" = stage ]; then
  STAGE="${2:?usage: pipeline-run.sh stage <transfer|transfer-mv|nurec|nurec-render|nurec-serve|alpasim|alpagym|alpasim-env|curate|autolabel|annotation|autolabel-train|cosmos3|cosmos3-wsm|cosmos3-auto|cosmos3-caption|cosmos3-transfer|alpamayo-export|rollout-judge>}"
  case "${ORCH:-auto}" in 0|1|auto) ;; *) die "ORCH must be 0, 1 or auto" ;; esac
  # TRANSFER_MODEL (launch transfer --model) picks the stage, with the rules of run-gpu.sh
  case "$STAGE" in transfer|cosmos3-transfer)
    STAGE=$("${PYTHON:-python3}" -I stacks/sfn_runner/stages.py transfer-model "$STAGE") || exit 1 ;;
  esac
  # PRESET_FILES comes only from this launcher and bin/run-gpu.sh, which hash the files themselves
  [ -z "${PRESET_FILES:-}" ] || die "PRESET_FILES is set by the launcher only: $CLI launch transfer --preset-file <name>.json"
  [ -z "${PRESET_FILE:-}" ] || { [ "$STAGE" = transfer ] && [ "${MULTIVIEW:-0}" != 1 ]; } \
    || die "PRESET_FILE is for single-view Cosmos (Transfer 2.5) only ($CLI launch transfer --preset-file …), not $CLI launch $STAGE"
  # The NVIDIA DCGM opt-in works only on the direct EC2 path (ORCH=0) and in cache fill. Through Step Functions, stop
  # instead of ignoring it. The default leaves DCGM out, which is the safe side; add it to the allowlist after a
  # check, if it becomes necessary.
  case "${ALPASIM_DCGM_EXPORTER:-0}" in 0|1) ;; *) die "ALPASIM_DCGM_EXPORTER must be 0 or 1" ;; esac
  [ "${ALPASIM_DCGM_EXPORTER:-0}" = 1 ] && [ "${ORCH:-auto}" != 0 ] \
    && die "ALPASIM_DCGM_EXPORTER=1 is supported only with ORCH=0 (direct EC2: --orch ec2) and $CLI cache fill"
  [ "$STAGE" = alpasim ] || [ -z "${OPENSCENARIO:-}${OPENSCENARIO_TRACKS:-}" ] \
    || die "$CLI launch $STAGE takes no OPENSCENARIO / OPENSCENARIO_TRACKS ($CLI launch alpasim --nurec-run <id> --openscenario …; docs/openscenario.md)"
  # DRIVER_TYPES: another name for TYPES, for a DRIVER_PLUGIN (the rule of run-gpu.sh)
  [ -z "${DRIVER_TYPES:-}" ] || { [ "$STAGE" = alpasim ] && [ -n "${DRIVER_PLUGIN:-}" ]; } \
    || die "DRIVER_TYPES applies to an alpasim run with DRIVER_PLUGIN only (use TYPES=…)"
  # An NVIDIA scene by its ID: the wizard takes the newest artifact of that ID (AlpaSim data/scenes/README.md)
  [ "$STAGE" != alpasim ] || [ -z "${SCENE_IDS:-}" ] || [ -n "${SCENE_UUID:-}" ] \
    || echo "WARNING: SCENE_IDS takes the newest artifact of each scene ID; not reproducible. --scene-uuid <uuid> (the scene's row in the pinned AlpaSim's data/scenes/clip_catalog.csv) pins one; run.json records each scene's sha256" >&2
  # The training scenes, before both paths (direct EC2 and Step Functions)
  if [ -n "${SCENE_SPLIT:-}" ]; then
    [ "$STAGE" = alpagym ] || die "SCENE_SPLIT applies to $CLI launch alpagym and $CLI pipeline improve (training) only"
    [ -z "${LOCAL_USDZ_DIR:-}" ] || die "SCENE_SPLIT cannot check LOCAL_USDZ_DIR scenes: train on NUREC_RUN= instead"
    IFS=',' read -ra GYM_SCENES <<< "${SCENE_IDS:-}"
    GYM_RUNS="${NUREC_RUNS:-}"; for r in ${GYM_RUNS//,/ }; do GYM_SCENES+=("nurec:$r"); done
    split_check ${GYM_SCENES[@]+"${GYM_SCENES[@]}"} ${NUREC_RUN:+"nurec:$NUREC_RUN"} \
      ${INIT_ALPAGYM_RUN:+"alpagym:$INIT_ALPAGYM_RUN"}
  fi
  # The render service takes operator data only, checked before both paths and again on the instance
  # (docs/design/byo-models.md D1)
  if [ "$STAGE" = nurec-serve ]; then
    SERVE_RUNS="${NUREC_RUN:-}"; [ -n "${NUREC_RUNS:-}" ] && SERVE_RUNS="${NUREC_RUNS//,/ }"
    [ -n "$SERVE_RUNS" ] || die "launch nurec-serve: give --nurec-run <run-id> or --nurec-runs <run-id>,<run-id>"
    SERVE_BUCKET=$(pai_get artifacts bucket) || die "PhysicalAiAutoArtifacts not found in $AWS_REGION"
    # Exit 1: a scene is refused; exit 2: a bad argument, such as a run named twice
    # shellcheck disable=SC2086  # $SERVE_RUNS: run IDs (scenes.py checks each)
    "${PYTHON:-python3}" -I scripts/nurec_serve/scenes.py check --bucket "$SERVE_BUCKET" --region "$AWS_REGION" $SERVE_RUNS
    SERVE_RC=$?
    [ "$SERVE_RC" != 2 ] || die "launch nurec-serve: fix the nurec runs (above)"
    [ "$SERVE_RC" = 0 ] \
      || die "launch nurec-serve takes scenes of operator data only (above): no scene of PhysicalAI-AV or NVIDIA data leaves the account"
    PF=$("${PYTHON:-python3}" -I stacks/sfn_runner/stages.py serve-forward "$AWS_REGION") || exit 1
    echo "port forward, when the log says serving: $CLI runs forward nurec-serve/<run-id> (it finds the run's instance and runs: $PF)"
  fi
  [ "${ORCH:-auto}" = 0 ] && exec bin/run-gpu.sh "$STAGE"
  # Only ParameterNotFound switches to direct EC2. Any other lookup failure stops: a silent switch would drop the Step
  # Functions instance limit, tracking and cleanup.
  LOOKUP_ERR=$(mktemp "${TMPDIR:-/tmp}/pai-sm.XXXXXX") || exit 1
  if ! SM=$(stage_sm "$STAGE" 2>"$LOOKUP_ERR"); then
    if grep -q '^warning: SSM' "$LOOKUP_ERR"; then
      cat "$LOOKUP_ERR" >&2; rm -f "$LOOKUP_ERR"
      die "cannot look up pai-auto-stage-$STAGE (see the warning above; not a missing deployment). Fix the credentials / region, or ORCH=0 for the direct EC2 path"
    fi
    rm -f "$LOOKUP_ERR"
    case "$STAGE" in curate|autolabel) GATE=" -c $STAGE=true" ;; annotation) GATE=" -c annotationRender=true" ;;
      autolabel-train) GATE=" -c autolabelTrain=true" ;; transfer-mv) GATE=" -c transferMultiview=true" ;;
      cosmos3|cosmos3-wsm|cosmos3-auto|cosmos3-caption|cosmos3-transfer) GATE=" -c cosmos3=true" ;;
      alpamayo-export) GATE=" -c alpamayoExport=true" ;;
      rollout-judge) GATE=" -c rolloutJudge=true" ;;
      *) GATE="" ;; esac
    if [ "${ORCH:-auto}" = 1 ]; then
      gate_kv=${GATE# -c }; gate_how=""
      [ -z "$gate_kv" ] || gate_how="set $("${PYTHON:-python3}" -I stacks/config.py line "${gate_kv%%=*}" "${gate_kv#*=}") in pai.toml, then "
      die "pai-auto-stage-$STAGE not deployed (${gate_how}$CLI infra deploy PhysicalAiAutoOrchestration)"
    fi
    [ -z "${BACKEND:-}" ] || [ "$BACKEND" = ec2 ] \
      || die "BACKEND=$BACKEND needs PhysicalAiAutoOrchestration ($CLI infra deploy PhysicalAiAutoOrchestration)"
    echo "PhysicalAiAutoOrchestration not deployed (or no $STAGE stage machine): direct EC2 ($CLI launch <stage> --orch ec2)" >&2
    exec bin/run-gpu.sh "$STAGE"
  fi
  rm -f "$LOOKUP_ERR"
  # Step Functions from here: bin/run-gpu.sh prints the same lines itself
  if [ "$STAGE" = alpagym ] && [ -n "${NUREC_RUN:-}${NUREC_RUNS:-}" ]; then
    pai_alpagym_own_scene_warning
    GYM_BUCKET=$(pai_get artifacts bucket) || die "PhysicalAiAutoArtifacts not found in $AWS_REGION"
    GYM_RUNS="${NUREC_RUN:-},${NUREC_RUNS:-}"
    pai_alpagym_own_scene_check "$GYM_BUCKET" ${GYM_RUNS//,/ } || die "launch alpagym: refused (above): nothing started"
  fi
  [ "$STAGE" != alpagym ] || pai_alpagym_training "the run" || exit 1
  BACKEND_SET="${BACKEND:-}"
  BACKEND="${BACKEND:-ec2}"
  case "$BACKEND" in ec2|batch|hyperpod) ;; *) die "BACKEND must be ec2, batch or hyperpod" ;; esac
  pai_run_label
  BUCKET=$(pai_get artifacts bucket) || die "PhysicalAiAutoArtifacts not found in $AWS_REGION"
  # The Cosmos guardrail is always on (NVIDIA Open Model License; THIRD_PARTY_LICENSES.md).
  case "$STAGE" in
    transfer|transfer-mv|cosmos3|cosmos3-auto|cosmos3-caption|cosmos3-transfer)
      [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
        || die "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)" ;;
    nurec-render)   # same as run-gpu.sh (the Harmonizer's guardrail)
      [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] || die "disabling the Cosmos guardrails is not supported" ;;
  esac
  # The derived values go into SENV and only to stages.py. The shell's own variables stay unchanged and unexported:
  # after a refused StartExecution, bin/run-gpu.sh runs with the caller's variables.
  SENV=()
  case "$STAGE" in
    transfer)
      [ -z "${CLIPS:-}" ] || [ -z "${CLIP_S3:-}" ] || die "set only one of CLIP_S3 and CLIPS"
      S_CLIPS="${CLIPS:-${CLIP_S3:-}}"
      if [ "${INPUT:-clips}" = ncore ]; then
        [ -z "$S_CLIPS" ] || die "INPUT=ncore reads CLIP_ID / NCORE_S3, not CLIPS / CLIP_S3"
      elif [ -n "${SCENARIO_RUN:-}" ]; then   # the preview's front video is the one input, as in bin/run-gpu.sh
        [ -z "$S_CLIPS" ] || die "SCENARIO_RUN is the one input: no CLIPS / CLIP_S3"
      elif [ -z "$S_CLIPS" ]; then
        K=$(aws s3 ls "s3://$BUCKET/clips/" --recursive 2>/dev/null | awk '/\.mp4$/ {print $4; exit}')
        [ -n "$K" ] || die "no clips in s3://$BUCKET/clips/ — run: $CLI data sync-clips (or pass --clips …)"
        S_CLIPS="s3://$BUCKET/$K"
      fi
      # The files' names go after the operator's presets (with files only, no default preset)
      S_PRESET="${PRESET:-${VARIANT:-}}" S_FILES=""
      if [ -n "${PRESET_FILE:-}" ]; then
        preset_files_check "$S_PRESET" "$BUCKET" || exit 1
        while IFS=$'\t' read -r n sha _; do S_PRESET+="${S_PRESET:+,}$n"; S_FILES+="${S_FILES:+,}$n=$sha"; done <<< "$PF_LINES"
      fi
      SENV=(PRESET="${S_PRESET:-real2real_snow}")
      [ -z "$S_FILES" ] || SENV+=(PRESET_FILES="$S_FILES")
      [ -z "$S_CLIPS" ] || SENV+=(CLIPS="$S_CLIPS") ;;
    transfer-mv)
      # NCORE_OUT is single view only (not in the transfer-mv allowlist): stop instead of dropping it, as
      # bin/run-gpu.sh does.
      [ "${NCORE_OUT:-0}" = 0 ] || die "NCORE_OUT is single-view only: $CLI launch transfer --input ncore --ncore-s3 … --ncore-out"
      SENV=(PRESET="${PRESET:-${VARIANT:-real2real_snow}}") ;;
    curate)
      [ -n "${DRIVE:-}" ] && [ -n "${CLIPS_PREFIX:-}" ] && die "set only one of DRIVE, CLIPS_PREFIX"
      [ -n "${DRIVE:-}${CLIPS_PREFIX:-}" ] \
        || die "curate: set DRIVE=<drive> (its clips/source=<source>/drive_id=<drive>/window=4s/) or CLIPS_PREFIX=clips/…|datasets/…: nothing launched"
      S_LAKE=""
      [ "${LAKE:-0}" = 1 ] && { S_LAKE=$(pai_get base data-lake-clips-bucket) || die "LAKE=1 needs [storage] data_lake_read = true"
        echo "note: with [storage] pii_strict_reads = true (or [stages.anonymise] enabled = true and an unredacted clip) the GPU role gets AccessDenied on a clip tagged unredacted: $CLI data sync-clips --drive … --allow-unredacted copies it, or deploy without [storage] pii_strict_reads" >&2; }
      if [ -n "${DRIVE:-}" ]; then
        S_PREFIX=$(. scripts/run_paths.sh && pai_drive_clips "${S_LAKE:-$BUCKET}" "$DRIVE") || die "DRIVE=$DRIVE: no clips of that drive (above)"
      else S_PREFIX="$CLIPS_PREFIX"; fi
      SENV=(CLIPS_PREFIX="$S_PREFIX")
      if [ "${LAKE:-0}" = 1 ]; then
        # As run-gpu.sh and the Lambda: only clips/ of the data lake can be read
        [[ "$S_PREFIX" == clips/* ]] || die "LAKE=1 reads the data lake clips/ only"
        SENV+=(CLIPS_BUCKET="$S_LAKE")
      fi ;;
  esac
  PARAMS=$(env ${SENV[@]+"${SENV[@]}"} "${PYTHON:-python3}" -I stacks/sfn_runner/stages.py params "$STAGE") || exit 1
  # TRANSFER_AUTO_RUN without RENDERER: the checks below need the renderer of the checked params
  if [ "$STAGE" = alpasim ] && [ -n "${TRANSFER_AUTO_RUN:-}" ] && [ -z "${RENDERER:-}" ]; then
    RENDERER=$(printf '%s' "$PARAMS" | "${PYTHON:-python3}" -I -c 'import json, sys; print(json.load(sys.stdin)["RENDERER"])')
  fi
  # The EC2 launch would refuse the type, so the plan refuses it first. read -d '' splits as the input's split() does,
  # with no glob
  T="${TYPES:-${DRIVER_TYPES:-}}"
  read -r -d '' -a TL <<< "$T" || true
  if [ "$BACKEND" = ec2 ] && [ "${#TL[@]}" -gt 0 ]; then
    "${PYTHON:-python3}" -I stacks/sfn_runner/stages.py types "$STAGE" "$PARAMS" "${TL[@]}" \
      || die "Step Functions takes the stage's types, or by name a GPU type of the g or p family that the runner AMI can run (above)"
  fi
  # A reservation sets the type and AZ, with no Spot. A deployed stage machine that takes no reservation would start
  # on Spot. The pai.toml default steps aside on another backend or with the caller's --types
  pai_reservation || exit 1
  if [ -n "$RES_ID" ] && [ "$BACKEND" != ec2 ]; then
    pai_reservation_off "--backend $BACKEND" \
      || die "--reservation runs on --backend ec2 only (the default), not $BACKEND: or give --reservation none"
  fi
  if [ -n "$RES_ID" ] && [ "${#TL[@]}" != 0 ]; then
    pai_reservation_off "--types is given" \
      || die "--reservation sets the instance type (the reservation's): give no --types"
  fi
  if [ -n "$RES_ID" ]; then
    SM_DEF=$(aws stepfunctions describe-state-machine --state-machine-arn "$SM" --query definition --output text) \
      || die "cannot read pai-auto-stage-$STAGE (above)"
    grep -q '"reservation"' <<<"$SM_DEF" \
      || die "the deployed pai-auto-stage-$STAGE takes no reservation and would start on Spot: $CLI infra deploy PhysicalAiAutoOrchestration"
    RES_VPC=$(pai_get base vpc-id) || die "PhysicalAiAutoBase VPC not found in $AWS_REGION"
    RES_SNAZ=$(pai_private_subnets "$RES_VPC" "$(pai_get base private-subnet-ids || true)") || die "cannot read the private subnets of $RES_VPC"
    pai_reservation_check "$STAGE" "$PARAMS" - "$RES_SNAZ" || exit 1
  fi
  # The prompt file of a world-model renderer: Validate cannot read scripts/ (D48)
  case "$STAGE:${RENDERER:-}" in alpasim:omnidreams|alpasim:sim-auto)
    "${PYTHON:-python3}" -I stacks/sfn_runner/stages.py prompt-file "$RENDERER" < "scripts/alpasim_prompts/$RENDERER.txt" \
      || die "fix scripts/alpasim_prompts/$RENDERER.txt (above): the runner gives it to each session of RENDERER=$RENDERER" ;;
  esac
  # The environment API sends frames outside the account, so it takes scenes from your drives only. The reward file
  # gets the runner's rule (no distance_to_gt term) (docs/design/byo-models.md D1)
  if [ "$STAGE" = alpasim-env ]; then
    IFS=',' read -ra ENV_RUNS <<< "${NUREC_RUNS:-}"
    "${PYTHON:-python3}" -I scripts/alpasim_env/prepare.py scene-check stacks/layout.py "$BUCKET" ${ENV_RUNS[@]+"${ENV_RUNS[@]}"} \
      || die "the environment takes scenes from your drives only (above): nothing started"
    if [ -n "${REWARD_FILE:-}" ]; then
      RW_TMP=$(mktemp -d) || exit 1
      aws s3 cp "$REWARD_FILE" "$RW_TMP/terms.in" --quiet || { rm -rf "$RW_TMP"; die "cannot read $REWARD_FILE"; }
      "${PYTHON:-python3}" -I scripts/alpasim_env/prepare.py reward "$RW_TMP/terms.in" "${REWARD_FILE_SHA256:-}" "$RW_TMP/terms.json" >/dev/null
      RW_RC=$?; rm -rf "$RW_TMP"
      [ "$RW_RC" = 0 ] || die "fix REWARD_FILE (above): nothing started"
    fi
    echo "port forward, when the log says READY: $CLI runs forward alpasim-env/<run-id> (it finds the run's instance and runs a line of this form: aws ssm start-session --target <instance-id> --document-name AWS-StartPortForwardingSession --parameters portNumber=8765,localPortNumber=8765 --region $AWS_REGION)"
  fi
  harness_check "$BUCKET"
  NAME="<run-id>"   # the run ID comes at the start
  SFN_INPUT=$("${PYTHON:-python3}" -I -c 'import json,sys
print(json.dumps({"backend": sys.argv[1], "params": json.loads(sys.argv[2]), "types": sys.argv[3].split(),
                  **({"label": sys.argv[4]} if sys.argv[4] else {}),
                  **({"reservation": sys.argv[5]} if sys.argv[5] else {})}))' \
    "$BACKEND" "$PARAMS" "$T" "${RUN_LABEL:-}" "$RES_ID")
  # As stages.py runs_dir
  case "$STAGE" in transfer-mv) RUNS_DIR=transfer ;; cosmos3-*) RUNS_DIR=cosmos3 ;; *) RUNS_DIR="$STAGE" ;; esac
  echo "Stage $STAGE on $BACKEND: runs/stage=$RUNS_DIR/dt=<dt>/run_id=$NAME/ (run.json)"
  FOLLOW="${WAIT:-1}"
elif [ "$CMD" = improve ]; then
  # AlpaSim (baseline) -> AlpaGym (RL of alpamayo1_5) -> AlpaSim (trained) on NVIDIA scenes
  SM=$(pai_get orchestration improve-loop-state-machine-arn) \
    || die "pai-auto-improve-loop not deployed ($CLI infra deploy PhysicalAiAutoOrchestration)"
  BUCKET=$(pai_get artifacts bucket) || die "PhysicalAiAutoArtifacts not found in $AWS_REGION"
  CLIP_ID="${CLIP_ID:-${CLIP:-}}"; DATASET_S3="${DATASET_S3:-${SCENE:-}}"
  N=0; for v in "$CLIP_ID" "$DATASET_S3" "${NUREC_RUN:-}" "${MINE_RUN:-}" "${SEARCH_RUN:-}"; do [ -n "$v" ] && N=$((N + 1)); done
  [ "$N" -le 1 ] || die "set only one of CLIP_ID, DATASET_S3 (SCENE), NUREC_RUN, MINE_RUN, SEARCH_RUN"
  # The verdict's criteria are declared before training. The held-out library's split is the default SCENE_SPLIT, and
  # the operator's SCENE_SPLIT does not replace it: the training scenes are checked against both
  CRITERIA_JSON=""; HELD_SPLIT=""
  if [ -n "${CRITERIA:-}" ]; then
    if [ -n "${EVAL_LIBRARY:-}" ]; then
      "${PYTHON:-python3}" -I scripts/alpasim_batch.py "$EVAL_LIBRARY" --plan >/dev/null \
        || die "EVAL_LIBRARY=$EVAL_LIBRARY: not a library that $CLI launch alpasim-batch plans (above)"
      HELD_SPLIT=$("${PYTHON:-python3}" -I scripts/flywheel/verdict.py split "$EVAL_LIBRARY") || exit 1
      SCENE_SPLIT="${SCENE_SPLIT:-$HELD_SPLIT}"
    fi
    CRITERIA_JSON=$("${PYTHON:-python3}" -I scripts/flywheel/verdict.py criteria "$CRITERIA" ${EVAL_LIBRARY:+--eval-library "$EVAL_LIBRARY"}) \
      || die "CRITERIA=$CRITERIA: refused (above): nothing started"
  elif [ -n "${EVAL_LIBRARY:-}" ]; then
    die "EVAL_LIBRARY goes with CRITERIA (--criteria): the held-out library of the criteria of scope heldout"
  fi
  # After the criteria: a search needs the split, and the held-out library's split is the default one
  GYM_IDS=""; GYM_RUNS=""; REVIEW_RUN=""; MINE_ID=""; SEARCH_ID=""; TRAIN=()
  if [ -n "${MINE_RUN:-}${SEARCH_RUN:-}" ]; then
    [ -z "${SCENE_MAP:-}" ] || die "SCENE_MAP goes with one NUREC_RUN: the scenes of MINE_RUN / SEARCH_RUN carry their own"
    [ -z "${NUREC_BACKEND:-}${EPOCHS:-}${CAMERAS:-}" ] \
      || die "MINE_RUN / SEARCH_RUN take scenes that are reconstructed already: no NUREC_BACKEND, EPOCHS or CAMERAS"
    SCENES=$(REGION="$AWS_REGION" SCENE_SPLIT="${SCENE_SPLIT:-}" "${PYTHON:-python3}" -I bin/flywheel.py scenes) \
      || die "MINE_RUN / SEARCH_RUN: no training scenes (above): nothing started"
    while IFS='=' read -r k v; do
      case "$k" in SCENE_IDS) GYM_IDS="$v" ;; NUREC_RUNS) GYM_RUNS="$v" ;; REVIEW_RUN) REVIEW_RUN="$v" ;;
        MINE_RUN) MINE_ID="$v" ;; SEARCH_RUN) SEARCH_ID="$v" ;; esac
    done <<< "$SCENES"
    IFS=',' read -ra TRAIN <<< "$GYM_IDS"
    for r in ${GYM_RUNS//,/ }; do TRAIN+=("nurec:$r"); done
    echo "training scenes (${MINE_ID:+flywheel-mine/$MINE_ID${REVIEW_RUN:+, review flywheel-review/$REVIEW_RUN}}${SEARCH_ID:+search-query/$SEARCH_ID}): ${TRAIN[*]}"
    [ -z "$GYM_IDS" ] || echo "WARNING: SCENE_IDS takes the newest artifact of each NVIDIA scene ID (AlpaGym's AlpaSim selects a scene by its ID); run.json records each scene's sha256" >&2
  fi
  # The scenes that the starting weights trained on count too: the baseline drives those weights
  split_check ${CLIP_ID:+"clip:$CLIP_ID"} ${DATASET_S3:+"$DATASET_S3"} ${NUREC_RUN:+"nurec:$NUREC_RUN"} ${TRAIN[@]+"${TRAIN[@]}"} \
    ${INIT_ALPAGYM_RUN:+"alpagym:$INIT_ALPAGYM_RUN"}
  [ -z "$HELD_SPLIT" ] || [ "$HELD_SPLIT" = "$SCENE_SPLIT" ] || SCENE_SPLIT="$HELD_SPLIT" \
    split_check ${CLIP_ID:+"clip:$CLIP_ID"} ${DATASET_S3:+"$DATASET_S3"} ${NUREC_RUN:+"nurec:$NUREC_RUN"} ${TRAIN[@]+"${TRAIN[@]}"} \
      ${INIT_ALPAGYM_RUN:+"alpagym:$INIT_ALPAGYM_RUN"}
  # A NuRec scene of this pipeline uses the default start of own_scene.sh
  [ -z "${START_OFFSET_US:-}" ] || die "$CLI pipeline improve takes no START_OFFSET_US ($CLI launch alpasim --nurec-run <id> --start-offset-us …; AlpaGym's rollout starts at the scene's first camera frame)"
  [ -z "${OPENSCENARIO:-}${OPENSCENARIO_TRACKS:-}" ] \
    || die "$CLI pipeline improve takes no OPENSCENARIO / OPENSCENARIO_TRACKS ($CLI launch alpasim --nurec-run <id> --openscenario …)"
  if [ -z "$GYM_IDS" ]; then
    pai_alpagym_own_scene_warning
    [ -z "$CLIP_ID$DATASET_S3" ] \
      || die "$CLI pipeline improve trains AlpaGym on NVIDIA scenes only, not on a scene that the loop reconstructs. $PAI_ALPAGYM_SCENE_WAY_OUT (--mine-run or --search-run with NVIDIA scenes)"
    pai_alpagym_own_scene_check "$BUCKET" ${NUREC_RUN:-} ${GYM_RUNS//,/ } || die "$CLI pipeline improve: refused (above): nothing started"
  fi
  # hyperpod needs -c orchestrationHyperPod=true (ValidateImprove checks it). AlpaSim: ec2 only.
  [ -z "${NUREC_BACKEND:-}" ] || [[ "$NUREC_BACKEND" =~ ^(ec2|batch)$ ]] || die "NUREC_BACKEND must be ec2 or batch"
  [ -z "${ALPAGYM_BACKEND:-}" ] || [[ "$ALPAGYM_BACKEND" =~ ^(ec2|hyperpod)$ ]] || die "ALPAGYM_BACKEND must be ec2 or hyperpod"
  pai_run_label
  KIND=improve-loop; NAME="$KIND-<pipeline-id>"   # the pipeline ID comes at the start
  SFN_INPUT=$("${PYTHON:-python3}" -I -c 'import json,sys
keys=["clip_id","dataset_s3","nurec_run","scene_map","cameras","epochs","steps","experiment","baseline_driver","nurec_backend","alpagym_backend","criteria",
      "mine_run","search_run","scene_ids","nurec_runs","review_run","reward","reward_file","reward_file_sha256","alpagym_overrides","init_alpagym_run",
      "cpu_decode"]
print(json.dumps({k: v for k, v in zip(keys, sys.argv[1:]) if v}))' \
    "$CLIP_ID" "${DATASET_S3:+${DATASET_S3%/}/}" "${NUREC_RUN:-}" "${SCENE_MAP:-}" "${CAMERAS:-}" "${EPOCHS:-}" "${STEPS:-}" \
    "${EXPERIMENT:-}" "${BASELINE_DRIVER:-}" "${NUREC_BACKEND:-}" "${ALPAGYM_BACKEND:-}" "$CRITERIA_JSON" \
    "$MINE_ID" "$SEARCH_ID" "$GYM_IDS" "$GYM_RUNS" "$REVIEW_RUN" "${REWARD:-}" "${REWARD_FILE:-}" \
    "${REWARD_FILE_SHA256:-}" "${ALPAGYM_OVERRIDES:-}" "${INIT_ALPAGYM_RUN:-}" "${CPU_DECODE:-}")
  # Several NVIDIA scenes in one AlpaSim launch: the driver serves their rollouts at once (CPU_DECODE in run_alpasim.sh)
  [[ "$GYM_IDS" == *,* ]] && [ "${CPU_DECODE:-}" != 1 ] \
    && echo "recommended: --cpu-decode (both AlpaSim runs drive ${#TRAIN[@]} scenes at once; docs/nurec-alpasim-extras.md)"
  # As ValidateImprove: a wrong STEPS / EXPERIMENT / driver must not run NuRec and the baseline AlpaSim for hours first
  "${PYTHON:-python3}" -I stacks/sfn_runner/stages.py improve "$SFN_INPUT" >/dev/null || exit 1
  if [ -n "$GYM_IDS$GYM_RUNS" ]; then
    echo "improve loop: AlpaSim -> AlpaGym (${#TRAIN[@]} scenes) -> AlpaSim${CRITERIA_JSON:+ -> Verdict}: no NuRec child; both AlpaSim runs on $([ -n "$GYM_IDS" ] && echo "the same NVIDIA scenes" || echo "the first scene of your own (one per AlpaSim launch)"); each child gets its run ID at the start (the input's run_ids)"
  else
    echo "improve loop: NuRec ${NUREC_RUN:+(reuse $NUREC_RUN) }-> AlpaSim -> AlpaGym -> AlpaSim${CRITERIA_JSON:+ -> Verdict}; each child gets its run ID at the start (the input's run_ids)"
  fi
  pai_alpagym_training "the loop" || exit 1
  echo "AlpaGym: reward ${REWARD_FILE:-${REWARD:-progress_safety}}${ALPAGYM_OVERRIDES:+, overrides $ALPAGYM_OVERRIDES}${INIT_ALPAGYM_RUN:+, starts from alpagym $INIT_ALPAGYM_RUN (the baseline AlpaSim drives it too)}"
  [ -z "$CRITERIA_JSON" ] || echo "verdict: criteria.json before any child starts, verdict.json after the trained AlpaSim (runs/stage=improve/dt=<dt>/run_id=<verdict run id>/), over the scenes that both AlpaSim runs ended (a scene with only failed rollouts is named, in no measure); a FAIL verdict does not fail the execution"
  FOLLOW="${WAIT:-0}"
else
  FOLLOW=0; SUMMARY=0
  # The Stage 5 Map runs Cosmos (Transfer 2.5) only: never run a Cosmos 3 request as it without notice
  case "${TRANSFER_MODEL:-}" in ""|transfer2.5) ;;
    *) die "$CLI pipeline run runs Cosmos (Transfer 2.5) on Batch; TRANSFER_MODEL=${TRANSFER_MODEL} is $CLI launch cosmos3-transfer (one EC2 instance per run)" ;;
  esac
  N=0
  for v in "${CLIP:-}" "${SCENE:-}" "${CLIPS:-}" "${CLIP_IDS:-}" "${QUERY:-}" "${QUERY_CLIP:-}" "${SEARCH_RUN:-}"; do
    [ -n "$v" ] && N=$((N + 1))
  done
  [ "$N" = 1 ] || die "set exactly one of CLIP=<uuid>, SCENE=s3://…/datasets/<scene>/, CLIPS=clips/<drive>/ | \"clips/…/<clip>.mp4 …\", CLIP_IDS=\"<uuid> …\", QUERY=\"…\", QUERY_CLIP=clips/…/<clip>.mp4, SEARCH_RUN=<RUN_ID of a search>"
  # Check K before anything starts; bin/search.sh checks the search values (docs/search-tools.md)
  SEARCH=""; [ -n "${QUERY:-}${QUERY_CLIP:-}${SEARCH_RUN:-}" ] && SEARCH=1
  if [ -n "$SEARCH" ]; then
    K="${K:-$QUERY_K_DEFAULT}"
    [[ "$K" =~ ^[0-9]+$ ]] && [ "$K" -ge 1 ] && [ "$K" -le "$QUERY_K_MAX" ] \
      || die "K must be 1-$QUERY_K_MAX (the clips a search hands to Transfer; browse more with $CLI search query --k …)"
    [ -z "${LIMIT:-}" ] || die "LIMIT does not apply to a search: K is the number of clips"
    [ -z "${TYPES:-}" ] \
      || die "TYPES does not apply: the Transfer jobs use the compute environment's types (for the search instance: $CLI search query --types …, then --search-run <id>)"
    case "${CONFIRM:-0}" in 0|1) ;; *) die "CONFIRM must be 0 or 1" ;; esac
    if [ -n "${SEARCH_RUN:-}" ]; then
      [[ "$SEARCH_RUN" =~ $SEARCH_RUN_RE ]] || die "SEARCH_RUN must be the RUN_ID of a search (a lower-case ULID)"
      for v in MODE FILTER SYNC SAME_DRIVE; do
        [ -z "${!v:-}" ] || die "$v belongs to the saved search: SEARCH_RUN takes none of QUERY, QUERY_CLIP, MODE, FILTER, SYNC, SAME_DRIVE"
      done
    fi
    SRC_REGION="${SRC_REGION:-$AWS_REGION}"
    [[ "$SRC_REGION" =~ ^[a-z]{2}(-[a-z]+)+-[0-9]+$ ]] || die "SRC_REGION must be a region name (the data lake's)"
  fi
  [ -z "${SCENE_SPLIT:-}" ] || die "SCENE_SPLIT applies to $CLI launch alpagym and $CLI pipeline improve (training) only"
  [ -z "${SCENE_MAP:-}${START_OFFSET_US:-}" ] \
    || die "$CLI pipeline run takes no SCENE_MAP / START_OFFSET_US (after the NuRec run: $CLI launch alpasim --nurec-run <id> --scene-map … --start-offset-us …, or $CLI pipeline improve --nurec-run <id> --scene-map …)"
  [ -z "${OPENSCENARIO:-}${OPENSCENARIO_TRACKS:-}" ] \
    || die "$CLI pipeline run takes no OPENSCENARIO / OPENSCENARIO_TRACKS (after the NuRec run: $CLI launch alpasim --nurec-run <id> --openscenario …)"
  [ -z "${QUALITY_GATE:-}" ] \
    || die "QUALITY_GATE is not a job key of $CLI pipeline run: its Transfer jobs run the quality gate with its default (for one instance: $CLI launch transfer --no-quality-gate)"
  for v in EPOCHS MAX_PARALLEL LIMIT CLIPS_PER_JOB; do
    [ -z "${!v:-}" ] || [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "$v must be a positive number"
  done
  [[ "${CAMERAS:-}" =~ ^[A-Za-z0-9_,]*$ ]] || die "CAMERAS must be comma-separated camera names"
  [[ "${DRIVER:-}" =~ ^[a-z0-9_]*$ ]] || die "DRIVER must be a driver name (the loop's AlpaSim runs on Batch: vavam)"
  [[ "${PRESET:-}" =~ ^[a-z0-9_,]*$ ]] || die "PRESET must be preset names ($CLI launch presets transfer)"
  [ "${CLIPS_PER_JOB:-1}" -le 8 ] || die "CLIPS_PER_JOB must be 1-8 (one GPU job processes them one after another)"
  case "${NCORE_CONTROL:-preset}" in preset|lidar|both) ;; *) die "NCORE_CONTROL must be preset, lidar or both" ;; esac
  # NCORE_CONTROL works only with CLIP_IDS (NCore input). With CLIPS / CLIP / SCENE, stop instead of ignoring it (as
  # bin/run-gpu.sh stops CLIP_ID / NCORE_S3 without INPUT=ncore).
  [ -z "${NCORE_CONTROL:-}" ] || [ -n "${CLIP_IDS:-}" ] || die "NCORE_CONTROL applies to CLIP_IDS (NCore clips) only"
  [ -z "${CLIPS_SECONDS:-}" ] || [[ "$CLIPS_SECONDS" =~ ^([4-9]|1[0-9]|20)$ ]] || die "CLIPS_SECONDS must be 4-20 (seconds)"
  [ -z "${CLIPS_SECONDS:-}" ] || [ -n "${CLIPS:-}$SEARCH" ] \
    || die "CLIPS_SECONDS applies to CLIPS and a search's hits (clips of the data lake) only"
  BUCKET=$(pai_get artifacts bucket) || die "PhysicalAiAutoArtifacts not found in $AWS_REGION"
  pai_run_label
  KIND=loop; [ -n "${CLIPS:-}${CLIP_IDS:-}$SEARCH" ] && KIND=transfer
  NAME="$KIND-<pipeline-id>"   # the pipeline ID comes at the start

  if [ -n "${CLIPS:-}${CLIP_IDS:-}$SEARCH" ]; then
    # A spelling error would fail after the job setup. The normalised list goes into the input, so the summary also
    # counts the samples of failed jobs.
    PRESET=$("${PYTHON:-python3}" -I scripts/transfer_spec.py presets "${PRESET:-${VARIANT:-real2real_snow}}") || die "invalid PRESET"
    for p in ${PRESET//,/ }; do
      [ -f "scripts/transfer_presets/$p.json" ] || die "PRESET: no scripts/transfer_presets/$p.json ($CLI launch presets transfer)"
    done
    SM=$(pai_get orchestration transfer-state-machine-arn) \
      || die "PhysicalAiAutoOrchestration not deployed ($CLI infra deploy PhysicalAiAutoOrchestration)"
    transfer_ce
    SEARCH_JSON=""
    if [ -n "$SEARCH" ]; then
      NCORE=0
      search_clips
    elif [ -n "${CLIPS:-}" ] && [[ "$CLIPS" == *.mp4 || "$CLIPS" =~ [[:space:]] ]]; then
      # Data lake URIs when TransferJobRole can read it (-c dataLakeRead=true), else the keys in the artifacts bucket
      CB=$(pai_get base data-lake-clips-bucket) || CB="$BUCKET"
      LIST=$(printf '%s' "$CLIPS" | "${PYTHON:-python3}" -I bin/lib/search_generate.py keys --bucket "$CB" --max "$QUERY_K_MAX") || exit 1
      head_clips
      [ -z "$gone_keys" ] || die "not in the data lake s3://$CB/:$gone_keys"
      if [ -n "$missing_drives" ]; then
        echo "clips missing in s3://$BUCKET/clips/ (no [storage] data_lake_read = true here). Copy them:" >&2
        sync_hints
        die "then run $CLI pipeline run --clips … again"
      fi
      FROM="from the key list in s3://$CB/"; NCORE=0
    elif [ -n "${CLIPS:-}" ]; then
      P="${CLIPS#s3://"$BUCKET"/}"; P="${P#/}"
      [[ "$P" == clips/* && "$P" != *..* ]] || die "CLIPS must be a prefix under clips/ of the artifacts bucket ($CLI data sync-clips first)"
      LIST=$(aws s3 ls "s3://$BUCKET/${P%/}/" --recursive | awk '$4 ~ /\.mp4$/ {print "s3://'"$BUCKET"'/" $4}' | sort)
      [ -n "$LIST" ] || die "no .mp4 under s3://$BUCKET/$P"
      FROM="under s3://$BUCKET/$P"; NCORE=0
    else
      # INPUT=ncore: one clip per job; the runner gets the NCore data at the pinned revision
      LIST=$(printf '%s\n' ${CLIP_IDS} | awk 'NF && !seen[$0]++')
      while read -r C; do
        [[ "$C" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] || die "CLIP_IDS: $C is not a PhysicalAI-AV clip UUID"
      done <<< "$LIST"
      [ "${CLIPS_PER_JOB:-1}" = 1 ] || die "CLIP_IDS runs one NCore clip per job (drop CLIPS_PER_JOB)"
      P="CLIP_IDS"; NCORE=1
    fi
    [ -n "${LIMIT:-}" ] && LIST=$(echo "$LIST" | head -n "$LIMIT")
    SFN_INPUT=$(echo "$LIST" | transfer_input "$SEARCH_JSON") || exit 1
    FOLLOW="${WAIT:-0}"; SUMMARY=1
    SCENE_TEXT="scene ${CLIPS_SECONDS:-of the default length}${CLIPS_SECONDS:+ s} around each clip of the data lake, inside its drive"
    if [ -n "$SEARCH" ]; then
      echo "Stage 5 Transfer: the top $(echo "$LIST" | grep -c .) clip(s) of search $SEARCH_RUN, ${CLIPS_PER_JOB:-1} per job, preset=$PRESET, parallel=${MAX_PARALLEL:-2}, $SCENE_TEXT"
    elif [ "$NCORE" = 1 ]; then
      echo "Stage 5 Transfer: $(echo "$LIST" | grep -c .) NCore clip(s) (INPUT=ncore, control=${NCORE_CONTROL:-preset}), 1 per job, preset=$PRESET, parallel=${MAX_PARALLEL:-2}"
      echo "note: outputs derived from the PhysicalAI-AV dataset are confidential (gate agreement): keep them in the artifacts bucket"
    else
      echo "Stage 5 Transfer: $(echo "$LIST" | grep -c .) clip(s) $FROM, ${CLIPS_PER_JOB:-1} per job, preset=$PRESET, parallel=${MAX_PARALLEL:-2}, $SCENE_TEXT"
    fi
  else
    SM=$(pai_get orchestration loop-state-machine-arn) \
      || die "PhysicalAiAutoOrchestration not deployed ($CLI infra deploy PhysicalAiAutoOrchestration)"
    if [ -n "${CLIP:-}" ]; then
      [[ "$CLIP" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] || die "CLIP must be a PhysicalAI-AV clip UUID"
    else
      # As the loop's first Lambda state (stages.py check_locations)
      [[ "$SCENE" == "s3://$BUCKET/datasets/"* || "$SCENE" == "s3://$BUCKET/ncore/"* ]] && [[ "$SCENE" != *..* ]] \
        || die "SCENE must be under s3://$BUCKET/datasets/ or ncore/ (an NCore scene of your own)"
      aws s3 ls "${SCENE%/}/" >/dev/null 2>&1 || die "$SCENE not found"
    fi
    SFN_INPUT=$("${PYTHON:-python3}" -I -c 'import json,sys
keys=["clip_id","dataset_s3","epochs","cameras","driver"]
print(json.dumps({k: v for k, v in zip(keys, sys.argv[1:]) if v}))' \
      "${CLIP:-}" "${SCENE:+${SCENE%/}/}" "${EPOCHS:-}" "${CAMERAS:-}" "${DRIVER:-}")
    echo "Stage 6 -> 8: NuRec ${CLIP:+clip $CLIP}${SCENE:+scene $SCENE} -> AlpaSim driver=${DRIVER:-vavam}"
  fi
  pipeline_check "$KIND" "$SFN_INPUT"
fi
# In the plan too: a NuRec image tag that ECR does not have stops before any GPU work
NUREC_CHECK=""
case "$CMD" in
  stage) pai_nurec_image_needed "$STAGE" && NUREC_CHECK=$STAGE ;;
  improve) NUREC_CHECK=nurec ;;
  *) [ -n "${CLIPS:-}${CLIP_IDS:-}${SEARCH:-}" ] || NUREC_CHECK=nurec ;;
esac
if [ -n "$NUREC_CHECK" ]; then NUREC_ERR=$(pai_nurec_image_check "$AWS_REGION" "$CLI" "$NUREC_CHECK") || die "$NUREC_ERR"; fi
# In the plan too: a PhysicalAI-AV clip that the pinned NCore revision does not have stops before any GPU work
PAI_CLIPS=()
case "$CMD" in
  stage) CLIP_ERR=$(pai_clip_check_stage "$STAGE" "$CLI") || die "$CLIP_ERR"
    LIDAR_ERR=$(pai_ncore_lidar_check_stage "$STAGE" "$CLI") || die "$LIDAR_ERR" ;;
  improve) [ -z "$CLIP_ID" ] || PAI_CLIPS=("$CLIP_ID") ;;
  *) if [ "${NCORE:-0}" = 1 ]; then read -r -d '' -a PAI_CLIPS <<< "$LIST" || true
     elif [ -n "${CLIP:-}" ]; then PAI_CLIPS=("$CLIP"); fi ;;
esac
if [ "${#PAI_CLIPS[@]}" -gt 0 ]; then CLIP_ERR=$(pai_clip_check "$CLI" "" - "${PAI_CLIPS[@]}") || die "$CLIP_ERR"; fi

echo "state machine: ${SM##*:}  execution: $NAME"
echo "input: $SFN_INPUT"
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "[dry-run] aws stepfunctions start-execution --state-machine-arn $SM --name $NAME --input '<above>'"
  if [ "$CMD" = stage ]; then
    echo "[dry-run] the start gets the run ID from scripts/run_catalog.py allocate (the clock check, then the register record in the data lake of ${SRC_REGION:-$AWS_REGION})"
    while IFS=$'\t' read -r n sha p; do
      [ -z "$n" ] || echo "[dry-run] preset file $n (sha256 $sha) $p -> s3://$BUCKET/runs/stage=$RUNS_DIR/dt=<dt>/run_id=$NAME/presets/$n.json, at the start (scripts/s3_put.py, before start-execution)"
    done <<< "${PF_LINES:-}"
  else
    echo "[dry-run] the start gets the pipeline ID and the run ID of each child from scripts/run_catalog.py pipeline (the clock check, each run's register and status records, then the pipeline record in the data lake of ${SRC_REGION:-$AWS_REGION}); the input gets them (run_ids / jobs[i].run_id)${RUN_LABEL:+ and the label $RUN_LABEL}"
  fi
  exit 0
fi
# The top K hits, which set the cost, are unknown until the search returns: by default, show the plan and stop
if [ -n "${SEARCH:-}" ] && [ "${CONFIRM:-0}" != 1 ]; then
  echo "plan only, nothing started (CONFIRM=1 starts it)"
  exit 0
fi
# Before billing, as bin/run-gpu.sh. The jobs of CLIP and CLIP_IDS get each clip as CLIP_ID, which makes the NCore
# licence necessary (stages.py HF_REPOS_SOME_INPUTS): give the check one of them, so that it stops before the jobs do.
# RENDERER=omnidreams and sim-auto read NVIDIA scenes with the driver of its checked params, so the check gets both,
# and the renderer, whose guardrail licence it needs (also the default renderer of a route b scene, not exported).
case "$CMD" in
  stage) if [ "$STAGE" = alpasim ] && [ "${RENDERER:-}" = omnidreams ]; then
       OMNI_DRIVER=$(printf '%s' "$PARAMS" | "${PYTHON:-python3}" -I -c 'import json,sys; print(json.load(sys.stdin).get("DRIVER", ""))')
       OMNI_SCENES="${SCENE_IDS:-${SUITE:-preset}}"; [ -z "${NUREC_RUN:-}${SCENE_USDZ:-}${TRANSFER_AUTO_RUN:-}" ] || OMNI_SCENES=""
       RENDERER="$RENDERER" DRIVER="$OMNI_DRIVER" SCENE_IDS="$OMNI_SCENES" pai_launch_check "$CLI launch $STAGE" "$STAGE" \
         || exit 1
     elif [ "$STAGE" = alpasim ] && [ "${RENDERER:-}" = sim-auto ]; then   # with the same defaults as omnidreams
       OMNI_DRIVER=$(printf '%s' "$PARAMS" | "${PYTHON:-python3}" -I -c 'import json,sys; print(json.load(sys.stdin).get("DRIVER", ""))')
       OMNI_SCENES="${SCENE_IDS:-${SUITE:-preset}}"; [ -z "${NUREC_RUN:-}${SCENE_USDZ:-}${TRANSFER_AUTO_RUN:-}" ] || OMNI_SCENES=""
       RENDERER="$RENDERER" DRIVER="$OMNI_DRIVER" SCENE_IDS="$OMNI_SCENES" pai_launch_check "$CLI launch $STAGE" "$STAGE" \
         || exit 1
     else pai_launch_check "$CLI launch $STAGE" "$STAGE" || exit 1; fi ;;
  improve) pai_launch_check "$CLI pipeline improve" nurec,alpasim,alpagym || exit 1 ;;
  *) if [ -n "${CLIPS:-}${CLIP_IDS:-}${SEARCH:-}" ]; then
       # the first of CLIP_IDS; CLIPS and SEARCH leave it unset, which bash 5's set -u refuses in ${CLIP_IDS%% *}
       ids="${CLIP_IDS:-}"
       CLIP_ID="${ids%% *}" pai_launch_check "$CLI pipeline run" transfer || exit 1
     else CLIP_ID="${CLIP:-}" pai_launch_check "$CLI pipeline run" nurec,alpasim || exit 1; fi ;;
esac
# Every start needs its records: any failure refuses the start before StartExecution. A stage's execution name is its
# run ID, which the state machine gives to the runner as RUN_ID.
REG_REGION="${SRC_REGION:-$AWS_REGION}"
REG_BUCKET=$(PAI_REGION="$REG_REGION" pai_get datalake bucket) \
  || die "no PhysicalAiAutoDataLake in $REG_REGION (SRC_REGION, the data lake's region): a start needs its register record ($CLI infra deploy PhysicalAiAutoDataLake): nothing started"
# Cancel the allocated runs that did not start, so that no list waits for them. A failure here only warns: the start's
# own error comes next
unstarted() {   # <reason>
  if [ "$CMD" = stage ]; then
    catalog cancel-unstarted --bucket "$REG_BUCKET" --lake-region "$REG_REGION" --run "$RUNS_DIR/$NAME" --job "$STAGE" \
      --reason "$1" >&2 || echo "WARNING: $RUNS_DIR/$NAME stays allocated: $CLI runs cancel $RUNS_DIR/$NAME closes it" >&2
  else
    catalog cancel-unstarted --bucket "$REG_BUCKET" --lake-region "$REG_REGION" --pipeline-id "$PIPELINE_ID" \
      --reason "$1" >&2 || echo "WARNING: the runs of pipeline $PIPELINE_ID stay allocated: $CLI runs cancel closes each" >&2
  fi
}
if [ "$CMD" != stage ]; then
  OUT=$(printf '%s' "$SFN_INPUT" | catalog pipeline --kind "$KIND" --bucket "$REG_BUCKET" --lake-region "$REG_REGION" \
    --region "$AWS_REGION" --launcher bin/pipeline-run.sh --command "pipeline $CMD" --require-register \
    ${RUN_LABEL:+--label "$RUN_LABEL"}) \
    || die "no pipeline ID (above): nothing started"
  PIPELINE_ID=${OUT%%$'\n'*}; SFN_INPUT=${OUT#*$'\n'}
  [[ "$PIPELINE_ID" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || die "scripts/run_catalog.py gave no pipeline ID: nothing started"
  NAME="$KIND-$PIPELINE_ID"
  echo "pipeline ID: $PIPELINE_ID (the execution $NAME; the child run IDs are in its input)"
fi
if [ "$CMD" = stage ]; then
  # SENV's values replace the caller's
  CAT=(--params-from-env)
  for KV in ${SENV[@]+"${SENV[@]}"}; do CAT+=(--param "$KV"); done
  NAME=$(catalog allocate --bucket "$REG_BUCKET" --lake-region "$REG_REGION" --region "$AWS_REGION" --job "$STAGE" \
    --launcher bin/pipeline-run.sh --command "launch $STAGE" --backend "sfn-$BACKEND" --require-register \
    ${RUN_LABEL:+--label "$RUN_LABEL"} "${CAT[@]}") || die "no run ID (above): nothing started"
  [[ "$NAME" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || die "scripts/run_catalog.py gave no run ID: nothing started"   # RUN_ID_RE of stages.py
  # The same folder as the runner Lambda's _run_uri
  RUN_DIR=$(. scripts/run_paths.sh && pai_run_dir artifacts "$RUNS_DIR" "$NAME") \
    || { unstarted "never started: no run folder"; die "no run folder (above): nothing started"; }
  echo "run ID: $NAME (the execution name)"
  # The preset files go into the run's folder before the start: Validate checks them there
  if [ -n "${PF_LINES:-}" ]; then
    preset_files_put "$BUCKET" "$RUN_DIR" "$NAME" \
      || { unstarted "never started: the preset files were not uploaded"; die "the preset files were not uploaded (above): nothing started"; }
  fi
fi
START_ERR=$(mktemp "${TMPDIR:-/tmp}/pai-start.XXXXXX") || exit 1
if ! ARN=$(aws stepfunctions start-execution --state-machine-arn "$SM" --name "$NAME" --input "$SFN_INPUT" \
    --query executionArn --output text 2>"$START_ERR"); then
  cat "$START_ERR" >&2
  # ORCH=auto, but these credentials have no StartExecution (a desktop deployed without -c orchestration=true).
  # Nothing has started, so continue on direct EC2 with its own run ID.
  if [ "$CMD" = stage ] && [ "${ORCH:-auto}" = auto ] && { [ -z "${BACKEND_SET:-}" ] || [ "$BACKEND_SET" = ec2 ]; } \
      && grep -q 'AccessDenied' "$START_ERR"; then
    rm -f "$START_ERR"
    echo "no states:StartExecution on ${SM##*:} for these credentials: direct EC2 ($CLI launch <stage> --orch ec2;" \
         "the desktop gets it with [tools.desktop] trigger = true and [stages.orchestration] enabled = true in pai.toml, then $CLI infra deploy PhysicalAiAutoDesktop)" >&2
    unstarted "never started: StartExecution was denied, so the launch went on direct EC2 under another run ID"
    exec bin/run-gpu.sh "$STAGE"
  fi
  rm -f "$START_ERR"
  unstarted "never started: StartExecution failed"
  die "start-execution failed"
fi
rm -f "$START_ERR"
echo "started: $ARN"
# The declared lines that callers read (as bin/run-gpu.sh), only after the execution started
[ "$CMD" = stage ] && { echo "RUN_ID=$NAME"; echo "RUN_URI=s3://$BUCKET/$RUN_DIR"; }
echo "follow:  $CLI runs watch $NAME   (status: $CLI pipeline show $NAME, or the Step Functions console)"
[ -n "${EVAL_LIBRARY:-}" ] && [ -n "${CRITERIA_JSON:-}" ] \
  && echo "held out, after it ends: $CLI flywheel verdict $NAME --eval-library $EVAL_LIBRARY (the plan)"
[ "${SUMMARY:-0}" = 1 ] && echo "results after it ends: $CLI pipeline summary $NAME"
[ "$FOLLOW" = 1 ] || exit 0
# Ctrl-C only stops the wait: the execution continues
trap 'echo; echo "stopped following; $ARN keeps running (stop it with: aws stepfunctions stop-execution --execution-arn $ARN)"; [ "${SUMMARY:-0}" = 1 ] && echo "results after it ends: $CLI pipeline summary $NAME"; exit 130' INT
LAST=""; MISSES=0; MAX_MISSES="${FOLLOW_MAX_ERRORS:-10}"
while :; do
  if ST=$(aws stepfunctions describe-execution --execution-arn "$ARN" --query status --output text 2>/dev/null); then
    MISSES=0
  else
    # Too many failed reads in a row (expired credentials, no network) stop the wait only
    ST=UNKNOWN; MISSES=$((MISSES + 1))
    if [ "$MISSES" -ge "$MAX_MISSES" ]; then
      echo "describe-execution failed $MISSES times in a row (credentials / network?); stopped following." >&2
      echo "$ARN may still be running: $CLI pipeline show $ARN" >&2
      [ "${SUMMARY:-0}" = 1 ] && echo "results after it ends: $CLI pipeline summary $NAME" >&2
      exit 3
    fi
  fi
  [ "$ST" != "$LAST" ] && echo "$(date -u +%H:%M:%SZ) $ST"; LAST="$ST"
  [ "$ST" = RUNNING ] || [ "$ST" = UNKNOWN ] || break
  sleep "${FOLLOW_INTERVAL_S:-60}"
done
aws stepfunctions describe-execution --execution-arn "$ARN" --query '{status:status,output:output,error:error,cause:cause}' --output json
trap - INT
[ "${SUMMARY:-0}" = 1 ] && transfer_summary "$ARN"
[ "$ST" = SUCCEEDED ]
