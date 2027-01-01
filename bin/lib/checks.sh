# shellcheck shell=bash
# =============================================================================
# checks.sh — shared parts of bin/preflight.sh, bin/setup.sh, bin/status.sh and bin/smoke.sh (source it)
#
# Read-only: only describe, list, get (metadata only) and head, never a secret value (no get-secret-value or
# get-parameter). tests/test_scripts.py checks this rule.
#
# Exit codes: 0 no FAIL and a PASS, 10 all SKIP, 4 a FAIL, 2 no aws CLI, credentials or region, 1 usage.
# It must run on bash 3.2 (the macOS default): no associative arrays, no mapfile.
# =============================================================================
N_PASS=0; N_WARN=0; N_SKIP=0; N_FAIL=0

pass() { N_PASS=$((N_PASS + 1)); printf '  PASS  %s\n' "$*"; }
warn() { N_WARN=$((N_WARN + 1)); printf '  WARN  %s\n' "$*"; }
skip() { N_SKIP=$((N_SKIP + 1)); printf '  SKIP  %s\n' "$*"; }
fail() { N_FAIL=$((N_FAIL + 1)); printf '  FAIL  %s\n' "$*"; }
section() { printf '\n== %s\n' "$*"; }

finish() {
  printf '\nSummary: %d pass, %d warn, %d skip, %d fail\n' "$N_PASS" "$N_WARN" "$N_SKIP" "$N_FAIL"
  [ "$N_FAIL" -gt 0 ] && exit 4
  [ "$N_PASS" -eq 0 ] && exit 10
  exit 0
}

precondition() { echo "ERROR: $*" >&2; exit 2; }

# Sets CALLER_ARN, or stops with exit 2.
require_aws() {
  command -v aws >/dev/null 2>&1 || precondition "aws CLI not found (install AWS CLI v2)"
  CALLER_ARN=$(aws sts get-caller-identity --query Arn --output text 2>/dev/null) \
    || precondition "no valid AWS credentials (aws sts get-caller-identity failed)"
}

# REGION: the GPU stacks. SRC_REGION: the data lake. Not contract.sh: it uses get-parameter.
. "$(dirname "${BASH_SOURCE[0]}")/region.sh"
resolve_regions() {
  REGION=$(pai_region)
  [ -n "$REGION" ] || precondition "no region: set REGION=... or AWS_REGION / AWS_DEFAULT_REGION"
  SRC_REGION="${SRC_REGION:-$REGION}"
}

# NONE if the stack does not exist, ERROR if the API fails: a missing permission is not "not deployed".
stack_status() {   # <region> <stack>
  local out rc err
  err=$(mktemp "${TMPDIR:-/tmp}/pai-check.XXXXXX")
  # stderr is read only after a failure, so a CLI warning cannot break the status string.
  out=$(aws cloudformation describe-stacks --region "$1" --stack-name "$2" \
    --query 'Stacks[0].StackStatus' --output text 2>"$err"); rc=$?
  if [ $rc -eq 0 ]; then echo "$out"
  elif grep -q "does not exist" "$err"; then echo NONE
  else echo ERROR
  fi
  rm -f "$err"
}

stack_output() {   # <region> <stack> <OutputKey>
  aws cloudformation describe-stacks --region "$1" --stack-name "$2" \
    --query "Stacks[0].Outputs[?OutputKey=='$3'].OutputValue|[0]" --output text 2>/dev/null
}

# By prefix and type, not list order: LineageGraph* also matches the Neptune instance.
stack_resource() {   # <region> <stack> <LogicalIdPrefix> <ResourceType>
  aws cloudformation describe-stack-resources --region "$1" --stack-name "$2" \
    --query "StackResources[?starts_with(LogicalResourceId,'$3') && ResourceType=='$4'].PhysicalResourceId|[0]" \
    --output text 2>/dev/null
}

# Returns 0 if the stack is usable.
report_stack() {   # <region> <stack> [missing-level: warn|skip|fail]
  local st missing="${3:-skip}"
  st=$(stack_status "$1" "$2")
  case "$st" in
    CREATE_COMPLETE|UPDATE_COMPLETE|UPDATE_ROLLBACK_COMPLETE|IMPORT_COMPLETE|UPDATE_COMPLETE_CLEANUP_IN_PROGRESS)
      # CLEANUP_IN_PROGRESS: the update is done and only old resources go (smoke can run).
      if [ "$st" = UPDATE_ROLLBACK_COMPLETE ]; then warn "$2 ($1): $st — the last update rolled back"
      else pass "$2 ($1): $st"; fi
      return 0 ;;
    NONE) "$missing" "$2 ($1): not deployed"; return 1 ;;
    ERROR) fail "$2 ($1): describe-stacks failed (permissions or region?)"; return 1 ;;
    *_IN_PROGRESS) warn "$2 ($1): $st"; return 1 ;;
    *) fail "$2 ($1): $st"; return 1 ;;
  esac
}

# The type, not the value. Empty if missing, ERROR if the API fails.
param_exists() {   # <region> <name>
  local t
  t=$(aws ssm describe-parameters --region "$1" --parameter-filters "Key=Name,Values=$2" \
    --query 'Parameters[0].Type' --output text 2>/dev/null) || { echo ERROR; return; }
  [ "$t" = None ] || echo "$t"
}

# An API failure counts as missing.
param_present() {   # <region> <name>
  local t
  t=$(param_exists "$1" "$2"); [ -n "$t" ] && [ "$t" != ERROR ]
}

# A missing contract key is a WARN: a deploy of the stack adds it.
contract_ok() {   # <region> <component> <label> <key>...
  local r="$1" c="$2" label="$3" k names miss=""
  shift 3
  # One call: the CLI pages the results.
  names=$(aws ssm describe-parameters --region "$r" \
    --parameter-filters "Key=Path,Option=OneLevel,Values=/pai-auto/$c" "Key=Type,Values=String" \
    --query 'Parameters[].Name' --output text 2>/dev/null) \
    || { warn "$label: describe-parameters on /pai-auto/$c failed (permissions?) — SSM contract not checked"; return; }
  names=" $(printf '%s' "$names" | tr '\t\n' '  ') "
  for k in "$@"; do
    case "$names" in *" /pai-auto/$c/$k "*) ;; *) miss="$miss $k" ;; esac
  done
  if [ -z "$miss" ]; then pass "$label: SSM contract /pai-auto/$c/* ($# keys)"
  else warn "$label: SSM contract missing under /pai-auto/$c/:$miss — deploy the stack again (the scripts read these keys)"; fi
}

# Fact lines for bin/lib/checklist.py (its module doc)
facts_stacks() {   # <region>
  local out
  if out=$(aws cloudformation list-stacks --region "$1" \
             --query "StackSummaries[?StackStatus!='DELETE_COMPLETE'].[StackName,StackStatus]" --output text 2>/dev/null); then
    awk -v r="$1" -F'\t' 'NF >= 2 && $1 != "None" {print "stack\t" r "\t" $1 "\t" $2}' <<<"$out"
  else
    printf 'stack\t%s\t*\tERROR\n' "$1"
  fi
}
facts_params() {   # <region>
  local out
  if out=$(aws ssm describe-parameters --region "$1" \
             --parameter-filters "Key=Path,Option=Recursive,Values=/pai-auto" \
             --query 'Parameters[].Name' --output text 2>/dev/null); then
    tr '\t' '\n' <<<"$out" | awk -v r="$1" 'NF && $1 != "None" {print "param\t" r "\t" $1}'
  else
    printf 'param\t%s\t*\n' "$1"
  fi
}

# The data-lake fill facts. A read that fails gives no line (docs/design/cache-fill.md D12).
facts_lake_fill() {   # <region> <data lake bucket, or empty> <CaptionJobDef of PhysicalAiAutoIngest (stack_resource)>
  local r="$1" b="$2" jd="$3" out k err img ref st
  if [ -n "$b" ] && [ "$b" != None ]; then
    if out=$(aws s3api list-objects-v2 --region "$r" --bucket "$b" --prefix cache-fill/markers/ \
               --query 'Contents[].Key' --output text 2>/dev/null); then
      printf 'object\tlake\tcache-fill/markers/\t1\n'
      [ "$out" = None ] || tr '\t' '\n' <<<"$out" | awk 'NF {print "lakemarker\t" $0}'
    fi
    for k in $("${PYTHON:-python3}" -I bin/lib/checklist.py lake-tars 2>/dev/null); do
      if err=$(aws s3api head-object --region "$r" --bucket "$b" --key "$k" 2>&1 >/dev/null); then
        printf 'object\tlake\t%s\t1\n' "$k"
      else
        case "$err" in *"(404)"*|*"Not Found"*|*NoSuchKey*) printf 'object\tlake\t%s\t0\n' "$k" ;; esac
      fi
    done
  fi
  case "$jd" in
    "") return 0 ;;
    None) printf 'captionimage\t-\tnone\n'; return 0 ;;
  esac
  img=$(aws batch describe-job-definitions --region "$r" --job-definitions "$jd" \
          --query 'jobDefinitions[0].containerProperties.image' --output text 2>/dev/null) || return 0
  case "$img" in
    ""|None) return 0 ;;
    *.dkr.ecr."$r".*/*:*) ;;
    *) printf 'captionimage\t%s\tother\n' "$img"; return 0 ;;
  esac
  ref=${img#*/}   # <repository>:<tag>
  if err=$(aws ecr describe-images --region "$r" --repository-name "${ref%:*}" --image-ids "imageTag=${ref##*:}" \
             --query 'imageDetails[0].imageTags' --output text 2>&1 >/dev/null); then
    st=present
  else
    case "$err" in
      *ImageNotFoundException*) st=missing ;;
      *RepositoryNotFoundException*) st=norepo ;;
      *) st=unknown ;;
    esac
  fi
  printf 'captionimage\t%s\t%s\n' "$img" "$st"
}

# The ECR replication facts. No line when the read fails.
facts_registry() {   # <region>
  local out
  # shellcheck disable=SC2016   # the backticks are JMESPath literals
  out=$(aws ecr describe-registry --region "$1" --output text --query \
    'replicationConfiguration.rules[].[join(`,`, destinations[].region), join(`,`, repositoryFilters[].filter || `[]`)]' \
    2>/dev/null) || return 0
  case "$out" in ""|None) printf 'replication\t-\n'; return 0 ;; esac
  awk -F'\t' 'NF {print "replication\t" $1 "\t" $2}' <<<"$out"
}

# Feed it the checklist.py lines by process substitution: after a pipe the loop runs in a subshell and loses the
# counts. Returns 1 if there is no line.
checklist_lines() {
  local level msg n=0
  while IFS=$'\t' read -r level msg; do
    n=$((n + 1))
    case "$level" in
      SECTION) section "$msg" ;; PASS) pass "$msg" ;; WARN) warn "$msg" ;; SKIP) skip "$msg" ;; FAIL) fail "$msg" ;;
      *) printf '        %s\n' "$msg" ;;
    esac
  done
  [ "$n" -gt 0 ]
}

# The words without duplicates (REGIONS="$REGION $SRC_REGION")
uniq_words() {
  local w out=""
  for w in "$@"; do case " $out " in *" $w "*) ;; *) out="$out $w" ;; esac; done
  echo "${out# }"
}

# A WARN when a live component version is not approved (flywheel registry check). No Spec: no line.
flywheel_check() {   # <region> <artifacts-bucket>
  local out rc
  [ -n "$2" ] && [ "$2" != None ] && [ -f scripts/flywheel/registry.py ] || return 0
  out=$("${PYTHON:-python3}" -I scripts/flywheel/registry.py check "$2" "$1" 2>/dev/null)
  rc=$?
  [ "$rc" -eq 10 ] && return 0
  section "Flywheel registry ($1)"
  case "$rc" in
    0) pass "$out" ;;
    *) warn "${out:-flywheel registry: not read (scripts/flywheel/registry.py exit $rc)}" ;;
  esac
}
