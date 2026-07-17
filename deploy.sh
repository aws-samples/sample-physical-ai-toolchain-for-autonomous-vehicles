#!/usr/bin/env bash
# deploy.sh — IDP monorepo orchestrator.
#
# Wraps `cdk deploy/destroy`, dispatches smoke tests, enforces preconditions.
# Canonical deploy order is load-bearing (see docs/DEPLOY.md §Deploy Order).
#
# Usage:
#   ./deploy.sh deploy  <module>|--all
#   ./deploy.sh destroy <module>|--all [--yes]
#   ./deploy.sh smoke   <module>|--all
#   ./deploy.sh status
# Global flags: --dry-run, --region <r>, --log-dir <dir>
# Destroy flags: --yes, --keep-buckets <glob>  (skip matching retained buckets)
# Exit codes: 0=ok 1=usage 2=precheck 3=cdk 4=smoke
#
# Narrative docs / troubleshooting: see docs/DEPLOY.md (D3).
# Per-module command detail: see modules/<m>/README.md.
# Requires: Bash 4+, aws CLI, cdk CLI, python with idp_constructs installed.

set -euo pipefail
IFS=$'\n\t'

# ---- Constants ----------------------------------------------------------------
readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly DEFAULT_REGION="us-east-2"
# Load-bearing canonical order (oracle §7). destroy --all reverses this.
readonly MODULES=(curate ncore nurec autolabelling transfer alpasim fiftyone)

# Per-module CDK stack id args (from facts sheet).
declare -A STACK_ARGS=(
  [curate]="--all"
  [ncore]="idp-ncore idp-ncore-dashboard"
  [nurec]="idp-nurec-pipeline idp-nurec-dashboard"
  [autolabelling]="idp-autolabelling-serving idp-autolabelling-dashboard"
  [transfer]="idp-transfer idp-transfer-dashboard"
  [alpasim]="idp-alpasim idp-alpasim-dashboard"
  [fiftyone]="idp-fiftyone idp-fiftyone-annotation idp-fiftyone-dashboard"
)

# Per-module upstream SSM params that must exist before deploy (facts sheet "Consumed").
# Publisher module noted after '|' for actionable error messages.
# UPSTREAM_SSM describes the cross-module SSM params each module reads at deploy time
# in the ORCHESTRATED (full-pipeline) path — i.e. `deploy.sh` with no standalone
# context overrides. The precheck verifies these exist before deploying, giving a
# clean "deploy <publisher> first" error instead of a mid-synth/CFN failure.
#
# Note: several modules can also deploy STANDALONE via raw `cdk deploy` with context
# overrides (see each module README's "Standalone Deployment"). Those paths bypass
# `deploy.sh` and this precheck entirely, so overridable deps are still listed here as
# required — this map reflects the orchestrated path, not the standalone one.
declare -A UPSTREAM_SSM=(
  [curate]=""
  [ncore]="/idp/curate/aoss-collection-arn|curate /idp/curate/aoss-endpoint|curate /idp/curate/aoss-index-metadata|curate /idp/curate/aoss-index-ncore|curate /idp/curate/source-bucket|curate"
  [nurec]=""
  [autolabelling]="/idp/ncore/output-bucket|ncore"
  [transfer]=""
  # alpasim (orchestrated): reads nurec + curate outputs for the sync endpoint and the
  # curate AOSS collection ARN for its read policy. Standalone bypasses these via
  # -c alpasim:fallback_usdz_bucket / :cosmos_curate_bucket / :skip_aoss (raw cdk only).
  [alpasim]="/idp/nurec/output-bucket|nurec /idp/curate/output-bucket|curate /idp/curate/aoss-collection-arn|curate"
  # fiftyone (orchestrated): the workstation stack hard-reads a broad set of curate,
  # ncore, nurec, and transfer params at deploy time (buckets + AOSS + SFN ARNs).
  # NOTE: /idp/ncore/replication-role-arn is intentionally NOT listed — it is only
  # read when -c enable_replication_destination is set, so requiring it here would
  # wrongly fail the common (replication-off) deploy.
  [fiftyone]="/idp/curate/aoss-collection-arn|curate /idp/curate/aoss-endpoint|curate /idp/curate/aoss-index-metadata|curate /idp/curate/aoss-index-visual|curate /idp/curate/aoss-index-caption|curate /idp/curate/output-bucket|curate /idp/curate/source-bucket|curate /idp/ncore/output-bucket|ncore /idp/ncore/input-bucket|ncore /idp/ncore/state-machine-arn|ncore /idp/nurec/input-bucket|nurec /idp/nurec/state-machine-arn|nurec /idp/transfer/input-bucket|transfer /idp/transfer/state-machine-arn|transfer"
)

# ---- Per-module extra CDK args ------------------------------------------------
# Some modules need additional CDK context params beyond the standard
# environment/region/account set. Pass them via IDP_<MODULE>_EXTRA_CDK_ARGS:
#
#   export IDP_ALPASIM_EXTRA_CDK_ARGS='-c alpasim:allowed_ip=1.2.3.4/32'
#   export IDP_FIFTYONE_EXTRA_CDK_ARGS='-c ami_ssm_param=/my/custom/ami'
#   export IDP_NCORE_EXTRA_CDK_ARGS='-c remove_outputs_bucket=true'
#
# The variable is word-split and appended to the cdk deploy command.
# User IP is resolved from SSM (/idp/shared/user-ip) during precheck_global
# and injected into all modules that need it (alpasim, fiftyone, autolabelling,
# curate). Override per-module via the env var if needed.

# ---- Globals set by arg parse -------------------------------------------------
DRY_RUN=0
REGION="${AWS_DEFAULT_REGION:-$DEFAULT_REGION}"
LOG_DIR=""
ASSUME_YES=0
KEEP_BUCKETS=""   # glob pattern; matching buckets are skipped during destroy cleanup
SUBCMD=""
TARGET=""

# ---- Logging ------------------------------------------------------------------
_ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

log() {  # log <module> <phase> <msg...>
  local m="$1" phase="$2"; shift 2
  local line="[$(_ts)] [$m] [$phase] $*"
  echo "$line"
  if [[ -n "$LOG_DIR" && "$m" != "-" ]]; then
    mkdir -p "$LOG_DIR"
    echo "$line" >> "$LOG_DIR/$m.log"
  fi
}

die() { echo "ERROR: $*" >&2; exit "${2:-1}"; }

# ---- Arg parsing --------------------------------------------------------------
usage() {
  sed -n '3,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 1
}

parse_args() {
  [[ $# -ge 1 ]] || usage
  SUBCMD="$1"; shift
  case "$SUBCMD" in
    deploy|destroy|smoke|status) ;;
    -h|--help) usage ;;
    *) die "unknown subcommand: $SUBCMD (expected deploy|destroy|smoke|status)" 1 ;;
  esac

  local positional=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dry-run) DRY_RUN=1 ;;
      --region) REGION="${2:?--region requires value}"; shift ;;
      --log-dir) LOG_DIR="${2:?--log-dir requires value}"; shift ;;
      --yes) ASSUME_YES=1 ;;
      --keep-buckets) KEEP_BUCKETS="${2:?--keep-buckets requires a glob pattern}"; shift ;;
      --all) positional+=("--all") ;;
      -*) die "unknown flag: $1" 1 ;;
      *) positional+=("$1") ;;
    esac
    shift
  done

  if [[ "$SUBCMD" != "status" ]]; then
    [[ ${#positional[@]} -eq 1 ]] || die "usage: $SUBCMD <module>|--all" 1
    TARGET="${positional[0]}"
  fi

  # Region defaults to us-east-2; override with --region or AWS_DEFAULT_REGION.
  # No hard-enforce — the platform is region-portable.
  export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" CDK_DEFAULT_REGION="$REGION"

  if [[ -z "$LOG_DIR" ]]; then
    LOG_DIR="$REPO_ROOT/.deploy-logs/$(_ts | tr ':' '-')"
  fi
  mkdir -p "$LOG_DIR"
}

# ---- Module discovery drift check --------------------------------------------
# Compare declared MODULES array vs filesystem modules/*/cdk/app.py — fail fast
# on drift so the load-bearing order can't silently diverge from reality.
check_module_drift() {
  local disk=() m
  for f in "$REPO_ROOT"/modules/*/cdk/app.py; do
    [[ -e "$f" ]] || continue
    m="${f#"$REPO_ROOT"/modules/}"; m="${m%/cdk/app.py}"
    disk+=("$m")
  done
  local declared_sorted disk_sorted
  declared_sorted="$(printf '%s\n' "${MODULES[@]}" | sort)"
  disk_sorted="$(printf '%s\n' "${disk[@]}" | sort)"
  if [[ "$declared_sorted" != "$disk_sorted" ]]; then
    echo "MODULE_ARRAY_DRIFT: declared vs on-disk differ" >&2
    echo "declared: $declared_sorted" >&2
    echo "on-disk:  $disk_sorted" >&2
    exit 2
  fi
}

# ---- Preconditions ------------------------------------------------------------
precheck_global() {
  log - PRECHECK "aws sts get-caller-identity"
  if ! aws sts get-caller-identity >/dev/null 2>&1; then
    echo "PRECHECK_FAIL: AWS credentials missing/expired." >&2
    echo "  Run: source scripts/setup-credentials.sh" >&2
    exit 2
  fi
  log - PRECHECK "cdk --version"
  command -v cdk >/dev/null 2>&1 || { echo "PRECHECK_FAIL: cdk CLI not found" >&2; exit 2; }
  log - PRECHECK "python3 -c 'import idp_constructs'"
  python3 -c 'import idp_constructs' >/dev/null 2>&1 \
    || { echo "PRECHECK_FAIL: idp_constructs not importable (pip install -e shared/idp_constructs)" >&2; exit 2; }
  ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text --region "$REGION" 2>/dev/null)
  export CDK_DEFAULT_ACCOUNT="$ACCOUNT_ID"
  log - PRECHECK "resolved ACCOUNT_ID=$ACCOUNT_ID"

  # Resolve user IP from SSM — used by all modules that need ingress rules.
  # The operator sets this once via: scripts/setup-credentials.sh --user-ip <YOUR_IP>/32
  # or directly: aws ssm put-parameter --name /idp/shared/user-ip --value '<IP>/32' --type String
  USER_IP=$(aws ssm get-parameter --name /idp/shared/user-ip --region "$REGION" --query 'Parameter.Value' --output text 2>/dev/null || true)
  if [[ -z "$USER_IP" ]]; then
    echo "WARNING: /idp/shared/user-ip not set in SSM ($REGION). Modules requiring" >&2
    echo "  ingress rules (alpasim, fiftyone, autolabelling, curate) will fail." >&2
    echo "  Set it: aws ssm put-parameter --name /idp/shared/user-ip --value '<YOUR_IP>/32' --type String --region $REGION" >&2
  else
    log - PRECHECK "resolved USER_IP=$USER_IP from /idp/shared/user-ip"
    # Inject into all modules that need user IP for security group ingress.
    # allowed_cidrs and gateway_ips expect JSON arrays — pass as single-element array.
    local ip_json_array="[\"${USER_IP}\"]"
    export IDP_ALPASIM_EXTRA_CDK_ARGS="${IDP_ALPASIM_EXTRA_CDK_ARGS:-} -c alpasim:allowed_ip=${USER_IP} -c alpasim:gateway_ip=${USER_IP}"
    export IDP_FIFTYONE_EXTRA_CDK_ARGS="${IDP_FIFTYONE_EXTRA_CDK_ARGS:-} -c gateway_cidr=${USER_IP} -c allowed_cidrs=${ip_json_array}"
    export IDP_AUTOLABELLING_EXTRA_CDK_ARGS="${IDP_AUTOLABELLING_EXTRA_CDK_ARGS:-} -c gateway_ips=${ip_json_array}"
    export IDP_CURATE_EXTRA_CDK_ARGS="${IDP_CURATE_EXTRA_CDK_ARGS:-} -c curate:download:gateway_ip=${USER_IP}"
  fi
}

precheck_module_ssm() {  # precheck_module_ssm <module>
  local m="$1" entries="${UPSTREAM_SSM[$1]:-}" entry name publisher
  [[ -n "$entries" ]] || return 0
  for entry in $entries; do
    name="${entry%%|*}"; publisher="${entry##*|}"
    if ! aws ssm get-parameter --name "$name" --region "$REGION" >/dev/null 2>&1; then
      echo "MISSING_UPSTREAM_SSM: $name (deploy $publisher first)" >&2
      exit 2
    fi
  done

  # Module-specific credential checks — fail fast before spending time synthesing CDK.
  case "$m" in
    nurec|curate)
      for param in /idp/credentials/hf-token /idp/credentials/ngc-api-key; do
        if ! aws ssm get-parameter --name "$param" --region "$REGION" >/dev/null 2>&1; then
          echo "PRECHECK_FAIL: $m requires $param in SSM." >&2
          echo "  Run: ./scripts/setup-credentials.sh --hf-token <T> --ngc-api-key <K> ..." >&2
          exit 2
        fi
      done
      ;;
  esac

  # Detect stuck REVIEW_IN_PROGRESS stacks (leftover from a previous rollback).
  # Auto-delete and log; cdk deploy will recreate them cleanly.
  local stack stack_name status
  IFS=' ' read -ra _stacks_chk <<< "${STACK_ARGS[$m]:-}"
  # For modules using --all (curate), dynamically discover stacks from CFN
  if [[ "${_stacks_chk[0]:-}" == "--all" ]]; then
    mapfile -t _stacks_chk < <(aws cloudformation list-stacks --region "$REGION" \
      --stack-status-filter CREATE_COMPLETE UPDATE_COMPLETE ROLLBACK_COMPLETE \
      REVIEW_IN_PROGRESS DELETE_FAILED UPDATE_ROLLBACK_COMPLETE \
      --query "StackSummaries[?starts_with(StackName,'idp-${m}-')].StackName" \
      --output text 2>/dev/null | tr '\t' '\n' | grep -v '^$' || true)
  fi
  for stack in "${_stacks_chk[@]}"; do
    [[ -z "$stack" || "$stack" == "--all" ]] && continue
    status=$(aws cloudformation describe-stacks --stack-name "$stack" \
      --region "$REGION" --query 'Stacks[0].StackStatus' --output text 2>/dev/null || true)
    if [[ "$status" == "REVIEW_IN_PROGRESS" || "$status" == "ROLLBACK_COMPLETE" ]]; then
      log "$m" PRECHECK "Stack $stack is in $status — deleting stale stack before redeploy"
      aws cloudformation delete-stack --stack-name "$stack" --region "$REGION"
      aws cloudformation wait stack-delete-complete --stack-name "$stack" --region "$REGION" 2>/dev/null || true
      log "$m" PRECHECK "Stack $stack deleted — will recreate"
    elif [[ "$status" == "DELETE_FAILED" ]]; then
      log "$m" PRECHECK "Stack $stack is in DELETE_FAILED — force-deleting with --retain-resources"
      # Get logical IDs of resources that couldn't be deleted
      local failed_res
      failed_res=$(aws cloudformation describe-stack-resources --stack-name "$stack" \
        --region "$REGION" \
        --query "StackResources[?ResourceStatus!='DELETE_COMPLETE'].LogicalResourceId" \
        --output text 2>/dev/null || true)
      if [[ -n "$failed_res" ]]; then
        # shellcheck disable=SC2086
        aws cloudformation delete-stack --stack-name "$stack" --region "$REGION" \
          --retain-resources $failed_res 2>&1 || true
      else
        aws cloudformation delete-stack --stack-name "$stack" --region "$REGION" 2>&1 || true
      fi
      aws cloudformation wait stack-delete-complete --stack-name "$stack" --region "$REGION" 2>/dev/null || {
        log "$m" PRECHECK "WARNING: $stack still not deleted — deploy may fail"
      }
      log "$m" PRECHECK "Stack $stack cleared (retained resources may need manual cleanup) — will recreate"
    fi
  done
}

# ---- Execution primitives -----------------------------------------------------
run() {  # run <module> <phase> <cmd...>
  local m="$1" phase="$2"; shift 2
  if [[ "$DRY_RUN" == "1" ]]; then
    log "$m" "$phase" "[DRY-RUN] $*"
    return 0
  fi
  log "$m" "$phase" "exec: $*"
  "$@"
}



# ---- Subcommand: deploy -------------------------------------------------------
deploy_one() {  # deploy_one <module>
  local m="$1"
  [[ -n "${STACK_ARGS[$m]:-}" ]] || die "unknown module: $m" 1
  precheck_module_ssm "$m"

  # Fetch Lambda layer deps (idempotent — skips if already present)
  if [[ "$m" == "curate" ]]; then
    if ! "$REPO_ROOT/scripts/fetch-lambda-deps.sh"; then
      echo "PRECHECK_FAIL: Lambda layer deps install failed. Run: ./scripts/fetch-lambda-deps.sh --help" >&2
      exit 2
    fi
  fi

  local extra_var="IDP_${m^^}_EXTRA_CDK_ARGS"
  local extra="${!extra_var:-}"
  local cdk_dir="$REPO_ROOT/modules/$m/cdk"
  # shellcheck disable=SC2206  # intentional word-split of stack-id list + extras
  # IFS must include space for word-splitting (global IFS is \n\t for safety)
  local cdk_cmd
  IFS=' ' read -ra _stacks <<< "${STACK_ARGS[$m]}"
  IFS=' ' read -ra _extras <<< "$extra"
  cdk_cmd=(cdk deploy "${_stacks[@]}" -c environment=production -c region=$REGION -c account=$ACCOUNT_ID "${_extras[@]}" --require-approval never)

  log "$m" DEPLOY "cd $cdk_dir && ${cdk_cmd[*]}"
  if [[ "$DRY_RUN" == "1" ]]; then
    log "$m" DEPLOY "[DRY-RUN] skipping execution"
    return 0
  fi
  pushd "$cdk_dir" >/dev/null
  rm -f cdk.context.json  # Clear stale synth-time lookups (cross-module SSM params)
  # Capture cdk's REAL exit code (PIPESTATUS[0]), not the pipe's. The CDK CLI
  # can exit non-zero even when every stack reached *_COMPLETE (e.g. advisory
  # notices, an unactionable warning path). So we don't trust the exit code
  # alone: on non-zero we verify the actual CloudFormation stack state and only
  # fail if a target stack is genuinely not in a COMPLETE state.
  "${cdk_cmd[@]}" 2>&1 | tee -a "$LOG_DIR/$m.log"
  local cdk_rc=${PIPESTATUS[0]}
  popd >/dev/null
  if [[ $cdk_rc -ne 0 ]]; then
    if stacks_all_complete "$m" "${_stacks[@]}"; then
      log "$m" DEPLOY "cdk exited $cdk_rc but all target stacks are *_COMPLETE — treating as success"
    else
      log "$m" DEPLOY "cdk deploy failed (exit $cdk_rc) — a target stack is not in a COMPLETE state"
      exit 3
    fi
  fi
  log "$m" DONE "deploy complete"
}

# stacks_all_complete <module> <stack-id...> — true if every target stack is in
# a *_COMPLETE state. Concrete stack ids are checked directly. If only flag args
# are given (e.g. '--all'), we enumerate the module's deployed stacks by the
# 'idp-<module>-' name prefix instead.
stacks_all_complete() {
  local m="$1"; shift
  local -a targets=()
  local s
  for s in "$@"; do
    [[ "$s" == --* ]] && continue
    targets+=("$s")
  done
  if [[ ${#targets[@]} -eq 0 ]]; then
    # flag-only (e.g. --all): discover deployed stacks for this module
    mapfile -t targets < <(aws cloudformation list-stacks --region "$REGION" \
      --query "StackSummaries[?starts_with(StackName,'idp-$m-') && StackStatus!='DELETE_COMPLETE'].StackName" \
      --output text 2>/dev/null | tr '\t' '\n' | sort -u)
    [[ ${#targets[@]} -eq 0 ]] && return 1
  fi
  for s in "${targets[@]}"; do
    local st
    st=$(aws cloudformation describe-stacks --stack-name "$s" --region "$REGION" \
         --query 'Stacks[0].StackStatus' --output text 2>/dev/null) || return 1
    case "$st" in
      CREATE_COMPLETE|UPDATE_COMPLETE|UPDATE_ROLLBACK_COMPLETE) ;;
      *) return 1 ;;
    esac
  done
  return 0
}

cmd_deploy() {
  precheck_global
  check_module_drift
  if [[ "$TARGET" == "--all" ]]; then
    local m rc
    local -a failed_modules=()
    for m in "${MODULES[@]}"; do
      rc=0
      ( deploy_one "$m" ) || rc=$?
      if [[ $rc -ne 0 ]]; then
        log "$m" DEPLOY "FAILED (exit $rc) — continuing with remaining modules"
        failed_modules+=("$m")
      fi
    done
    # Second pass: redeploy curate AOSS to pick up SSM params published by
    # pipeline + enrichment stacks (ingest Lambda role, tag extraction roles).
    # The Custom Resource reads these params at deploy time; on first pass they
    # don't exist yet because AOSS deploys before pipeline/enrichment.
    log "curate" DEPLOY "second-pass: refreshing AOSS data access policy"
    if [[ "$DRY_RUN" != "1" ]]; then
      local extra_var="IDP_CURATE_EXTRA_CDK_ARGS"
      local extra="${!extra_var:-}"
      IFS=' ' read -ra _extras <<< "$extra"
      pushd "$REPO_ROOT/modules/curate/cdk" >/dev/null
      rm -f cdk.context.json
      cdk deploy idp-curate-aoss --exclusively -c environment=production -c region=$REGION -c account=$ACCOUNT_ID "${_extras[@]}" --require-approval never 2>&1 | tee -a "$LOG_DIR/curate-aoss-refresh.log"
      popd >/dev/null
    fi

    # Report any module failures
    if [[ ${#failed_modules[@]} -gt 0 ]]; then
      echo "" >&2
      log "-" SUMMARY "${#failed_modules[@]} module(s) FAILED: ${failed_modules[*]}"
      exit 3
    fi
  else
    deploy_one "$TARGET"
  fi
}

# ---- Subcommand: destroy ------------------------------------------------------

# _empty_retained_buckets <module> — empties idp-<module>-* buckets in the target
# region so cdk destroy doesn't leave orphans (RemovalPolicy.RETAIN buckets).
_empty_retained_buckets() {
  local m="$1"
  local prefix="idp-${m}-"
  local buckets
  # List all buckets matching idp-<module>-* and filter to target region
  mapfile -t buckets < <(
    aws s3api list-buckets --query "Buckets[?starts_with(Name,'${prefix}')].Name" \
      --output text 2>/dev/null | tr '\t' '\n' | grep -v '^None$' | grep -v '^$' || true
  )
  for bucket in "${buckets[@]}"; do
    [[ -z "$bucket" ]] && continue
    # shellcheck disable=SC2053
    if [[ -n "$KEEP_BUCKETS" && "$bucket" == $KEEP_BUCKETS ]]; then
      log "$m" DESTROY "KEEP (matches --keep-buckets '$KEEP_BUCKETS'): $bucket"
      continue
    fi
    local region
    region=$(aws s3api get-bucket-location --bucket "$bucket" \
      --query 'LocationConstraint' --output text 2>/dev/null || echo "unknown")
    # us-east-1 returns 'None' for location — treat it as us-east-1
    [[ "$region" == "None" ]] && region="us-east-1"
    [[ "$region" != "$REGION" ]] && continue
    log "$m" DESTROY "Emptying retained bucket: $bucket"
    _purge_bucket_versions "$bucket"
    aws s3 rm "s3://${bucket}" --recursive --region "$REGION" 2>&1 | tail -1 || true
    log "$m" DESTROY "Deleting retained bucket: $bucket"
    aws s3 rb "s3://${bucket}" --region "$REGION" 2>&1 || \
      log "$m" DESTROY "WARNING: could not delete $bucket (may have versioned objects)"
  done
}

# _purge_bucket_versions <bucket> — deletes ALL object versions AND delete-markers
# from a versioned bucket. `aws s3 rm --recursive` only removes current versions,
# leaving delete-markers/noncurrent versions that block bucket deletion. This is
# the fix for the recurring "BucketNotEmpty ... must delete all versions" failures.
_purge_bucket_versions() {
  local bucket="$1"
  python3 - "$bucket" "$REGION" <<'PY' 2>/dev/null || true
import sys, boto3
bucket, region = sys.argv[1], sys.argv[2]
s3 = boto3.client('s3', region_name=region)
try:
    paginator = s3.get_paginator('list_object_versions')
    for page in paginator.paginate(Bucket=bucket):
        objs = [{'Key': o['Key'], 'VersionId': o['VersionId']}
                for o in page.get('Versions', [])]
        objs += [{'Key': o['Key'], 'VersionId': o['VersionId']}
                 for o in page.get('DeleteMarkers', [])]
        for i in range(0, len(objs), 1000):
            s3.delete_objects(Bucket=bucket, Delete={'Objects': objs[i:i+1000]})
except s3.exceptions.NoSuchBucket:
    pass
except Exception:
    pass
PY
}

destroy_one() {  # destroy_one <module>
  local m="$1"
  [[ -n "${STACK_ARGS[$m]:-}" ]] || die "unknown module: $m" 1
  local cdk_dir="$REPO_ROOT/modules/$m/cdk"
  # shellcheck disable=SC2206
  local cdk_cmd
  IFS=' ' read -ra _stacks <<< "${STACK_ARGS[$m]}"
  # Pass 'destroy' sentinel for context keys that require an IP at synth time.
  # The stacks check for this sentinel and skip SG rule creation (safe for destroy).
  cdk_cmd=(cdk destroy "${_stacks[@]}" -c environment=production -c region=$REGION \
    -c gateway_cidr=destroy -c allowed_cidrs='["destroy"]' \
    -c gateway_ips='["destroy"]' -c curate:download:gateway_ip=203.0.113.1/32 \
    -c alpasim:allowed_ip=203.0.113.1/32 -c alpasim:gateway_ip=203.0.113.1/32 \
    --force)

  log "$m" DESTROY "cd $cdk_dir && ${cdk_cmd[*]}"
  if [[ "$DRY_RUN" == "1" ]]; then
    log "$m" DESTROY "[DRY-RUN] skipping execution"
    return 0
  fi
  # Empty retained S3 buckets BEFORE cdk destroy — otherwise the stacks will
  # succeed but leave orphan buckets that block a future fresh deploy.
  _empty_retained_buckets "$m"
  pushd "$cdk_dir" >/dev/null
  if ! "${cdk_cmd[@]}" 2>&1 | tee -a "$LOG_DIR/$m.log"; then
    popd >/dev/null
    # NON-FATAL: a single module's DELETE_FAILED (e.g. versioned bucket, GuardDuty
    # SG re-injection) must NOT abort a `destroy --all` run and strand the rest.
    # Return non-zero so the caller can track failures, but let the loop continue.
    # teardown.sh Phase 1a/1b/2 mop up any DELETE_FAILED stacks + orphan resources.
    log "$m" DESTROY "WARNING: cdk destroy failed for $m (continuing; teardown will mop up)"
    return 3
  fi
  popd >/dev/null
  # Post-destroy sweep: CDK only destroys the stacks named in STACK_ARGS. Modules
  # that spawn dynamically-named instances (e.g. alpasim's per-scene
  # `idp-alpasim-<name>` + `-dashboard` stacks) leave those behind. Delete any
  # remaining `idp-<module>-*` CFN stacks directly so `destroy --all` is complete.
  _sweep_leftover_stacks "$m"
  log "$m" DONE "destroy complete"
}

# _sweep_leftover_stacks <module> — delete any idp-<module>-* CFN stacks that
# survived `cdk destroy` (dynamically-named instances not in STACK_ARGS).
_sweep_leftover_stacks() {
  local m="$1" leftovers stack
  mapfile -t leftovers < <(aws cloudformation list-stacks --region "$REGION" \
    --stack-status-filter CREATE_COMPLETE UPDATE_COMPLETE ROLLBACK_COMPLETE \
    REVIEW_IN_PROGRESS DELETE_FAILED UPDATE_ROLLBACK_COMPLETE \
    --query "StackSummaries[?starts_with(StackName,'idp-${m}-')].StackName" \
    --output text 2>/dev/null | tr '\t' '\n' | grep -v '^$' || true)
  for stack in "${leftovers[@]}"; do
    [[ -z "$stack" ]] && continue
    log "$m" DESTROY "Sweeping leftover stack: $stack"
    aws cloudformation delete-stack --stack-name "$stack" --region "$REGION" 2>/dev/null || true
    aws cloudformation wait stack-delete-complete --stack-name "$stack" \
      --region "$REGION" 2>/dev/null || \
      log "$m" DESTROY "WARNING: $stack may still be deleting (teardown Phase 1a will retry)"
  done
}

cmd_destroy() {
  precheck_global
  check_module_drift
  if [[ "$TARGET" == "--all" ]]; then
    [[ "$ASSUME_YES" == "1" ]] || die "destroy --all requires --yes" 1
    local i m destroy_failures=0
    for (( i=${#MODULES[@]}-1 ; i>=0 ; i-- )); do
      m="${MODULES[$i]}"
      # Non-fatal: keep going even if one module fails, so `--all` always
      # attempts every module. Track failures and report at the end.
      destroy_one "$m" || destroy_failures=$((destroy_failures+1))
    done
    [[ "$destroy_failures" -gt 0 ]] && \
      log "-" DESTROY "$destroy_failures module(s) reported errors — teardown.sh will mop up DELETE_FAILED stacks + orphans"
  else
    destroy_one "$TARGET"
  fi
}

# ---- Subcommand: smoke --------------------------------------------------------
smoke_one() {  # smoke_one <module>
  local m="$1"
  [[ -n "${STACK_ARGS[$m]:-}" ]] || die "unknown module: $m" 1

  local script="$REPO_ROOT/tests/smoke/modules/$m.sh"
  if [[ ! -f "$script" ]]; then
    log "$m" SMOKE "SMOKE_SCRIPT_MISSING: $script (owned by D5 — tests/smoke/modules/$m.sh)"
    exit 4
  fi
  log "$m" SMOKE "dispatch $script"
  if [[ "$DRY_RUN" == "1" ]]; then
    log "$m" SMOKE "[DRY-RUN] bash $script"
    return 0
  fi
  if ! bash "$script" 2>&1 | tee -a "$LOG_DIR/$m.log"; then
    log "$m" SMOKE "smoke failed"
    exit 4
  fi
  log "$m" DONE "smoke pass"
}

cmd_smoke() {
  precheck_global
  if [[ "$TARGET" == "--all" ]]; then
    local m rc
    for m in "${MODULES[@]}"; do
      rc=0
      ( smoke_one "$m" ) || rc=$?
      [[ $rc -eq 0 || $rc -eq 10 ]] || exit "$rc"
    done
  else
    smoke_one "$TARGET"
  fi
}

# ---- Subcommand: status -------------------------------------------------------
status_one() {  # status_one <module>
  local m="$1" stack_status ssm_count stacks
  stacks="${STACK_ARGS[$m]}"
  # curate uses --all; resolve to concrete stack ids for describe-stacks.
  if [[ "$stacks" == "--all" ]]; then
    stacks="idp-curate-aoss idp-curate-image idp-curate-pipeline idp-curate-enrichment idp-curate-download idp-curate-dashboard"
  fi
  for s in $stacks; do
    stack_status="$(aws cloudformation describe-stacks --stack-name "$s" --region "$REGION" \
      --query 'Stacks[0].StackStatus' --output text 2>/dev/null || echo "NOT_FOUND")"
    printf '  %-40s %s\n' "$s" "$stack_status"
  done
  ssm_count="$(aws ssm get-parameters-by-path --path "/idp/$m/" --recursive --region "$REGION" \
    --query 'length(Parameters)' --output text 2>/dev/null || echo 0)"
  printf '  %-40s %s params under /idp/%s/\n' "(ssm)" "$ssm_count" "$m"
}

cmd_status() {
  precheck_global
  check_module_drift
  local m
  for m in "${MODULES[@]}"; do
    echo "== $m =="
    status_one "$m"
  done
}

# ---- Main ---------------------------------------------------------------------
main() {
  parse_args "$@"
  case "$SUBCMD" in
    deploy)  cmd_deploy ;;
    destroy) cmd_destroy ;;
    smoke)   cmd_smoke ;;
    status)  cmd_status ;;
  esac
}

main "$@"
