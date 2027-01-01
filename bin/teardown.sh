#!/bin/bash
# =============================================================================
# teardown.sh — removes all stacks of one region and, if asked, the retained resources, in the order of
# docs/teardown.md
#
# The default is a DRY-RUN: it calls only read APIs and prints the actions. It deletes only with --execute.
#
#   bin/teardown.sh [--region R] [--execute] [--keep-data] [--confirm-region R] [--yes]
#   infra teardown [--region R] [--keep-data] [--confirm-region R] [--yes]   # --yes gives --execute
#
# --execute asks for a confirmation on a terminal. Without --keep-data it deletes the drives too, so you type a sentence
# with the account, the region and the date, and no option takes its place. With --keep-data you type the region name,
# or give it as --confirm-region R (R must be the region of the teardown) or skip it with --yes, so that it runs
# without a terminal.
#
# Order (teardown.md §0 to §7):
#   0. List: the deployed stacks, the running instances, the queued and running Batch jobs.
#   1. Stop running work: cancel or terminate the jobs in the queues with a Project tag, and terminate the instances
#      with a Project tag.
#   2. Copy results: not automatic (--keep-data keeps the retained resources).
#   3. First the stacks with out-of-band resources: PhysicalAiAutoHyperPod,
#      PhysicalAiAutoSearchRuntime (its ENIs stay for up to 8 hours), PhysicalAiAutoSearch, PhysicalAiAutoLineage (tables that remain
#      make the delete of the table bucket fail), PhysicalAiAutoLakeCacheFill (its builds write to the data lake and to
#      the caption image's repository of PhysicalAiAutoIngest).
#   4. GPU side: the GPU stacks (in the order of STACK_ORDER_GPU in this script) -> PhysicalAiAutoBase.
#   5. Ingest side: PhysicalAiAutoIngest; the storage stacks PhysicalAiAutoArtifacts and PhysicalAiAutoDataLake (with
#      --keep-data they stay deployed, with their buckets, keys and SSM contract); the region's network
#      PhysicalAiAutoNetwork (none in attach mode). The
#      endpoints and security groups that GuardDuty creates in the VPC are outside CloudFormation and block the VPC
#      delete, so the script deletes them first.
#   6. Retained resources (RETAIN buckets, KMS keys and log groups, desktop AMIs, SSM parameters): --keep-data keeps
#      them (the storage stacks hold the buckets and keys). Else the script empties and deletes them, and deletes the
#      S3 Metadata tables of each deleted bucket (namespace b_<bucket> in the AWS managed table bucket aws-s3: a bucket
#      of the same name cannot get a configuration while they exist) (a KMS key is scheduled for deletion in 7 days, after the
#      buckets are deleted).
#      The Secrets Manager secrets of the HF token and the NGC key are scheduled for deletion with
#      PhysicalAiAutoBase, LakeHfToken with PhysicalAiAutoLakeCacheFill.
#   7. Verify: running instances, NAT. With --keep-data, it prints the plan line that deploys the
#      other stacks again on the kept storage stacks (infra deploy).
#
# It never deletes CDKToolkit (cdk bootstrap). If you deployed to many regions, run it once per region.
# --execute first checks the pinned CDK CLI of the checkout (bin/lib/cdk.sh: npx installs nothing), so that a
# teardown that cannot run cdk destroy stops before it changes anything.
# Exit codes: 0 = done (also a dry run) 1 = argument or precondition error 3 = some steps failed
# =============================================================================
set -uo pipefail
. "$(dirname "$0")/lib/contract.sh"   # pai_region
. "$(dirname "$0")/lib/cli.sh"        # pai_cli
. "$(dirname "$0")/lib/cost-tags.sh"  # PAI_PROJECT, the Project tag
. "$(dirname "$0")/lib/cdk.sh"        # pai_cdk_check

REGION=$(pai_region)   # --region overrides it
EXECUTE=0; KEEP_DATA=0; YES=0; CONFIRM_REGION=""
usage() { sed -n '2,/^# Exit codes/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --region) REGION="${2:?--region needs a value}"; shift 2 ;;
    --execute) EXECUTE=1; shift ;;
    --dry-run) EXECUTE=0; shift ;;
    --keep-data) KEEP_DATA=1; shift ;;
    --confirm-region) CONFIRM_REGION="${2:?--confirm-region needs a value}"; shift 2 ;;
    --yes) YES=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 1 ;;
  esac
done
[ -n "$REGION" ] || { echo "ERROR: no region (REGION= / --region)" >&2; exit 1; }
[ -z "$CONFIRM_REGION" ] || [ "$CONFIRM_REGION" = "$REGION" ] || {
  echo "ERROR: --confirm-region $CONFIRM_REGION is not the region of this teardown ($REGION): nothing was changed" >&2
  exit 1
}
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
# The plan refuses --confirm-region too, so that its start line is one that starts
if [ "$KEEP_DATA" = 0 ] && { [ "$EXECUTE" = 1 ] || [ -n "$CONFIRM_REGION" ]; }; then
  [ -z "$CONFIRM_REGION" ] && [ "$YES" = 0 ] && [ -t 0 ] || {
    echo "ERROR: this teardown deletes the data, so it asks you to type a confirmation: start it in your own terminal," \
      "without --confirm-region, or keep the data with --keep-data. Nothing was changed" >&2
    exit 1
  }
fi
cd "$(dirname "$0")/.." || exit 1
[ "$EXECUTE" = 0 ] || pai_cdk_check || exit 1

FAILED=0
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
# Continue after a failed delete (exit code 3 at the end).
warn() { echo "WARNING: $*" >&2; FAILED=1; }
# Every command that changes something goes through run (a dry run only prints it).
run() {
  if [ "$EXECUTE" = 1 ]; then "$@" || { warn "failed: $*"; return 1; }
  else echo "  [dry-run] $*"; fi
}
PROJECTS="$PAI_PROJECT"
# Every gated stack's -c, so that every stack can synth. -c gpuRegions=$REGION maps the stack IDs to this region only:
# a teardown of a second GPU region keeps the primary region's stacks. app.py refuses -c lakeCacheFill=false while a
# caption path runs, and -c hyperpod=true turns the HyperPod captions on when pai.toml sets [stages.hyperpod] lake or
# lake_bucket.
CDK_FLAGS=(-c search=true -c lineage=true -c hyperpod=true -c cacheFill=true -c orchestration=true
           -c curate=true -c autolabel=true -c annotationRender=true -c autolabelTrain=true -c transferMultiview=true -c cosmos3=true
           -c alpamayoExport=true -c rolloutJudge=true -c orchestrationHyperPod=true -c tracking=true -c scenario=true
           -c lakeCacheFill=true -c "gpuRegions=$REGION")

ACCOUNT=$(aws sts get-caller-identity --query Account --output text 2>/dev/null) \
  || { echo "ERROR: no AWS credentials" >&2; exit 1; }
MODE=$([ "$EXECUTE" = 1 ] && echo EXECUTE || echo DRY-RUN)
echo "teardown region=$REGION mode=$MODE keep-data=$KEEP_DATA"

# --- 0. List -----------------------------------------------------------------
STACK_ORDER_FIRST="PhysicalAiAutoHyperPod PhysicalAiAutoSearchRuntime PhysicalAiAutoSearch PhysicalAiAutoLineage PhysicalAiAutoLakeCacheFill"
STACK_ORDER_GPU="PhysicalAiAutoTracking PhysicalAiAutoScenario PhysicalAiAutoOps PhysicalAiAutoOrchestration PhysicalAiAutoCacheFill PhysicalAiAutoDesktop PhysicalAiAutoGpuBatch PhysicalAiAutoCurate PhysicalAiAutoAutolabel PhysicalAiAutoAnnotation PhysicalAiAutoAutolabelTrain PhysicalAiAutoTransferMultiview PhysicalAiAutoCosmos3 PhysicalAiAutoAlpamayoExport PhysicalAiAutoRolloutJudge PhysicalAiAutoTransfer PhysicalAiAutoNuRec PhysicalAiAutoAlpamayo PhysicalAiAutoAlpaSim"
STACK_ORDER_LAST="PhysicalAiAutoBase PhysicalAiAutoQuery PhysicalAiAutoIngest PhysicalAiAutoArtifacts PhysicalAiAutoDataLake PhysicalAiAutoNetwork"
# A failed list is not "no stacks": stop.
DEPLOYED=$(aws cloudformation list-stacks --query \
  "StackSummaries[?StackStatus!='DELETE_COMPLETE'].StackName" --output text) \
  || { echo "ERROR: cannot list CloudFormation stacks in $REGION" >&2; exit 1; }
DEPLOYED=$(echo "$DEPLOYED" | tr '\t' '\n')
# exists / gone (only on a confirmed "does not exist") / error
stack_state() {
  local out
  if out=$(aws cloudformation describe-stacks --stack-name "$1" --query 'Stacks[0].StackStatus' --output text 2>&1); then
    [ "$out" = DELETE_COMPLETE ] && echo gone || echo exists
  elif [[ "$out" == *"does not exist"* ]]; then echo gone
  else echo error; fi
}
# A here-string, not echo | grep -q: under pipefail, echo takes SIGPIPE when grep exits at the first match.
has() { grep -qx -- "$1" <<<"$DEPLOYED"; }
# Only if it exists: its synth works only in a region with AgentCore Runtime V2
has PhysicalAiAutoSearchRuntime && CDK_FLAGS+=(-c searchRuntime=true)
# So that destroy sees the fill stack also when pai.toml turned the captions off
has PhysicalAiAutoLakeCacheFill && CDK_FLAGS+=(-c autoCaption=true)
PRESENT=""
for s in $STACK_ORDER_FIRST $STACK_ORDER_GPU $STACK_ORDER_LAST; do has "$s" && PRESENT="$PRESENT $s"; done
echo "stacks:${PRESENT:- (none)}"

# A list that cannot be read stops the teardown: it could miss a GPU instance, or a retained bucket and delete its key.
inv_fail() { echo "ERROR: cannot read $1 in $REGION — nothing was changed" >&2; exit 1; }
INSTANCES=$(aws ec2 describe-instances --filters "Name=tag:Project,Values=${PROJECTS// /,}" \
  "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query "Reservations[].Instances[].InstanceId" --output text) || inv_fail "EC2 instances"
echo "instances: ${INSTANCES:-none}"

QJSON=$(aws batch describe-job-queues --output json) || inv_fail "Batch job queues"
QUEUES=$(echo "$QJSON" | python3 -c '
import json, sys
p = sys.argv[1].split()
for q in json.load(sys.stdin).get("jobQueues", []):
    if q.get("tags", {}).get("Project") in p:
        print(q["jobQueueArn"])' "$PROJECTS") || inv_fail "Batch job queues"
list_jobs() {   # JOBS=(<id>:<status> …)
  JOBS=()
  local q st J j
  for q in $QUEUES; do
    for st in SUBMITTED PENDING RUNNABLE STARTING RUNNING; do
      J=$(aws batch list-jobs --job-queue "$q" --job-status "$st" --query 'jobSummaryList[].jobId' --output text) \
        || inv_fail "Batch jobs in $q"
      for j in $J; do JOBS+=("$j:$st"); done
    done
  done
}
list_jobs
echo "batch jobs: ${JOBS[*]:-none}"
# Running executions start GPU work again, so they stop first (RunnerCleanup terminates their instances). Only this
# stack's names: a prefix match would also stop another workload's executions in the same account.
SFN_NAMES="pai-auto-loop pai-auto-transfer pai-auto-improve-loop pai-auto-alpasim-library pai-auto-flywheel-outer"
for st in transfer transfer-mv nurec nurec-render nurec-serve alpasim alpagym alpasim-env curate autolabel annotation autolabel-train cosmos3 cosmos3-wsm cosmos3-auto cosmos3-caption cosmos3-transfer alpamayo-export rollout-judge; do SFN_NAMES="$SFN_NAMES pai-auto-stage-$st"; done
SFN=""
if has PhysicalAiAutoOrchestration; then
  SFN_Q=$(printf "name=='%s' || " $SFN_NAMES); SFN_Q="${SFN_Q% || }"
  SFN=$(aws stepfunctions list-state-machines --query "stateMachines[?$SFN_Q].stateMachineArn" --output text) \
    || inv_fail "Step Functions state machines"
fi
# The data lake machines resubmit after a capacity cancel too (their names only)
LAKE_SFN=""
has PhysicalAiAutoIngest && LAKE_SFN="pai-auto-caption pai-auto-anonymise"
has PhysicalAiAutoSearch && LAKE_SFN="$LAKE_SFN pai-auto-embed"
if [ -n "$LAKE_SFN" ]; then
  SFN_Q=$(printf "name=='%s' || " $LAKE_SFN); SFN_Q="${SFN_Q% || }"
  L=$(aws stepfunctions list-state-machines --query "stateMachines[?$SFN_Q].stateMachineArn" --output text) \
    || inv_fail "Step Functions state machines"
  SFN="$SFN $L"
fi
EXECS=()
for sm in $SFN; do
  E=$(aws stepfunctions list-executions --state-machine-arn "$sm" --status-filter RUNNING \
    --query 'executions[].executionArn' --output text) || inv_fail "executions of ${sm##*:}"
  for e in $E; do EXECS+=("$e"); done
done
echo "step functions executions: ${EXECS[*]:-none}"
BUILDS=""
FILL_PROJECTS=""
has PhysicalAiAutoCacheFill && FILL_PROJECTS="pai-auto-cache-fill"
has PhysicalAiAutoLakeCacheFill && FILL_PROJECTS="$FILL_PROJECTS pai-auto-lake-cache-fill"
for P in $FILL_PROJECTS; do
  IDS=$(aws codebuild list-builds-for-project --project-name "$P" --query 'ids[:20]' --output text) \
    || inv_fail "CodeBuild builds of $P"
  if [ -n "$IDS" ] && [ "$IDS" != None ]; then
    # shellcheck disable=SC2086
    B=$(aws codebuild batch-get-builds --ids $IDS --query "builds[?buildStatus=='IN_PROGRESS'].id" --output text) \
      || inv_fail "CodeBuild build status"
    [ -z "$B" ] || BUILDS="${BUILDS:+$BUILDS }$B"
  fi
done
echo "cache-fill builds: ${BUILDS:-none}"

# Before destroy: after it, the stack cannot give its retained resources.
RETAINED=$(mktemp); trap 'rm -f "$RETAINED"' EXIT
for s in $PRESENT; do
  TPL=$(aws cloudformation get-template --stack-name "$s" --query TemplateBody --output json) \
    || inv_fail "the template of $s"
  LIDS=$(echo "$TPL" | python3 -c '
import json, sys
body = json.load(sys.stdin)
if isinstance(body, str):
    body = json.loads(body)
for lid, r in body.get("Resources", {}).items():
    if r.get("DeletionPolicy") in ("Retain", "RetainExceptOnCreate"):
        print(lid, r["Type"])') || inv_fail "the template of $s"
  while read -r lid typ; do
    [ -n "$lid" ] || continue
    if ! pid=$(aws cloudformation describe-stack-resource --stack-name "$s" --logical-resource-id "$lid" \
        --query StackResourceDetail.PhysicalResourceId --output text 2>&1); then
      # Skip only a resource confirmed as not created (a rolled-back stack)
      [[ "$pid" == *"does not exist"* ]] && continue
      echo "$pid" >&2; inv_fail "resource $lid of $s"
    fi
    [ -n "$pid" ] && [ "$pid" != None ] || inv_fail "the physical ID of $lid in $s"
    echo "$typ $pid $s" >> "$RETAINED"
  done <<< "$LIDS"
done
echo "retained after destroy:"; sed 's/^/  /' "$RETAINED"; [ -s "$RETAINED" ] || echo "  (none)"

if [ "$EXECUTE" = 1 ] && [ "$YES" != 1 ]; then
  [ -n "$CONFIRM_REGION" ] || [ -t 0 ] || {
    echo "ERROR: not a terminal: type the region in a terminal, or pass --confirm-region $REGION to $(pai_cli) infra teardown" >&2
    exit 1
  }
  echo
  echo "This DESTROYS the stacks above in $REGION of account $ACCOUNT$([ "$KEEP_DATA" = 1 ] && echo ' (data kept)' || echo ' AND DELETES the retained data (buckets, keys, logs, AMIs)')."
  if [ "$KEEP_DATA" = 0 ]; then
    SENTENCE="I confirm that this deletes all the infrastructure and data of this sample in account $ACCOUNT and region $REGION on $(date +%F)"
    echo "Every drive, clip, run and model in the buckets above is lost, and nobody can restore it."
    echo "To continue, type this sentence. Anything else stops:"
    echo "  $SENTENCE"
    read -r ans || ans=""
    [ "$ans" = "$SENTENCE" ] || { echo "aborted: nothing was changed"; exit 1; }
  elif [ -n "$CONFIRM_REGION" ]; then
    echo "Region confirmed on the command line (--confirm-region $CONFIRM_REGION)."
  else
    echo "Type the region name ($REGION) to continue, anything else to stop:"  # a whole line: a pipe shows it at once
    read -r ans || ans=""
    [ "$ans" = "$REGION" ] || { echo "aborted: nothing was changed"; exit 1; }
  fi
fi

# --- 1. Stop running work -----------------------------------------------------
log "1. stop running work"
# State machines and builds first: else a job submitted after the list stays.
for e in ${EXECS[@]+"${EXECS[@]}"}; do
  run aws stepfunctions stop-execution --execution-arn "$e" --cause teardown --query stopDate --output text
done
for b in $BUILDS; do
  run aws codebuild stop-build --id "$b" --query build.buildStatus --output text
done
if [ "$EXECUTE" = 1 ] && [ ${#EXECS[@]} -gt 0 ]; then
  sleep 15; list_jobs   # also gets the jobs that a stopped execution submitted just before
  echo "batch jobs after stopping executions: ${JOBS[*]:-none}"
fi
for js in ${JOBS[@]+"${JOBS[@]}"}; do
  j="${js%%:*}"; st="${js##*:}"
  case "$st" in
    STARTING|RUNNING) run aws batch terminate-job --job-id "$j" --reason teardown ;;
    *) run aws batch cancel-job --job-id "$j" --reason teardown ;;
  esac
done
if [ -n "$INSTANCES" ]; then
  # shellcheck disable=SC2086
  run aws ec2 terminate-instances --instance-ids $INSTANCES --query 'TerminatingInstances[].InstanceId' --output text
  # A desktop deletes its per-instance secrets at each stop, but a stop can be cut off.
  for i in $INSTANCES; do
    for k in $PAI_DESKTOP_SECRET_KEYS; do   # bin/lib/contract.sh
      if [ "$EXECUTE" = 1 ]; then aws ssm delete-parameter --name "/pai-auto/desktop/$i/$k" 2>/dev/null || true
      else echo "  [dry-run] aws ssm delete-parameter --name /pai-auto/desktop/$i/$k (if it exists)"; fi
    done
  done
  [ "$EXECUTE" = 1 ] && { aws ec2 wait instance-terminated --instance-ids $INSTANCES 2>/dev/null || warn "instances not terminated yet"; }
fi
log "2. results are not copied automatically — see docs/teardown.md §2 (use --keep-data to keep the buckets)"

# --exclusively: else cdk destroy also deletes the dependent stacks, also one kept on purpose (Lineage, --keep-data).
destroy() {   # $@ = stack names (pass only stacks that exist)
  [ $# -gt 0 ] || return 0
  run npx cdk destroy "$@" --exclusively --force "${CDK_FLAGS[@]}"
}
KEPT=""; LEFT_STACKS=""   # stacks kept on purpose / stacks left at the end
# Prints the stacks ($2…) that depend on stack $1 and still exist. In a dry run, only the stacks marked as kept.
blockers() {
  local s out=""
  for s in "${@:2}"; do
    if [ "$EXECUTE" = 1 ]; then
      [ "$(stack_state "$s")" = gone ] || out="$out $s"   # a state that cannot be read counts as still present
    else
      case " $KEPT " in *" $s "*) out="$out $s" ;; esac
    fi
  done
  echo "${out# }"
}

# --- 3. Stacks with out-of-band resources ----------------------------------------
log "3. stacks with out-of-band resources"
has PhysicalAiAutoHyperPod && destroy PhysicalAiAutoHyperPod
# It reads PhysicalAiAutoSearch's contract, so it goes first. Its ENIs stay up to 8 hours: a DependencyViolation of
# SearchRuntimeSg means run again later (docs/teardown.md).
has PhysicalAiAutoSearchRuntime && destroy PhysicalAiAutoSearchRuntime
has PhysicalAiAutoSearch && destroy PhysicalAiAutoSearch
if has PhysicalAiAutoLineage; then
  TB=$(aws cloudformation describe-stack-resources --stack-name PhysicalAiAutoLineage \
    --query "StackResources[?ResourceType=='AWS::S3Tables::TableBucket'].PhysicalResourceId|[0]" --output text 2>/dev/null)
  if [ -n "$TB" ] && [ "$TB" != None ]; then
    TABLES=$(aws s3tables list-tables --table-bucket-arn "$TB" --query 'tables[].[namespace[0],name]' --output text 2>/dev/null)
    if [ -n "$TABLES" ] && [ "$KEEP_DATA" = 1 ]; then
      warn "PhysicalAiAutoLineage kept: its table bucket has tables (--keep-data). Export them and delete the" \
        "tables (docs/teardown.md §3), then run again with --keep-data"
      KEPT="$KEPT PhysicalAiAutoLineage"
    else
      while read -r ns name; do
        [ -n "$name" ] && run aws s3tables delete-table --table-bucket-arn "$TB" --namespace "$ns" --name "$name"
      done <<< "$TABLES"
      # Every namespace, also one emptied by hand: a table bucket that holds a namespace cannot be deleted
      for ns in $(aws s3tables list-namespaces --table-bucket-arn "$TB" --query 'namespaces[].namespace[0]' \
        --output text 2>/dev/null); do
        run aws s3tables delete-namespace --table-bucket-arn "$TB" --namespace "$ns"
      done
      destroy PhysicalAiAutoLineage
    fi
  else
    destroy PhysicalAiAutoLineage
  fi
fi
# Before PhysicalAiAutoIngest, whose code it runs and whose repository it pushes to
has PhysicalAiAutoLakeCacheFill && destroy PhysicalAiAutoLakeCacheFill

# GuardDuty Runtime Monitoring creates these endpoints and security groups in the VPC, outside CloudFormation.
clean_guardduty() {   # $1 = the stack that owns the VPC
  local vpc eps sgs
  # Only the stack's own VPC: in attach mode it owns none, and the network belongs to its owner.
  vpc=$(pai_stack_vpc "$1" 2>/dev/null)
  [ -n "$vpc" ] || return 0
  eps=$(aws ec2 describe-vpc-endpoints --filters "Name=vpc-id,Values=$vpc" "Name=tag:GuardDutyManaged,Values=true" \
    --query 'VpcEndpoints[?State!=`deleted`].VpcEndpointId' --output text 2>/dev/null)
  sgs=$(aws ec2 describe-security-groups --filters "Name=vpc-id,Values=$vpc" \
    --query "SecurityGroups[?starts_with(GroupName,'GuardDutyManagedSecurityGroup')].GroupId" --output text 2>/dev/null)
  [ -n "$eps$sgs" ] || return 0
  log "GuardDuty-managed resources in $vpc ($1): ${eps:-} ${sgs:-}"
  # shellcheck disable=SC2086
  [ -n "$eps" ] && run aws ec2 delete-vpc-endpoints --vpc-endpoint-ids $eps
  [ "$EXECUTE" = 1 ] && [ -n "$eps" ] && sleep 60   # a security group stays until the endpoint ENIs are gone
  for sg in $sgs; do run aws ec2 delete-security-group --group-id "$sg"; done
}

# --- 4. GPU side -------------------------------------------------------------
log "4. GPU side"
GPU=(); for s in $STACK_ORDER_GPU; do has "$s" && GPU+=("$s"); done
destroy ${GPU[@]+"${GPU[@]}"}
if has PhysicalAiAutoBase; then
  # PhysicalAiAutoOps does not refer to Base, so it is not in the list.
  B=$(blockers PhysicalAiAutoBase ${STACK_ORDER_GPU/PhysicalAiAutoOps /} PhysicalAiAutoHyperPod)
  if [ -n "$B" ]; then warn "still present: $B (they import PhysicalAiAutoBase); PhysicalAiAutoBase is kept"
  else destroy PhysicalAiAutoBase; fi
fi

# --- 5. Ingest side ----------------------------------------------------------
log "5. ingest side and the network"
# No data of its own: the catalogue's records stay in the data lake
has PhysicalAiAutoQuery && destroy PhysicalAiAutoQuery
if has PhysicalAiAutoIngest; then
  # No CloudFormation reference, but the fill's builds run its code and push to its repository: a fill keeps it
  B=$(blockers PhysicalAiAutoIngest PhysicalAiAutoSearchRuntime PhysicalAiAutoSearch PhysicalAiAutoLineage \
    PhysicalAiAutoLakeCacheFill)
  if [ -n "$B" ]; then
    warn "still present: $B (the teardown destroys them before PhysicalAiAutoIngest); PhysicalAiAutoIngest is kept"
  else
    destroy PhysicalAiAutoIngest
  fi
fi
# Every stack that reads a storage stack's SSM contract goes first (PhysicalAiAutoArtifacts reads the data lake's).
KEPT_STORAGE=""
for S in PhysicalAiAutoArtifacts PhysicalAiAutoDataLake; do
  has "$S" || continue
  if [ "$KEEP_DATA" = 1 ]; then
    log "--keep-data: keeping $S (its buckets, KMS keys and SSM contract)"; KEPT="$KEPT $S"; KEPT_STORAGE="$KEPT_STORAGE $S"
    continue
  fi
  B=$(blockers "$S" $STACK_ORDER_FIRST $STACK_ORDER_GPU PhysicalAiAutoBase PhysicalAiAutoQuery PhysicalAiAutoIngest \
        $([ "$S" = PhysicalAiAutoDataLake ] && echo PhysicalAiAutoArtifacts))
  if [ -n "$B" ]; then warn "still present: $B (they read its SSM contract); $S is kept"
  else destroy "$S"; fi
done
# Every other stack takes its VPC through the SSM contract, so the network goes last
if has PhysicalAiAutoNetwork; then
  B=$(blockers PhysicalAiAutoNetwork $STACK_ORDER_FIRST $STACK_ORDER_GPU PhysicalAiAutoBase PhysicalAiAutoIngest)   # not the storage
  if [ -n "$B" ]; then warn "still present: $B (they use its VPC); PhysicalAiAutoNetwork is kept"
  else clean_guardduty PhysicalAiAutoNetwork; destroy PhysicalAiAutoNetwork; fi
fi

# --- 6. Retained resources --------------------------------------------------
log "6. retained resources"
gone() { [ "$(stack_state "$1")" = gone ]; }
empty_bucket() {   # empties a versioned bucket (all versions and delete markers)
  local tmp n res; tmp=$(mktemp)
  while :; do
    # delete-objects takes at most 1000 keys (else MalformedXML). --max-items counts versions only, so the query keeps
    # the first 1000 of versions and delete markers, and the loop lists again.
    aws s3api list-object-versions --bucket "$1" --max-items 1000 --output json \
      --query '{Objects: ([Versions, DeleteMarkers][][].{Key: Key, VersionId: VersionId})[:1000], Quiet: `true`}' > "$tmp" 2>/dev/null \
      || { warn "cannot list $1"; break; }
    n=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["Objects"] or []))' "$tmp" 2>/dev/null || echo 0)
    [ "$n" -gt 0 ] || break
    # A version that cannot be deleted comes back in Errors and in the next list: stop.
    res=$(aws s3api delete-objects --bucket "$1" --delete "file://$tmp" --query 'length(Errors || `[]`)' --output text) \
      || { warn "delete-objects failed on $1"; break; }
    [ "${res:-0}" = 0 ] || { warn "$res object version(s) in $1 could not be deleted (object lock / policy?)"; break; }
  done
  rm -f "$tmp"
}
if [ "$KEEP_DATA" = 1 ]; then
  log "--keep-data: keeping the retained resources listed above (they keep costing; teardown.md §6)"
else
  # Buckets, then log groups, then KMS keys: without its key, a bucket's content cannot be read. Access logs can arrive
  # hours late, so each bucket gets several tries.
  while read -r typ pid stack <&3; do
    [ "$typ" = "AWS::S3::Bucket" ] || continue
    if [ "$EXECUTE" = 1 ] && ! gone "$stack"; then warn "$stack still exists; keeping bucket $pid"; continue; fi
    if [ "$EXECUTE" != 1 ]; then
      echo "  [dry-run] empty s3://$pid (all versions and delete markers)"
      run aws s3api delete-bucket --bucket "$pid"; continue
    fi
    ok=0
    for attempt in 1 2 3 4 5; do
      log "emptying s3://$pid (attempt $attempt)"; empty_bucket "$pid"
      aws s3api delete-bucket --bucket "$pid" 2>/dev/null && { ok=1; log "deleted s3://$pid"; break; }
      sleep 60
    done
    [ "$ok" = 1 ] || warn "could not delete s3://$pid (new objects keep arriving?)"
  done 3< "$RETAINED"
  # The S3 Metadata tables of the deleted buckets
  TABLES_ARN="arn:aws:s3tables:$REGION:$ACCOUNT:bucket/aws-s3"
  while read -r typ pid stack <&3; do
    [ "$typ" = "AWS::S3::Bucket" ] || continue
    ns="b_$pid"   # the namespace of the bucket's tables (the -an names have no periods to convert)
    t=$(aws s3tables list-tables --table-bucket-arn "$TABLES_ARN" --namespace "$ns" --query 'tables[].name' \
          --output text 2>/dev/null) || continue
    [ -n "$t" ] && [ "$t" != None ] || continue
    for n in $t; do run aws s3tables delete-table --table-bucket-arn "$TABLES_ARN" --namespace "$ns" --name "$n"; done
    run aws s3tables delete-namespace --table-bucket-arn "$TABLES_ARN" --namespace "$ns"
  done 3< "$RETAINED"
  while read -r typ pid stack <&3; do
    [ "$typ" = "AWS::Logs::LogGroup" ] || continue
    if [ "$EXECUTE" = 1 ] && ! gone "$stack"; then warn "$stack still exists; keeping log group $pid"; continue; fi
    run aws logs delete-log-group --log-group-name "$pid"
  done 3< "$RETAINED"
  while read -r typ pid stack <&3; do
    [ "$typ" = "AWS::KMS::Key" ] || continue
    if [ "$EXECUTE" = 1 ] && ! gone "$stack"; then warn "$stack still exists; keeping KMS key $pid"; continue; fi
    # Keep the key while a bucket that it encrypts still exists. A failed check (not a 404) counts as present.
    LEFT=""
    while read -r t2 p2 s2 <&4; do
      [ "$t2" = "AWS::S3::Bucket" ] && [ "$EXECUTE" = 1 ] || continue
      if ! hb=$(aws s3api head-bucket --bucket "$p2" 2>&1); then
        [[ "$hb" == *"404"* || "$hb" == *"Not Found"* ]] && continue
        LEFT="$p2"; continue
      fi
      enc=$(aws s3api get-bucket-encryption --bucket "$p2" --output text \
        --query 'ServerSideEncryptionConfiguration.Rules[].ApplyServerSideEncryptionByDefault.KMSMasterKeyID' 2>/dev/null) \
        || { LEFT="$p2"; continue; }
      [[ "$enc" == *"$pid"* ]] && LEFT="$p2"
    done 4< "$RETAINED"
    if [ -n "$LEFT" ]; then warn "bucket $LEFT may still use $pid; keeping the key"; continue; fi
    run aws kms schedule-key-deletion --key-id "$pid" --pending-window-in-days 7
  done 3< "$RETAINED"
  # The items below (AMIs, SSM parameters) belong to no stack, so leave them if a stack was kept.
  LEFT_STACKS=$(blockers - $STACK_ORDER_FIRST $STACK_ORDER_GPU $STACK_ORDER_LAST)
fi
if [ "$KEEP_DATA" != 1 ] && [ -n "$LEFT_STACKS" ]; then
  warn "stacks still present ($LEFT_STACKS): keeping desktop AMIs and /pai-auto/* parameters"
elif [ "$KEEP_DATA" != 1 ]; then
  while read -r ami snaps; do
    [ -n "$ami" ] || continue
    run aws ec2 deregister-image --image-id "$ami"
    for sn in ${snaps//,/ }; do run aws ec2 delete-snapshot --snapshot-id "$sn"; done
  done < <(aws ec2 describe-images --owners self --filters "Name=name,Values=pai-auto-desktop-*" \
    --query 'Images[].[ImageId,join(`,`,BlockDeviceMappings[].Ebs.SnapshotId)]' --output text 2>/dev/null)
  # The stacks delete their own parameters: these were made by hand
  for p in $(aws ssm get-parameters-by-path --path /pai-auto --recursive \
      --query 'Parameters[].Name' --output text 2>/dev/null); do
    run aws ssm delete-parameter --name "$p"
  done
fi
echo "  CDKToolkit (cdk bootstrap) is never deleted by this script."

# --- 7. Verify ---------------------------------------------------------------
log "7. verify (hourly-billed resources still present)"
echo "  instances: $(aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running \
  --query 'Reservations[].Instances[].InstanceId' --output text 2>/dev/null)"
echo "  NAT gateways: $(aws ec2 describe-nat-gateways --filter Name=state,Values=available \
  --query 'NatGateways[].NatGatewayId' --output text 2>/dev/null)"
if [ -n "$KEPT_STORAGE" ]; then
  echo "kept:$KEPT_STORAGE. To deploy the other stacks again on them, check the plan of: $(pai_cli) infra deploy --region $REGION (docs/teardown.md)"
fi
[ "$EXECUTE" = 1 ] || echo "DRY-RUN only. Re-run with --execute to apply."
[ "$FAILED" = 0 ] || { echo "finished with warnings (see above)"; exit 3; }
