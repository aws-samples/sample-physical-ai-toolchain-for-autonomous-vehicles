#!/bin/bash
# =============================================================================
# deploy.sh — runs cdk synth / diff / deploy with the gates that each stack needs (infra synth / diff / deploy)
#
#   bin/deploy.sh synth|diff|deploy [<stack ID> …]
#   infra deploy [PhysicalAiAutoBase PhysicalAiAutoNuRec …] [-c KEY=VALUE …] [--deps] [--allow-standing-cost]
#                [--all] [--yes]
#
# No stack given: all stacks of the app (deploy uses --all). Without FLAGS too, the default set (docs/deploy-and-run.md).
# Stacks given: only those stacks (--exclusively; DEPS=1 also updates the stacks they depend on).
#   A gated stack gets its gate (bin/lib/stacks.sh).
# A gate's value: FLAGS (this run only), else the settings: pai.toml and the context of cdk.json (bin/lib/checklist.py
#   context; the CLI passes them in PAI_CONTEXT_JSON; the rules of app.py ctx_bool), else the default.
# In both cases, it adds the gate of each gated stack that is deployed in REGION and in the GPU regions (-c gpuRegions
#   of FLAGS, else [global] gpu_regions of the settings).
#   Without it, other stacks whose content depends on that gate shrink (the PhysicalAiAutoOrchestration state machines,
#   the PhysicalAiAutoDesktop launch permissions). If pai.toml does not set the gate, it adds it and says
#   'set <its pai.toml line> in pai.toml'. A false there stays: it does not add the gate and says what happens.
# Boolean gates that change a deployed stack (bin/lib/checklist.py CHANGES: anonymise / autoCaption / recordings /
#   datasetImport / dataLakeRead / desktopTrigger / desktopBedrock / searchTags): deploy stops if all of these are true:
#   - the gate's marker (an SSM contract name) exists,
#   - this deploy updates a deployed stack that reads the gate (for dataLakeRead: Base, GpuBatch, Desktop and
#     Orchestration),
#   - neither FLAGS nor pai.toml sets the gate.
#   A deploy without the gate removes what it adds. synth / diff only warn. Put the gate in pai.toml: true keeps it,
#   false removes it. Keys that take a value ([ops] budget_usd, ARNs and others) go in pai.toml too: app.py reads them
#   there (docs/deployment-options.md "Change a deployment").
# The key of the secrets ([global] secrets_key, on by default): a deploy that updates the deployed PhysicalAiAutoBase
#   stops if it switches the secrets to SecretsKey while a deployed reader stack (PAI_SECRETS_READERS) is not in the
#   same run. synth / diff only warn (docs/runbooks/kms-caches-and-secrets-key.md).
# A deploy that creates a stack with a standing cost (PAI_STANDING_COST_STACKS in bin/lib/stacks.sh) needs CONFIRM=1
#   (infra deploy --allow-standing-cost), also when FLAGS or pai.toml turns its gate on. The plan does not stop: it
#   prints a WARNING line for each such stack on stdout. The same holds for a gate that adds a standing cost to a stack
#   (PAI_STANDING_COST_GATES: [tools.flywheel] schedule = true in PhysicalAiAutoOrchestration) while its marker is
#   missing.
# A gate that needs another gate to synth (PAI_GATE_NEEDS: searchRuntime -> search) also gets the needed gate.
# A named stack that reads the SSM contract of another stack at deploy time (PAI_STACK_NEEDS: PhysicalAiAutoSearchRuntime
#   -> PhysicalAiAutoSearch) also names that stack: an older version of it lacks the contract keys. If that stack does not
#   exist yet, the CONFIRM=1 rule above applies. The same is true with DEPS=1. With a gate on (PAI_GATE_STACK_NEEDS:
#   flywheelSchedule, PhysicalAiAutoOrchestration -> PhysicalAiAutoOps), it names the deployed stack only while that
#   stack's contract lacks the key.
# A deploy that includes PhysicalAiAutoSearchRuntime checks for Docker that can build linux/arm64, and for Cosmos-Embed1
#   in the model cache. If one is missing, a deploy without STACKS leaves a runtime that is not deployed yet out
#   (-c searchRuntime=false) and prints the next steps; any other deploy stops.
# FLAGS takes -c <key>=<value> pairs only (no other cdk options). The keys to attach to an existing VPC (vpcId /
#   vpcPrivateSubnets) go in pai.toml [network] only (FLAGS stops on them).
# The attach check: a deploy stops if the mode of the settings does not match the deployed stacks: vpcId while
#   PhysicalAiAutoNetwork owns the region's VPC, no vpcId or another VPC for the attached PhysicalAiAutoIngest /
#   PhysicalAiAutoBase, a change of the subnet list that is not an append at the end, or STACKS with a changed list.
#   synth / diff only warn about the same things (docs/design/network-attach.md D11, D12).
# The write-once probe of the run register: after a deploy that includes PhysicalAiAutoDataLake (all stacks, or the
#   stack named), one PutObject of catalog/runs/_probe.json without If-None-Match must be refused (AccessDenied). An
#   accepted write, or another answer, fails the deploy: a data lake bucket without DenyRegisterOverwrite (a bucket
#   that pai.toml brings) is not accepted. `pai smoke` only reads the bucket policy.
# PLAN=1: prints the cdk command and the probe only (it reads the deployed stack list, the attach check, the SSM
#   contract names and the search runtime's checks, and writes nothing).
# NO_APPROVAL=1 (infra deploy --all): every stack in one run, without cdk's approval prompt for each stack
#   (--require-approval never: cdk does not stop for IAM or security group changes). No STACK. Review the changes
#   first with infra diff.
# After `infra teardown --keep-data` the storage stacks stay deployed, so a deploy makes the other stacks on them.
# The CDK CLI is the pinned one of the checkout (bin/lib/cdk.sh): npx installs nothing, and a CDK CLI of another
#   version, or none, stops synth, diff, the plan and the deploy before any cdk command.
#
# Exit codes: 0 = success, 1 = argument or precondition error, or a failed write-once probe (the stacks are deployed),
# other = the cdk exit code
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
. bin/lib/region.sh
. bin/lib/contract.sh
. bin/lib/stacks.sh
. bin/lib/cli.sh
. bin/lib/cdk.sh
. bin/lib/gpu_types.sh

usage() { sed -n '2,/^# Exit codes/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
die() { echo "ERROR: $*" >&2; exit 1; }
CMD="${1:-}"
case "$CMD" in
  synth|diff|deploy) shift ;;
  -h|--help) usage 0 ;;
  *) usage 1 ;;
esac

REGION=$(pai_region)
[ -n "$REGION" ] || die "no region (REGION=, AWS_REGION or the CLI profile's region)"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
REGION_RE='^[a-z]{2}(-gov)?-[a-z]+-[0-9]$'
[[ "$REGION" =~ $REGION_RE ]] || die "not a region name: $REGION"
pai_cdk_check || exit 1

# A value is one word, as with cdk -c
FLAG_ARGS=(); FLAG_KEYS=" "; GPU_REGIONS=""; GPU_REGIONS_FROM=""
read -r -a WORDS <<< "${FLAGS:-}"
i=0
while [ "$i" -lt "${#WORDS[@]}" ]; do
  kv="${WORDS[$((i + 1))]:-}"
  [ "${WORDS[$i]}" = -c ] && [[ "$kv" =~ ^[A-Za-z][A-Za-z0-9]*=[^[:space:]]*$ ]] \
    || die "FLAGS takes -c <key>=<value> pairs only (got: ${FLAGS:-})"
  case " $PAI_NETWORK_KEYS " in
    *" ${kv%%=*} "*) die "${kv%%=*} goes in pai.toml [network], not -c (it must hold on every deploy and npx cdk run; $(pai_cli) infra network-context prints it)" ;;
  esac
  case " $PAI_STORAGE_KEYS " in
    *" ${kv%%=*} "*) die "${kv%%=*} goes in pai.toml [storage], not -c (it must hold on every deploy and npx cdk run: without it the deploy makes the bucket)" ;;
  esac
  FLAG_ARGS+=(-c "$kv"); FLAG_KEYS="$FLAG_KEYS${kv%%=*} "
  [ "${kv%%=*}" = gpuRegions ] && GPU_REGIONS="${kv#*=}" && GPU_REGIONS_FROM="-c gpuRegions=${kv#*=}"
  i=$((i + 2))
done
flag_value() {   # $1 = key -> its value in FLAGS (empty if none)
  local j=1
  while [ "$j" -lt "${#FLAG_ARGS[@]}" ]; do
    [ "${FLAG_ARGS[$j]%%=*}" = "$1" ] && { echo "${FLAG_ARGS[$j]#*=}"; return; }
    j=$((j + 2))
  done
}
is_true() { case "$1" in [Tt][Rr][Uu][Ee]) return 0 ;; esac; return 1; }   # same as app.py ctx_bool (any case)

# Not added as -c: app.py reads the settings itself
if [ -z "$GPU_REGIONS_FROM" ]; then
  GPU_REGIONS=$("${PYTHON:-python3}" -I bin/lib/checklist.py setting gpuRegions) \
    || die "cannot read [global] gpu_regions of the settings (pai.toml, cdk.json; bin/lib/checklist.py)"
  GPU_REGIONS_FROM="[global] gpu_regions ($GPU_REGIONS)"
fi

# "<gate>\t<on|off|invalid>" lines, not added as -c: app.py reads pai.toml and cdk reads cdk.json
CDK_GATES=$("${PYTHON:-python3}" -I bin/lib/checklist.py context) || die "cannot read the gates of the settings (pai.toml, cdk.json; bin/lib/checklist.py)"
pai_setting() { "${PYTHON:-python3}" -I stacks/config.py line "$1" "${2:-true}"; }   # the pai.toml line of a gate
cdk_gate() { awk -F'\t' -v g="$1" '$1 == g {print $2}' <<<"$CDK_GATES"; }   # on / off / invalid / empty (unset)
in_flags() { case "$FLAG_KEYS" in *" $1 "*) return 0 ;; esac; return 1; }
gate_set() { in_flags "$1" || [ -n "$(cdk_gate "$1")" ]; }   # FLAGS or the settings set it
gate_on() {   # FLAGS > the settings
  if in_flags "$1"; then is_true "$(flag_value "$1")"; else [ "$(cdk_gate "$1")" = on ]; fi
}

GATES=" "
# Also adds the gate it needs to synth (PAI_GATE_NEEDS). A gate that FLAGS or the settings set stays as it is.
add_gate() {
  local need
  case "$GATES" in *" $1 "*) return ;; esac
  GATES="$GATES$1 "
  need=$(pai_gate_needs "$1")
  [ -z "$need" ] || gate_set "$need" || add_gate "$need"
}
# The gates needed to synth the gates that FLAGS or the settings turn on
for k in $FLAG_KEYS $(awk -F'\t' '$2 == "on" {print $1}' <<<"$CDK_GATES"); do
  gate_on "$k" || continue
  need=$(pai_gate_needs "$k")
  [ -z "$need" ] || gate_set "$need" || add_gate "$need"
done

# PAI_STACK_NEEDS: the stack whose contract a named stack reads is named too, first
NAMED=("$@")
for s in "$@"; do
  n=$(pai_stack_needs "$s")
  [ -n "$n" ] || continue
  case " ${NAMED[*]} " in *" $n "*) continue ;; esac
  NAMED=("$n" "${NAMED[@]}")
  echo "$s reads the SSM contract of $n at deploy: $n is named too"
done
set -- ${NAMED[@]+"${NAMED[@]}"}

# Digits are allowed (PhysicalAiAutoCosmos3). The optional end is a second GPU region's suffix.
STACK_RE='^[A-Z][A-Za-z0-9]+(-[a-z]{2}(-gov)?-[a-z]+-[0-9])?$'
# app.py adds -<region> in the second GPU region (gpu_side), and to PhysicalAiAutoNetwork in each GPU region outside
# REGION (net_for). For another suffix, cdk finds no stack.
suffix_in_app() {   # $1 = stack ID with a -<region> suffix
  local id="${1%%-*}" r="${1#*-}" x rs=()
  read -r -a rs <<< "${GPU_REGIONS//,/ }"   # the comma list as app.py reads it: empty items dropped
  [ "$id" = PhysicalAiAutoNetwork ] || { [ "$r" = "${rs[1]:-}" ]; return; }
  [ "$r" != "$REGION" ] || return 1
  for x in ${rs[@]+"${rs[@]}"}; do [ "$x" != "$r" ] || return 0; done
  return 1
}
for s in "$@"; do
  [[ "$s" =~ $STACK_RE ]] || die "not a stack ID: $s"
  g=$(pai_stack_gate "$s") || die "unknown stack $s (the stack IDs are in bin/lib/stacks.sh)"
  [ "$s" = "${s%%-*}" ] || suffix_in_app "$s" \
    || die "$s is a second-GPU-region stack: set [global] gpu_regions = [\"<primary>\", \"<second>\"] in pai.toml (docs/multi-region.md)"
  [ -n "$g" ] || continue
  if ! gate_set "$g"; then add_gate "$g"
  elif in_flags "$g" && ! gate_on "$g"; then die "$s needs $(pai_setting "$g"), but -c $g=$(flag_value "$g") was given"
  elif ! gate_on "$g"; then die "$s needs $(pai_setting "$g"), but pai.toml turns it $(cdk_gate "$g"): set $(pai_setting "$g") in pai.toml"
  fi
done

# The deployed stacks of REGION and the GPU regions (a stack name is the same in each)
REGIONS="$REGION"
for r in ${GPU_REGIONS//,/ }; do
  [[ "$r" =~ $REGION_RE ]] || die "$GPU_REGIONS_FROM: not a region name: $r"
  case " $REGIONS " in *" $r "*) ;; *) REGIONS="$REGIONS $r" ;; esac
done
DEPLOYED=" "; HERE=" "   # HERE: the stacks in REGION only
for r in $REGIONS; do
  if out=$(aws cloudformation list-stacks --region "$r" \
             --query "StackSummaries[?StackStatus!='DELETE_COMPLETE'].StackName" --output text 2>/dev/null); then
    DEPLOYED="$DEPLOYED$(echo "$out" | tr '\t\n' '  ') "
    [ "$r" != "$REGION" ] || HERE="$HERE$(echo "$out" | tr '\t\n' '  ') "
  elif [ "$CMD" = deploy ]; then
    die "cannot list the CloudFormation stacks in $r (credentials?) — nothing was deployed"
  else
    echo "WARNING: cannot list the CloudFormation stacks in $r: the gates of deployed stacks are not added" >&2
  fi
done
deployed() { case "$DEPLOYED" in *" $1 "*) return 0 ;; esac; return 1; }
STICKY=""
for s in $(pai_gated_stacks); do
  deployed "$s" || continue
  g=$(pai_stack_gate "$s")
  in_flags "$g" && continue   # a gate that FLAGS sets stays as it is
  case "$(cdk_gate "$g")" in
    on|invalid) continue ;;
    off) echo "note: pai.toml sets $(pai_setting "$g" false) and $s is deployed: it stays deployed but is left out of this run, and the stacks that read the gate lose what it adds to them at their deploy (docs/teardown.md removes a stack)" ;;
    *) add_gate "$g"; STICKY="$STICKY $s"
       echo "note: set $(pai_setting "$g") in pai.toml ($s is deployed; this run adds -c $g=true)" ;;
  esac
done

# PAI_GATE_STACK_NEEDS: a deployed source stack without the key is older, so it is named too, first
NAMED=("$@")
for line in $PAI_GATE_STACK_NEEDS; do
  g=${line%%:*}; rest=${line#*:}; s=${rest%%:*}; rest=${rest#*:}; n=${rest%%:*}; m=${rest#*:}
  gate_on "$g" || continue
  case " ${NAMED[*]} " in *" $s "*) ;; *) continue ;; esac
  case " ${NAMED[*]} " in *" $n "*) continue ;; esac
  case "$HERE" in *" $n "*) ;; *) continue ;; esac
  PAI_REGION="$REGION" pai_get "${m%%/*}" "${m#*/}" >/dev/null 2>&1 && continue
  NAMED=("$n" "${NAMED[@]}")
  echo "$s with $g reads /pai-auto/$m of $n at deploy, and the deployed $n has no such key: $n is named too"
done
set -- ${NAMED[@]+"${NAMED[@]}"}

# The attach check (the rule is in the header). A network stack, or an older stack, can own the VPC.
NSTACKS=$#
NETWORK_FINDINGS=""
network_finding() { NETWORK_FINDINGS="$NETWORK_FINDINGS$1
"; }
check_network() {
  local net want_vpc="" want_ids="" s comp line owned err rc dep_vpc dep_ids
  net=$("${PYTHON:-python3}" -I stacks/network.py check "$REGION" 2>&1) || die "the network settings: $net"
  if [ -n "$net" ]; then
    want_vpc=$(head -n 1 <<<"$net")
    want_ids=$(tail -n +2 <<<"$net" | awk '{print $1}' | paste -sd, -)
  fi
  # Created mode: REGION's network stack owns the VPC. Attach mode: PAI_ATTACH_STACKS publish the attached VPC.
  for line in $PAI_NETWORK_STACKS $PAI_ATTACH_STACKS; do
    s=${line%%:*}; comp=${line#*:}
    deployed "$s" || continue
    err=$(mktemp "${TMPDIR:-/tmp}/pai-deploy.XXXXXX")
    owned=$(PAI_REGION="$REGION" pai_stack_vpc "$s" 2>"$err"); rc=$?
    if [ $rc -ne 0 ]; then
      grep -q "does not exist" "$err" && { rm -f "$err"; continue; }   # the stack is only in another region
      network_finding "cannot list the resources of $s in $REGION ($(tr '\n' ' ' < "$err" | cut -c1-160)): the network mode is not checked"
      rm -f "$err"; continue
    fi
    rm -f "$err"
    if [ -n "$owned" ]; then
      [ -z "$want_vpc" ] || network_finding "$s owns its VPC $owned, and pai.toml names vpcId=$want_vpc: moving a deployed stack set to an existing VPC is a teardown and a fresh deploy (docs/design/network-attach.md D12)"
      [ "$s" != "$comp" ] || return   # PhysicalAiAutoNetwork: the other stacks import its VPC
      continue
    fi
    [ "$s" != "$comp" ] || continue   # a network stack without a VPC (it is being created or deleted)
    dep_vpc=$(PAI_REGION="$REGION" pai_get "$comp" vpc-id) \
      || { network_finding "$s owns no VPC and /pai-auto/$comp/vpc-id cannot be read: the network mode is not checked"; continue; }
    dep_ids=$(PAI_REGION="$REGION" pai_get "$comp" private-subnet-ids) || dep_ids=""
    if [ -z "$want_vpc" ]; then
      network_finding "$s is attached to $dep_vpc, but pai.toml has no vpcId: without vpcId / vpcPrivateSubnets the deploy would create a VPC and replace every network-bound resource. Put them back in pai.toml [network]"
    elif [ "$want_vpc" != "$dep_vpc" ]; then
      network_finding "$s is attached to $dep_vpc, and pai.toml names vpcId=$want_vpc: moving to another VPC is a teardown and a fresh deploy (D12)"
    elif [ "$want_ids" != "$dep_ids" ]; then
      case "$want_ids," in
        "$dep_ids,"*)
          [ "$NSTACKS" -eq 0 ] || network_finding "pai.toml appends subnets to $s's list ($dep_ids): the stacks that take the list get it at their own deploy, so this needs a full $(pai_cli) infra deploy (no stack named)" ;;
        *) network_finding "pai.toml vpcPrivateSubnets ($want_ids) is not $s's deployed list ($dep_ids) with subnets appended: the mount targets follow the list position, so only appending works in place (D12)" ;;
      esac
    fi
  done
}
check_network
if [ -n "$NETWORK_FINDINGS" ]; then
  if [ "$CMD" = deploy ]; then
    printf 'ERROR: %s' "$NETWORK_FINDINGS" >&2
    die "nothing was deployed (docs/design/network-attach.md D11)"
  fi
  printf 'WARNING: %s' "$NETWORK_FINDINGS" >&2
fi

# The gates that change a deployed stack (the rule is in the header). A marker's value is not read. A gate that is on
# by default (autoCaption) is not removed.
NAMED_LIST=" $* "
updates() {   # <stack>: this run updates it
  { [ "$NSTACKS" -eq 0 ] || [ "${DEPS:-}" = 1 ]; } && return 0
  case "$NAMED_LIST" in *" $1 "*) return 0 ;; esac
  return 1
}
touched() {   # <stack …>: those that are deployed and that this run updates (", "-separated; empty if none)
  local x out=""
  for x in $1; do deployed "$x" && updates "$x" && out="$out${out:+, }$x"; done
  printf '%s' "$out"
}
CHANGE_FINDINGS=""
check_changes() {
  local rows names g s p what hit any=""
  rows=$("${PYTHON:-python3}" -I bin/lib/checklist.py changes) || die "bin/lib/checklist.py changes failed"
  while IFS=$'\t' read -r g s p what def; do
    ! in_flags "$g" && [ -n "$(touched "$s")" ] && any=1
  done <<<"$rows"
  [ -n "$any" ] || return 0
  if ! names=$(aws ssm describe-parameters --region "$REGION" \
                 --parameter-filters "Key=Path,Option=Recursive,Values=/pai-auto" \
                 --query 'Parameters[].Name' --output text 2>/dev/null); then
    CHANGE_FINDINGS="cannot list the SSM contract in $REGION (ssm:DescribeParameters): the gates that change a deployed stack are not checked
"
    return
  fi
  names=" $(tr '\t\n' '  ' <<<"$names") "
  while IFS=$'\t' read -r g s p what def; do
    in_flags "$g" && continue
    hit=$(touched "$s")
    [ -n "$hit" ] || continue
    case "$names" in *" /pai-auto/$p "*) ;; *) continue ;; esac
    case "$(cdk_gate "$g")" in
      on|invalid) ;;
      off) echo "note: pai.toml sets $(pai_setting "$g" false): this run removes $what from $hit" ;;
      *) [ "$def" = 1 ] && continue
         CHANGE_FINDINGS="$CHANGE_FINDINGS$hit has $what ($(pai_setting "$g")) and pai.toml does not set it: a deploy without it removes it. Set $(pai_setting "$g") in pai.toml (or $(pai_setting "$g" false) to remove it)
" ;;
    esac
  done <<<"$rows"
}
check_changes
if [ -n "$CHANGE_FINDINGS" ]; then
  if [ "$CMD" = deploy ]; then
    printf 'ERROR: %s' "$CHANGE_FINDINGS" >&2
    die "nothing was deployed"
  fi
  printf 'WARNING: %s' "$CHANGE_FINDINGS" >&2
fi

# A GPU type that the region does not offer fails the stack after half of the deploy. Stop before the first change.
if [ "$CMD" = deploy ]; then
  OVER=()
  for g in $GATES; do OVER+=("$g=true"); done
  for kv in ${FLAG_ARGS[@]+"${FLAG_ARGS[@]}"}; do [ "$kv" = -c ] || OVER+=("$kv"); done
  in_this_run() { updates "$1" || updates "$1-$2"; }   # <stack> <region>
  TYPES_MISSING=$(GPU_TYPES_ONLY=in_this_run gpu_types_missing "$REGION" "${GPU_REGIONS:-$REGION}" ${OVER[@]+"${OVER[@]}"}) \
    || echo "WARNING: cannot read the instance types of each region (ec2:DescribeInstanceTypeOfferings): not checked" >&2
  TYPES_FAIL=0
  while IFS=$'\t' read -r s r t; do
    [ -n "$s" ] || continue
    echo "ERROR: $("${PYTHON:-python3}" -I bin/lib/checklist.py gpu-types-row "$s" "$r" "$t")" >&2; TYPES_FAIL=1
  done <<<"$TYPES_MISSING"
  [ "$TYPES_FAIL" = 0 ] || die "nothing was deployed"
fi

# Base moves the secrets to the key, and each reader gets kms:Decrypt at its own deploy: REGION's readers must be in
# the same run (docs/runbooks/kms-caches-and-secrets-key.md).
KEY_FINDINGS=""
check_secrets_key() {
  local names s left=""
  case "$HERE" in *" PhysicalAiAutoBase "*) ;; *) return 0 ;; esac   # a first deploy makes the key before its readers
  updates PhysicalAiAutoBase || return 0
  if ! names=$(aws ssm describe-parameters --region "$REGION" \
                 --parameter-filters "Key=Path,Option=Recursive,Values=/pai-auto" \
                 --query 'Parameters[].Name' --output text 2>/dev/null); then
    KEY_FINDINGS="cannot list the SSM contract in $REGION (ssm:DescribeParameters): the order of a secrets key switch is not checked
"
    return
  fi
  names=" $(tr '\t\n' '  ' <<<"$names") "
  if gate_set secretsKey && ! gate_on secretsKey; then return 0; fi   # off: no reader needs the key
  case "$names" in *" /pai-auto/base/secrets-key-arn "*) return 0 ;; esac   # the key is deployed
  for s in $PAI_SECRETS_READERS; do
    case "$HERE" in *" $s "*) updates "$s" || left="$left${left:+, }$s" ;; esac
  done
  [ -z "$left" ] || KEY_FINDINGS="this deploy of PhysicalAiAutoBase moves the NGC key and HF token to SecretsKey ($(pai_setting secretsKey), the default), and the roles of $left get the key's kms:Decrypt only at their own deploy, so their secret reads fail until then. Deploy them in the same run ($(pai_cli) infra deploy --region $REGION --all, or name them too), or set $(pai_setting secretsKey false) in pai.toml
"
}
check_secrets_key
if [ -n "$KEY_FINDINGS" ]; then
  if [ "$CMD" = deploy ]; then
    printf 'ERROR: %s' "$KEY_FINDINGS" >&2
    die "nothing was deployed (docs/runbooks/kms-caches-and-secrets-key.md)"
  fi
  printf 'WARNING: %s' "$KEY_FINDINGS" >&2
fi

# S3 Metadata: a new configuration fails while a journal table of a bucket of the same name exists, and the -an names
# repeat after a teardown. So refuse the leftover tables of a bucket with no live configuration (reads only).
METADATA_FINDINGS=""
check_metadata() {
  local acct r p b t
  [ "$CMD" = deploy ] || return 0   # synth and diff make no configuration
  if gate_set s3Metadata && ! gate_on s3Metadata; then return 0; fi   # FLAGS or the settings turn it off
  { [ "$NSTACKS" -eq 0 ] || [ "${DEPS:-}" = 1 ] || case " $* " in *" PhysicalAiAutoDataLake "*|*" PhysicalAiAutoArtifacts"*) true ;; *) false ;; esac; } \
    || return 0
  acct=$(aws sts get-caller-identity --query Account --output text 2>/dev/null) \
    || { METADATA_FINDINGS="cannot read the account (sts): leftover S3 Metadata tables are not checked
"; return; }
  for r in $REGIONS; do
    # The data lake buckets are in REGION only
    for p in artifacts $([ "$r" = "$REGION" ] && echo datalake restricted); do
      b="pai-auto-$p-$acct-$r-an"
      t=$(aws s3tables list-tables --region "$r" --table-bucket-arn "arn:aws:s3tables:$r:$acct:bucket/aws-s3" \
            --namespace "b_$b" --query 'tables[].name' --output text 2>/dev/null) || continue
      [ -n "$t" ] && [ "$t" != None ] || continue
      aws s3api get-bucket-metadata-configuration --region "$r" --bucket "$b" >/dev/null 2>&1 && continue
      METADATA_FINDINGS="$METADATA_FINDINGS$b ($r) has leftover S3 Metadata tables (b_$b: $t) and no live configuration: a new configuration fails while they exist. Delete them first (docs/teardown.md), or set $(pai_setting s3Metadata false) in pai.toml
"
    done
  done
}
check_metadata "$@"
if [ -n "$METADATA_FINDINGS" ]; then
  if [ "$CMD" = deploy ]; then
    printf 'ERROR: %s' "$METADATA_FINDINGS" >&2
    die "nothing was deployed"
  fi
  printf 'WARNING: %s' "$METADATA_FINDINGS" >&2
fi

# Standing cost (the rule is in the header). The WARNING goes to stdout: the CLI reads it there for the start line.
if [ "$CMD" = deploy ]; then
  for s in $PAI_STANDING_COST_STACKS; do
    deployed "$s" && continue
    g=$(pai_stack_gate "$s")
    if [ $# -gt 0 ]; then
      case " $* " in *" $s "*) ;; *) continue ;; esac
    else
      case "$GATES" in *" $g "*) ;; *) gate_on "$g" || continue ;; esac
    fi
    if [ "${PLAN:-}" = 1 ]; then
      echo "WARNING: $s has a standing cost while it exists (docs/cost-model.md): its start needs --allow-standing-cost"
    elif [ "${CONFIRM:-}" != 1 ]; then
      die "$s has a standing cost while it exists (docs/cost-model.md) and is not deployed in $REGION yet:" \
          "deploy with --allow-standing-cost — nothing was deployed"
    fi
  done
  # PAI_STANDING_COST_GATES: the same, while the marker is missing
  for line in $PAI_STANDING_COST_GATES; do
    g=${line%%:*}; rest=${line#*:}; s=${rest%%:*}; m=${rest#*:}
    gate_on "$g" && updates "$s" || continue
    PAI_REGION="$REGION" pai_get "${m%%/*}" "${m#*/}" >/dev/null 2>&1 && continue
    if [ "${PLAN:-}" = 1 ]; then
      echo "WARNING: $s with $g has a standing cost while it is on (docs/cost-model.md): its start needs --allow-standing-cost"
    elif [ "${CONFIRM:-}" != 1 ]; then
      die "$s with $g has a standing cost while it is on (docs/cost-model.md) and is not deployed in $REGION yet:" \
          "deploy with --allow-standing-cost — nothing was deployed"
    fi
  done
fi

# The search runtime's checks only read, so the plan runs them too. Without the model the runtime never becomes
# healthy: the deploy fails and rolls back after some minutes. A full deploy leaves a new runtime out: the cache fill
# needs that deploy's artifacts bucket and PhysicalAiAutoCacheFill (docs/search-tools.md).
runtime_in_scope() {
  if [ $# -gt 0 ]; then case " $* " in *" PhysicalAiAutoSearchRuntime "*) return 0 ;; esac; return 1; fi
  case "$GATES" in *" searchRuntime "*) return 0 ;; esac
  gate_on searchRuntime
}
DEFER=""
if [ "$CMD" = deploy ] && runtime_in_scope "$@"; then
  no_arm=""; no_model=""; waits=""; order=""; rg="--region $REGION"
  # No pipe: with pipefail, an early grep -q exit fails docker's write and the check
  if ! grep -q 'linux/arm64' <<<"$(docker buildx inspect 2>/dev/null)"; then
    no_arm="PhysicalAiAutoSearchRuntime builds a linux/arm64 image at cdk deploy: Docker with buildx and linux/arm64 is needed (docker buildx inspect lists the platforms)"
    waits="docker buildx with linux/arm64"; order="docker buildx with linux/arm64, "
  fi
  rev=$("${PYTHON:-python3}" -I stacks/pins.py cache_manifest.json \
    | "${PYTHON:-python3}" -I -c 'import json,sys; print(json.load(sys.stdin)["models"]["cosmos_embed1_448p"]["revision"])') \
    || die "pins/cache.json has no cosmos_embed1_448p"
  mb=$(flag_value searchModelBucket); mk=$(flag_value searchModelKeyArn); mr="$REGION"
  [ -z "$mk" ] || mr=$(cut -d: -f4 <<<"$mk")
  [ -n "$mb" ] || mb=$(pai_get artifacts bucket) || mb=""
  if ! { [ -n "$mb" ] && aws s3api head-object --region "$mr" --bucket "$mb" \
           --key "cache-fill/markers/cosmos_embed1_448p@$rev" >/dev/null 2>&1; }; then
    no_model="no Cosmos Embed (Embed1) at ${rev:0:12} in the model cache${mb:+ of s3://$mb}: run $(pai_cli) cache fill --models cosmos_embed1_448p first (the runtime loads it at start)"
    waits="${waits:+$waits and }Cosmos Embed (Embed1) in the model cache"
    order="$order$(pai_cli) secrets set all $rg, $(pai_cli) cache fill --models cosmos_embed1_448p $rg, "
  fi
  order="$order$(pai_cli) infra deploy PhysicalAiAutoSearchRuntime $rg"
  if [ -z "$waits" ]; then :
  elif [ "$NSTACKS" -eq 0 ] && ! deployed PhysicalAiAutoSearchRuntime; then
    DEFER="PhysicalAiAutoSearchRuntime waits for $waits: this deploy leaves it out (-c searchRuntime=false). Then: $order"
  else
    [ -n "$mb" ] || order="$(pai_cli) infra deploy $rg (it leaves PhysicalAiAutoSearchRuntime out), $order"
    die "${no_arm:-$no_model}. The order: $order — nothing was deployed"
  fi
fi
if [ -n "$DEFER" ]; then   # searchRuntime=false in FLAGS, set or added
  j=1
  while [ "$j" -lt "${#FLAG_ARGS[@]}" ]; do
    [ "${FLAG_ARGS[$j]%%=*}" != searchRuntime ] || FLAG_ARGS[j]=searchRuntime=false
    j=$((j + 2))
  done
  in_flags searchRuntime || FLAG_ARGS+=(-c searchRuntime=false)
  echo "note: $DEFER"
fi

ARGS=(npx cdk "$CMD")
if [ $# -gt 0 ]; then
  ARGS+=("$@")
  [ "${DEPS:-}" = 1 ] || ARGS+=(--exclusively)
elif [ "$CMD" = deploy ]; then
  ARGS+=(--all)
fi
if [ "${NO_APPROVAL:-}" = 1 ]; then
  { [ "$CMD" = deploy ] && [ $# -eq 0 ]; } || die "NO_APPROVAL=1 (infra deploy --all) deploys every stack: name no STACK"
  ARGS+=(--require-approval never)
fi
[ "$CMD" = synth ] && ARGS+=(--quiet)
for g in $GATES; do ARGS+=(-c "$g=true"); done
[ "${#FLAG_ARGS[@]}" -gt 0 ] && ARGS+=("${FLAG_ARGS[@]}")

# Without DenyRegisterOverwrite, any writer could replace a run's register record (its identity, inputs and PII
# class). The probe key has no dt= partition, so no reader takes it for a run (docs/design/s3-layout.md).
PROBE_KEY="catalog/runs/_probe.json"
probe_in_scope() {   # this run deploys PhysicalAiAutoDataLake
  [ "$CMD" = deploy ] || return 1
  [ "$NSTACKS" -eq 0 ] && return 0
  case "$NAMED_LIST" in *" PhysicalAiAutoDataLake "*) return 0 ;; esac
  return 1
}
register_probe() {
  local lake body out
  lake=$(PAI_REGION="$REGION" pai_get datalake bucket) \
    || { echo "ERROR: no /pai-auto/datalake/bucket in $REGION: the write-once probe of the run register did not run" >&2; return 1; }
  body=$(mktemp "${TMPDIR:-/tmp}/pai-probe.XXXXXX") || return 1
  printf '{"probe": "%s"}\n' "an unconditional put of the run register must be refused (pai infra deploy)" > "$body"
  out=$(aws s3api put-object --region "$REGION" --bucket "$lake" --key "$PROBE_KEY" --body "$body" \
          --content-type application/json 2>&1)
  local put=$?
  rm -f "$body"
  if [ "$put" = 0 ]; then
    echo "ERROR: s3://$lake/$PROBE_KEY: an unconditional overwrite of the run register was accepted: the bucket policy has no DenyRegisterOverwrite (a data lake that pai.toml brings sets its own policy: add a DenyRegisterOverwrite statement that refuses a PutObject on catalog/runs/* without If-None-Match). The register is not write-once, and the deployment is not accepted" >&2
    return 1
  fi
  case "$out" in
    *AccessDenied*) echo "register probe: s3://$lake/$PROBE_KEY without If-None-Match was refused (AccessDenied): the run register is write-once" ;;
    *) echo "ERROR: the write-once probe of s3://$lake/$PROBE_KEY got no AccessDenied ($(tr '\n' ' ' <<<"$out" | cut -c1-200)): the run register is not shown to be write-once" >&2
       return 1 ;;
  esac
}

echo "region=$REGION${STICKY:+  gates of the deployed stacks:$STICKY}"
echo "+ ${ARGS[*]}"
probe_in_scope && echo "+ then the write-once probe: a put of s3://<data lake>/$PROBE_KEY without If-None-Match must be refused (an accepted write fails the deploy)"
[ "${PLAN:-}" = 1 ] && exit 0
"${ARGS[@]}"
rc=$?
if [ "$rc" = 0 ] && probe_in_scope; then register_probe || rc=1; fi
if [ "$rc" != 0 ] && [ "$CMD" = deploy ] && [ $# -gt 0 ] && [ "${DEPS:-}" != 1 ]; then
  echo "hint: if a stack it depends on is not deployed yet, name that one too (STACKS=\"PhysicalAiAutoBase …\") or add DEPS=1" >&2
fi
exit "$rc"
