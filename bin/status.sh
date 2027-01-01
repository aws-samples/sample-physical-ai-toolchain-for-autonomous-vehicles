#!/bin/bash
# =============================================================================
# status.sh — list what is deployed and what bills, read only (status)
#
# A resource that bills is a WARN; only a stack in a failed state or an API error is a FAIL.
# env: REGIONS (default "REGION SRC_REGION") / REGION / SRC_REGION
# Exit codes: 0 = no FAIL / 10 = no stack and no billing resource in any region / 4 = a FAIL / 2 = a prerequisite
#   is missing
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=bin/lib/checks.sh
. bin/lib/checks.sh
# shellcheck source=bin/lib/cost-tags.sh
. bin/lib/cost-tags.sh   # PAI_PROJECT, the Project tag

[ $# -eq 0 ] || { echo "usage: bin/status.sh   (env: REGIONS, REGION, SRC_REGION)" >&2; exit 1; }
require_aws
if [ -z "${REGIONS:-}" ]; then resolve_regions; REGIONS=$(uniq_words "$REGION" "$SRC_REGION"); fi
PROJECT_TAGS="$PAI_PROJECT"
FOUND=0     # the number of regions with stacks
BILLING=0   # 1 if a billing resource was found
UNKNOWN=0   # 1 if a billing check could not run: then never 10, "nothing"
# Attach mode makes no NAT gateway: the attached VPC's egress belongs to the network owner, outside the Project tags.
ATTACHED_VPC=""
command -v python3 >/dev/null 2>&1 && ATTACHED_VPC=$("${PYTHON:-python3}" -I stacks/network.py check 2>/dev/null | head -n 1)

for R in $REGIONS; do
  section "$R — stacks"
  STACKS=$(aws cloudformation list-stacks --region "$R" --output text \
    --stack-status-filter CREATE_IN_PROGRESS CREATE_FAILED CREATE_COMPLETE ROLLBACK_IN_PROGRESS ROLLBACK_FAILED \
      ROLLBACK_COMPLETE DELETE_IN_PROGRESS DELETE_FAILED UPDATE_IN_PROGRESS UPDATE_COMPLETE_CLEANUP_IN_PROGRESS \
      UPDATE_COMPLETE UPDATE_FAILED UPDATE_ROLLBACK_IN_PROGRESS UPDATE_ROLLBACK_FAILED \
      UPDATE_ROLLBACK_COMPLETE_CLEANUP_IN_PROGRESS UPDATE_ROLLBACK_COMPLETE IMPORT_COMPLETE \
    --query "StackSummaries[?starts_with(StackName,'PhysicalAiAuto') || StackName=='CDKToolkit'].[StackName,StackStatus]" \
    2>/dev/null) || { fail "list-stacks failed in $R"; continue; }
  if grep -q '^PhysicalAiAuto' <<<"$STACKS"; then FOUND=$((FOUND + 1))
  else skip "no PhysicalAiAuto* stacks"; fi
  while read -r NAME ST; do
    [ -n "$NAME" ] || continue
    case "$ST" in
      *_FAILED|ROLLBACK_COMPLETE) fail "$NAME: $ST" ;;
      *_IN_PROGRESS|UPDATE_ROLLBACK_COMPLETE) warn "$NAME: $ST" ;;
      *) pass "$NAME: $ST" ;;
    esac
  done <<< "$STACKS"
  # Estimates from public us-east-1 on-demand prices (also the NAT line below)
  for S in PhysicalAiAutoLineage:"Neptune Serverless from ~\$115/month" \
           PhysicalAiAutoHyperPod:"HyperPod cluster (p4d/p5 class, \$30+/h)"; do
    case " $(printf '%s\n' "$STACKS" | awk '{print $1}' | tr '\n' ' ') " in
      *" ${S%%:*} "*) warn "${S%%:*} is deployed: ${S#*:} while it exists" ;;
    esac
  done
  # The Flywheel Outer loop's schedule starts GPU batches by itself, so it bills between runs too (docs/cost-model.md)
  case " $(printf '%s\n' "$STACKS" | awk '{print $1}' | tr '\n' ' ') " in
    *" PhysicalAiAutoOrchestration "*)
      if SCHED=$(aws scheduler get-schedule --region "$R" --name pai-auto-flywheel-outer \
          --query '[State, ScheduleExpression]' --output text 2>&1); then
        case "$SCHED" in
          ENABLED*) warn "the Flywheel Outer loop's schedule pai-auto-flywheel-outer is on ($(printf '%s' "$SCHED" | cut -f2)): each start bills the GPU launches of one library batch" ;;
        esac
      elif ! grep -q ResourceNotFoundException <<<"$SCHED"; then
        fail "get-schedule pai-auto-flywheel-outer failed in $R"
      fi ;;
  esac

  section "$R — running instances (Project=$PROJECT_TAGS)"
  if INST=$(aws ec2 describe-instances --region "$R" --output text \
      --filters "Name=tag:Project,Values=$PROJECT_TAGS" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
      --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,InstanceLifecycle||`on-demand`,LaunchTime,Tags[?Key==`Name`]|[0].Value]' \
      2>/dev/null); then
    if [ -n "$INST" ]; then
      printf '%s\n' "$INST" | while read -r line; do printf '        %s\n' "$line"; done
      warn "$(printf '%s\n' "$INST" | grep -c .) instance(s) billing (stopped ones still bill for EBS)"; BILLING=1
    else
      pass "no project instances"
    fi
  else
    fail "describe-instances failed in $R"
  fi

  section "$R — Batch jobs"
  if QUEUES=$(aws batch describe-job-queues --region "$R" --output text \
      --query "jobQueues[?tags.Project=='$PAI_PROJECT'].jobQueueName" 2>/dev/null); then
    [ -n "$QUEUES" ] || skip "no project job queues"
  else
    fail "describe-job-queues failed in $R"; QUEUES=""
  fi
  for Q in $QUEUES; do
    QOK=1
    for JS in RUNNABLE STARTING RUNNING; do
      if N=$(aws batch list-jobs --region "$R" --job-queue "$Q" --job-status "$JS" \
          --query 'length(jobSummaryList)' --output text 2>/dev/null); then
        if [ "${N:-0}" != 0 ]; then warn "$Q: $N $JS job(s)"; BILLING=1; fi
      else
        fail "list-jobs $Q $JS failed"; QOK=0
      fi
    done
    [ "$QOK" = 1 ] && pass "$Q: queried"
  done

  # Both cache fill builds bill while they run, each in the region of its stack
  FILLS=""
  for S in PhysicalAiAutoCacheFill:pai-auto-cache-fill PhysicalAiAutoLakeCacheFill:pai-auto-lake-cache-fill; do
    case " $(printf '%s\n' "$STACKS" | awk '{print $1}' | tr '\n' ' ') " in
      *" ${S%%:*} "*) FILLS="$FILLS ${S#*:}" ;;
    esac
  done
  [ -z "$FILLS" ] || section "$R — cache fill builds"
  for P in $FILLS; do
    if ! IDS=$(aws codebuild list-builds-for-project --region "$R" --project-name "$P" --sort-order DESCENDING \
        --query 'ids[:20]' --output text 2>/dev/null); then
      fail "list-builds-for-project $P failed in $R"; continue
    fi
    B=""
    if [ -n "$IDS" ] && [ "$IDS" != None ]; then
      # shellcheck disable=SC2086
      B=$(aws codebuild batch-get-builds --region "$R" --ids $IDS \
        --query "builds[?buildStatus=='IN_PROGRESS'].id" --output text 2>/dev/null) \
        || { fail "batch-get-builds $P failed in $R"; continue; }
    fi
    if [ -n "$B" ] && [ "$B" != None ]; then warn "$P: build running: ${B//$'\t'/ } (CodeBuild bills until it ends)"; BILLING=1
    else pass "$P: no running build"; fi
  done

  section "$R — always-on network and clusters"
  if NAT=$(aws ec2 describe-nat-gateways --region "$R" \
      --filter "Name=tag:Project,Values=$PROJECT_TAGS" "Name=state,Values=available,pending" \
      --query 'length(NatGateways)' --output text 2>/dev/null); then
    if [ "${NAT:-0}" != 0 ]; then warn "$NAT NAT gateway(s) (~\$1.1/day each + data)"; BILLING=1
    elif [ -n "$ATTACHED_VPC" ]; then pass "no NAT gateways of this app (attach mode: the egress of $ATTACHED_VPC is not created by this app; it bills the network owner, outside the Project tags)"
    else pass "no NAT gateways"; fi
  else
    fail "describe-nat-gateways failed in $R"
  fi
  if HP=$(aws sagemaker list-clusters --region "$R" --name-contains pai-auto-hyperpod \
      --query 'ClusterSummaries[].[ClusterName,ClusterStatus]' --output text 2>/dev/null); then
    if [ -n "$HP" ]; then warn "HyperPod: $HP"; BILLING=1; else pass "no HyperPod cluster"; fi
  else
    warn "sagemaker list-clusters failed in $R (permissions or region) — HyperPod billing unknown"; UNKNOWN=1
  fi
done

# Nothing deployed or billing is 10: PASS lines such as "no project instances" alone do not make it 0.
if [ "$FOUND" = 0 ] && [ "$BILLING" = 0 ] && [ "$UNKNOWN" = 0 ] && [ "$N_FAIL" = 0 ]; then
  printf '\nSummary: nothing deployed or billing in %s\n' "$REGIONS"; exit 10
fi
finish
