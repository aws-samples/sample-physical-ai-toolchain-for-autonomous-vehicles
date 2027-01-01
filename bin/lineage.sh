#!/bin/bash
# =============================================================================
# lineage.sh — rebuilds the Layer A lineage graph (PhysicalAiAutoLineage, -c lineage=true)
#
#   lineage build [--yes]      starts one runner (launch template pai-auto-lineage-runner)
#
# The runner writes the lineage tables, graph and brief, then terminates itself (a 2-hour billing guard). The launch
# bills, one runner at a time. DRY_RUN=1 checks the permissions only. The region is the data lake's.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
. bin/lib/contract.sh
. bin/lib/cli.sh
. bin/lib/launch.sh
. bin/lib/cost-tags.sh
die() { echo "ERROR: $*" >&2; exit 1; }
AWS_REGION="${SRC_REGION:-$(pai_region)}"; export AWS_REGION
[ -n "$AWS_REGION" ] || die "set SRC_REGION (the data lake region)"
PAI_REGION="$AWS_REGION"
LT_NAME=pai-auto-lineage-runner   # stacks/lineage_stack.py launch_template_name
case "${DRY_RUN:-0}" in 0|1) ;; *) die "DRY_RUN must be 0 or 1" ;; esac

pai_get lineage table-bucket-arn >/dev/null \
  || die "PhysicalAiAutoLineage not deployed in $AWS_REGION ($(pai_cli) infra deploy PhysicalAiAutoLineage)"
LAKE=$(pai_get datalake bucket) || die "$(pai_lake_missing "$AWS_REGION")"
# A private subnet: the launch template has no NetworkInterfaces, so the subnet's settings apply.
VPC=$(pai_get ingest vpc-id) || die "PhysicalAiAutoIngest VPC not found in $AWS_REGION"
SUBNET_IDS=$(pai_get ingest private-subnet-ids) || SUBNET_IDS=""
SUBNET=$(pai_private_subnets "$VPC" "$SUBNET_IDS" | awk 'NR == 1 {print $1}')
[[ "$SUBNET" =~ ^subnet-[0-9a-f]+$ ]] \
  || die "no private subnet in $VPC from /pai-auto/ingest/private-subnet-ids (none without public IPs and IPv6): nothing was launched"
LT_ID=$(aws ec2 describe-launch-templates --launch-template-names "$LT_NAME" \
  --query 'LaunchTemplates[0].LaunchTemplateId' --output text 2>/dev/null)
[[ "$LT_ID" =~ ^lt-[0-9a-f]+$ ]] || die "launch template $LT_NAME not found in $AWS_REGION (redeploy PhysicalAiAutoLineage)"
BUSY=$(aws ec2 describe-instances --filters "Name=tag:aws:ec2launchtemplate:id,Values=$LT_ID" \
  "Name=instance-state-name,Values=pending,running" --query 'Reservations[].Instances[].InstanceId' --output text) \
  || die "describe-instances failed"
[ -z "$BUSY" ] || die "a lineage runner is still running ($BUSY): one at a time (log: s3://$LAKE/lineage/brief/runner.log)"

# The runner's self-terminate permission has a condition on Project=pai-auto and Component=lineage.
pai_run_tag lineage
pai_cost_tags "$PAI_PROJECT" lineage lineage "$RUN_TAG" "$LT_ID" || die "invalid cost-allocation tag value"
# Version=$Latest is required: a CloudFormation update of the launch template does not move its default version.
ARGS=(ec2 run-instances --launch-template "LaunchTemplateId=$LT_ID,Version=\$Latest" --subnet-id "$SUBNET" --count 1
  "${PAI_TAG_ARGS[@]}")
echo "lineage runner: $LT_NAME ($LT_ID) in $SUBNET ($AWS_REGION)"
if [ "${DRY_RUN:-0}" = 1 ]; then
  out=$(aws "${ARGS[@]}" --dry-run 2>&1)
  grep -q DryRunOperation <<<"$out" || die "run-instances --dry-run: $(tr '\n' ' ' <<<"$out" | cut -c1-300)"
  echo "dry run: run-instances would start the runner (nothing was launched)"
  exit 0
fi
IID=$(aws "${ARGS[@]}" --query 'Instances[0].InstanceId' --output text) && [[ "$IID" =~ ^i-[0-9a-f]+$ ]] \
  || die "run-instances failed"
echo "started: $IID"
echo "log: s3://$LAKE/lineage/brief/runner.log (every 30 s while it runs; the graph: lineage/brief/latest.json)"
