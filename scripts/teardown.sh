#!/usr/bin/env bash
# teardown.sh — Full IDP teardown: stacks + retained S3 buckets + SSM params + secrets.
#
# Usage:
#   ./scripts/teardown.sh [--region <r>] [--yes] [--dry-run] [--keep-credentials]
#
# What this does (in order):
#   1. cdk destroy all 7 modules in reverse deploy order (via deploy.sh)
#   1b. Clean GuardDuty-injected VPC endpoints and security groups that block VPC deletion
#   2. Empty and delete all idp-* S3 buckets in the target region (retained buckets)
#   3. Delete all /idp/* SSM parameters
#   4. Delete /idp/credentials/ngc-pull-secret from Secrets Manager
#   6. Deregister orphaned Image Builder AMIs + snapshots, delete idp log groups
#      and idp-* EC2 key pairs (not owned by CloudFormation)
#   5. Print a verification summary
#
# NOTE: AWS GuardDuty injects managed security groups and VPC endpoints into VPCs.
# These are not owned by CloudFormation and must be removed before the VPC can be
# deleted. This script handles that automatically in step 1b.
#
# Flags:
#   --keep-credentials   Skip step 3+4 for /idp/credentials/* and /idp/shared/* params.
#                        Use when you plan to redeploy soon and don't want to re-enter creds.
#   --keep-buckets <g>   Glob pattern of bucket names to preserve (skipped during
#                        empty/delete). Example: --keep-buckets 'idp-curate-source-*'
#   --yes                Skip confirmation prompt (required for CI/scripted use)
#   --dry-run            Print what would be done without doing it
#   --region <r>         Target region (default: us-east-2)
#
# Exit codes: 0=ok 1=usage 2=precheck 3=partial-failure
set -euo pipefail
IFS=$'\n\t'

REGION="us-east-2"
DRY_RUN=false
ASSUME_YES=false
KEEP_CREDENTIALS=false
KEEP_BUCKETS=""
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: ./scripts/teardown.sh [OPTIONS]

Full IDP teardown: destroys all CDK stacks and cleans up retained resources.

Options:
  --region <r>         AWS region (default: us-east-2)
  --yes                Skip confirmation prompt
  --dry-run            Print actions without executing
  --keep-credentials   Preserve /idp/credentials/* and /idp/shared/* SSM params
  --keep-buckets <g>   Preserve buckets matching glob (e.g. 'idp-curate-source-*')
  --help, -h           Show this help
EOF
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)        REGION="$2"; shift 2 ;;
    --yes)           ASSUME_YES=true; shift ;;
    --dry-run)       DRY_RUN=true; shift ;;
    --keep-credentials) KEEP_CREDENTIALS=true; shift ;;
    --keep-buckets)  KEEP_BUCKETS="$2"; shift 2 ;;
    --help|-h)       usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 1 ;;
  esac
done

log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
run() {
  if "$DRY_RUN"; then echo "[DRY-RUN] $*"; else "$@"; fi
}

# ── Confirm ──────────────────────────────────────────────────────────────────
if ! "$ASSUME_YES" && ! "$DRY_RUN"; then
  echo ""
  echo "⚠️  This will DESTROY all IDP stacks and retained S3 data in region: $REGION"
  echo "   Account: $(aws sts get-caller-identity --query Account --output text 2>/dev/null)"
  if "$KEEP_CREDENTIALS"; then
    echo "   Credentials: PRESERVED (--keep-credentials)"
  else
    echo "   Credentials: DELETED (all /idp/* SSM params + Secrets Manager secrets)"
  fi
  if [[ -n "$KEEP_BUCKETS" ]]; then
    echo "   Buckets:     PRESERVED pattern: $KEEP_BUCKETS"
  fi
  echo ""
  read -r -p "Type 'yes' to continue: " confirm
  [[ "$confirm" == "yes" ]] || { echo "Aborted."; exit 0; }
  echo ""
fi

# ── Step 1: CDK destroy (reverse order, via deploy.sh) ───────────────────────
log "=== Phase 1: CDK destroy (reverse order) ==="
if ! "$DRY_RUN"; then
  cd "$REPO_ROOT"
  # Run deploy.sh destroy --all — it empties retained buckets per module before
  # running cdk destroy.
  DESTROY_ARGS=(destroy --all --yes --region "$REGION")
  [[ -n "$KEEP_BUCKETS" ]] && DESTROY_ARGS+=(--keep-buckets "$KEEP_BUCKETS")
  bash "$REPO_ROOT/deploy.sh" "${DESTROY_ARGS[@]}" || {
    log "WARNING: deploy.sh destroy reported errors — continuing with manual cleanup"
  }
else
  log "[DRY-RUN] Would run: ./deploy.sh destroy --all --yes --region $REGION${KEEP_BUCKETS:+ --keep-buckets $KEEP_BUCKETS}"
fi

# ── Step 1a: Force-delete any DELETE_FAILED stacks ────────────────────────────
log "=== Phase 1a: Clean up DELETE_FAILED stacks ==="
# After `cdk destroy`, stacks may be stuck in DELETE_FAILED due to resources
# that CFN couldn't delete (ENIs in VPC, non-empty subnets, etc.). We retry
# with --retain-resources to unblock, then clean the retained resources below.
DELETE_FAILED_STACKS=$(aws cloudformation list-stacks --region "$REGION" \
  --stack-status-filter DELETE_FAILED \
  --query "StackSummaries[?starts_with(StackName,'idp-')].StackName" \
  --output text 2>/dev/null || true)

for stack in $DELETE_FAILED_STACKS; do
  [[ -z "$stack" ]] && continue
  log "  Stack $stack stuck in DELETE_FAILED — retrying with --retain-resources"
  # Get the resources that failed to delete
  FAILED_RESOURCES=$(aws cloudformation describe-stack-resources --stack-name "$stack" \
    --region "$REGION" \
    --query "StackResources[?ResourceStatus=='DELETE_FAILED'].LogicalResourceId" \
    --output text 2>/dev/null || true)
  if [[ -z "$FAILED_RESOURCES" ]]; then
    # Fallback: retain all remaining resources
    FAILED_RESOURCES=$(aws cloudformation describe-stack-resources --stack-name "$stack" \
      --region "$REGION" \
      --query "StackResources[?ResourceStatus!='DELETE_COMPLETE'].LogicalResourceId" \
      --output text 2>/dev/null || true)
  fi
  if [[ -n "$FAILED_RESOURCES" ]]; then
    # shellcheck disable=SC2086
    run aws cloudformation delete-stack --stack-name "$stack" --region "$REGION" \
      --retain-resources $FAILED_RESOURCES 2>&1 || true
    log "  Waiting for $stack deletion..."
    run aws cloudformation wait stack-delete-complete --stack-name "$stack" \
      --region "$REGION" 2>/dev/null || \
      log "  WARNING: $stack may still be deleting"
  fi
done

# ── Step 1b: Clean GuardDuty + orphan VPC artifacts (blocks VPC deletion) ──────
log "=== Phase 1b: Remove VPC endpoints, ENIs, and security groups ==="
# GuardDuty injects VPC endpoints and managed SGs into VPCs. Lambda-in-VPC
# and other services can leave ENIs behind. CloudFormation cannot delete the
# VPC (DependencyViolation) until ALL of these are removed first.
VPCS=$(aws ec2 describe-vpcs --region "$REGION" \
  --filters "Name=tag:aws:cloudformation:stack-name,Values=idp-*" \
  --query 'Vpcs[].VpcId' --output text 2>/dev/null || true)
# Also check for any idp-* VPCs by Name tag
VPCS+=" $(aws ec2 describe-vpcs --region "$REGION" \
  --query "Vpcs[?Tags[?Key=='Name'&&starts_with(Value,'idp-')]].VpcId" \
  --output text 2>/dev/null || true)"
# Deduplicate
VPCS=$(echo "$VPCS" | tr ' \t' '\n' | sort -u | grep -v '^$' || true)

for vpc in $VPCS; do
  [[ -z "$vpc" ]] && continue
  log "  Cleaning VPC $vpc..."

  # Delete VPC endpoints (GuardDuty or otherwise)
  ENDPOINTS=$(aws ec2 describe-vpc-endpoints \
    --filters "Name=vpc-id,Values=$vpc" --region "$REGION" \
    --query 'VpcEndpoints[?State!=`deleted`].VpcEndpointId' \
    --output text 2>/dev/null || true)
  for ep in $ENDPOINTS; do
    [[ -z "$ep" ]] && continue
    log "    Deleting VPC endpoint $ep"
    run aws ec2 delete-vpc-endpoints --vpc-endpoint-ids "$ep" --region "$REGION" >/dev/null
  done

  # Detach and delete orphan ENIs (Lambda-in-VPC, ELB, etc.)
  ENIS=$(aws ec2 describe-network-interfaces \
    --filters "Name=vpc-id,Values=$vpc" --region "$REGION" \
    --query 'NetworkInterfaces[].{Id:NetworkInterfaceId,Att:Attachment.AttachmentId,Status:Attachment.Status}' \
    --output json 2>/dev/null || echo '[]')
  echo "$ENIS" | python3 -c "
import json, sys, subprocess
enis = json.load(sys.stdin)
for eni in enis:
    eni_id = eni['Id']
    att_id = eni.get('Att')
    if att_id and eni.get('Status') != 'detaching':
        subprocess.run(['aws', 'ec2', 'detach-network-interface',
            '--attachment-id', att_id, '--force',
            '--region', '$REGION'], capture_output=True)
        import time; time.sleep(2)
    subprocess.run(['aws', 'ec2', 'delete-network-interface',
        '--network-interface-id', eni_id,
        '--region', '$REGION'], capture_output=True)
    print(f'    Cleaned ENI {eni_id}')" 2>/dev/null || true

  # Delete non-default security groups
  ALL_SGS=$(aws ec2 describe-security-groups \
    --filters "Name=vpc-id,Values=$vpc" --region "$REGION" \
    --query 'SecurityGroups[?GroupName!=`default`].GroupId' \
    --output text 2>/dev/null || true)
  for sg in $ALL_SGS; do
    [[ -z "$sg" ]] && continue
    log "    Deleting security group $sg"
    run aws ec2 delete-security-group --group-id "$sg" --region "$REGION" 2>/dev/null || true
  done

  # Delete subnets
  SUBNETS=$(aws ec2 describe-subnets \
    --filters "Name=vpc-id,Values=$vpc" --region "$REGION" \
    --query 'Subnets[].SubnetId' --output text 2>/dev/null || true)
  for subnet in $SUBNETS; do
    [[ -z "$subnet" ]] && continue
    log "    Deleting subnet $subnet"
    run aws ec2 delete-subnet --subnet-id "$subnet" --region "$REGION" 2>/dev/null || true
  done

  # Detach and delete internet gateways
  IGWS=$(aws ec2 describe-internet-gateways \
    --filters "Name=attachment.vpc-id,Values=$vpc" --region "$REGION" \
    --query 'InternetGateways[].InternetGatewayId' --output text 2>/dev/null || true)
  for igw in $IGWS; do
    [[ -z "$igw" ]] && continue
    log "    Detaching + deleting IGW $igw"
    run aws ec2 detach-internet-gateway --internet-gateway-id "$igw" --vpc-id "$vpc" --region "$REGION" 2>/dev/null || true
    run aws ec2 delete-internet-gateway --internet-gateway-id "$igw" --region "$REGION" 2>/dev/null || true
  done

  # Delete route tables (non-main)
  RTS=$(aws ec2 describe-route-tables \
    --filters "Name=vpc-id,Values=$vpc" --region "$REGION" \
    --query 'RouteTables[?Associations[0].Main!=`true`].RouteTableId' \
    --output text 2>/dev/null || true)
  for rt in $RTS; do
    [[ -z "$rt" ]] && continue
    run aws ec2 delete-route-table --route-table-id "$rt" --region "$REGION" 2>/dev/null || true
  done

  # GuardDuty re-injection guard: GuardDuty automatically recreates its managed
  # security group (GuardDutyManagedSecurityGroup-<vpc>) seconds after deletion.
  # If it reappears, the VPC delete fails with DependencyViolation. Retry the
  # VPC delete a few times, re-sweeping any (re-injected) non-default SGs first.
  log "    Deleting VPC $vpc"
  vpc_deleted=false
  for attempt in 1 2 3 4 5; do
    if "$DRY_RUN"; then
      echo "[DRY-RUN] aws ec2 delete-vpc --vpc-id $vpc --region $REGION"
      vpc_deleted=true; break
    fi
    # Re-sweep any non-default SGs that reappeared (GuardDuty re-injection)
    for sg in $(aws ec2 describe-security-groups \
        --filters "Name=vpc-id,Values=$vpc" --region "$REGION" \
        --query 'SecurityGroups[?GroupName!=`default`].GroupId' \
        --output text 2>/dev/null || true); do
      [[ -z "$sg" ]] && continue
      aws ec2 delete-security-group --group-id "$sg" --region "$REGION" 2>/dev/null || true
    done
    if aws ec2 delete-vpc --vpc-id "$vpc" --region "$REGION" 2>/dev/null; then
      vpc_deleted=true; break
    fi
    log "    VPC $vpc delete attempt $attempt failed (likely GuardDuty SG re-injection) — retrying in 8s"
    sleep 8
  done
  "$vpc_deleted" || \
    log "  WARNING: VPC $vpc could not be deleted after retries (may have remaining dependencies)"
done

# ── Step 2: Mop up any remaining idp-* S3 buckets ────────────────────────────
log "=== Phase 2: Empty and delete remaining idp-* S3 buckets in $REGION ==="
REMAINING_BUCKETS=$(aws s3api list-buckets \
  --query "Buckets[?starts_with(Name,'idp-')].Name" \
  --output text 2>/dev/null | tr '\t' '\n' | grep -v '^None$' | grep -v '^$' || true)

for bucket in $REMAINING_BUCKETS; do
  [[ -z "$bucket" ]] && continue
  # shellcheck disable=SC2053
  if [[ -n "$KEEP_BUCKETS" && "$bucket" == $KEEP_BUCKETS ]]; then
    log "  KEEP (matches --keep-buckets '$KEEP_BUCKETS'): $bucket"
    continue
  fi
  bregion=$(aws s3api get-bucket-location --bucket "$bucket" \
    --query 'LocationConstraint' --output text 2>/dev/null || echo "unknown")
  [[ "$bregion" == "None" ]] && bregion="us-east-1"
  [[ "$bregion" != "$REGION" ]] && continue

  log "  Emptying $bucket..."
  if ! "$DRY_RUN"; then
    # Remove all object versions (versioned buckets)
    aws s3api list-object-versions --bucket "$bucket" \
      --query '{Objects: Versions[].{Key:Key,VersionId:VersionId}, Markers: DeleteMarkers[].{Key:Key,VersionId:VersionId}}' \
      --output json 2>/dev/null | python3 -c "
import json, sys, boto3
data = json.load(sys.stdin)
objs = (data.get('Objects') or []) + (data.get('Markers') or [])
if objs:
    c = boto3.client('s3', region_name='$REGION')
    for i in range(0, len(objs), 1000):
        c.delete_objects(Bucket='$bucket', Delete={'Objects': objs[i:i+1000]})
" 2>/dev/null || true
    aws s3 rm "s3://${bucket}" --recursive --region "$REGION" 2>&1 | tail -1 || true
    aws s3 rb "s3://${bucket}" --region "$REGION" 2>&1 && \
      log "  ✅ Deleted $bucket" || \
      log "  ⚠️  Could not delete $bucket (may still have objects)"
  else
    log "[DRY-RUN] Would empty and delete s3://$bucket"
  fi
done

# ── Step 3: Delete /idp/* SSM parameters ─────────────────────────────────────
log "=== Phase 3: Delete /idp/* SSM parameters in $REGION ==="
ALL_PARAMS=$(aws ssm get-parameters-by-path \
  --path /idp --recursive --region "$REGION" \
  --query 'Parameters[].Name' --output json 2>/dev/null || echo "[]")

PARAMS_TO_DELETE=$(echo "$ALL_PARAMS" | python3 -c "
import json, sys
params = json.load(sys.stdin)
keep = '$KEEP_CREDENTIALS' == 'true'
for p in params:
    if keep and (p.startswith('/idp/credentials') or p.startswith('/idp/shared')):
        print(f'  SKIP (--keep-credentials): {p}', file=sys.stderr)
        continue
    print(p)
")

for param in $PARAMS_TO_DELETE; do
  [[ -z "$param" ]] && continue
  log "  Deleting SSM: $param"
  run aws ssm delete-parameter --name "$param" --region "$REGION" 2>&1 | grep -v "^$" || true
done

if "$KEEP_CREDENTIALS"; then
  log "  (Preserved /idp/credentials/* and /idp/shared/* per --keep-credentials)"
fi

# ── Step 4: Delete Secrets Manager secrets ───────────────────────────────────
log "=== Phase 4: Delete Secrets Manager secrets ==="
SECRET="/idp/credentials/ngc-pull-secret"
if ! "$KEEP_CREDENTIALS"; then
  if aws secretsmanager describe-secret --secret-id "$SECRET" \
      --region "$REGION" >/dev/null 2>&1; then
    log "  Deleting secret: $SECRET"
    run aws secretsmanager delete-secret \
      --secret-id "$SECRET" \
      --force-delete-without-recovery \
      --region "$REGION" 2>&1 | grep -v "^$" || true
  else
    log "  Secret $SECRET not found — skipping"
  fi
else
  log "  Skipping secret deletion (--keep-credentials)"
fi

# ── Step 6: Orphaned Image Builder AMIs, snapshots, log groups, key pairs ─────
# These resources are created by the curate Image Builder pipeline and various
# Lambdas/instances but are NOT owned by CloudFormation (AMIs are baked, log
# groups auto-created, key pairs SSM-managed). They persist after cdk destroy
# and accumulate across redeploy cycles. Clean them here so a redeploy starts
# from a truly clean slate.
log "=== Phase 6: Orphaned AMIs, snapshots, log groups, key pairs ==="

# 6a. Deregister idp-* AMIs and delete their backing EBS snapshots
AMI_JSON=$(aws ec2 describe-images --owners self --region "$REGION" \
  --filters "Name=name,Values=idp-*" \
  --query 'Images[].{Id:ImageId,Name:Name,Snaps:BlockDeviceMappings[].Ebs.SnapshotId}' \
  --output json 2>/dev/null || echo "[]")

echo "$AMI_JSON" | python3 -c "
import json, sys
for img in json.load(sys.stdin):
    print(img['Id'])
    for s in (img.get('Snaps') or []):
        if s: print('SNAP:' + s)
" 2>/dev/null | while read -r line; do
  [[ -z "$line" ]] && continue
  if [[ "$line" == SNAP:* ]]; then
    snap="${line#SNAP:}"
    log "  Deleting snapshot: $snap"
    run aws ec2 delete-snapshot --snapshot-id "$snap" --region "$REGION" 2>&1 | grep -v "^$" || true
  else
    log "  Deregistering AMI: $line"
    run aws ec2 deregister-image --image-id "$line" --region "$REGION" 2>&1 | grep -v "^$" || true
  fi
done

# 6b. Delete idp-related CloudWatch log groups
for prefix in "/aws/lambda/idp-" "/idp/" "/aws/imagebuilder/idp-" "/aws/ecs/idp-" "/aws/sagemaker/idp-"; do
  LGS=$(aws logs describe-log-groups --region "$REGION" \
    --log-group-name-prefix "$prefix" \
    --query 'logGroups[].logGroupName' --output text 2>/dev/null || true)
  for lg in $LGS; do
    [[ -z "$lg" ]] && continue
    log "  Deleting log group: $lg"
    run aws logs delete-log-group --log-group-name "$lg" --region "$REGION" 2>&1 | grep -v "^$" || true
  done
done

# 6c. Delete idp-* EC2 key pairs
KEYS=$(aws ec2 describe-key-pairs --region "$REGION" \
  --filters "Name=key-name,Values=idp-*" \
  --query 'KeyPairs[].KeyName' --output text 2>/dev/null || true)
for key in $KEYS; do
  [[ -z "$key" ]] && continue
  log "  Deleting key pair: $key"
  run aws ec2 delete-key-pair --key-name "$key" --region "$REGION" 2>&1 | grep -v "^$" || true
done

# ── Step 5: Verify clean state ───────────────────────────────────────────────
log "=== Phase 5: Verification ==="
if ! "$DRY_RUN"; then
  REMAINING_STACKS_JSON=$(aws cloudformation list-stacks --region "$REGION" \
    --stack-status-filter CREATE_COMPLETE UPDATE_COMPLETE ROLLBACK_COMPLETE REVIEW_IN_PROGRESS \
    --query "StackSummaries[?starts_with(StackName,'idp-')].{Name:StackName,Status:StackStatus}" \
    --output json 2>/dev/null || echo "[]")
  STACK_COUNT=$(echo "$REMAINING_STACKS_JSON" | python3 -c "import json,sys; print(len(json.load(sys.stdin)))" 2>/dev/null || echo "?")

  REMAINING_BUCKETS_FINAL=$(aws s3api list-buckets \
    --query "Buckets[?starts_with(Name,'idp-')].Name" \
    --output json 2>/dev/null | python3 -c "
import fnmatch, json, sys, boto3
buckets = json.load(sys.stdin)
keep = '$KEEP_BUCKETS'
s3 = boto3.client('s3')
for b in buckets:
    if keep and fnmatch.fnmatch(b, keep):
        continue
    try:
        loc = s3.get_bucket_location(Bucket=b)['LocationConstraint'] or 'us-east-1'
        if loc == '$REGION':
            print(b)
    except: pass
" 2>/dev/null || true)

  REMAINING_PARAMS=$(aws ssm get-parameters-by-path \
    --path /idp --recursive --region "$REGION" \
    --query 'Parameters[].Name' --output json 2>/dev/null || echo "[]")
  PARAM_COUNT=$(echo "$REMAINING_PARAMS" | python3 -c "import json,sys; print(len(json.load(sys.stdin)))" 2>/dev/null || echo "?")

  REMAINING_AMIS=$(aws ec2 describe-images --owners self --region "$REGION" \
    --filters "Name=name,Values=idp-*" \
    --query 'length(Images)' --output text 2>/dev/null || echo "?")
  REMAINING_LGS=$(aws logs describe-log-groups --region "$REGION" \
    --query "length(logGroups[?starts_with(logGroupName,'/aws/lambda/idp-') || starts_with(logGroupName,'/idp/') || starts_with(logGroupName,'/aws/imagebuilder/idp-')])" \
    --output text 2>/dev/null || echo "?")

  echo ""
  echo "── Remaining CFN stacks (active): $STACK_COUNT ──"
  if [[ "$STACK_COUNT" != "0" ]]; then
    echo "$REMAINING_STACKS_JSON" | python3 -c "
import json, sys
for s in json.load(sys.stdin): print(f'  {s[\"Name\"]}: {s[\"Status\"]}')" 2>/dev/null || true
  else
    echo "  (none)"
  fi
  echo "── Remaining idp-* S3 buckets in $REGION ──"
  if [[ -n "$KEEP_BUCKETS" ]]; then
    echo "  (excluding preserved pattern: $KEEP_BUCKETS)"
  fi
  if [[ -z "$REMAINING_BUCKETS_FINAL" ]]; then
    echo "  (none)"
  else
    echo "$REMAINING_BUCKETS_FINAL"
  fi
  echo "── Remaining /idp/* SSM params: $PARAM_COUNT ──"
  if "$KEEP_CREDENTIALS"; then
    echo "  (Credentials preserved as requested)"
  fi
  echo "── Remaining idp-* AMIs: $REMAINING_AMIS | idp log groups: $REMAINING_LGS ──"
  echo ""
  if [[ "$STACK_COUNT" == "0" && -z "$REMAINING_BUCKETS_FINAL" ]] && \
     ( [[ "$PARAM_COUNT" == "0" ]] || "$KEEP_CREDENTIALS" ); then
    log "✅ Teardown complete — environment is clean"
  else
    log "⚠️  Some resources may remain — review above"
    [[ "$STACK_COUNT" != "0" ]] && log "  → Stacks: run 'aws cloudformation delete-stack --stack-name <name>' for any stuck stacks"
    [[ -n "$REMAINING_BUCKETS_FINAL" ]] && log "  → Buckets: empty and delete manually"
    [[ "$PARAM_COUNT" != "0" ]] && ! "$KEEP_CREDENTIALS" && log "  → SSM: aws ssm delete-parameters-by-path --path /idp --recursive"
    exit 3
  fi
else
  log "[DRY-RUN] Teardown simulation complete"
fi
