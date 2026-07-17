#!/bin/bash
# =============================================================================
# trigger-download.sh — Trigger download from the gateway (SSM Run Command)
#
# Usage:
#   ./scripts/trigger-download.sh --chunks 0-1 [--sensors all]
#   ./scripts/trigger-download.sh --chunks 5-9 --sensors minimal
#
# Sends SSM Run Command to the download instance to start downloading.
# =============================================================================
set -euo pipefail

REGION="${AWS_DEFAULT_REGION:-us-east-2}"
CHUNK_RANGE=""
SENSORS="all"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --chunks) CHUNK_RANGE="$2"; shift 2 ;;
        --sensors) SENSORS="$2"; shift 2 ;;
        --region) REGION="$2"; shift 2 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

if [[ -z "$CHUNK_RANGE" ]]; then
    echo "Usage: $0 --chunks <start>-<end> [--sensors all|minimal]"
    exit 1
fi

CHUNK_START="${CHUNK_RANGE%-*}"
CHUNK_END="${CHUNK_RANGE#*-}"

# Resolve download instance from the AutoScalingGroup (CFN output DownloadAsgName).
# The instance runs in whichever AZ had capacity, so we look it up at runtime
# rather than relying on a fixed instance id.
ASG_NAME=$(aws cloudformation describe-stacks \
    --stack-name idp-curate-download \
    --region "$REGION" \
    --query 'Stacks[0].Outputs[?OutputKey==`DownloadAsgName`].OutputValue' \
    --output text)

if [[ -z "$ASG_NAME" || "$ASG_NAME" == "None" ]]; then
    echo "ERROR: Could not find download ASG. Is idp-curate-download deployed?" >&2
    exit 1
fi

INSTANCE_ID=$(aws autoscaling describe-auto-scaling-groups \
    --auto-scaling-group-names "$ASG_NAME" \
    --region "$REGION" \
    --query 'AutoScalingGroups[0].Instances[?LifecycleState==`InService`]|[0].InstanceId' \
    --output text)

if [[ -z "$INSTANCE_ID" || "$INSTANCE_ID" == "None" ]]; then
    echo "ERROR: Download ASG '$ASG_NAME' has no InService instance yet. Wait for it to come up." >&2
    exit 1
fi

echo "Triggering download on $INSTANCE_ID:"
echo "  Chunks: ${CHUNK_START}-${CHUNK_END}"
echo "  Sensors: ${SENSORS}"
echo "  Region: ${REGION}"

# Scale timeout with chunk count: ~20 min/chunk (lidar is ~32GB) + 10 min buffer
NUM_CHUNKS=$(( CHUNK_END - CHUNK_START + 1 ))
TIMEOUT_SECS=$(( NUM_CHUNKS * 1500 + 600 ))
# Cap at SSM max (48 hours) and floor at 1 hour
[[ $TIMEOUT_SECS -lt 3600 ]] && TIMEOUT_SECS=3600
[[ $TIMEOUT_SECS -gt 172800 ]] && TIMEOUT_SECS=172800

echo "  Timeout: ${TIMEOUT_SECS}s (~$(( TIMEOUT_SECS / 60 )) min)"

CMD_ID=$(aws ssm send-command \
    --instance-ids "$INSTANCE_ID" \
    --region "$REGION" \
    --document-name "AWS-RunShellScript" \
    --parameters "{\"commands\":[\"cd /opt/scripts && bash run-download.sh $CHUNK_START $CHUNK_END $SENSORS\"]}" \
    --timeout-seconds $TIMEOUT_SECS \
    --query 'Command.CommandId' \
    --output text)

echo "✅ SSM Command sent: $CMD_ID"
echo ""
echo "Monitor progress:"
echo "  aws ssm get-command-invocation --command-id $CMD_ID --instance-id $INSTANCE_ID --region $REGION"
echo "  # Or check logs on instance:"
echo "  aws ssm send-command --instance-ids $INSTANCE_ID --region $REGION \\"
echo "    --document-name AWS-RunShellScript \\"
echo "    --parameters '{\"commands\":[\"tail -20 /var/log/download-chunk${CHUNK_START}-${CHUNK_END}.log\"]}'"
