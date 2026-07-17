#!/bin/bash
# =============================================================================
# run-download.sh — Trigger NVIDIA data download with parameters
#
# Usage:
#   ./run-download.sh <chunk_start> <chunk_end> [sensors]
#
# Examples:
#   ./run-download.sh 0 1         # Download chunks 0 and 1, all sensors
#   ./run-download.sh 0 4 all     # Download chunks 0-4, all sensors
#   ./run-download.sh 5 5 minimal # Download chunk 5, minimal cameras only
#
# Runs download.py with the specified chunk range. Logs to /var/log/download.log.
# =============================================================================
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <chunk_start> <chunk_end> [sensors]"
    echo "  sensors: all (default) | minimal | cameras_only"
    exit 1
fi

export CHUNK_START="$1"
export CHUNK_END="$2"
export SENSORS="${3:-all}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-$(TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60') && curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)}"

# Resolve HF token from SSM
export HF_TOKEN=$(aws ssm get-parameter \
    --name /idp/credentials/hf-token \
    --with-decryption \
    --region "$AWS_DEFAULT_REGION" \
    --query Parameter.Value \
    --output text 2>/dev/null || echo "")

if [[ -z "$HF_TOKEN" ]]; then
    echo "WARNING: HF_TOKEN empty — gated datasets will fail"
fi

# Resolve destination bucket from SSM
export DEST_BUCKET=$(aws ssm get-parameter \
    --name /idp/curate/source-bucket \
    --region "$AWS_DEFAULT_REGION" \
    --query Parameter.Value \
    --output text 2>/dev/null || echo "")

if [[ -z "$DEST_BUCKET" ]]; then
    echo "ERROR: Could not resolve /idp/curate/source-bucket from SSM" >&2
    exit 1
fi

LOGFILE="/var/log/download-chunk${CHUNK_START}-${CHUNK_END}.log"
echo "=== Download started: $(date -u) ===" | tee "$LOGFILE"
echo "  Chunks: ${CHUNK_START}-${CHUNK_END}" | tee -a "$LOGFILE"
echo "  Sensors: ${SENSORS}" | tee -a "$LOGFILE"
echo "  Bucket: ${DEST_BUCKET}" | tee -a "$LOGFILE"
echo "  Log: ${LOGFILE}" | tee -a "$LOGFILE"

cd /opt/scripts
python3 download.py >> "$LOGFILE" 2>&1
EXIT=$?

echo "=== Download finished: $(date -u), exit=$EXIT ===" | tee -a "$LOGFILE"
exit $EXIT
