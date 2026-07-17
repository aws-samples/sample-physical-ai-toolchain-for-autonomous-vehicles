#!/bin/bash
# =============================================================================
# write-summary.sh — Pipeline completion marker
#
# Writes summary.json to S3 after the curate pipeline finishes.
# This triggers EventBridge → PostProcessSFN (ingest → tag → src → destroy).
#
# Env vars (set by systemd-run from lifecycle step 10):
#   OUTPUT_BUCKET, CHUNK_START, CHUNK_END
# =============================================================================
set -euo pipefail

ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
_OUTPUT_BUCKET="${OUTPUT_BUCKET}"
CLIP_COUNT=$(find /opt/dlami/nvme/av-curate-output/clips -name "*.mp4" 2>/dev/null | wc -l)

echo "Writing summary.json to s3://${_OUTPUT_BUCKET}/av-curate-output/summary.json"
echo "  Chunks: ${CHUNK_START:-unknown}-${CHUNK_END:-unknown}"
echo "  Clips: ${CLIP_COUNT}"

aws s3 cp - "s3://${_OUTPUT_BUCKET}/av-curate-output/summary.json" \
    --content-type application/json \
    --region ${AWS_DEFAULT_REGION:?AWS_DEFAULT_REGION required} <<JSON
{
  "status": "DONE",
  "chunks": "${CHUNK_START:-unknown}-${CHUNK_END:-unknown}",
  "clip_count": ${CLIP_COUNT},
  "ts_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

echo "summary.json written — EventBridge will trigger PostProcessSFN."
