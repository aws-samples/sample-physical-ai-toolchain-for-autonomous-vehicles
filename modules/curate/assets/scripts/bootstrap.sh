#!/bin/bash
# =============================================================================
# bootstrap.sh — Download EC2 Bootstrap (deps only, no auto-download)
#
# Called by CDK UserData on first boot. Installs dependencies and verifies
# the download script is in place. Does NOT start downloading — that's
# triggered manually via SSM Run Command or SSH.
# =============================================================================
set -euo pipefail
exec > >(tee /var/log/download-bootstrap.log) 2>&1

echo "=== Bootstrap started: $(date -u) ==="

# ── Install dependencies ──────────────────────────────────────────────────────
echo "Installing Python deps..."
dnf install -y python3-pip 2>/dev/null || yum install -y python3-pip 2>/dev/null || apt-get install -y python3-pip
pip3 install -q boto3 requests huggingface_hub

# ── Verify download.py exists (extracted from S3 asset zip by UserData) ───────
DOWNLOAD_SCRIPT="/opt/scripts/download.py"
if [[ ! -f "$DOWNLOAD_SCRIPT" ]]; then
    echo "ERROR: $DOWNLOAD_SCRIPT not found. Check UserData asset extraction." >&2
    ls -la /opt/scripts/ 2>/dev/null || echo "  /opt/scripts/ does not exist"
    exit 1
fi

echo "✅ Download instance ready. Scripts at /opt/scripts/"
echo "   Trigger downloads via:"
echo "     ./scripts/trigger-download.sh --chunks 0-1 --sensors all"
echo "   Or directly:"
echo "     aws ssm send-command --instance-ids <id> --document-name AWS-RunShellScript \\"
echo "       --parameters '{\"commands\":[\"cd /opt/scripts && ./run-download.sh 0 1 all\"]}'"
echo "=== Bootstrap finished: $(date -u) ==="
