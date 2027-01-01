#!/bin/bash
# =============================================================================
# on_create.sh: the HyperPod lifecycle script. It runs the official SLURM base-config of awslabs/awsome-distributed-ai
# with provisioning_parameters.json, which HyperPod delivers from the same S3 directory.
# =============================================================================
set -euxo pipefail

# The AMI can lack git.
sudo yum install -y git jq htop 2>/dev/null || sudo apt-get install -y git jq htop || true

# The work area is on the NVMe so that the root EBS volume does not fill up. The jobs of every user make their folders
# in it, so it is root's and 1777: the sticky bit stops a user from replacing another user's job folder or scripts.
if [ -d /opt/dlami/nvme ]; then
  sudo mkdir -p /opt/dlami/nvme/work && sudo chown root:root /opt/dlami/nvme/work && sudo chmod 1777 /opt/dlami/nvme/work
  ln -sfn /opt/dlami/nvme/work "$HOME/work" || true
fi

# The hyperpod backend of Step Functions: sfn_inbox.sh reads the S3 inbox every minute and runs sbatch (only on the
# slurmctld node). A failure does not stop the cluster creation: a manual sbatch still works.
install_sfn_inbox() {
  local b r t
  b=$(aws ssm get-parameter --name /pai-auto/artifacts/bucket --query Parameter.Value --output text 2>/dev/null) || return 0
  t=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
  r=$(curl -s -H "X-aws-ec2-metadata-token: $t" http://169.254.169.254/latest/meta-data/placement/region)
  sudo mkdir -p /opt/pai-auto
  echo "$b" | sudo tee /opt/pai-auto/bucket >/dev/null
  echo "$r" | sudo tee /opt/pai-auto/region >/dev/null
  sudo install -m 0755 sfn_inbox.sh sbatch_alpagym.sh /opt/pai-auto/
  sudo tee /etc/systemd/system/pai-sfn-inbox.service >/dev/null <<'UNIT'
[Unit]
Description=physical-ai: submit Step Functions requests (s3 state/hyperpod/inbox) to SLURM
[Service]
Type=oneshot
ExecStart=/opt/pai-auto/sfn_inbox.sh
UNIT
  sudo tee /etc/systemd/system/pai-sfn-inbox.timer >/dev/null <<'UNIT'
[Unit]
Description=physical-ai: poll the Step Functions HyperPod inbox every minute
[Timer]
OnBootSec=5min
OnUnitActiveSec=1min
[Install]
WantedBy=timers.target
UNIT
  sudo systemctl daemon-reload && sudo systemctl enable --now pai-sfn-inbox.timer
}
install_sfn_inbox || echo "[lifecycle] sfn inbox not installed (Step Functions hyperpod backend unavailable)"

# The lifecycle gets no BUCKET, so the bucket comes from SSM and the region from IMDS (docs/pinned-dependencies.md).
IMDS_TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-$(curl -s -H "X-aws-ec2-metadata-token: $IMDS_TOKEN" http://169.254.169.254/latest/meta-data/placement/region)}"
BUCKET=$(aws ssm get-parameter --name /pai-auto/artifacts/bucket --query Parameter.Value --output text) \
  || { echo "[lifecycle] FAIL: cannot read /pai-auto/artifacts/bucket (SSM)"; exit 1; }
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"

# The upstream base-config (MIT-0) runs as root, so it is pinned to a commit.
LCS_REF="${LCS_REF:-$PIN_LCS_REF}"
# An override must also be a 40-hex commit: a branch or a tag can move.
[[ "$LCS_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
  || { echo "[lifecycle] FAIL: LCS_REF='$LCS_REF' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }
LCS_DIR=/tmp/awsome-distributed-ai
if [ ! -d "$LCS_DIR/.git" ]; then
  git init -q "$LCS_DIR" && git -C "$LCS_DIR" remote add origin https://github.com/awslabs/awsome-distributed-ai.git
fi
git -C "$LCS_DIR" fetch -q --depth 1 origin "$LCS_REF" && git -C "$LCS_DIR" checkout -q FETCH_HEAD \
  || { echo "[lifecycle] FAIL: cannot fetch awsome-distributed-ai $LCS_REF"; exit 1; }
BASE="$LCS_DIR/1.architectures/5.sagemaker-hyperpod/LifecycleScripts/base-config"

# HyperPod runs on_create.sh in a copy of SourceS3Uri.
cp -f provisioning_parameters.json "$BASE/provisioning_parameters.json"
cd "$BASE"
python3 lifecycle_script.py \
  -rc /opt/ml/config/resource_config.json \
  provisioning_parameters.json

echo "[lifecycle] on_create done (SLURM provisioned per official base-config)"
