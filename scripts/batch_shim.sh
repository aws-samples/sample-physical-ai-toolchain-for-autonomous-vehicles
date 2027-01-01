#!/bin/bash
# =============================================================================
# batch_shim.sh — runs the EC2 runners unchanged in an AWS Batch job container that acts like their Ubuntu VM: sudo is
#   a pass-through (root), shutdown a no-op (the job timeout ends the job), docker the host's socket (sibling
#   containers), and /home/ubuntu a host bind mount, so sibling volume paths match.
# Required env: BUCKET, RUNNER (a script under scripts/), and the runner's env
# =============================================================================
set -uo pipefail
echo "[shim] start: RUNNER=${RUNNER:?} BUCKET=${BUCKET:?}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null 2>&1
# build-essential etc.: AlpaSim's Rust extension builds with cc (the DLAMI has it). docker-compose-v2: docker.io has no
# compose plugin, so `docker compose` fails with "unknown shorthand flag 'f'". SHIM_DOCKER=0: a runner without sibling
# containers (Transfer), whose job mounts no docker socket.
SHIM_DOCKER="${SHIM_DOCKER:-1}"
DOCKER_PKGS=""; [ "$SHIM_DOCKER" = 1 ] && DOCKER_PKGS="docker.io docker-compose-v2"
# shellcheck disable=SC2086
apt-get install -y -q $DOCKER_PKGS awscli git curl unzip ca-certificates jq build-essential pkg-config libssl-dev >/dev/null 2>&1 \
  || { echo "[shim] FAIL: apt bootstrap"; exit 1; }

# The shims come first on PATH. The sudo shim drops sudo's options.
cat > /usr/local/bin/sudo << 'SUDOEOF'
#!/bin/bash
while [ $# -gt 0 ]; do
  case "$1" in
    -E|--preserve-env|-H|-n|-i|-s|-b) shift ;;
    --preserve-env=*) shift ;;
    -u|-g|-p) shift 2 ;;
    [A-Za-z_]*=*) export "$1"; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done
exec "$@"
SUDOEOF
chmod +x /usr/local/bin/sudo
printf '#!/bin/bash\nexit 0\n'   > /usr/local/bin/shutdown && chmod +x /usr/local/bin/shutdown
printf '#!/bin/bash\nexit 0\n'   > /usr/local/sbin/shutdown 2>/dev/null && chmod +x /usr/local/sbin/shutdown || true

# fail early without the host docker socket
if [ "$SHIM_DOCKER" = 1 ]; then
  docker info >/dev/null 2>&1 || { echo "[shim] FAIL: docker socket not reachable (check the volumes of the job definition)"; exit 1; }
fi

mkdir -p /home/ubuntu
export HOME=/home/ubuntu

# AWS CLI v2 for scripts/run_catalog.py only ($PAI_AWS_V2): it needs put-object --if-match, which apt's v1 lacks. v1
# stays the aws on PATH.
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet \
  && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] && { set -a; . "$PINS_ENV"; set +a; } \
  || { echo "[shim] FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
       exit 1; }
rm -f "$PINS_ENV"
AWSCLI_V2_VERSION="$PIN_AWSCLI_V2_VERSION"
AWSCLI_V2_SHA256="$PIN_AWSCLI_V2_SHA256"
AWS_V2_TMP=$(mktemp -d)
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$AWS_V2_TMP/fetch_verified.sh" --quiet \
  && . "$AWS_V2_TMP/fetch_verified.sh" \
  && fetch_verified "https://awscli.amazonaws.com/awscli-exe-linux-x86_64-$AWSCLI_V2_VERSION.zip" "$AWSCLI_V2_SHA256" \
       "$AWS_V2_TMP/awscli.zip" \
  && unzip -q "$AWS_V2_TMP/awscli.zip" -d "$AWS_V2_TMP" \
  && "$AWS_V2_TMP/aws/install" -i /opt/aws-cli-v2 -b /opt/aws-cli-v2/bin >/dev/null \
  || { echo "[shim] FAIL: AWS CLI v2 $AWSCLI_V2_VERSION install (scripts/fetch_verified.sh)"; exit 1; }
rm -rf "$AWS_V2_TMP"
export PAI_AWS_V2=/opt/aws-cli-v2/bin/aws

aws s3 cp "s3://$BUCKET/code/scripts/$RUNNER" /opt/runner.sh \
  || { echo "[shim] FAIL: runner download"; exit 1; }
chmod +x /opt/runner.sh

echo "[shim] exec runner: $RUNNER"
bash /opt/runner.sh
RC=$?
echo "[shim] runner exited rc=$RC"
exit $RC
