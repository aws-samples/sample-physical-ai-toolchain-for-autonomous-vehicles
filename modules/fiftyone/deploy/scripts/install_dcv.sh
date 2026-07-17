#!/usr/bin/env bash
# install_dcv.sh — NICE DCV + XFCE desktop + Google Chrome + Console Session
# Sourced by bootstrap.sh — inherits all env vars and set -euo pipefail.
#
# Setup (validated 2026-05-19 on us-east-2 g6e.4xlarge):
#   1. XFCE desktop + LightDM (display manager with autologin)
#   2. Chrome 146 (pinned — 148+ broke WebGL)
#   3. DCV server + DCV-GL + web-viewer
#   4. LightDM starts Xorg on :0 with NVIDIA → XFCE autologin for ubuntu
#   5. DCV console session attaches to that Xorg → native GPU WebGL
#
# Why console session (not virtual):
#   Console session attaches directly to the LightDM Xorg display which has
#   native NVIDIA GLX. Chrome gets hardware WebGL without DCV-GL bridging.
#   Virtual sessions require a separate Xorg + DCV-GL to bridge GL calls,
#   which is more complex and fragile.
#
# Access via: https://<IP>:8443 — username: ubuntu, password from SSM
#
# Reusable across modules. Two knobs (env vars, with FiftyOne-compatible defaults):
#   DCV_PW_PARAM      — SSM SecureString param holding the desktop password
#                       (default: /idp/fiftyone/dcv-password)
#   DCV_SESSION_NAME  — DCV console session name (default: fiftyone-session)
# The file is intended to be byte-identical everywhere it is used; callers set
# the two vars before sourcing it (see each module's bootstrap).

echo "=== install_dcv.sh: DCV + XFCE + Chrome setup ==="

export DEBIAN_FRONTEND=noninteractive
DCV_PW_PARAM="${DCV_PW_PARAM:-/idp/fiftyone/dcv-password}"
DCV_SESSION_NAME="${DCV_SESSION_NAME:-fiftyone-session}"

# Self-contained apt retry helper so this script is byte-identical across modules
# regardless of the host bootstrap's apt_retry flavor (fiftyone wraps apt-get;
# alpasim runs the raw command). _dcv_apt always calls apt-get itself.
_dcv_apt() {
    local attempt=0
    until apt-get "$@"; do
        attempt=$((attempt + 1))
        [ "$attempt" -ge 30 ] && { echo "apt-get failed after 30 attempts" >&2; exit 1; }
        echo "apt-get failed, retrying in 10s (attempt $attempt/30)..."
        sleep 10
    done
}

# ── Fix fuse3 package corruption (common on DL AMIs after unattended-upgrades) ─
if dpkg -l fuse3 2>/dev/null | grep -qE "^iU|^rU|^rc"; then
    echo "Fixing corrupted fuse3 package..."
    dpkg --force-all --purge fuse3 2>/dev/null || true
    apt-get install -f -y 2>/dev/null || true
fi

# ── 1. XFCE Desktop + LightDM ─────────────────────────────────────────────────
echo "[1/5] Installing XFCE desktop + LightDM..."
_dcv_apt install -y xfce4 xfce4-terminal dbus-x11 lightdm
echo /usr/sbin/lightdm > /etc/X11/default-display-manager
systemctl set-default graphical.target

# Configure LightDM autologin for ubuntu (no login screen needed — headless server)
mkdir -p /etc/lightdm/lightdm.conf.d
cat > /etc/lightdm/lightdm.conf.d/50-autologin.conf << 'LIGHTDMCONF'
[Seat:*]
autologin-user=ubuntu
autologin-user-timeout=0
user-session=xfce
LIGHTDMCONF
echo "[1/5] XFCE + LightDM installed"

# ── 2. Google Chrome 146 (pinned) ─────────────────────────────────────────────
CHROME_VERSION="146.0.7680.164"
echo "[2/5] Installing Google Chrome ${CHROME_VERSION}..."
cd /tmp
wget -q "https://dl.google.com/linux/chrome/deb/pool/main/g/google-chrome-stable/google-chrome-stable_${CHROME_VERSION}-1_amd64.deb" -O chrome-pinned.deb
_dcv_apt install -y ./chrome-pinned.deb
rm -f chrome-pinned.deb

# Pin to prevent auto-upgrade past 146 (148+ broke WebGL in DCV)
cat > /etc/apt/preferences.d/pin-chrome << 'PINCHROME'
Package: google-chrome-stable
Pin: version 146.*
Pin-Priority: 1001
PINCHROME

# Chrome .desktop with WebGL flags
mkdir -p /home/ubuntu/.local/share/applications
cat > /home/ubuntu/.local/share/applications/google-chrome.desktop << 'CHROMEDESKTOP'
[Desktop Entry]
Version=1.0
Name=Google Chrome
Exec=google-chrome-stable --enable-webgl --ignore-gpu-blocklist --enable-gpu-rasterization %U
Terminal=false
Icon=google-chrome
Type=Application
Categories=Network;
CHROMEDESKTOP
chown -R ubuntu:ubuntu /home/ubuntu/.local/share/applications
echo "[2/5] Chrome ${CHROME_VERSION} installed + pinned"

# ── 3. NICE DCV Server + GL + Web Viewer ──────────────────────────────────────
echo "[3/5] Installing NICE DCV..."
cd /tmp
wget -q https://d1uj6qtbmh3dt5.cloudfront.net/NICE-GPG-KEY
gpg --batch --no-tty --import NICE-GPG-KEY
wget -q https://d1uj6qtbmh3dt5.cloudfront.net/nice-dcv-ubuntu2204-x86_64.tgz
tar -xzf nice-dcv-ubuntu2204-x86_64.tgz
cd nice-dcv-*-x86_64
_dcv_apt install -y \
    ./nice-dcv-server_*.deb \
    ./nice-dcv-web-viewer_*.deb \
    ./nice-xdcv_*.deb \
    ./nice-dcv-gl_*.deb
cd /
rm -rf /tmp/nice-dcv-* /tmp/NICE-GPG-KEY

# DCV configuration
cat > /etc/dcv/dcv.conf << 'DCVCONF'
[license]
[log]
level="info"

[session-management]

[session-management/defaults]

[display]

[connectivity]
web-port=8443
web-use-https=true
idle-timeout=0

[security]
authentication="system"
DCVCONF
echo "[3/5] DCV installed"

# ── 4. DCV password + Xorg config ─────────────────────────────────────────────
echo "[4/5] Configuring DCV password + Xorg..."
DCV_PASSWORD=$(aws ssm get-parameter \
    --name "${DCV_PW_PARAM}" \
    --with-decryption \
    --query Parameter.Value \
    --output text \
    --region "${AWS_DEFAULT_REGION}" 2>/dev/null) || true
if [ -z "$DCV_PASSWORD" ] || [ "$DCV_PASSWORD" = "None" ]; then
    # Self-heal: the password param may not exist on a fresh deploy (the CDK
    # stack does not pre-seed it). Generate a strong random password and store
    # it as a SecureString so the desktop is reachable and the value is
    # retrievable later. Requires ssm:PutParameter on ${DCV_PW_PARAM} (granted
    # in the module's instance role).
    echo "[4/5] ${DCV_PW_PARAM} not found — generating and storing a new password."
    # SIGPIPE-safe generation: `tr ... | head -c N` makes head close the pipe early,
    # which sends SIGPIPE to tr (exit 141). Under `set -o pipefail` (inherited from
    # bootstrap.sh) that propagates and `set -e` kills the whole bootstrap before the
    # password is ever used. Read a bounded chunk first, then tr+cut with no early
    # pipe close, and tolerate SIGPIPE defensively.
    DCV_PASSWORD=$(head -c 4096 /dev/urandom | LC_ALL=C tr -dc 'A-Za-z0-9' | cut -c1-24 || true)
    if [ "${#DCV_PASSWORD}" -lt 24 ]; then
        # Extremely unlikely fallback if the entropy chunk yielded <24 usable chars.
        DCV_PASSWORD=$(date +%s%N | sha256sum | head -c 24)
    fi
    # Retry the put: on a fresh deploy the instance role's ssm:PutParameter
    # grant may not have propagated yet (IAM eventual consistency), which would
    # otherwise fail the whole bootstrap here under `set -e`.
    _put_ok=""
    for _attempt in 1 2 3 4 5 6; do
        if aws ssm put-parameter \
            --name "${DCV_PW_PARAM}" \
            --type SecureString \
            --value "${DCV_PASSWORD}" \
            --overwrite \
            --region "${AWS_DEFAULT_REGION}" >/dev/null 2>&1; then
            _put_ok=1
            break
        fi
        echo "[4/5] put-parameter attempt ${_attempt} failed (IAM propagation?), retrying in 10s..."
        sleep 10
    done
    if [ -z "$_put_ok" ]; then
        echo "ERROR: could not read or create ${DCV_PW_PARAM} after retries (missing ssm:PutParameter?)." >&2
        exit 1
    fi
fi
echo "ubuntu:${DCV_PASSWORD}" | chpasswd

# Generate Xorg config for NVIDIA GPU (headless — ConnectedMonitor=DFP-0)
nvidia-xconfig --preserve-busid --enable-all-gpus --connected-monitor=DFP-0 2>/dev/null || true
sed -i /UseDisplayDevice/d /etc/X11/xorg.conf 2>/dev/null || true
echo "[4/5] Xorg + password configured"

# ── 5. Start LightDM → Xorg → XFCE, then DCV console session ─────────────────
echo "[5/5] Starting display stack..."

# Start LightDM (launches Xorg with NVIDIA + auto-logs in ubuntu → XFCE)
systemctl enable lightdm
systemctl start lightdm
sleep 5

# Verify Xorg is running
if ! pgrep -x Xorg > /dev/null; then
    echo "WARNING: Xorg did not start — retrying lightdm..."
    systemctl restart lightdm
    sleep 5
fi

# Allow DCV to access the X display
DISPLAY=:0 XAUTHORITY=/var/run/lightdm/root/:0 xhost +LOCAL: 2>/dev/null || true

# Start DCV server
systemctl enable dcvserver
systemctl start dcvserver
sleep 3

# Create console session (attaches to LightDM's Xorg = native GPU WebGL)
dcv create-session --type=console --owner ubuntu "${DCV_SESSION_NAME}" || true

echo "DCV ready: https://<IP>:8443  (ubuntu / see SSM ${DCV_PW_PARAM})"
echo "Console session: native NVIDIA WebGL via LightDM Xorg"
echo "=== install_dcv.sh: done ==="
