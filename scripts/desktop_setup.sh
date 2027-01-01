#!/bin/bash
# =============================================================================
# desktop_setup.sh: the first-boot setup of the GPU developer desktop (NICE DCV + Xfce + AlpaSim manual driving +
# developer tools)
#
# Connect: no public IP. bin/desktop.sh connect opens an SSM port forward (8443), and the browser opens
#       https://localhost:8443/?authToken=<token>#desktop (DCV listens on 127.0.0.1 only; TCP only, QUIC off).
#       DCV_AUTH=token (default): a token per boot and start (DCV Simple External Authenticator, 127.0.0.1:8444; SSM
#       SecureString /pai-auto/desktop/<instance-id>/dcv-token, replaced DCV_TOKEN_TTL_MIN minutes after
#       the first connection; session-ensure.sh / lib.sh). DCV_AUTH=none: no authentication (the only way in is the
#       SSM port forward).
# Password: the OS password of ubuntu is new at every boot and start (for the polkit and app password dialogs; sudo
#       stays NOPASSWD from cloud-init). On the desktop: pai-password; on your computer: desktop password
# Session: the default is the DCV console session (DCV_SESSION=console). GDM3 logs ubuntu in to Xfce automatically,
#       and DCV streams the GPU Xorg (:0) as it is (OpenGL also on the GPU). If Xorg does not come up, the desktop
#       switches to a virtual session (Xdcv). DCV_SESSION=virtual is the Xdcv virtual session (nice-dcv-gl with
#       DCV_GL=1)
# Stop: shutdown after IDLE_MINUTES without a DCV connection, unless the desktop is busy (lib.sh desktop_busy). The
#       hard limit is DESKTOP_HOURS. A shutdown terminates (the launch template setting); PERSIST=1 stops (the EBS
#       stays; the limit is per start: lib.sh desktop_renew_deadline). If the setup fails, the desktop stops 15
#       minutes later (KEEP_ON_FAIL=1 keeps it until the hard limit)
# Reboot and start: user data runs this script only at the first boot. After that, the systemd units (units/) restore
#       the limit, the mounts and the DCV session (a second run does not install again what is baked in or done for
#       TOOLS_REV)
# Parts: scripts/desktop/ (S3 -> /opt/desktop; the head of each file says what it does)
# Output: s3://$BUCKET/desktop/logs/<instance-id>/desktop.log (DESKTOP_WRITE_PREFIX of stacks/desktop_stack.py; the
#       work goes to desktop/workspace/<role ID>:<instance-id>/ at every stop)
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
SECRET_ARN="${SECRET_ARN:-}"
IDLE_MINUTES="${IDLE_MINUTES:-30}"
IDLE_STOP="${IDLE_STOP:-1}"             # 0: no idle stop (the DESKTOP_HOURS hard limit stays)
DESKTOP_HOURS="${DESKTOP_HOURS:-8}"
DCV_SESSION="${DCV_SESSION:-console}"   # console (the GPU Xorg) | virtual (Xdcv)
DCV_GL="${DCV_GL:-0}"                   # virtual only: nice-dcv-gl (the console always has GPU OpenGL)
# The largest resolution of the one head (DCV web-client-max-head-resolution / the Xorg virtual screen)
DCV_MAX_RES="${DCV_MAX_RES:-3840x2160}"
DCV_IDLE_TIMEOUT="${DCV_IDLE_TIMEOUT:-120}"   # minutes until DCV disconnects an idle client (0 = never)
DCV_AUTH="${DCV_AUTH:-token}"           # token (a token per boot) | none (no authentication: only the SSM port forward)
# Minutes from a token's first use to its replacement (0 = until the next boot or start)
DCV_TOKEN_TTL_MIN="${DCV_TOKEN_TTL_MIN:-10}"
PERSIST="${PERSIST:-0}"                 # 1: bin/desktop.sh launched it with stop on shutdown (the limit is per boot)
DESKTOP_JP_INPUT="${DESKTOP_JP_INPUT:-0}"   # 1: Japanese input (fcitx5-mozc)
KEEP_ON_FAIL="${KEEP_ON_FAIL:-0}"
TOOLS_REV=7          # increase it when scripts/desktop/tools.sh changes (a baked AMI then installs again)
ECR_REPO=pai-auto/cache/alpasim-base
SESSION=desktop
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
IID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)}"
export AWS_REGION="$AWS_DEFAULT_REGION"
S3="s3://$BUCKET/desktop/logs/$IID"
LOG=/var/log/desktop-setup.log
: > "$LOG"   # do not keep the log of the source instance that an AMI baked in
exec > >(tee -a "$LOG") 2>&1
T0=$(date +%s)
STOP_WORD=terminating; [ "$PERSIST" = 1 ] && STOP_WORD=stopping
mkdir -p /run/desktop && touch /run/desktop/setup-running   # session-ensure.sh does not write READY (this script does)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; aws s3 cp "$LOG" "$S3/desktop.log" --quiet || true; }
fail() { phase "FAIL: $1"; exit 1; }
# On a failed exit, stop in 15 minutes (to debug: sudo shutdown -c). On success, do nothing.
on_exit() {
  local rc=$?
  rm -f /run/desktop/setup-running
  [ "$rc" -eq 0 ] && return
  systemctl start apt-daily.timer apt-daily-upgrade.timer unattended-upgrades 2>/dev/null   # do not leave them stopped
  if [ "$KEEP_ON_FAIL" = 1 ]; then
    phase "FAIL (rc=$rc): KEEP_ON_FAIL=1 — the desktop stays up until the hard limit (${DESKTOP_HOURS} h)"
  else
    shutdown -c 2>/dev/null; shutdown -h +15 "desktop setup failed" 2>/dev/null
    # With PERSIST=1 this is a stop and the disk stays. The log has no DESKTOP READY, so the next desktop launch
    # --persist does not start it (bin/desktop.sh setup_state). desktop terminate --iid <id> --yes deletes it.
    phase "FAIL (rc=$rc): $STOP_WORD in 15 min (debug: sudo shutdown -c; \`desktop stop\` when done)$( [ "$PERSIST" = 1 ] && echo "; not started again by \`desktop launch --persist\` — \`desktop terminate --iid $IID\` deletes it")"
  fi
}
trap on_exit EXIT
case "$DCV_SESSION" in console|virtual) ;; *) fail "DCV_SESSION must be console or virtual (got $DCV_SESSION)" ;; esac
case "$DCV_AUTH" in token|none) ;; *) fail "DCV_AUTH must be token or none (got $DCV_AUTH)" ;; esac
# Minutes and hours without a leading 0 ($(( )) reads 08 and 09 as octal, and the watcher fails).
[[ "$DCV_TOKEN_TTL_MIN" =~ ^(0|[1-9][0-9]*)$ ]] \
  || fail "DCV_TOKEN_TTL_MIN must be a whole number of minutes without a leading zero (got $DCV_TOKEN_TTL_MIN)"
[[ "$IDLE_MINUTES" =~ ^(0|[1-9][0-9]*)$ ]] && [[ "$DESKTOP_HOURS" =~ ^[1-9][0-9]*$ ]] && [ "$DESKTOP_HOURS" -le 168 ] \
  || fail "IDLE_MINUTES / DESKTOP_HOURS must be whole numbers without a leading zero, DESKTOP_HOURS 1-168 (got $IDLE_MINUTES / $DESKTOP_HOURS)"
case "$IDLE_STOP" in 0|1) ;; *) fail "IDLE_STOP must be 0 or 1 (got $IDLE_STOP)" ;; esac
[[ "$DCV_MAX_RES" =~ ^([0-9]{3,4})x([0-9]{3,4})$ ]] && [ "${BASH_REMATCH[1]}" -le 4096 ] && [ "${BASH_REMATCH[2]}" -le 4096 ] \
  || fail "DCV_MAX_RES must be <W>x<H> up to 4096x4096 (DCV's limit), got $DCV_MAX_RES"
MAX_W=${BASH_REMATCH[1]}; MAX_H=${BASH_REMATCH[2]}
# The hard limit (it replaces the scheduled shutdown of the user data).
shutdown -c 2>/dev/null; shutdown -h "+$(( DESKTOP_HOURS * 60 ))" 2>/dev/null || true
phase "desktop $IID: $DCV_SESSION session, $( [ "$IDLE_STOP" = 0 ] && echo "idle stop off" || echo "idle $STOP_WORD after ${IDLE_MINUTES} min without a DCV connection"), hard limit ${DESKTOP_HOURS} h$( [ "$PERSIST" = 1 ] && echo " per start (PERSIST=1)")"
# The pins (generated from pins/; PhysicalAiAutoBase puts them in s3://$BUCKET/code/scripts/pins.env;
# docs/pinned-dependencies.md). desktop_tools_install below puts the same file in /opt/pins.env for the desktop tools.
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
ALPASIM_REF="${ALPASIM_REF:-$PIN_ALPASIM_REF}"   # the same pinned commit as run_alpasim.sh
# NICE DCV has a pinned version, checked by sha256 (the Ubuntu 22.04 x86_64 tgz; the value of its .sha256sum on
# d1uj6qtbmh3dt5.cloudfront.net). With another DCV_VERSION, also pass DCV_SHA256 (without it, stop: fail closed;
# docs/pinned-dependencies.md).
DCV_VERSION_PINNED="$PIN_DCV_VERSION_PINNED"
DCV_SHA256_PINNED="$PIN_DCV_SHA256_PINNED"
DCV_VERSION="${DCV_VERSION:-$DCV_VERSION_PINNED}"
if [ "$DCV_VERSION" = "$DCV_VERSION_PINNED" ]; then DCV_SHA256="${DCV_SHA256:-$DCV_SHA256_PINNED}"; else DCV_SHA256="${DCV_SHA256:-}"; fi
export DEBIAN_FRONTEND=noninteractive
U=ubuntu; UH=/home/$U
REPO="$UH/sample-physical-ai-autonomous-vehicle-toolchain"
# The key of the bundle that bin/desktop.sh launch put for this launch. Download it early: it is deleted at the end.
REPO_KEY="${REPO_KEY:-}"
APT=(apt-get -o DPkg::Lock::Timeout=600 -y -q)
# Make the apt lock wait the global default (so unattended-upgrades and the apt / pai-install runs on the desktop do
# not collide).
printf 'DPkg::Lock::Timeout "600";\n' > /etc/apt/apt.conf.d/99pai-lock-timeout

# --- parts and settings --------------------------------------------------------------------------------------
# The desktop tools: scripts/desktop/ -> /opt/desktop (bin/* -> /usr/local/bin, lib/*.py -> /usr/local/lib/pai) and the
# single scripts in /opt (HF token read, shared cache, a NuRec scene of this pipeline and its map,
# fetch_verified.sh, the AlpaSim patches and their list). desktop_tools_stage / desktop_tools_install of the deployed
# lib.sh copy them (on a stopped and started desktop, desktop refresh copies them again with the same functions).
TOOLS_DIR=$(mktemp -d /opt/.desktop-tools.XXXXXX) || fail "mktemp -d under /opt"
aws s3 cp --quiet "s3://$BUCKET/code/scripts/desktop/lib.sh" "$TOOLS_DIR/lib.sh" && . "$TOOLS_DIR/lib.sh" \
  && desktop_tools_stage "$TOOLS_DIR" && desktop_tools_install "$TOOLS_DIR" \
  || fail "cannot install the desktop tools from s3://$BUCKET/code/scripts/ (pai infra deploy PhysicalAiAutoBase)"
rm -rf "$TOOLS_DIR"
. /opt/fetch_verified.sh || fail "cannot load /opt/fetch_verified.sh (the desktop tools above)"
RBF=/var/tmp/pai-repo.bundle; rm -f "$RBF"
if [ -n "$REPO_KEY" ]; then
  aws s3 cp "s3://$BUCKET/$REPO_KEY" "$RBF" --quiet || phase "WARNING: cannot download s3://$BUCKET/$REPO_KEY"
fi
# The settings that systemd and the root scripts read (no secrets). An AMI from desktop image keeps them, and
# DESKTOP_IID tells them apart.
cat > /etc/default/desktop <<EOF
DESKTOP_IID=$IID
BUCKET=$BUCKET
AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION
AWS_REGION=$AWS_DEFAULT_REGION
IDLE_MINUTES=$IDLE_MINUTES
IDLE_STOP=$IDLE_STOP
DESKTOP_HOURS=$DESKTOP_HOURS
PERSIST=$PERSIST
DCV_SESSION=$DCV_SESSION
DCV_MAX_RES=${MAX_W}x${MAX_H}
DCV_AUTH=$DCV_AUTH
DCV_TOKEN_TTL_MIN=$DCV_TOKEN_TTL_MIN
SESSION=$SESSION
LOG=$LOG
S3_LOG=$S3/desktop.log
EOF
. /opt/desktop/lib.sh
. /etc/default/desktop
desktop_set_deadline $(( T0 + DESKTOP_HOURS * 3600 ))
# Pass the region and bucket to the desktop session too (Xfce, terminals, CLI; the CLI / run-gpu.sh read REGION).
# Turn off FiftyOne's usage analytics. Login shells, the desktop session and pai-* read this file;
# SSH sessions without a login shell (ssh commands, VS Code Remote-SSH) read /etc/environment through pam_env.
cat > /etc/profile.d/pai.sh <<EOF
export AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION AWS_REGION=$AWS_DEFAULT_REGION REGION=$AWS_DEFAULT_REGION
export SRC_REGION=\${SRC_REGION:-${SRC_REGION:-$AWS_DEFAULT_REGION}}
export BUCKET=$BUCKET PAI_REPO=$REPO IDLE_MINUTES=$IDLE_MINUTES IDLE_STOP=${IDLE_STOP:-1}
export PATH=\$HOME/.local/bin:\$PATH
export FIFTYONE_DO_NOT_TRACK=true
export FIFTYONE_CVAT_URL=http://localhost:8080
EOF
# FIFTYONE_CVAT_URL: this desktop's CVAT (pai-cvat) in place of app.cvat.ai, the default of FiftyOne's CVAT backend
[ -f /etc/environment ] && sed -i.pai -e '/^FIFTYONE_DO_NOT_TRACK=/d' -e '/^FIFTYONE_CVAT_URL=/d' /etc/environment \
  && rm -f /etc/environment.pai
echo FIFTYONE_CVAT_URL=http://localhost:8080 >> /etc/environment
echo FIFTYONE_DO_NOT_TRACK=true >> /etc/environment
install -d -o $U -g $U "$UH/.aws"
sudo -u $U -H aws configure set region "$AWS_DEFAULT_REGION"   # also right when the AMI is used in another region
# Do not use a baked password hash (one that desktop image locked). session-ensure.sh
# (lib.sh desktop_issue_password) sets this boot's password.
usermod -p '*' $U
usermod -aG video $U   # the GPU devices (/dev/dri, the console Xorg)
# Add the docker group before the console session (the Xfce that gl.sh console logs in through GDM). If it comes later,
# the desktop session of this boot does not get it, and alpasim-drive / docker fail on /var/run/docker.sock with
# permission denied.
getent group docker >/dev/null && usermod -aG docker $U
# No crash reports (apport / whoopsie): no dialogs, and no cores piling up in /var/crash (and none baked into an AMI).
systemctl disable --now apport.service whoopsie.service >/dev/null 2>&1
[ -f /etc/default/apport ] && sed -i 's/^enabled=1/enabled=0/' /etc/default/apport
rm -rf /var/crash/* 2>/dev/null

# On a boot from an AMI made with desktop image, the packages, DCV and AlpaSim are baked in (the marker records them).
# Run only the steps that every boot needs (mounts, helper updates, the DCV session, the automatic stop).
IMAGE_MARKER=/opt/desktop-image
BAKED=0; BAKED_REF=""
if [ -f "$IMAGE_MARKER" ]; then
  BAKED=1; BAKED_REF=$(sed -n 's/^alpasim_ref=//p' "$IMAGE_MARKER")
  phase "baked desktop image: $(tr '\n' ' ' < "$IMAGE_MARKER") — skipping installs"
fi
# Compare the baked DCV server version (dcv_version in the marker; the installed package version for an AMI without
# it) with DCV_VERSION. A difference is not fixed in place (a DCV update must close the session and carry over dcv.conf
# and pam.d/dcv): only a WARNING.
dcv_image_version_check() {   # <marker>
  local v want="${DCV_VERSION/-/.}"   # <version>-<build> -> package version <version>.<build>-<revision>
  v=$(sed -n 's/^dcv_version=//p' "$1" 2>/dev/null)
  [ -n "$v" ] || v=$(dpkg-query -W -f='${Version}' nice-dcv-server 2>/dev/null)
  [ -n "$v" ] && [ "${v%-*}" = "$want" ] && return 0
  phase "WARNING: the image's DCV server is ${v:-unknown}, DCV_VERSION is $DCV_VERSION (package $want) — not upgraded in place; to bake $DCV_VERSION: \`desktop launch --no-use-ami\`, then \`desktop image\`"
}
[ "$BAKED" = 1 ] && dcv_image_version_check "$IMAGE_MARKER"

# Just after a DLAMI boot, unattended-upgrades holds the dpkg lock for minutes. Stop it during the setup and wait for
# the lock (the apt timers start again at the end; they do not stay stopped).
systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer apt-daily.service apt-daily-upgrade.service 2>/dev/null
for i in $(seq 1 60); do
  fuser /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock >/dev/null 2>&1 || break
  [ "$i" = 1 ] && phase "waiting for the dpkg lock (unattended-upgrades)"
  sleep 5
done

D=""
# Download the pinned tgz and check its sha256 (on a mismatch, do not use it).
dcv_tarball() {
  [ -n "$D" ] && return 0
  [[ "$DCV_SHA256" =~ ^[0-9a-f]{64}$ ]] || { echo "DCV $DCV_VERSION: no DCV_SHA256 given — refusing an unverified download"; return 1; }
  local f="nice-dcv-$DCV_VERSION-ubuntu2204-x86_64"
  cd /tmp || return 1
  rm -rf "/tmp/$f" "/tmp/$f.tgz"
  fetch_verified "https://d1uj6qtbmh3dt5.cloudfront.net/${DCV_VERSION%%-*}/Servers/$f.tgz" "$DCV_SHA256" "/tmp/$f.tgz" || return 1
  tar xzf "$f.tgz" && [ -d "/tmp/$f" ] || return 1
  D="/tmp/$f"
}
if [ "$BAKED" = 0 ]; then
  phase "packages: Xfce desktop"
  "${APT[@]}" update >/dev/null
  "${APT[@]}" install xfce4 xfce4-terminal dbus-x11 x11-xserver-utils mesa-utils git-lfs jq zenity psmisc >/dev/null \
    || fail "apt install"

  phase "NICE DCV $DCV_VERSION server + virtual sessions + web client + simple external authenticator (sha256 pinned)"
  dcv_tarball || fail "DCV download / checksum"
  # The external authenticator is nice-dcv-simple-external-authenticator_*.deb in the DCV tgz. Install it also with
  # DCV_AUTH=none, so that a baked AMI works with both; the service is enabled only for token.
  "${APT[@]}" install "$D"/nice-dcv-server_*.deb "$D"/nice-xdcv_*.deb "$D"/nice-dcv-web-viewer_*.deb \
    "$D"/nice-dcv-simple-external-authenticator_*.deb >/dev/null || fail "DCV install"
  usermod -aG video dcv 2>/dev/null || true
fi
# Add it to an AMI that does not have the external authenticator.
if ! dpkg -s nice-dcv-simple-external-authenticator >/dev/null 2>&1; then
  { dcv_tarball && "${APT[@]}" install "$D"/nice-dcv-simple-external-authenticator_*.deb >/dev/null; } \
    || { [ "$DCV_AUTH" = token ] && fail "nice-dcv-simple-external-authenticator install (DCV_AUTH=token needs it; DCV_AUTH=none does not)"; \
         phase "WARNING: nice-dcv-simple-external-authenticator not installed (DCV_AUTH=none does not use it)"; }
fi
if ! grep -qx "tools_rev=$TOOLS_REV" /opt/desktop-tools 2>/dev/null; then
  phase "tools: developer tools (scripts/desktop/tools.sh, TOOLS_REV=$TOOLS_REV)"
  TOOLS_REV=$TOOLS_REV bash /opt/desktop/tools.sh || phase "WARNING: tools.sh failed (the desktop still works)"
fi
# desktop ssh --write-config (EC2 Instance Connect + SSM's AWS-StartSSHSession). Install it if the DLAMI lacks it.
dpkg -s ec2-instance-connect >/dev/null 2>&1 || "${APT[@]}" install ec2-instance-connect >/dev/null \
  || phase "WARNING: ec2-instance-connect not installed — \`desktop ssh --write-config\` will not work"
# The clipboard of pai-password (also added to a baked AMI)
dpkg -s xclip >/dev/null 2>&1 || "${APT[@]}" install xclip >/dev/null \
  || phase "WARNING: xclip not installed — pai-password cannot copy (pai-password --show prints the password)"
# sudo: cloud-init gives ubuntu NOPASSWD sudo (/etc/sudoers.d/90-cloud-init-users; the sudo -n pai-extend of pai-ui
# relies on it). Only check it and log it, without a change. The per-boot password is for the polkit, app and PAM
# password dialogs.
if sudo -l -U $U 2>/dev/null | grep -q 'NOPASSWD'; then
  phase "sudo: $U has passwordless sudo (cloud-init, unchanged); the per-launch password is for polkit and app prompts (pai-password)"
else
  phase "WARNING: $U has no passwordless sudo — sudo asks for the per-launch password (pai-password)"
fi
if [ "$DESKTOP_JP_INPUT" = 1 ] && ! dpkg -s fcitx5-mozc >/dev/null 2>&1; then
  phase "Japanese input: fcitx5-mozc (DESKTOP_JP_INPUT=1)"
  "${APT[@]}" install fcitx5 fcitx5-mozc fcitx5-config-qt >/dev/null && sudo -u $U -H im-config -n fcitx5 >/dev/null 2>&1 \
    || phase "WARNING: fcitx5-mozc install failed"
fi

# The DCV settings (authentication, Origin / Host, listener, screen; lib.sh desktop_dcv_conf lists the items and the
# reasons) and the external authenticator (DCV_AUTH=token). session-ensure.sh makes the token itself at every boot
# and start (lib.sh desktop_issue_token).
desktop_dcv_conf /etc/dcv/dcv.conf || fail "cannot write /etc/dcv/dcv.conf"   # DCV_AUTH, MAX_W/MAX_H, DCV_IDLE_TIMEOUT
desktop_dcv_pam /etc/pam.d/dcv || fail "cannot write /etc/pam.d/dcv"   # DCV_AUTH=token: no password on the login screen
if [ "$DCV_AUTH" = token ]; then
  desktop_extauth_conf /etc/dcv/simpleextauth.conf || fail "cannot write /etc/dcv/simpleextauth.conf"
  systemctl enable dcvsimpleextauth.service >/dev/null 2>&1
  systemctl restart dcvsimpleextauth.service || fail "dcvsimpleextauth did not start (journalctl -u dcvsimpleextauth)"
else
  systemctl disable --now dcvsimpleextauth.service >/dev/null 2>&1
fi
# File transfer: upload only (~/Transfers). Download is denied (a later allow cannot undo a deny).
# A connected client is ubuntu (DCV_AUTH=token) or unauthenticated (DCV_AUTH=none). Both get the owner's permissions.
install -d -o $U -g $U "$UH/Transfers"
# The permissions file has no comments: the comment character of the DCV format is not confirmed.
cat > "$DESKTOP_PERM" <<'EOF'
[permissions]
%owner% allow builtin
%any% allow builtin
%any% deny file-download
EOF
chmod 644 "$DESKTOP_PERM"
cat > /usr/local/bin/dcv-xfce <<'EOF'
#!/bin/sh
# The Xfce of a virtual session (DCV_SESSION=virtual). Pass the region, bucket and PATH to the whole session.
[ -r /etc/profile.d/pai.sh ] && . /etc/profile.d/pai.sh
# Turn off screen blanking and DPMS (nothing that could bring up a lock screen).
xset s off -dpms 2>/dev/null
# Start on its own D-Bus session bus. After a switch from the console, the GDM auto-login Xfce (:0) runs on the systemd
# user bus of the same ubuntu (the two sessions must not share a session manager and xfconfd).
command -v dbus-run-session >/dev/null 2>&1 && exec dbus-run-session -- startxfce4
exec startxfce4
EOF
chmod +x /usr/local/bin/dcv-xfce
# The same for the Xfce of the console session (GDM auto-login): no blanking, no DPMS.
mkdir -p /etc/xdg/autostart
cat > /etc/xdg/autostart/pai-no-blank.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Physical AI: no screen blanking
Exec=sh -c 'xset s off -dpms'
OnlyShowIn=XFCE;
NoDisplay=true
EOF

# --- the only login is the DCV connection (= the SSM port forward); no screen lock, no login screen -----------------
#  - Console: GDM3 logs ubuntu in automatically (no greeter; TimedLogin also after a Log Out). gl.sh console
#  - Virtual: stop the display manager (with DCV_GL=1 it stays, because the Xorg on :0 needs the GDM3 greeter; no
#    automatic login)
#  - Remove the screen lockers and replace xflock4 (the menu's "Lock") with a script that does nothing
#  - Turn off lock, screensaver and DPMS in the Xfce defaults (/etc/xdg) and remove the user overrides
"${APT[@]}" purge light-locker xfce4-screensaver gnome-screensaver xscreensaver >/dev/null 2>&1 || true
if [ ! -e /usr/bin/xflock4.distrib ] && [ -e /usr/bin/xflock4 ]; then
  dpkg-divert --local --rename --add /usr/bin/xflock4 >/dev/null 2>&1
fi
printf '#!/bin/sh\n# The desktop screen lock is off (the only login is the DCV connection)\nexit 0\n' > /usr/bin/xflock4
chmod 755 /usr/bin/xflock4
XFX=/etc/xdg/xfce4/xfconf/xfce-perchannel-xml
mkdir -p "$XFX"
# xfce4-session.xml is the default of the xfce4-session package (FailsafeSessionName and the Failsafe session). If it
# is replaced, Xfce stops at "Unable to load a failsafe session" and the autostart (also the DCV agent launcher
# dcvxdgagentlauncher) does not run. Add only the shutdown items to the default file. A file that an earlier setup or
# an AMI replaced comes back from the package.
xfce_session_defaults() {   # <xfce4-session.xml>
  local f="$1" d rc=0
  if ! grep -q 'name="FailsafeSessionName"' "$f" 2>/dev/null; then
    d=$(mktemp -d) || return 1
    ( cd "$d" && apt-get download -q xfce4-session >/dev/null 2>&1 \
        && dpkg-deb --fsys-tarfile xfce4-session_*.deb \
           | tar -xO ./etc/xdg/xfce4/xfconf/xfce-perchannel-xml/xfce4-session.xml > s.xml \
        && grep -q 'name="FailsafeSessionName"' s.xml && install -m 644 s.xml "$f" ) || rc=1
    rm -rf "$d"
    [ "$rc" = 0 ] || return 1
  fi
  python3 -I - "$f" <<'PY'
import sys
import xml.etree.ElementTree as ET
path = sys.argv[1]
tree = ET.parse(path)
channel = tree.getroot()
def child(parent, name, **attrs):
    for e in parent.findall("property"):
        if e.get("name") == name:
            return e
    return ET.SubElement(parent, "property", name=name, **attrs)
shutdown = child(channel, "shutdown", type="empty")
for key in ("LockScreen", "ShowSuspend", "ShowHibernate"):
    e = child(shutdown, key)
    e.set("type", "bool")
    e.set("value", "false")
ET.indent(tree, space="  ")
tree.write(path, encoding="UTF-8", xml_declaration=True)
PY
}
xfce_session_defaults "$XFX/xfce4-session.xml" \
  || phase "WARNING: could not restore xfce4-session's default $XFX/xfce4-session.xml (Xfce may stop at \"Unable to load a failsafe session\")"
cat > "$XFX/xfce4-screensaver.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<channel name="xfce4-screensaver" version="1.0">
  <property name="saver" type="empty"><property name="enabled" type="bool" value="false"/></property>
  <property name="lock" type="empty"><property name="enabled" type="bool" value="false"/></property>
</channel>
EOF
cat > "$XFX/xfce4-power-manager.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<channel name="xfce4-power-manager" version="1.0">
  <property name="xfce4-power-manager" type="empty">
    <property name="lock-screen-suspend-hibernate" type="bool" value="false"/>
    <property name="dpms-enabled" type="bool" value="false"/>
    <property name="blank-on-ac" type="int" value="0"/>
    <property name="inactivity-on-ac" type="uint" value="0"/>
  </property>
</channel>
EOF
# On a baked AMI, the user settings take precedence over the defaults, so remove the 3 that affect the lock.
rm -f "$UH"/.config/xfce4/xfconf/xfce-perchannel-xml/{xfce4-session,xfce4-screensaver,xfce4-power-manager}.xml
# In a remote session, colord tries to add the virtual display, and polkit shows a password dialog ("Authentication is
# required to create a color managed device"). Allow it for the logged-in user. The .pkla is for polkit 0.105 (Ubuntu
# 22.04); the .rules is for polkit 121 and later (24.04 and later, which do not read .pkla).
COLORD_ACTIONS="org.freedesktop.color-manager.create-device;org.freedesktop.color-manager.create-profile;org.freedesktop.color-manager.delete-device;org.freedesktop.color-manager.delete-profile;org.freedesktop.color-manager.modify-device;org.freedesktop.color-manager.modify-profile"
mkdir -p /etc/polkit-1/localauthority/50-local.d /etc/polkit-1/rules.d
cat > /etc/polkit-1/localauthority/50-local.d/45-allow-colord.pkla <<EOF
[Allow colord for the desktop user]
Identity=unix-user:*
Action=$COLORD_ACTIONS
ResultAny=no
ResultInactive=no
ResultActive=yes
EOF
cat > /etc/polkit-1/rules.d/45-allow-colord.rules <<'EOF'
polkit.addRule(function(action, subject) {
  if (action.id.indexOf("org.freedesktop.color-manager.") === 0 && subject.active && subject.local) {
    return polkit.Result.YES;
  }
});
EOF
# Actions that need admin authentication (auth_admin): ubuntu authenticates with its own password (per boot;
# pai-password). They do not become YES (no authentication). The defaults of other actions do not change. polkit 121
# and later use addAdminRule; 0.105 (the .pkla generation) uses AdminIdentities. ubuntu is also the distribution's
# default admin (sudo group), so the session condition of the rule (active, local) does not narrow anything: a
# session that does not match (pkexec from SSH and others) also authenticates as ubuntu through the default rules
# (sudo is NOPASSWD, so no permission is added).
mkdir -p /etc/polkit-1/localauthority.conf.d
cat > /etc/polkit-1/localauthority.conf.d/60-pai-admin-self.conf <<EOF
[Configuration]
AdminIdentities=unix-user:$U
EOF
cat > /etc/polkit-1/rules.d/46-pai-admin-self.rules <<EOF
polkit.addAdminRule(function(action, subject) {
  if (subject.user == "$U" && subject.active && subject.local) {
    return ["unix-user:$U"];
  }
});
EOF

# The display setup of a virtual session: stop the display manager and move aside the NVIDIA xorg.conf of an AMI baked
# with console / DCV_GL=1 (so that Xorg in a virtual session without GL does not read the NVIDIA settings and fail).
virtual_display() {
  for dm in gdm3 gdm lightdm sddm; do
    systemctl disable --now "$dm" >/dev/null 2>&1; systemctl mask "$dm" >/dev/null 2>&1
  done
  systemctl set-default multi-user.target >/dev/null 2>&1
  if grep -qs 'Driver *"nvidia"' /etc/X11/xorg.conf; then
    mv -f /etc/X11/xorg.conf /etc/X11/xorg.conf.pai-disabled && phase "moved the NVIDIA xorg.conf aside (virtual session without GL)"
  fi
  command -v dcvgladmin >/dev/null && dcvgladmin disable >/dev/null 2>&1
}
SESSION_TYPE="$DCV_SESSION"
if [ "$DCV_SESSION" = console ]; then
  phase "DCV console session: GDM3 autologin (ubuntu → Xfce) + NVIDIA Xorg on :0 (max ${MAX_W}x${MAX_H})"
  if ! bash /opt/desktop/gl.sh console "${MAX_W}x${MAX_H}"; then
    phase "WARNING: the GPU's Xorg did not come up — falling back to a virtual session (DCV_SESSION=virtual). See /var/log/Xorg.0.log and journalctl -u gdm3"
    SESSION_TYPE=virtual
    sed -i 's/^DCV_SESSION=.*/DCV_SESSION=virtual/' /etc/default/desktop
    virtual_display
  fi
elif [ "$DCV_GL" = 1 ]; then
  phase "DCV-GL: nice-dcv-gl + NVIDIA Xorg (DCV_SESSION=virtual DCV_GL=1)"
  { dcv_tarball && bash /opt/desktop/gl.sh virtual-gl "$D"; } || { phase "WARNING: DCV-GL setup failed — OpenGL stays software-rendered (Vulkan still uses the GPU)"; virtual_display; }
else
  virtual_display
fi
. /etc/default/desktop
# On a boot from an AMI: delete the TLS certificate and key that DCV made (dcv.pem and dcv.key in /etc/dcv and
# /var/lib/dcv, as the desktop image cleanup does), then restart dcvserver. This gives a key per instance, not a pair
# that the source dcvserver made again before the snapshot or one made from the AMI at this boot (this desktop has no
# certificate of its own).
[ "$BAKED" = 1 ] && find /etc/dcv /var/lib/dcv -type f \( -name dcv.pem -o -name dcv.key \) -delete 2>/dev/null
systemctl enable dcvserver >/dev/null 2>&1; systemctl restart dcvserver || fail "dcvserver did not start"
for i in $(seq 1 12); do ss -ltn 2>/dev/null | grep -q '127.0.0.1:8443' && break; sleep 5; done
ss -ltn 2>/dev/null | grep -q '127.0.0.1:8443' || phase "WARNING: DCV is not listening on 127.0.0.1:8443 (see /var/log/dcv/server.log)"
if [ "$DCV_AUTH" = token ] && ! ss -ltn 2>/dev/null | grep -q "127.0.0.1:$DCV_EXTAUTH_PORT"; then
  phase "WARNING: the DCV authenticator is not listening on 127.0.0.1:$DCV_EXTAUTH_PORT (journalctl -u dcvsimpleextauth)"
fi

phase "tooling: docker group, uv, cargo, S3 Files cache + runs/, AlpaSim $ALPASIM_REF"
getent group docker >/dev/null || phase "WARNING: no docker group (DLAMI without Docker?) — alpasim-drive needs Docker"
aws s3 cp "s3://$BUCKET/code/scripts/alpasim_dockerfile.py" /opt/alpasim_dockerfile.py --quiet \
  || fail "s3://$BUCKET/code/scripts/alpasim_dockerfile.py missing (pai infra deploy PhysicalAiAutoBase)"
# The AlpaSim patches that the pinned commit always gets (scripts/alpasim_patches.sh, docs/alpasim-patches.md).
# ~/alpasim and the worktree of pai-install alpasim-scene-edit use this copy in /opt.
AP_DIR=/opt/alpasim-patches   # put there by desktop_tools_install
. /opt/alpasim_patches.sh || fail "cannot load /opt/alpasim_patches.sh (the desktop tools above)"
desktop_mount_cache   # /mnt/cache (HF / scenes / pip), writable for ubuntu too
desktop_mount_runs || phase "WARNING: runs/ not mounted at /mnt/runs (see above)"
sudo -u $U -H bash -c 'set -a; . /opt/pins.env; set +a; . /opt/fetch_verified.sh && install_uv' \
  || phase "WARNING: the pinned uv is not installed for $U (see above) — the AlpaSim setup and pai-install need uv"
sudo -u $U -H bash -lc 'set -a; . /opt/pins.env; set +a; . /opt/fetch_verified.sh && install_rust' >/dev/null \
  || phase "WARNING: the pinned Rust is not installed for $U (see above) — the AlpaSim setup needs cargo"
# If the baked AlpaSim commit is ALPASIM_REF, AlpaSim is not set up again. Before a switch to another commit, restore
# the patched files (git runs as $U: root does not touch another user's checkout).
if [ -d "$UH/alpasim/.git" ] && [ "$(sudo -u $U -H git -C "$UH/alpasim" rev-parse HEAD 2>/dev/null)" != "$ALPASIM_REF" ]; then
  sudo -u $U -H bash -c 'set -a; . /opt/pins.env; set +a; . /opt/alpasim_patches.sh && alpasim_patches_restore "$1" "$2"' _ "$UH/alpasim" "$AP_DIR"
fi
if [ "$BAKED" = 0 ] || [ "$BAKED_REF" != "$ALPASIM_REF" ]; then
  # Without HF_TOKEN, setup_local_env.sh waits for input (as in run_alpasim.sh). Pass the value in the environment,
  # never on argv. HF_HOME is not passed on (the token must not go into the shared cache, which syncs to S3).
  . /opt/hf_token.sh && hf_token_export || phase "WARNING: no Hugging Face token (see above) — the AlpaSim setup may wait for one"
  sudo -u $U -H --preserve-env=HF_TOKEN bash -lc "set -e; cd ~; [ -d alpasim ] || git clone -q https://github.com/NVlabs/alpasim.git; cd alpasim
    git fetch -q origin || true; git checkout -q -- Dockerfile 2>/dev/null || true; git checkout -q $ALPASIM_REF
    git lfs install >/dev/null; git lfs pull >/dev/null 2>&1 || true
    source ~/.cargo/env; export PATH=\$HOME/.local/bin:\$PATH; timeout 25m bash -c 'source setup_local_env.sh' >/tmp/alpasim-setup.log 2>&1" \
    || { tail -20 /tmp/alpasim-setup.log; fail "AlpaSim setup"; }
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
fi

# No NVIDIA DCGM / dcgm-exporter (as in run_alpasim.sh / cache_fill.sh; the reason: scripts/alpasim_dockerfile.py).
# Check it at every boot, also on a baked AMI: remove it from the Dockerfile that alpasim-drive builds, and if
# upstream's Dockerfile at that commit has DCGM, the tag is <commit>-nodcgm. The desktop has no ALPASIM_DCGM_EXPORTER
# opt-in.
sudo -u $U -H python3 /opt/alpasim_dockerfile.py strip "$UH/alpasim/Dockerfile" >/dev/null \
  || fail "could not remove NVIDIA DCGM from ~/alpasim/Dockerfile (unexpected layout)"
DCGM_TAG_SUFFIX=""
sudo -u $U -H git -C "$UH/alpasim" show HEAD:Dockerfile > /tmp/alpasim-upstream.Dockerfile 2>/dev/null \
  && ! python3 /opt/alpasim_dockerfile.py check /tmp/alpasim-upstream.Dockerfile >/dev/null && DCGM_TAG_SUFFIX=-nodcgm
# The patches that always apply (at every boot, also on a baked AMI; nothing happens if they are in). PATCH_TAG is the
# key in the image tag.
PATCH_TAG=$(sudo -u $U -H bash -c 'set -a; . /opt/pins.env; set +a; . /opt/alpasim_patches.sh && alpasim_patches_apply "$1" "$2" >&2 \
  && printf "%s" "$ALPASIM_PATCH_TAG"' _ "$UH/alpasim" "$AP_DIR") || fail "the AlpaSim patches do not apply to ~/alpasim (above)"
[ -n "$PATCH_TAG" ] && phase "AlpaSim patches: ${ALPASIM_PATCHES[*]} on ~/alpasim (image tag key ${PATCH_TAG#-})"

phase "alpasim-base image from the ECR cache"
ACCT=$(aws sts get-caller-identity --query Account --output text)
REG="$ACCT.dkr.ecr.$AWS_DEFAULT_REGION.amazonaws.com"
VER=$(sed -n 's/^version *= *"\(.*\)"/\1/p' $UH/alpasim/pyproject.toml | head -1)
TAG=${ALPASIM_REF:0:12}$DCGM_TAG_SUFFIX$PATCH_TAG
# Remove and pull again an alpasim-base whose patched files differ from ~/alpasim (for example from an AMI made before a
# patch; nothing in it runs).
if docker image inspect "alpasim-base:$VER" >/dev/null 2>&1 \
    && alpasim_patches_image_stale "alpasim-base:$VER" "$UH/alpasim" "$AP_DIR"; then
  phase "image cache: alpasim-base:$VER has other AlpaSim patches than ~/alpasim — removing it"
  docker rmi -f "alpasim-base:$VER" >/dev/null 2>&1 || fail "cannot remove alpasim-base:$VER (other AlpaSim patches)"
fi
if docker image inspect "alpasim-base:$VER" >/dev/null 2>&1; then
  phase "image cache: alpasim-base:$VER already on the image"
else
  aws ecr get-login-password | docker login --username AWS --password-stdin "$REG" >/dev/null 2>&1 \
    && docker pull -q "$REG/$ECR_REPO:$TAG" >/dev/null && docker tag "$REG/$ECR_REPO:$TAG" "alpasim-base:$VER" \
    && phase "image cache: hit (alpasim-base:$VER)" || phase "image cache: miss — the first alpasim-drive builds the image before it drives (pai cache fill --fill image builds it ahead)"
fi

# --- repository (desktop launch puts a bundle from the operator's computer at s3://…/desktop/repo-*.bundle) ---------
# The checkout's origin can be a private SSH remote that the desktop cannot reach, so the code comes as a bundle. Also
# make the uv venv for synth / diff (requirements.txt).
if [ -s "$RBF" ]; then
  chmod 644 "$RBF"
  phase "repository checkout at $REPO (+ .venv for the pipeline CLI and cdk synth)"
  sudo -u $U -H bash -lc "set -e
    [ -d '$REPO/.git' ] || git init -q '$REPO'
    cd '$REPO'; git fetch -q '$RBF' HEAD
    # Check out the operator's HEAD detached (with local changes, touch nothing; the fetched code is in FETCH_HEAD).
    if [ -z \"\$(git status --porcelain)\" ]; then git checkout -q --detach FETCH_HEAD
    else echo 'local changes kept; the operator HEAD is in FETCH_HEAD'; fi
    export PATH=\$HOME/.local/bin:\$PATH
    # The operator CLI needs Python 3.12 or newer (pyproject.toml; the DLAMI python3 is 3.10): a .venv whose Python
    # does not start, or none, gets 3.14, the minor version of PYTHON_VERSION (pins/ci.toml) that the CI tests on.
    .venv/bin/python -c '' 2>/dev/null || uv venv -q --clear --python 3.14 .venv
    timeout 10m uv pip install -q -p .venv/bin/python -r requirements.txt" \
    || phase "WARNING: repository checkout / venv failed"
  # The operator CLI (pai-run and pai-fiftyone call .venv/bin/python -I -m pipeline_cli) is a separate step: if its
  # install fails, the cdk synth venv above stays.
  sudo -u $U -H bash -lc "cd '$REPO' || exit 0
    export PATH=\$HOME/.local/bin:\$PATH
    timeout 10m uv pip install -q -p .venv/bin/python -e ." \
    || phase "WARNING: the pipeline CLI (pip install -e .) failed: pai-run and the FiftyOne starts need it"
  rm -f "$RBF"
else
  phase "no repository bundle for this launch (--no-repo-bundle or upload failed) — repository checkout not updated"
fi

# --- helpers and launchers (desktop_tools_install above put the helpers) ----------------------------------------
echo "$BUCKET" > /etc/desktop-bucket; echo "$SECRET_ARN" > /etc/desktop-ngc-secret
bash /opt/desktop/launchers.sh $U "$REPO" || phase "WARNING: launchers"
cat > $UH/Desktop-README.txt <<EOF
GPU desktop $IID — Physical AI tools (menu: Applications > Physical AI, and the icons on the desktop)
  alpasim-drive --scene clipgt-<uuid>          AlpaSim manual driving on an NVIDIA scene
  alpasim-drive --nurec-run <run-id>           ... on a NuRec scene of this pipeline (a scene from your drives)
  SCENE_MAP=<s3://…|file>.xodr [START_OFFSET_US=<us>] alpasim-drive --nurec-run <run-id>   ... with its OpenDRIVE map
  nurec-view <run-id>                          open a NuRec scene in Isaac Sim (first run asks for the EULA, installs it)
  pai-status                                   runs/, the app's instances, Batch jobs, Step Functions, dashboard URL, limits
  pai-run [<command>]                          a pipeline command: its options, the plan, then Start in a dialog
                                               (needs PhysicalAiAutoDesktop with [tools.desktop] trigger = true; some
                                               stages need their own [stages.<stage>] enabled = true: docs/desktop.md)
  pai-fiftyone load <autolabel run> | videos <annotation run> | search-load <search run> | cds-search "<text>" |
               variants <execution> | app
                                               review auto-labels / overlays / search results in FiftyOne (127.0.0.1:5151)
  pai-mcap <autolabel run | clip UUID>         the same frames as MCAP (~/pai-mcap) for Lichtblick and rerun
  pai-sfn [ls|show|history|url] [<execution>]  Step Functions executions (read-only; start with pai-run pipeline run)
  pai-usdz info|ls|tree|check|cat <usdz|s3://...|nurec:<run>>  inspect USDZ scenes (OpenUSD usd-core)
  pai-install <tool>                           on-demand tools (run pai-install alone for the list)
  pai-install cds; pai-cds up|down|status|sync PREFIX=clips/source=<s>/drive_id=<id>/|search "<text>"|purge CONFIRM=1
                                               Cosmos Dataset Search on 127.0.0.1:8890 (docs/search-tools.md)
  pai-install cvat; pai-cvat up|down|status|password|purge CONFIRM=1
                                               CVAT on 127.0.0.1:8080, user pai-admin (docs/desktop.md)
  pai-password [--show]                        copy this launch's ubuntu password for sudo / polkit / app prompts
                                               (desktop icon "Copy sudo password"; new at every boot and start)
  pai-keepalive <minutes>|off                  do not idle-stop for this long (e.g. a long job; capped by the hard limit)
  pai-extend <minutes>                         move the hard limit
  pai-gui env | check | <app> …                from an SSH shell: this screen's DISPLAY, a check, or start alpasim-drive,
                                               nurec-view, lichtblick, rerun, fiftyone or a local page on it
  jq, yq, rg, fd, tree, htop, nvtop, tmux, ncdu, sqlite3, zstd     preinstalled CLI tools
  Desktop: "Pipeline commands" folder (one icon per run command), "CloudWatch dashboard", "Step Functions"
  ~/Transfers                                  files uploaded from your computer (DCV file transfer: upload only)
  /mnt/runs                                    all run results, read-only (S3 Files)
  $REPO   repository and the pipeline CLI (source .venv/bin/activate: its commands and cdk synth)
          saved to S3 on every stop (bundle + diff; desktop pull with the CLI on your computer)
  Keys (alpasim-drive): W/S speed, A/D steer, SPACE stop, ESC quit.
  Map panels (Lichtblick, rerun, FiftyOne) load tiles from public servers, which see the area shown: do not open
  them over PhysicalAI-AV data or your own drives (docs/desktop.md, Map tiles).
Session: $SESSION_TYPE$( [ "$SESSION_TYPE" = console ] && echo " (the GPU's own display: OpenGL uses the GPU)" || echo " (Xdcv; OpenGL $( [ "$DCV_GL" = 1 ] && echo "DCV-GL requested — check glxinfo -B" || echo "software (Mesa); Vulkan apps use the GPU"))")
This desktop $( [ "$PERSIST" = 1 ] && echo "STOPS (the disk is kept; desktop launch --persist with the CLI starts it again)" || echo "is TERMINATED") after ${IDLE_MINUTES} min without
a DCV connection unless it is busy (pai-keepalive, GPU > 20 %, load, an SSH session: an open VS Code Remote-SSH
window counts as busy until the hard limit, so close it when done), DCV disconnects a client after
${DCV_IDLE_TIMEOUT} min without input, and the hard limit is ${DESKTOP_HOURS} h$( [ "$PERSIST" = 1 ] && echo " per start"). Extend: pai-extend <minutes>
(sudo shutdown -c does not help: a timer checks the limit every minute).
EOF
chown $U:$U $UH/Desktop-README.txt

# --- billing guard, workspace save, session (systemd; they come back after a reboot or start) -------------------
phase "systemd: desktop-cleanup (workspace + log on stop), desktop-session (limit, mounts, DCV session), watcher, guard, desktop-xorg (console xorg.conf at boot)"
# Install and enable the units, and restart the billing guard, the session and the watcher (lib.sh desktop_units_apply;
# desktop refresh uses the same function but does not restart the session).
desktop_units_apply --session; rc=$?
[ "$rc" = 1 ] && fail "cannot install the systemd units from /opt/desktop/units/"
[ "$rc" = 2 ] && fail "desktop-session (DCV session) — journalctl -u desktop-session"
# No READY without a running billing guard (a failure -> the desktop stops 15 minutes later).
for u in desktop-cleanup.service desktop-session.service desktop-session-watcher.service desktop-guard.timer; do
  systemctl is-enabled -q "$u" && systemctl is-active -q "$u" || fail "$u is not enabled and active (journalctl -u $u)"
done
# Console readiness: wait for the Xfce panel and the DCV agent (one reset if one is missing; lib.sh
# desktop_console_ready; session-ensure.sh does this at later boots). READY comes also if something is still missing
# (the session can still work), and the READY line names it.
NOT_READY=""
desktop_console_ready || NOT_READY=" — console session not ready: $DESKTOP_CONSOLE_MISS"
SESSION_TYPE=$(desktop_session_type)   # a reset can switch to a virtual session

# Check OpenGL in the session (console: the GPU Xorg; virtual + DCV_GL=1: turn off DCV-GL if the renderer is not
# NVIDIA). The display and -auth come from x11-display / x11-authority of dcv describe-session --json (fields of the
# DCV documentation; Xdcv of a virtual session picks the number with -displayfd, so its arguments have no :N), read
# within GL_CHECK_WAIT_S seconds (default 60). For a console without them: lib.sh desktop_console_display /
# desktop_console_xauth. If nothing can be read (no display, no glxinfo, no renderer), change nothing: DCV-GL goes off
# only when a renderer was read and it is not NVIDIA.
gl_session_check() {
  local i=0 n=$(( ${GL_CHECK_WAIT_S:-60} / 5 )) j disp xa e r why left=""
  [ "$SESSION_TYPE" = virtual ] && [ "$DCV_GL" = 1 ] && left=" — DCV-GL left as is"
  while :; do
    j=$(dcv describe-session "$SESSION" --json 2>/dev/null)
    disp=$(jq -r '."x11-display" // empty' <<<"$j" 2>/dev/null)
    xa=$(jq -r '."x11-authority" // empty' <<<"$j" 2>/dev/null)
    if [ "$SESSION_TYPE" = console ]; then
      [ -n "$disp" ] || disp=$(desktop_console_display) || disp=""
      [ -n "$xa" ] || xa=$(desktop_console_xauth)
    fi
    [ -n "$disp" ] && break
    [ "$i" -lt "$n" ] || break
    sleep 5; i=$((i + 1))
  done
  if [ -z "$disp" ]; then
    phase "GL check skipped: no X display for the $SESSION_TYPE session after ${GL_CHECK_WAIT_S:-60} s (no x11-display in dcv describe-session $SESSION --json)$left"
    return 0
  fi
  if ! command -v glxinfo >/dev/null 2>&1; then
    phase "GL check skipped: no glxinfo (mesa-utils)$left"
    return 0
  fi
  e=$(mktemp) || e=/dev/null
  r=$(sudo -u $U env DISPLAY="$disp" XAUTHORITY="$xa" timeout 60 glxinfo -B 2>"$e" | sed -n 's/^OpenGL renderer string: //p')
  # Make glxinfo's stderr one short line. Write FAIL and PHASE in lower case (bin/desktop.sh stops at FAIL in a PHASE
  # line).
  why=$(tr '\n' ' ' < "$e" 2>/dev/null | tr -d '\000-\037' | sed 's/FAIL/fail/g; s/PHASE/phase/g' | cut -c1-300)
  [ "$e" = /dev/null ] || rm -f "$e"
  if [ -z "$r" ]; then
    phase "GL check skipped: glxinfo gave no OpenGL renderer on $disp ($SESSION_TYPE session)$left: ${why:-no output}"
    return 0
  fi
  phase "OpenGL renderer in the $SESSION_TYPE session ($disp): $r"
  if [ "$SESSION_TYPE" = virtual ] && [ "$DCV_GL" = 1 ] && [[ "$r" != *NVIDIA* ]]; then
    # Turn off DCV-GL, and also stop the greeter's Xorg on :0 that is no longer used (the xhost +local: of gl.sh
    # virtual-gl opens it to every local user): the same display setup as after a failed gl.sh virtual-gl
    # (virtual_display).
    virtual_display
    phase "WARNING: DCV-GL renderer is '$r', not NVIDIA — disabled DCV-GL and stopped the GDM3 greeter's X server (software OpenGL)"
  fi
}
gl_session_check
systemctl start apt-daily.timer apt-daily-upgrade.timer unattended-upgrades 2>/dev/null
# The authentication note depends on whether the token reached SSM (lib.sh desktop_auth_note; if not, the watcher
# retries every minute).
phase "DESKTOP READY: connect with \`desktop connect\` (port forward to https://localhost:8443/#$SESSION, $SESSION_TYPE session$NOT_READY, $(desktop_auth_note))"
