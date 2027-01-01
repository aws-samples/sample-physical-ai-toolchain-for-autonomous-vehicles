#!/bin/bash
# =============================================================================
# gl.sh: run the NVIDIA Xorg on the GPU. Run it as root.
#
#   gl.sh console [<W>x<H>]   the default (DCV_SESSION=console), for the DCV console session. GDM3 logs ubuntu in to
#                             Xfce automatically (TimedLogin also after a log out) and the script waits for the NVIDIA
#                             Xorg (it installs nvidia_drv.so of the same version if it is missing). If Xorg does not
#                             come up, it resets the console once; then it exits 1 (desktop_setup.sh switches to a
#                             virtual session). The console session does not need nice-dcv-gl
#   gl.sh virtual-gl <dir>    DCV_SESSION=virtual DCV_GL=1: GPU OpenGL in a virtual session (nice-dcv-gl + the NVIDIA
#                             Xorg on :0; the display manager is only the GDM3 greeter, no automatic login). The setup
#                             checks glxinfo in the session and runs dcvgladmin disable if the renderer is not NVIDIA
#   gl.sh xorg [<W>x<H>]      at every boot before GDM (units/desktop-xorg.service), only with DCV_SESSION=console: if
#                             the BusIDs (GPU count) in xorg.conf differ from the GPUs, rewrite it as console does (a
#                             persistent desktop can start as another instance type: bin/desktop.sh start_persistent).
#                             The virtual screen is DCV_MAX_RES of /etc/default/desktop
#
# The data center driver (DLAMI) runs without a monitor. So xorg.conf marks DFP-0 as connected and allows modes without
# EDID (ModeValidation; AllowEmptyInitialConfiguration is the fallback when no monitor is found). The virtual screen is
# <W>x<H> (DCV_MAX_RES of desktop_setup.sh). scripts/desktop/NOTICE names the source of these steps.
# =============================================================================
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
. "${PAI_DESKTOP_LIB:-/opt/desktop/lib.sh}"   # desktop_console_reset
MODE="${1:?usage: gl.sh console [<W>x<H>] | virtual-gl <nice-dcv-dir> | xorg [<W>x<H>]}"
APT=(apt-get -o DPkg::Lock::Timeout=600 -y -q)
XORG="${PAI_XORG_CONF:-/etc/X11/xorg.conf}"

# Add the settings for a headless data center GPU to the nvidia-xconfig output (safe to run again).
xorg_headless() {   # <W> <H>
  local w="$1" h="$2"
  sed -i '/UseDisplayDevice/d; /"HardDPMS"/d; /"AllowEmptyInitialConfiguration"/d; /"ModeValidation"/d; /^ *Virtual /d' "$XORG"
  sed -i '/Section "Device"/a\    Option         "HardDPMS" "false"\n    Option         "AllowEmptyInitialConfiguration" "True"' "$XORG"
  sed -i '/Section "Screen"/a\    Option         "ModeValidation" "AllowNonEdidModes, NoMaxPClkCheck, NoEdidMaxPClkCheck, NoMaxSizeCheck, NoHorizSyncCheck, NoVertRefreshCheck, NoVirtualSizeCheck, NoTotalSizeCheck, NoDualLinkDVICheck, NoDisplayPortBandwidthCheck"' "$XORG"
  sed -i "/SubSection *\"Display\"/a\        Virtual     $w $h" "$XORG"
}

# Wait until Xorg runs and an X socket exists. GDM picks the number with -displayfd, so it is not always :0.
# lib.sh desktop_console_display picks the display to stream from the Xorg of ubuntu.
wait_xorg() {
  local i s
  for i in $(seq 1 "${1:-24}"); do
    if pgrep -x Xorg >/dev/null; then
      for s in "${PAI_X11_DIR:-/tmp/.X11-unix}"/X*; do [ -S "$s" ] && return 0; done
    fi
    sleep 5
  done
  return 1
}

# The NVIDIA driver for Xorg (nvidia_drv.so). If the DLAMI driver is the apt -server flavour,
# xserver-xorg-video-nvidia-<version>-server is a separate package. Without it, Xorg does not come up (and the script
# only waits 2 minutes before the switch to a virtual session). Install the same version if it is missing, and return 1
# at once if it is still missing.
NV_DRV_DIRS="${PAI_NV_DRV_DIRS:-/usr/lib/xorg/modules/drivers /usr/lib/x86_64-linux-gnu/nvidia/xorg}"
has_nvidia_drv() {
  local d
  for d in $NV_DRV_DIRS; do [ -e "$d/nvidia_drv.so" ] && return 0; done
  return 1
}
ensure_nvidia_drv() {
  has_nvidia_drv && return 0
  local pkg flavor
  # Get the version and flavour from nvidia-utils-<version>[-server] / nvidia-driver-<version>[-server] (a runfile
  # driver is not in dpkg).
  pkg=$(dpkg-query -W -f='${Package} ${Status}\n' 'nvidia-utils-*' 'nvidia-driver-*' 2>/dev/null \
        | awk '/install ok installed/ {print $1}' | grep -oE -- '-[0-9]+(-server)?$' | head -1)
  if [ -n "$pkg" ]; then
    flavor="xserver-xorg-video-nvidia${pkg}"
    echo "[gl] console: no nvidia_drv.so — installing $flavor (same branch as the installed driver)"
    "${APT[@]}" install --no-install-recommends "$flavor" >/dev/null 2>&1 || echo "[gl] could not install $flavor"
  fi
  has_nvidia_drv && return 0
  echo "[gl] FAIL: no NVIDIA Xorg driver (nvidia_drv.so in $NV_DRV_DIRS)${pkg:+; xserver-xorg-video-nvidia$pkg did not provide it} — the GPU Xorg cannot start"
  return 1
}

# The BusIDs in xorg.conf (one per line, sorted)
xorg_conf_busids() { sed -n 's/^[[:space:]]*BusID[[:space:]]*"\([^"]*\)".*/\1/p' "$XORG" | sort; }
# The BusIDs of the GPUs (the xorg.conf form PCI:<bus>:<device>:<function>, decimal, sorted). If nvidia-xconfig
# --query-gpu-info fails, make them from the hex bus IDs of nvidia-smi (<domain>:<bus>:<device>.<function>). 1 if none.
gpu_busids() {
  local ids l
  ids=$(nvidia-xconfig --query-gpu-info 2>/dev/null \
        | sed -n 's/^[[:space:]]*PCI BusID[[:space:]]*:[[:space:]]*\(PCI:[0-9@:]*\).*/\1/p')
  if [ -z "$ids" ]; then
    ids=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | while read -r l; do
      [[ "$l" =~ ^([0-9A-Fa-f]+):([0-9A-Fa-f]+):([0-9A-Fa-f]+)\.([0-9A-Fa-f]+)$ ]] || continue
      if [ $(( 16#${BASH_REMATCH[1]} )) = 0 ]; then
        echo "PCI:$(( 16#${BASH_REMATCH[2]} )):$(( 16#${BASH_REMATCH[3]} )):$(( 16#${BASH_REMATCH[4]} ))"
      else
        echo "PCI:$(( 16#${BASH_REMATCH[2]} ))@$(( 16#${BASH_REMATCH[1]} )):$(( 16#${BASH_REMATCH[3]} )):$(( 16#${BASH_REMATCH[4]} ))"
      fi
    done)
  fi
  [ -n "$ids" ] || return 1
  sort <<<"$ids"
}
oneline() { tr '\n' ' ' | sed 's/ *$//'; }

case "$MODE" in
console)
  RES="${2:-3840x2160}"
  [[ "$RES" =~ ^([0-9]{3,4})x([0-9]{3,4})$ ]] || { echo "[gl] FAIL: resolution $RES is not <W>x<H>"; exit 1; }
  W=${BASH_REMATCH[1]}; H=${BASH_REMATCH[2]}
  command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 \
    || { echo "[gl] FAIL: no working NVIDIA driver (nvidia-smi) — console session needs the GPU's Xorg"; exit 1; }
  echo "[gl] console: GDM3 autologin (ubuntu → Xfce, no greeter) + NVIDIA Xorg (virtual screen ${W}x${H})"
  if ! dpkg -s gdm3 >/dev/null 2>&1; then
    # Do not install ubuntu-desktop (no full GNOME). gdm3 pulls in gnome-shell (the greeter).
    "${APT[@]}" install --no-install-recommends gdm3 xserver-xorg mesa-utils >/dev/null \
      || { echo "[gl] FAIL: gdm3 install"; exit 1; }
  fi
  echo /usr/sbin/gdm3 > /etc/X11/default-display-manager
  # The console session uses GDM3, not LightDM. An AMI made with DCV_SESSION=virtual DCV_GL=1 can run LightDM. Stop it
  # first, then remove it: disable alone leaves its Xorg running, and wait_xorg takes that for the GDM Xorg.
  systemctl disable --now lightdm >/dev/null 2>&1; systemctl mask lightdm >/dev/null 2>&1
  # DCV-GL of the same AMI (nice-dcv-gl's libGL replacement) is not for the console session (the DCV documentation:
  # it is for virtual sessions). Apps on the GPU Xorg use the NVIDIA libGL as it is. If DCV-GL stays on, DCV's GDM
  # hook (it reads dcvgladmin status) opens the console X to every local user (xhost +local:). If it cannot be turned
  # off, do not use the console: exit 1, and the setup switches to a virtual session.
  if command -v dcvgladmin >/dev/null 2>&1; then
    dcvgladmin disable >/dev/null 2>&1
    if dcvgladmin status >/dev/null 2>&1; then
      echo "[gl] FAIL: DCV-GL is still enabled after dcvgladmin disable — DCV's GDM hook would open the console X server to every local user"
      exit 1
    fi
  fi
  # Let the dcv user into the console X (DCV's post-install check: SI:localuser:dcv in xhost). The display manager's
  # hook gives the access (/etc/gdm3/Prime/Default for GDM on Ubuntu), and the nice-dcv-server postinst writes only
  # the hooks that exist at that time. gdm3 goes in after DCV, so write the hook again (safe to run again). DCV-GL
  # stays off: with it on, the hook allows X to every local user, not only dcv.
  DCVX=/usr/lib/x86_64-linux-gnu/dcv/dcvxgrantaccessinstaller
  if [ -x "$DCVX" ]; then
    "$DCVX" install >/dev/null 2>&1 || echo "[gl] WARNING: $DCVX install failed — the dcv user may not reach the console X server"
    grep -qs '^# BEGIN-DCV$' /etc/gdm3/Prime/Default \
      || echo "[gl] WARNING: no DCV stanza in /etc/gdm3/Prime/Default — the dcv user may not reach the console X server"
  fi
  systemctl unmask gdm3 gdm >/dev/null 2>&1
  # Wayland off (the DCV console session is on Xorg). Automatic login + TimedLogin (no stop at the greeter after an
  # Xfce Log Out).
  mkdir -p /etc/gdm3
  cat > /etc/gdm3/custom.conf <<'EOF'
# Physical AI desktop (scripts/desktop/gl.sh): DCV console session on the GPU Xorg
[daemon]
WaylandEnable=false
DefaultSession=xfce.desktop
AutomaticLoginEnable=true
AutomaticLogin=ubuntu
TimedLoginEnable=true
TimedLogin=ubuntu
TimedLoginDelay=1

[security]

[xdmcp]

[chooser]

[debug]
EOF
  # Make Xfce the default session of ubuntu (GDM 42 reads XSession from AccountsService).
  mkdir -p /var/lib/AccountsService/users
  printf '[User]\nSession=xfce\nXSession=xfce\nSystemAccount=false\n' > /var/lib/AccountsService/users/ubuntu
  ensure_nvidia_drv || exit 1
  rm -f /etc/X11/XF86Config*   # with an old config file, nvidia-xconfig edits that one (the DCV documentation)
  nvidia-xconfig --preserve-busid --enable-all-gpus --connected-monitor=DFP-0 --output-xconfig="$XORG" >/dev/null 2>&1 \
    || { echo "[gl] FAIL: nvidia-xconfig"; exit 1; }
  xorg_headless "$W" "$H"
  systemctl set-default graphical.target >/dev/null 2>&1
  systemctl enable gdm3 >/dev/null 2>&1
  # Reset the whole ubuntu session, not only a restart (lib.sh desktop_console_reset). The Xfce of the AMI's automatic
  # login at boot read the old settings, and they must not stay.
  desktop_console_reset
  if ! wait_xorg 24; then
    # Retry once before the switch to a virtual session, so that one failure just after boot does not lose the GPU
    # display.
    echo "[gl] console: no GPU Xorg after 2 min — resetting the console once"
    desktop_console_reset
    wait_xorg 24 || { echo "[gl] FAIL: the GPU Xorg did not start (see /var/log/Xorg.0.log, journalctl -u gdm3)"; exit 1; }
  fi
  echo "[gl] console: the GPU Xorg is up"
  ;;
virtual-gl)
  D="${2:?usage: gl.sh virtual-gl <nice-dcv-dir>}"
  X11D=$(dirname "$XORG")
  GDM_DIR="${PAI_GDM_DIR:-/etc/gdm3}"
  DCVX="${PAI_DCVX:-/usr/lib/x86_64-linux-gnu/dcv/dcvxgrantaccessinstaller}"
  echo "[gl] virtual-gl: nice-dcv-gl + NVIDIA Xorg on :0 (GDM3 greeter, no automatic login)"
  if ! dpkg -s gdm3 >/dev/null 2>&1; then
    "${APT[@]}" install --no-install-recommends gdm3 xserver-xorg mesa-utils >/dev/null \
      || { echo "[gl] FAIL: gdm3 install"; exit 1; }
  fi
  # This mode uses GDM3, not LightDM (an AMI made with DCV_GL=1 runs LightDM: stop it, then remove it). The X on :0
  # has only the GDM3 greeter. There is no automatic login: the ubuntu desktop is the virtual session, and the same
  # user must not get a second session.
  systemctl disable --now lightdm >/dev/null 2>&1; systemctl mask lightdm >/dev/null 2>&1
  echo /usr/sbin/gdm3 > "$X11D/default-display-manager"
  systemctl unmask gdm3 gdm >/dev/null 2>&1
  mkdir -p "$GDM_DIR"
  cat > "$GDM_DIR/custom.conf" <<'EOF'
# Physical AI desktop (scripts/desktop/gl.sh virtual-gl): GDM3 greeter on the GPU Xorg for DCV-GL, no automatic login
[daemon]
WaylandEnable=false

[security]

[xdmcp]

[chooser]

[debug]
EOF
  ensure_nvidia_drv || exit 1
  # The nvidia-xconfig of the DCV documentation for GPU sharing (without the console's DFP-0 and virtual screen). The
  # xorg.conf of a console AMI must not be the input (--preserve-busid keeps its BusID and settings): keep it as
  # .pai-prev, and put it back if the write fails.
  rm -f "$X11D"/XF86Config*
  MOVED=0
  if [ -f "$XORG" ]; then mv -f "$XORG" "$XORG.pai-prev" && MOVED=1; fi
  if ! nvidia-xconfig --preserve-busid --enable-all-gpus --output-xconfig="$XORG" >/dev/null 2>&1; then
    [ "$MOVED" = 1 ] && mv -f "$XORG.pai-prev" "$XORG"
    echo "[gl] FAIL: nvidia-xconfig"; exit 1
  fi
  # Install nice-dcv-gl after gdm3: dcvxgrantaccessinstaller in its postinst writes only the display manager hooks that
  # exist at that time (/etc/gdm3/Prime/Default, the autostart of the GDM greeter). If the package is already
  # installed, the postinst does not run, so write the hook again (safe to run again). With DCV-GL on, the hook opens
  # the X on :0 to every local user (xhost +local:).
  "${APT[@]}" install "$D"/nice-dcv-gl_*.deb "$D"/nice-dcv-gltest_*.deb >/dev/null 2>&1 \
    || "${APT[@]}" install "$D"/nice-dcv-gl_*.deb >/dev/null || { echo "[gl] FAIL: nice-dcv-gl install"; exit 1; }
  if [ -x "$DCVX" ]; then
    "$DCVX" install >/dev/null 2>&1 || echo "[gl] WARNING: $DCVX install failed — DCV-GL may not reach the X server on :0"
  fi
  grep -qs '^# BEGIN-DCV$' "$GDM_DIR/Prime/Default" \
    || echo "[gl] WARNING: no DCV stanza in $GDM_DIR/Prime/Default — DCV-GL may not reach the X server on :0"
  systemctl set-default graphical.target >/dev/null 2>&1
  systemctl enable gdm3 >/dev/null 2>&1
  # The order of the DCV documentation: stop X, dcvgladmin disable / enable, start X. The documentation isolates
  # multi-user.target and graphical.target. During cloud-init, do not switch targets: stop and start only gdm3.
  systemctl stop gdm3 >/dev/null 2>&1
  dcvgladmin disable >/dev/null 2>&1
  dcvgladmin enable >/dev/null 2>&1 || { echo "[gl] FAIL: dcvgladmin enable"; exit 1; }
  systemctl start gdm3 >/dev/null 2>&1
  wait_xorg 12 || { echo "[gl] FAIL: the GPU Xorg (GDM3 greeter) did not start (see /var/log/Xorg.0.log, journalctl -u gdm3)"; exit 1; }
  # DCV's post-install check for GPU sharing: LOCAL: in the xhost list of the X server. Wait GL_XHOST_WAIT_S seconds
  # (default 30) for the greeter's autostart to give the access. Without it, do not stop (a WARNING; the setup checks
  # glxinfo in the session again). DCV-GL's default gl-displays is :0.0. lib.sh desktop_console_display /
  # desktop_console_xauth give the display and -auth (the greeter's Xorg, because ubuntu has no Xorg here).
  i=0; n=$(( ${GL_XHOST_WAIT_S:-30} / 5 )); GD=""; OUT=""
  while :; do
    if GD=$(desktop_console_display); then
      OUT=$(DISPLAY="$GD" XAUTHORITY="$(desktop_console_xauth)" timeout 5 xhost 2>&1)
      grep -q 'LOCAL:$' <<<"$OUT" && break
    else
      GD=""; OUT="no X server socket for the GPU Xorg"
    fi
    [ "$i" -lt "$n" ] || break
    sleep 5; i=$((i + 1))
  done
  if grep -q 'LOCAL:$' <<<"$OUT"; then
    echo "[gl] virtual-gl: X $GD: xhost lists LOCAL: (DCV-GL can use it)"
    [ "$GD" = :0 ] || echo "[gl] WARNING: the GPU Xorg is $GD, not :0 (DCV-GL's default gl-displays is :0.0)"
  else
    echo "[gl] WARNING: X ${GD:-:0}: xhost does not list LOCAL: (DCV post-installation check for GPU sharing) — OpenGL in the virtual session may stay software-rendered: $(printf '%s' "$OUT" | tr '\n' ' ' | tr -d '\000-\037' | cut -c1-200)"
  fi
  dcvgldiag 2>&1 | grep -iE 'error|warn|pass|fail' | head -10 | sed 's/^/[gl] dcvgldiag: /'
  echo "[gl] enabled (checked again inside the session after it starts)"
  ;;
xorg)
  # If the BusIDs in xorg.conf match no GPU, Xorg makes no screen and the console falls back to a virtual session
  # (software OpenGL). If they match, do nothing.
  # shellcheck disable=SC1090
  [ -r "$DESKTOP_ENV" ] && . "$DESKTOP_ENV"
  [ "${DCV_SESSION:-}" = console ] || { echo "[gl] xorg: DCV_SESSION=${DCV_SESSION:-} is not console — nothing to do"; exit 0; }
  [ -f "$XORG" ] || { echo "[gl] xorg: no $XORG — nothing to do"; exit 0; }
  # The virtual screen: the argument, else DCV_MAX_RES, else the Virtual line of xorg.conf (a setup without
  # DCV_MAX_RES).
  RES="${2:-${DCV_MAX_RES:-}}"
  [ -n "$RES" ] || RES=$(awk '$1 == "Virtual" {print $2 "x" $3; exit}' "$XORG")
  RES="${RES:-3840x2160}"
  [[ "$RES" =~ ^([0-9]{3,4})x([0-9]{3,4})$ ]] || { echo "[gl] FAIL: resolution $RES is not <W>x<H>"; exit 1; }
  W=${BASH_REMATCH[1]}; H=${BASH_REMATCH[2]}
  if ! NOW=$(gpu_busids); then
    _desktop_note "WARNING: gl.sh xorg: cannot read the GPUs' bus IDs (nvidia-xconfig --query-gpu-info, nvidia-smi) — $XORG unchanged"
    exit 1
  fi
  WAS=$(xorg_conf_busids)
  if [ "$NOW" = "$WAS" ]; then
    echo "[gl] xorg: $XORG matches the GPUs ($(oneline <<<"$NOW")) — unchanged"
    exit 0
  fi
  rm -f "$(dirname "$XORG")"/XF86Config*
  # Write a fresh file: with the old file as input, --preserve-busid keeps its BusIDs. Keep the old file as .pai-prev,
  # and put it back if the write fails.
  mv -f "$XORG" "$XORG.pai-prev" || { echo "[gl] FAIL: cannot move $XORG aside"; exit 1; }
  if ! nvidia-xconfig --preserve-busid --enable-all-gpus --connected-monitor=DFP-0 --output-xconfig="$XORG" >/dev/null 2>&1; then
    mv -f "$XORG.pai-prev" "$XORG"
    _desktop_note "WARNING: gl.sh xorg: nvidia-xconfig failed — kept $XORG (BusID $(oneline <<<"$WAS"), GPUs now $(oneline <<<"$NOW"))"
    exit 1
  fi
  xorg_headless "$W" "$H"
  _desktop_note "gl.sh xorg: the GPUs changed ($(grep -c . <<<"$WAS") → $(grep -c . <<<"$NOW"); BusID $(oneline <<<"$WAS") → $(oneline <<<"$NOW")) — rewrote $XORG before GDM (virtual screen ${W}x${H}; the old file is $XORG.pai-prev)"
  ;;
*) echo "usage: gl.sh console [<W>x<H>] | virtual-gl <nice-dcv-dir> | xorg [<W>x<H>]"; exit 1 ;;
esac
