# shellcheck shell=bash
# =============================================================================
# lib.sh: the shared functions of the GPU desktop (the root scripts source it).
#
# The settings are in /etc/default/desktop (desktop_setup.sh writes it; no secrets). An AMI from desktop image keeps
# the settings of the source instance, so every function runs only when "the instance ID in the settings = this
# instance". On a new instance, desktop_setup.sh writes the settings again, then restarts the services.
# Test overrides: DESKTOP_ENV / _STATE / _RUN / _PERM, DCV_EXTAUTH_LOG, PAI_*, CONSOLE_WAIT_S, CONSOLE_READY_S
# (tests/test_desktop_session.py, tests/test_desktop_auth.py; not set on a desktop). Without DCV_AUTH, the value is
# token (the closed side, the same default as bin/desktop.sh and desktop_setup.sh).
# =============================================================================
DESKTOP_ENV="${DESKTOP_ENV:-/etc/default/desktop}"
DESKTOP_STATE="${DESKTOP_STATE:-/var/lib/desktop}"   # the hard limit (deadline); it survives a reboot
DESKTOP_RUN="${DESKTOP_RUN:-/run/desktop}"           # last-seen, keep-until, token state, password copies (tmpfs)
DESKTOP_PERM="${DESKTOP_PERM:-/etc/dcv/pai-desktop.perm}"               # DCV permissions (file transfer: upload only)
# The per-instance secrets (SecureString): /pai-auto/desktop/<instance-id>/<key> (desktop_param). This
# desktop writes and deletes them; only the operator reads them (the desktop role cannot: DESKTOP_SECRET_PATTERN in
# stacks/ssm_contract.py). Every stop deletes them. The same list as DESKTOP_SECRET_KEYS in stacks/ssm_contract.py and
# bin/lib/contract.sh (the tests compare them).
# pragma: allowlist nextline secret  the key names of the parameters, not their values
DESKTOP_SECRET_KEYS="dcv-token password cvat-password"
# The DCV external authenticator (DCV Simple External Authenticator = nice-dcv-simple-external-authenticator). It
# listens on 127.0.0.1 only, and DCV checks the token with a POST at each connection. The auth file (the token's
# sha256) is in /var/run on tmpfs.
DCV_EXTAUTH_PORT=8444
DCV_EXTAUTH_DIR=/var/run/dcvsimpleextauth
DCV_EXTAUTH_LOG="${DCV_EXTAUTH_LOG:-/var/log/dcv/dcvsimpleextauth.log}"   # accepted auth lines (no token in it)

imds() {
  local t
  t=$(curl -sf -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60') || return 1
  curl -sf -m 5 -H "X-aws-ec2-metadata-token: $t" "http://169.254.169.254/latest/meta-data/$1"
}

# Load the settings; 0 if they are for this instance. The instance ID does not change while the instance runs, so keep
# it in /run (for the timers that run every minute).
desktop_env_ok() {
  [ -r "$DESKTOP_ENV" ] || return 1
  # shellcheck disable=SC1090
  . "$DESKTOP_ENV"
  export AWS_DEFAULT_REGION AWS_REGION
  local cur i
  cur=$(cat "$DESKTOP_RUN/iid" 2>/dev/null)
  if [ -z "$cur" ]; then
    for i in 1 2 3 4 5 6; do cur=$(imds instance-id) && break; sleep 5; done
    [ -n "$cur" ] && mkdir -p "$DESKTOP_RUN" && echo "$cur" > "$DESKTOP_RUN/iid"
  fi
  [ -n "${cur:-}" ] && [ "$cur" = "${DESKTOP_IID:-}" ]
}

desktop_boot_id() { cat "${PAI_BOOT_ID_FILE:-/proc/sys/kernel/random/boot_id}" 2>/dev/null; }

# Add one line to the log (/var/log/desktop-setup.log) and upload it to S3_LOG of /etc/default/desktop
# (s3://<bucket>/desktop/logs/<instance-id>/desktop.log; bin/desktop.sh launch / start waits for DESKTOP READY there).
desktop_phase() {
  echo "[PHASE $(date -u +%FT%TZ)] $1" >> "$LOG"
  timeout 30 aws s3 cp "$LOG" "$S3_LOG" --quiet 2>/dev/null || true
}

# The hard limit (epoch seconds). Empty if there is none, or if it is another instance's.
#   Form: "<instance-id> <epoch> [<boot-id>]" (boot-id is the boot that set the limit; the per-session limit of
#   PERSIST=1 uses it)
desktop_deadline() {
  local iid t
  [ -r "$DESKTOP_STATE/deadline" ] || return 1
  read -r iid t _ < "$DESKTOP_STATE/deadline" || return 1
  [ "$iid" = "$DESKTOP_IID" ] && [[ "$t" =~ ^[0-9]+$ ]] && echo "$t"
}

desktop_deadline_boot() {
  local iid t b
  read -r iid t b < "$DESKTOP_STATE/deadline" 2>/dev/null || return 1
  echo "${b:-}"
}

desktop_set_deadline() {   # <epoch>
  mkdir -p "$DESKTOP_STATE"
  echo "$DESKTOP_IID $1 $(desktop_boot_id)" > "$DESKTOP_STATE/deadline.tmp" \
    && mv "$DESKTOP_STATE/deadline.tmp" "$DESKTOP_STATE/deadline"
}

# The kind of shutdown (called during the stop, from ExecStop of desktop-cleanup.service): reboot if the systemd jobs
# have reboot.target (sudo reboot, an apt reboot); poweroff for poweroff.target / halt.target (an EC2 stop / terminate
# is the ACPI power button = poweroff; the idle stop and the hard limit's shutdown -h are also poweroff). Else unknown.
desktop_shutdown_kind() {
  local jobs
  jobs=$(timeout 5 ${PAI_SYSTEMCTL:-systemctl} list-jobs --no-legend 2>/dev/null | awk '{print $2}')
  if grep -qxE 'reboot\.target|kexec\.target|soft-reboot\.target' <<<"$jobs"; then echo reboot
  elif grep -qxE 'poweroff\.target|halt\.target' <<<"$jobs"; then echo poweroff
  else echo unknown; fi
}

# Record the kind of shutdown and the boot-id of the ending boot (/var/lib/desktop/last-shutdown; desktop_renew_deadline
# of the next boot reads it).
desktop_record_shutdown() {
  mkdir -p "$DESKTOP_STATE" && echo "$(desktop_shutdown_kind) $(desktop_boot_id)" > "$DESKTOP_STATE/last-shutdown"
}

# PERSIST=1: the limit is per start-instances. If a previous boot set the limit, set it to DESKTOP_HOURS from now and
# return 0. But if the previous boot ended with an OS reboot (last-shutdown is reboot, and its boot-id set the limit),
# this is the same start, so keep the limit (a reboot must not go past the limit or pai-extend's 1440 minutes). No
# record, or unknown (a crash, stop --force), counts as a start (do not stop at an old limit just after boot). Not
# persistent (the default): return 1 (the limit stays for the life of the instance).
desktop_renew_deadline() {
  [ "${PERSIST:-0}" = 1 ] || return 1
  local b db kind sb d
  b=$(desktop_boot_id)
  db=$(desktop_deadline_boot)
  [ -n "$b" ] && [ "$db" = "$b" ] && return 1
  read -r kind sb < "$DESKTOP_STATE/last-shutdown" 2>/dev/null || kind=""
  if [ "$kind" = reboot ] && [ -n "${sb:-}" ] && [ "$sb" = "$db" ] && d=$(desktop_deadline); then
    desktop_set_deadline "$d"   # same limit; write only this boot's boot-id (so this boot does not check it again)
    return 1
  fi
  desktop_set_deadline $(( $(date +%s) + ${DESKTOP_HOURS:-8} * 3600 ))
  rm -f "$DESKTOP_RUN/last-seen" "$DESKTOP_RUN/keep-until"
}

# Schedule the shutdown at the hard limit. A reboot removes the scheduled shutdown, so call this at every boot. 1 if
# the limit is past.
desktop_arm_deadline() {
  local d now
  d=$(desktop_deadline) || return 0
  now=$(date +%s)
  [ "$now" -lt "$d" ] || return 1
  # Cancel the current schedule, then schedule again (do not rely on a replace). On a failure, desktop-guard.timer
  # still stops the desktop.
  shutdown -c 2>/dev/null
  shutdown -h "+$(( (d - now + 59) / 60 ))" "desktop hard limit" 2>/dev/null \
    || logger "desktop: could not schedule the hard-limit shutdown (desktop-guard.timer still enforces it)"
}

# The stop action (for logs and messages). PERSIST=1: stop (the EBS stays); default: terminate.
desktop_stop_word() { [ "${PERSIST:-0}" = 1 ] && echo "stop" || echo "terminate"; }

# Export the pins (generated from pins/; docs/pinned-dependencies.md) as PIN_*. The desktop tools read /opt/pins.env
# (desktop_tools_install puts it there; PAI_PINS_ENV names another file). Without it, s3://$BUCKET/code/scripts/pins.env.
# Call this before you source a helper that uses the pins (fetch_verified.sh, alpasim_patches.sh, scene_edit.sh). If
# the pins cannot be read, print the reason and return 1.
desktop_pins_load() {
  local f="${PAI_PINS_ENV:-/opt/pins.env}" t rc
  if [ -e "$f" ]; then
    [ "$(tail -n 1 "$f")" = PIN__END=1 ] || { echo "$f is incomplete (run: pai desktop refresh)" >&2; return 1; }
    set -a; . "$f"; set +a
    return 0
  fi
  [ -n "${BUCKET:-}" ] || { echo "no pins.env: run on the desktop (pai desktop refresh) or set BUCKET" >&2; return 1; }
  t=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$t" --quiet && [ "$(tail -n 1 "$t")" = PIN__END=1 ] \
    && { set -a; . "$t"; set +a; }
  rc=$?
  rm -f "$t"
  [ "$rc" = 0 ] || echo "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2
  return "$rc"
}

# The S3 Files mount helper (amazon-efs-utils >= 3.0). Install it with the official installer, as cache.sh does, after
# a check against the pinned sha256 (/opt/fetch_verified.sh install_efs_utils).
desktop_efs_utils() {
  command -v mount.s3files >/dev/null 2>&1 && return 0
  { declare -F install_efs_utils >/dev/null || { desktop_pins_load && . /opt/fetch_verified.sh; }; } \
    && install_efs_utils > /tmp/efs-utils-install.log 2>&1
  command -v mount.s3files >/dev/null 2>&1
}

# Mount runs/ read-only at /mnt/runs (independent of the cache).
desktop_mount_runs() {
  local fs
  mountpoint -q /mnt/runs && return 0
  fs=$(aws ssm get-parameter --name /pai-auto/base/runs-fs-id --query Parameter.Value --output text 2>/dev/null)
  if [ -z "$fs" ] || [ "$fs" = None ]; then echo "[runs] no runs/ file system in this region ([tools.cache] enabled = false?)"; return 0; fi
  desktop_efs_utils || { echo "[runs] WARNING: amazon-efs-utils install failed (see /tmp/efs-utils-install.log)"; return 1; }
  mkdir -p /mnt/runs
  timeout 180 mount -t s3files -o ro "$fs:/" /mnt/runs \
    && echo "[runs] mounted $fs read-only at /mnt/runs" || { echo "[runs] WARNING: could not mount $fs"; return 1; }
}

# Mount the S3 Files cache and let the desktop user (ubuntu) write it.
# The runners write as root, so the shared directories get mode 1777 (sticky: nobody can delete another user's files).
# An existing model (subdirectories owned by root) can be readable but not writable. So the users (alpasim-drive and
# others) check that ubuntu can write, and use the local cache if not.
desktop_mount_cache() {
  [ -f /opt/cache.sh ] || return 0
  # shellcheck disable=SC1091
  mountpoint -q /mnt/cache || { desktop_pins_load && source /opt/cache.sh; }   # cache.sh sources fetch_verified.sh
  mountpoint -q /mnt/cache || return 0
  local d
  for d in /mnt/cache/hf /mnt/cache/hf/hub /mnt/cache/hf/hub/.locks /mnt/cache/pip /mnt/cache/alpasim \
           /mnt/cache/alpasim/nre-artifacts; do
    mkdir -p "$d" && chmod 1777 "$d" 2>/dev/null || echo "[cache] WARNING: cannot chmod $d"
  done
  # The model and scene directories that the root runners made (hub/models--*/{blobs,snapshots,refs}, .locks/models--*)
  timeout 120 find /mnt/cache/hf/hub /mnt/cache/alpasim/nre-artifacts -maxdepth 3 -type d ! -perm -1777 \
    -exec chmod 1777 {} + 2>/dev/null || echo "[cache] WARNING: could not open up all cache directories"
}

# --- DCV session ---------------------------------------------------------------------------------------------
# Console session (default, DCV_SESSION=console): stream the GPU Xorg as it is (the display manager GDM logs ubuntu in
# to Xfce automatically). Virtual session (DCV_SESSION=virtual): Xfce on Xdcv.
# If the console Xorg does not come up, this boot switches to a virtual session (the log records the reason).

# The GPU Xorg (not Xdcv): the Xorg of ubuntu (GDM's automatic login session) first, else the first Xorg. After an
# Xfce Log Out, the GDM greeter (user gdm) and the TimedLogin session can be separate Xorg servers, so "the first Xorg
# = :0" is not assumed. The output is the Xorg arguments.
desktop_console_xorg() {
  local rows
  rows=$(ps -o user=,args= -C Xorg 2>/dev/null) || true
  [ -n "$rows" ] || return 1
  # Pick with one awk. With two awks piped into head -1, head closes first, the second awk gets SIGPIPE, and the
  # caller's set -o pipefail turns that into a failure. END runs also after exit, so it checks the found flag.
  awk '{u = $1; $1 = ""; sub(/^ /, "")} NR == 1 {first = $0} u == "ubuntu" {print; found = 1; exit}
       END {if (!found && first != "") print first}' <<<"$rows"
}

# The display of ubuntu's X11 login session (GDM picks the number with -displayfd, so the arguments have no :N).
desktop_login_display() {
  local s
  command -v loginctl >/dev/null 2>&1 || return 1
  for s in $(loginctl list-sessions --no-legend 2>/dev/null | awk '$3 == "ubuntu" {print $1}'); do
    [ "$(loginctl show-session "$s" -p Type --value 2>/dev/null)" = x11 ] || continue
    loginctl show-session "$s" -p Display --value 2>/dev/null | grep -m1 -E '^:[0-9]+$' && return 0
  done
  return 1
}

# The display of the GPU Xorg (:0 or another): the :N in its arguments -> ubuntu's login session (loginctl) -> :0. 1 if
# there is no socket.
desktop_console_display() {
  local a d
  a=$(desktop_console_xorg) || return 1
  [ -n "$a" ] || return 1
  d=$(grep -oE ' :[0-9]+' <<<" $a" | head -1 | tr -d ' ')
  [ -n "$d" ] || d=$(desktop_login_display) || d=""
  d="${d:-:0}"
  [ -S "${PAI_X11_DIR:-/tmp/.X11-unix}/X${d#:}" ] || return 1
  echo "$d"
}

# The -auth of the same Xorg (for the glxinfo check)
desktop_console_xauth() { desktop_console_xorg | grep -oE -- '-auth [^ ]+' | awk '{print $2}'; }

desktop_wait_console() {   # [<seconds>]
  local i=0 n=$(( ${1:-120} / 5 ))
  while [ "$i" -lt "$n" ]; do desktop_console_display >/dev/null && return 0; sleep 5; i=$((i + 1)); done
  desktop_console_display >/dev/null
}

# Reset the console (every place that restarts GDM uses this). systemctl restart gdm3 alone leaves ubuntu's user
# manager (user@<uid>) and the xfconfd on its bus. The next automatic login comes back within logind's
# UserStopDelaySec, and the new Xfce uses the channels that xfconfd already loaded (it does not read /etc/xdg again;
# the old settings that the AMI's automatic login at boot read stay).
# So stop GDM, end ubuntu (wait up to PAI_USER_STOP_WAIT_S seconds until user@<uid> stops and ubuntu's xfconfd is
# gone), remove the 3 user channels that affect the lock (after xfconfd ends, because it can write them back to
# ~/.config at exit), then start GDM. terminate-user ends every process of ubuntu (tmux and nohup jobs, docker run
# clients and their containers). So if the desktop is busy (desktop_busy: pai-keepalive, GPU, load, an SSH session of
# ubuntu (VS Code Remote-SSH), an interactive login such as tmux, an open desktop app), do not end ubuntu: stop only
# xfconfd.
desktop_console_reset() {
  local uid s why i=0 n="${PAI_USER_STOP_WAIT_S:-30}" xf="${PAI_HOME:-/home/ubuntu}/.config/xfce4/xfconf/xfce-perchannel-xml"
  systemctl stop gdm3 >/dev/null 2>&1
  if why=$(desktop_busy); then
    logger "desktop: console reset: the desktop is busy ($why) — not ending ubuntu's processes, restarting only its xfconfd"
    pkill -u ubuntu -x xfconfd >/dev/null 2>&1
    while pgrep -u ubuntu -x xfconfd >/dev/null 2>&1 && [ "$i" -lt "$n" ]; do sleep 1; i=$((i + 1)); done
  else
    loginctl terminate-user ubuntu >/dev/null 2>&1
    uid=$(id -u ubuntu 2>/dev/null)
    # terminate-user queues a stop job and returns. A user@<uid> that is stopping is deactivating, and systemctl
    # is-active calls that not running (3). So wait until ActiveState is inactive / failed (no wait if it cannot be
    # read), and wait for xfconfd too.
    while [ -n "$uid" ]; do
      s=$(systemctl show -p ActiveState --value "user@$uid.service" 2>/dev/null)
      case "$s" in inactive|failed|"") pgrep -u ubuntu -x xfconfd >/dev/null 2>&1 || break; s="${s:-unknown}, xfconfd still running" ;; esac
      [ "$i" -lt "$n" ] || { logger "desktop: WARNING: console reset: ubuntu has not ended after $n s (user@$uid.service: $s)"; break; }
      sleep 1; i=$((i + 1))
    done
  fi
  rm -f "$xf/xfce4-session.xml" "$xf/xfce4-screensaver.xml" "$xf/xfce4-power-manager.xml"
  systemctl start gdm3 >/dev/null 2>&1
}

# The type of session to make (virtual if this boot switched).
desktop_session_type() {
  local t
  t=$(cat "$DESKTOP_RUN/session-type" 2>/dev/null)
  echo "${t:-${DCV_SESSION:-console}}"
}

desktop_create_session() {   # <console|virtual>
  local home="${PAI_HOME:-/home/ubuntu}"
  install -d -o ubuntu -g ubuntu "$home/Transfers"
  local opts=(--owner ubuntu --storage-root "$home/Transfers")
  [ -r "$DESKTOP_PERM" ] && opts+=(--permissions-file "$DESKTOP_PERM")
  if [ "$1" = console ]; then
    dcv create-session --type console "${opts[@]}" "$SESSION"
  else
    dcv create-session --type virtual "${opts[@]}" --init /usr/local/bin/dcv-xfce "$SESSION"
  fi
}

# Add one line to the log ($LOG) and the journal. It is not a PHASE line, so bin/desktop.sh does not read it; the next
# desktop_phase uploads it to S3.
_desktop_note() {
  logger "desktop: $1"
  [ -n "${LOG:-}" ] && echo "[desktop $(date -u +%FT%TZ)] $1" >> "$LOG"
  return 0
}

# Diagnostics: add the ends of the DCV, Xorg and GDM logs, and the Xfce, failsafe and DCV lines of .xsession-errors,
# to $LOG. They stay in the S3 log; a default desktop loses its disk at terminate. Call this at the switch from
# console to virtual, when the console is not ready, and at a stop (desktop_cleanup). Each part runs at the same time
# with timeout 5 and is added in order (about 5 seconds in total). .xsession-errors also gets app stderr, so only some
# lines go in. The GPU runner role can also read the log (runs/*), so remove what looks like a token or password
# (authToken=…, 40 or more URL-safe characters in a row, xxxxxx-xxxxxx-xxxxxx-xxxxxx) and write PHASE in lower case
# (bin/desktop.sh reads the progress and READY / FAIL from the PHASE lines).
_desktop_diag_part() {   # <output> <lines> <heading> <command…>
  local o="$1" n="$2" h="$3"; shift 3
  { echo "--- $h"; timeout 5 "$@" 2>/dev/null | tail -n "$n"; } > "$o" 2>/dev/null
}
desktop_diag() {   # <where>
  [ -n "${LOG:-}" ] || return 0
  local t f k=0 i=1 d="${PAI_DCV_LOG_DIR:-/var/log/dcv}" h="${PAI_HOME:-/home/ubuntu}"
  local pids=()
  t=$(mktemp -d 2>/dev/null) || return 0
  for f in "$d/server.log" "$d"/agent*.log "$d/sessionlauncher.log"; do
    [ -f "$f" ] || continue
    k=$((k + 1)); _desktop_diag_part "$t/$k" 30 "$f (last 30 lines)" tail -n 30 "$f" & pids+=($!)
  done
  k=$((k + 1)); _desktop_diag_part "$t/$k" 30 "$h/.xsession-errors (xfce4-session, failsafe and DCV lines)" \
    grep -iE 'xfce4-session|failsafe|dcv' "$h/.xsession-errors" & pids+=($!)
  for f in "${PAI_XORG_LOG:-/var/log/Xorg.0.log}" "$h/.local/share/xorg/Xorg.0.log"; do
    [ -f "$f" ] || continue
    k=$((k + 1)); _desktop_diag_part "$t/$k" 30 "$f ((EE) and (WW) lines)" grep -E '\((EE|WW)\)' "$f" & pids+=($!)
  done
  k=$((k + 1)); _desktop_diag_part "$t/$k" 50 "journalctl -b -u gdm3 -u dcvserver" \
    journalctl -b -u gdm3 -u dcvserver -n 50 --no-pager & pids+=($!)
  wait "${pids[@]}"
  { echo "[desktop $(date -u +%FT%TZ)] diagnostics ($1)"
    while [ "$i" -le "$k" ]; do cat "$t/$i" 2>/dev/null; i=$((i + 1)); done
  } | tr -d '\000-\010\013-\037' | sed -E \
        -e 's/PHASE/phase/g' \
        -e 's/([Aa]uth[-_]?[Tt]oken|[Tt]oken|TOKEN|[Pp]assword|PASSWORD)([=:][[:space:]]*)[^[:space:]&#"]+/\1\2<redacted>/g' \
        -e 's/[A-Za-z0-9_-]{40,}/<redacted>/g' \
        -e 's/[[:alnum:]]{6}-[[:alnum:]]{6}-[[:alnum:]]{6}-[[:alnum:]]{6}/<redacted>/g' \
    | cut -c1-300 >> "$LOG"
  rm -rf "$t"
}

# Make the DCV session or reset the console one at a time (the watcher, session-ensure.sh and the setup must not make
# it at the same time). A watcher that sees no session during a reset waits for the reset to end, then checks again.
desktop_session_locked() {   # <function> [<args>…]
  mkdir -p "$DESKTOP_RUN" || return 1
  command -v flock >/dev/null 2>&1 || { "$@"; return; }
  { flock -w 900 8 || { logger "desktop: WARNING: $DESKTOP_RUN/session.lock is busy — $1 skipped"; return 1; }
    "$@"; } 8>"$DESKTOP_RUN/session.lock"
}

# Make the DCV session if there is none (an Xfce Log Out, a dcvserver restart or a reboot removes it).
desktop_ensure_session() { desktop_session_locked _desktop_ensure_session; }
_desktop_ensure_session() {
  local i t
  for i in $(seq 1 24); do dcv list-sessions >/dev/null 2>&1 && break; sleep 5; done
  dcv describe-session "$SESSION" >/dev/null 2>&1 && return 0
  t=$(desktop_session_type)
  if [ "$t" = console ]; then
    local why out try
    # Before the switch, reset the console once and wait again (desktop_console_reset), so that one failure at boot
    # (no NVIDIA device yet, a GDM race) does not lose the GPU display for this boot.
    for try in first reset; do
      if ! desktop_wait_console "${CONSOLE_WAIT_S:-120}"; then
        why="no GPU Xorg display after ${CONSOLE_WAIT_S:-120} s (Xorg: $(ps -o user=,args= -C Xorg 2>/dev/null \
          | tr '\n' ';' | tr -d '\000-\037' | cut -c1-200))"
      elif out=$(desktop_create_session console 2>&1); then
        [ "$try" = first ] || _desktop_note "console session created after the console reset"
        return 0
      else
        why="dcv create-session --type console failed: $(printf '%s' "$out" | tr '\n' ' ' | tr -d '\000-\037' | tail -c 300)"
      fi
      [ "$try" = first ] && [ -z "${_DESKTOP_RESET_DONE:-}" ] || break
      _desktop_note "console session unavailable: $why — resetting the console once before falling back"
      desktop_console_reset
    done
    # The automatic switch (this boot only: session-type is on tmpfs): no GPU Xorg found, or no console session made
    # (the log records which). Stop GDM (no disable or mask: the next boot tries the console again), so that the GPU
    # Xorg and the auto-login Xfce do not run next to the virtual session. Two desktops of the same ubuntu would share
    # ~/.config, xfconf and the keyring, and the DCV documentation asks not to run two sessions of one user at once.
    logger "desktop: console session unavailable: $why — falling back to a virtual session"
    desktop_diag "console fallback"
    [ -n "${LOG:-}" ] && desktop_phase "WARNING: DCV console session unavailable: $why — falling back to a virtual session after one console reset (the DCV, Xorg and GDM log tails are above in this log)"
    mkdir -p "$DESKTOP_RUN"; echo virtual > "$DESKTOP_RUN/session-type"
    systemctl stop gdm3 >/dev/null 2>&1
  elif command -v dcvgladmin >/dev/null 2>&1 && dcvgladmin status >/dev/null 2>&1; then
    # DCV-GL (DCV_SESSION=virtual DCV_GL=1) renders on the GPU Xorg on :0 (the default gl-displays) = the GDM3
    # greeter. Xdcv also takes the lowest free number with -displayfd, so if it starts first it can take :0. So wait up
    # to CONSOLE_WAIT_S seconds (default 120) for the greeter's Xorg before making the session (at every boot).
    if ! desktop_wait_console "${CONSOLE_WAIT_S:-120}"; then
      logger "desktop: WARNING: DCV-GL: no GPU Xorg on :0 after ${CONSOLE_WAIT_S:-120} s — creating the virtual session anyway"
      [ -n "${LOG:-}" ] && desktop_phase "WARNING: DCV-GL: no GPU Xorg (GDM3 greeter) on :0 after ${CONSOLE_WAIT_S:-120} s — the virtual session is created anyway and its OpenGL may not use the GPU (journalctl -u gdm3)"
    fi
  fi
  desktop_create_session virtual
}

# What the console session is missing (empty if nothing): whether ubuntu's Xfce reached its panel (if xfce4-session
# stops at a failsafe dialog or similar, the XDG autostart does not run), and the DCV agent of ubuntu's session (the
# XDG autostart dcvxdgagentlauncher starts dcvagentlauncher and ends; one of them, or dcvagent). Without these two,
# the screen shows nothing, also with Xorg and a DCV session.
_desktop_console_missing() {
  if ! pgrep -u ubuntu -x xfce4-panel >/dev/null 2>&1; then
    echo "Xfce did not reach its panel: no xfce4-panel for ubuntu"
  elif ! pgrep -u ubuntu -f 'dcv/dcv(xdg)?agentlauncher' >/dev/null 2>&1 && ! pgrep -u ubuntu -x dcvagent >/dev/null 2>&1; then
    echo "no DCV agent for ubuntu: neither dcvagentlauncher nor dcvagent runs"
  fi
}

# Check every 5 seconds for up to <seconds>. Put what is missing in DESKTOP_CONSOLE_MISS; 0 if nothing is missing.
_desktop_console_wait_ready() {   # <seconds>
  local i=0 n=$(( ${1:-60} / 5 ))
  while DESKTOP_CONSOLE_MISS=$(_desktop_console_missing); [ -n "$DESKTOP_CONSOLE_MISS" ]; do
    [ "$i" -lt "$n" ] || return 1
    sleep 5; i=$((i + 1))
  done
}

# DCV's post-install check (the dcv user can reach the console X: SI:localuser:dcv in xhost). Diagnostics only (to the
# log). GDM picks the number with -displayfd, so do not assume :0: use the display and -auth of ubuntu's Xorg. If
# LOCAL: is there (every local user; the grant of DCV's GDM hook when DCV-GL is on), remove it (xhost -local:) and
# write a WARNING: the console needs only dcv.
_desktop_xhost_note() {
  local d xa out
  d=$(desktop_console_display) || { _desktop_note "console X: no display for the xhost check"; return 0; }
  xa=$(desktop_console_xauth)
  out=$(DISPLAY="$d" XAUTHORITY="$xa" timeout 5 xhost 2>&1)
  if grep -q '^LOCAL:$' <<<"$out"; then
    if DISPLAY="$d" XAUTHORITY="$xa" timeout 5 xhost -local: >/dev/null 2>&1; then
      desktop_phase "WARNING: console X $d admitted every local user (xhost LOCAL:, DCV's grant when DCV-GL is enabled) — removed it (xhost -local:)"
    else
      desktop_phase "WARNING: console X $d admits every local user (xhost LOCAL:) and xhost -local: failed"
    fi
  fi
  if grep -q 'SI:localuser:dcv$' <<<"$out"; then
    _desktop_note "console X $d: xhost lists SI:localuser:dcv"
  else
    _desktop_note "console X $d: xhost does not list SI:localuser:dcv (diagnostic only): $(printf '%s' "$out" \
      | tr '\n' ' ' | tr -d '\000-\037' | cut -c1-200)"
  fi
}

# Close the DCV session, reset the console and make the session again (inside desktop_session_locked). The reset is
# done, so _desktop_ensure_session does not reset again (if the console does not come up, it switches to virtual).
_desktop_console_redo() {
  local _DESKTOP_RESET_DONE=1
  dcv close-session "$SESSION" >/dev/null 2>&1
  desktop_console_reset
  _desktop_ensure_session
}

# Check that the console session is ready (after the DCV session is made: session-ensure.sh at every boot, and
# desktop_setup.sh before READY at the first boot). Wait up to CONSOLE_READY_S seconds (default 60) for the Xfce
# panel and the DCV agent. If one is missing, reset once (close the DCV session, desktop_console_reset,
# desktop_ensure_session) and wait again. Do not reset while a DCV client is connected (do not remove a screen in
# use). If something is still missing, write diagnostics (desktop_diag) and a WARNING to the log and return 1. What is
# missing goes in DESKTOP_CONSOLE_MISS (the caller writes it in the READY line; READY still happens, because the
# session can still work). 0 for a virtual session (from the start, or after a switch).
DESKTOP_CONSOLE_MISS=""
desktop_console_ready() {
  local w="${CONSOLE_READY_S:-60}"
  DESKTOP_CONSOLE_MISS=""
  [ "$(desktop_session_type)" = console ] || return 0
  if ! _desktop_console_wait_ready "$w"; then
    if [ "$(desktop_nconn)" -gt 0 ] 2>/dev/null; then
      _desktop_note "console session not ready ($DESKTOP_CONSOLE_MISS) while a DCV client is connected — not resetting it"
    else
      _desktop_note "console session not ready after $w s ($DESKTOP_CONSOLE_MISS) — resetting the console once"
      desktop_session_locked _desktop_console_redo >/dev/null 2>&1 \
        || _desktop_note "dcv create-session failed after the console reset"
      if [ "$(desktop_session_type)" != console ]; then DESKTOP_CONSOLE_MISS=""; return 0; fi
      _desktop_console_wait_ready "$w" && _desktop_note "console session ready after the console reset"
    fi
  fi
  _desktop_xhost_note
  [ -n "$DESKTOP_CONSOLE_MISS" ] || return 0
  desktop_diag "console not ready"
  desktop_phase "WARNING: DCV console session not ready: $DESKTOP_CONSOLE_MISS — it may still work; the DCV, Xorg and GDM log tails are above in this log"
  return 1
}

# --- DCV settings (dcv.conf) ---------------------------------------------------------------------------------
# Write the items on stdin in one pass: one item per line, "<section> <key> <value>" (set) or "- <key>" (remove only).
# Remove every line of the same key (also commented-out ones, in any section) and add <key>=<value> just after
# [<section>] (at the end, with a new section, if there is none). The values go in as awk input (-v would interpret
# backslashes). Write to a temporary file in the same directory with the same owner and mode, then mv it into place
# (a failure on the way leaves the original). 1 on a failure.
desktop_dcv_edit() {   # <dcv.conf>   stdin: items
  local f="$1" ops t rc
  ops=$(mktemp) || return 1
  cat > "$ops" || { rm -f "$ops"; return 1; }
  t=$(mktemp "$f.XXXXXX") || { rm -f "$ops"; return 1; }
  cp -p "$f" "$t" && awk '
    FILENAME == ARGV[1] {
      if (NF < 2) next
      drop[$2] = 1
      if ($1 == "-") next
      v = $0; sub(/^[^ ]+ +[^ ]+ +/, "", v)
      n++; sec[n] = $1; key[n] = $2; val[n] = v
      if (!(("[" $1 "]") in want)) { want["[" $1 "]"] = 1; order[++ns] = $1 }
      next
    }
    { l = $0; sub(/^#?[ \t]*/, "", l)
      if (match(l, /^[^ \t=]+[ \t]*=/)) { k = l; sub(/[ \t]*=.*$/, "", k); if (k in drop) next } }
    { print; h = $0; gsub(/^[ \t]+|[ \t]+$/, "", h)
      if ((h in want) && !(h in done)) {
        done[h] = 1; s = substr(h, 2, length(h) - 2)
        for (i = 1; i <= n; i++) if (sec[i] == s) print key[i] "=" val[i]
      } }
    END {
      for (j = 1; j <= ns; j++) {
        h = "[" order[j] "]"; if (h in done) continue
        print ""; print h
        for (i = 1; i <= n; i++) if (sec[i] == order[j]) print key[i] "=" val[i]
      } }
  ' "$ops" "$f" > "$t" && mv -f "$t" "$f"
  rc=$?; rm -f "$ops" "$t"; return "$rc"
}

# The DCV settings that desktop_setup.sh writes at every boot (env: DCV_AUTH, MAX_W, MAX_H, DCV_IDLE_TIMEOUT):
#  - Authentication: DCV_AUTH=token (default) is system + the external authenticator (auth-token-verifier = the DCV
#    Simple External Authenticator on 127.0.0.1). The client gets in with ?authToken=<per-boot token> in the URL. A
#    client without a valid token sees the DCV login screen (PAM), but a password does not get in
#    (desktop_dcv_pam). DCV_AUTH=none has no authentication (the only way in is the SSM port forward). Neither locks
#    the OS at the last disconnect.
#  - Only the Origin / Host of the local port forward (localhost / 127.0.0.1, any port) is accepted, in place of DCV's
#    default '^https://.+$'.
#  - Listen on 127.0.0.1:8443 only (the SSM port forward arrives locally; the SG has no inbound rule either). No QUIC
#    (UDP, on all addresses by default): the port forward is TCP only.
#  - Disconnect an idle client (the DCV default is 60 minutes; the stop comes IDLE_MINUTES after the disconnect).
#  - Screen: 1 head, at most MAX_W x MAX_H, resized to the client window. For the console session (Xorg),
#    enable-console-scaling: the default (false) allows only the resolutions of the connected display device. true
#    scales with an XRandR transform from the framebuffer to the display and accepts the client size (the sizes that
#    the DLAMI's data center driver really accepts: "Checks after deployment" in docs/desktop.md).
desktop_dcv_conf() {   # <dcv.conf>
  {
    if [ "${DCV_AUTH:-token}" = token ]; then
      echo 'security authentication "system"'
      echo 'security auth-token-verifier "http://127.0.0.1:8444"'
    else
      echo 'security authentication "none"'
      echo '- auth-token-verifier'
    fi
    echo 'security allowed-ws-origin-regex "^https://(localhost|127[.]0[.]0[.]1)(:[0-9]+)?$"'
    echo 'security allowed-http-host-regex "^(localhost|127[.]0[.]0[.]1)(:[0-9]+)?$"'
    echo 'security os-auto-lock false'
    echo "connectivity web-listen-endpoints ['127.0.0.1:8443']"
    echo 'connectivity enable-quic-frontend false'
    echo "connectivity idle-timeout ${DCV_IDLE_TIMEOUT:-120}"
    echo "display web-client-max-head-resolution (${MAX_W:-3840}, ${MAX_H:-2160})"
    echo "display max-head-resolution (${MAX_W:-3840}, ${MAX_H:-2160})"
    echo 'display max-num-heads 1'
    echo 'display enable-client-resize true'
    echo 'display/linux enable-console-scaling true'
  } | desktop_dcv_edit "$1"
}

# On the DCV login screen (the PAM service dcv: the default pam-service-name of dcv.conf, used only with system
# authentication), nobody gets in with a password when DCV_AUTH=token (pam_deny at the top of auth). The only way in
# is the per-boot token, with its DCV_TOKEN_TTL_MIN (the ubuntu password has no expiry). A token
# connection does not go through PAM auth (the external authenticator checks it). The account and session lines and
# the other PAM services (sudo, polkit-1, dcv-graphical-sso) do not change. DCV_AUTH=none removes the 2 added lines.
# Without the file, make it with the same layout as /etc/pam.d/other.
DCV_PAM_MARK="# physical-ai: no password sign-in on the DCV login page (scripts/desktop/lib.sh desktop_dcv_pam)"
desktop_dcv_pam() {   # <pam.d/dcv>
  local f="$1" t rc
  [ -e "$f" ] || [ "${DCV_AUTH:-token}" = token ] || return 0
  t=$(mktemp "$f.XXXXXX") || return 1
  if [ -e "$f" ]; then cp -p "$f" "$t" || { rm -f "$t"; return 1; }; else chmod 644 "$t"; fi
  { if [ -e "$f" ]; then cat "$f"
    else printf '%s\n' '#%PAM-1.0' '@include common-auth' '@include common-account' '@include common-password' \
                       '@include common-session'; fi; } \
    | M="$DCV_PAM_MARK" A="${DCV_AUTH:-token}" awk '
        { line[++n] = $0 }
        END {
          for (i = 1; i <= n; i++) {
            if (line[i] == ENVIRON["M"]) { if (line[i + 1] ~ /^auth[ \t]+requisite[ \t]+pam_deny\.so[ \t]*$/) i++; continue }
            out[++o] = line[i]
          }
          s = 1
          if (o >= 1 && out[1] ~ /^#%PAM/) { print out[1]; s = 2 }
          if (ENVIRON["A"] == "token") { print ENVIRON["M"]; print "auth requisite pam_deny.so" }
          for (i = s; i <= o; i++) print out[i]
        }' > "$t" && mv -f "$t" "$f"
  rc=$?; rm -f "$t"; return "$rc"
}

# The settings of the DCV Simple External Authenticator (/etc/dcv/simpleextauth.conf; the package's dcvsimpleextauth
# sources it). Fix the address to 127.0.0.1, not the default localhost (the address and port of auth-token-verifier).
# HTTP (loopback only).
desktop_extauth_conf() {   # <simpleextauth.conf>
  cat > "$1" <<EOF
# physical-ai: written by desktop_extauth_conf (scripts/desktop/lib.sh). Listens on 127.0.0.1 only.
EXTAUTH_HOST=127.0.0.1
EXTAUTH_PORT=$DCV_EXTAUTH_PORT
EXTAUTH_AUTH_DIR=$DCV_EXTAUTH_DIR
EXTAUTH_LOG_DIR=$(dirname "$DCV_EXTAUTH_LOG")
EOF
}

# --- per-instance secrets (the DCV token, the OS password of ubuntu) ----------------------------------------
# The values travel only on stdin / stdout: python3's secrets makes them (stdout), and dcvsimpleextauth / aws read
# them on stdin. A value never goes on argv (ps, /proc/<pid>/cmdline) or into a log (desktop-setup.log, which goes to
# S3, and logger).
desktop_param() { echo "/pai-auto/desktop/$DESKTOP_IID/$1"; }   # <key>

# token: 32 URL-safe random bytes. password: 4 groups of 6 characters from 56 characters without the confusing ones
# (0 O 1 l I); about 139 bits, and it can also be typed by hand.
desktop_secret() {   # token | password
  python3 -I -c '
import secrets, sys
if sys.argv[1] == "token":
    print(secrets.token_urlsafe(32))
else:
    a = "abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # pragma: allowlist secret  the alphabet of the generated password, no secret
    print("-".join("".join(secrets.choice(a) for _ in range(6)) for _ in range(4)))
' "$1"
}

# Put a SecureString (the default aws/ssm key). The value comes on stdin. At boot, IAM can still be on its way just
# after the first deploy, so try up to 6 times. The watcher's retry (desktop_secrets_tick) tries once (it must not
# hold up the loop; the next round tries again).
desktop_put_secret() {   # <name> [<attempts>]   stdin: value
  local v i n="${2:-6}"
  v=$(cat) && [ -n "$v" ] || return 1
  for i in $(seq 1 "$n"); do
    printf '%s' "$v" | timeout 30 aws ssm put-parameter --name "$1" --type SecureString --overwrite \
      --value file:///dev/stdin >/dev/null 2>&1 && return 0
    [ "$i" = "$n" ] || sleep "${PAI_RETRY_S:-10}"
  done
  return 1
}

# Make and replace secrets one at a time (session-ensure.sh, the watcher's retry and expiry, the desktop image
# restore). If systemctl restart desktop-session and the watcher make a token at the same time, the external
# authenticator and SSM get different tokens. flock is in util-linux (without it, no lock: the macOS tests). The stop
# (desktop_drop_secrets) takes no lock: the watcher stops before the ExecStop of desktop-cleanup.service (the reverse
# order of the units' After=).
desktop_secrets_locked() {   # <function> [<args>…]
  mkdir -p "$DESKTOP_RUN" || return 1
  command -v flock >/dev/null 2>&1 || { "$@"; return; }
  { flock -w 120 9 || { logger "desktop: WARNING: $DESKTOP_RUN/secrets.lock is busy — $1 skipped"; return 1; }
    "$@"; } 9>"$DESKTOP_RUN/secrets.lock"
}

# The mark of a secret that could not be made or stored ($DESKTOP_RUN/<key>.pending; it holds the last return code,
# - = in progress). The watcher retries every minute (whatever the expiry setting is). A stop removes the mark: without
# a mark nothing is put back, so nothing comes back after a stop or desktop image.
_desktop_pending() { echo "$2" > "$DESKTOP_RUN/$1.pending"; }   # <key> <rc>

# At a stop (ExecStop of desktop-cleanup.service): delete the secret SSM parameters (in parallel, to fit in
# TimeoutStopSec), lock the ubuntu password (if the next boot or start cannot make one, the old password still does
# not work, also not on the DCV login screen), revoke the DCV token, and remove the password copies and retry marks.
desktop_drop_secrets() {
  local k
  for k in $DESKTOP_SECRET_KEYS; do
    timeout 10 aws ssm delete-parameter --name "$(desktop_param "$k")" >/dev/null 2>&1 &
  done
  usermod -p '*' ubuntu >/dev/null 2>&1 || logger "desktop: WARNING: could not lock the ubuntu password (usermod)"
  command -v dcvsimpleextauth >/dev/null 2>&1 \
    && dcvsimpleextauth remove-auth --session "$SESSION" --auth-dir "$DCV_EXTAUTH_DIR" >/dev/null 2>&1
  rm -f "$DESKTOP_RUN/dcv-token.state" "$DESKTOP_RUN/dcv-token.pending" "$DESKTOP_RUN/password" \
    "$DESKTOP_RUN/password.pending" "$DESKTOP_RUN/cvat-password"
  wait
  return 0
}

# The password of the CVAT (pai-cvat up) admin pai-admin. Make it once per boot (when $DESKTOP_RUN/cvat-password is
# missing; it is on tmpfs, so a stop or reboot removes it and the next boot makes a new one). Put a copy that only
# ubuntu can read (0400) and put it in SSM …/cvat-password (desktop password --cvat). Nothing makes it at boot and the
# watcher does not retry it (pai-cvat up calls this).
# 0 = exists or made, 1 = cannot make it, 2 = made but not stored in SSM (pai-cvat password works)
desktop_issue_cvat_password() { desktop_secrets_locked _desktop_issue_cvat_password; }
_desktop_issue_cvat_password() {
  local pw f="$DESKTOP_RUN/cvat-password"
  [ -s "$f" ] && return 0
  pw=$(desktop_secret password) && [ "${#pw}" -ge 24 ] || return 1
  rm -f "$f.tmp" || return 1
  (umask 077; printf '%s' "$pw" > "$f.tmp") && chown ubuntu:ubuntu "$f.tmp" && chmod 0400 "$f.tmp" \
    && mv -f "$f.tmp" "$f" || { rm -f "$f.tmp"; return 1; }
  printf '%s' "$pw" | desktop_put_secret "$(desktop_param cvat-password)" 3 || return 2
}

# Renew the OS password of ubuntu (at every boot and start; for the polkit, app and PAM password dialogs; sudo stays
# NOPASSWD from cloud-init). Pass it to chpasswd on stdin, put the copy that pai-password reads in
# $DESKTOP_RUN/password (tmpfs, 0400, only ubuntu can read it), and put it in the SSM SecureString …/password
# (desktop password).
# 1 = cannot set it (the password is locked), 2 = not stored in SSM (pai-password works). Both leave a pending mark.
desktop_issue_password() { desktop_secrets_locked _desktop_issue_password 6; }
_desktop_issue_password() {   # <SSM attempts>
  local pw f="$DESKTOP_RUN/password"
  _desktop_pending password - || return 1
  pw=$(desktop_secret password) && [ "${#pw}" -ge 24 ] || { _desktop_pending password 1; return 1; }
  printf 'ubuntu:%s\n' "$pw" | chpasswd >/dev/null 2>&1 \
    || { usermod -p '*' ubuntu >/dev/null 2>&1; _desktop_pending password 1; return 1; }
  rm -f "$f.tmp" || { _desktop_pending password 1; return 1; }
  (umask 077; printf '%s' "$pw" > "$f.tmp") && chown ubuntu:ubuntu "$f.tmp" && chmod 0400 "$f.tmp" \
    && mv -f "$f.tmp" "$f" || { rm -f "$f.tmp"; _desktop_pending password 1; return 1; }
  printf '%s' "$pw" | desktop_put_secret "$(desktop_param password)" "$1" || { _desktop_pending password 2; return 2; }
  rm -f "$DESKTOP_RUN/password.pending"
}

# Retry (watcher): if only the SSM write failed, store the copy again (= the current OS password, which pai-password
# can already have handed out). If the password was not set, make a new one. 0 when done.
desktop_password_tick() { desktop_secrets_locked _desktop_password_tick; }
_desktop_password_tick() {
  local prev rc f="$DESKTOP_RUN/password"
  prev=$(cat "$f.pending" 2>/dev/null) || return 1
  if [ "$prev" = 2 ] && [ -s "$f" ]; then
    desktop_put_secret "$(desktop_param password)" 1 < "$f" && rc=0 || rc=2
    [ "$rc" = 0 ] && rm -f "$f.pending"
  else
    _desktop_issue_password 1; rc=$?
  fi
  case $rc in
    0) logger "desktop: ubuntu password for this boot stored (\`desktop password\` reads it)"; return 0 ;;
    "$prev") ;;   # log the same failure only once
    2) logger "desktop: WARNING: the ubuntu password could not be stored in SSM — retried every minute (pai-password works meanwhile)" ;;
    *) logger "desktop: WARNING: could not set the ubuntu password (chpasswd) — retried every minute" ;;
  esac
  return 1
}

# How many times the external authenticator accepted a token (DCV connections that used a token). A restart of
# dcvsimpleextauth truncates the log.
desktop_token_accepts() {
  local n
  n=$(grep -c 'Accepted request authentication' "$DCV_EXTAUTH_LOG" 2>/dev/null)
  echo "${n:-0}"
}

# Add a token to the external authenticator (on stdin). --append: add it to the current tokens. Without it: this
# becomes the session's only token.
_desktop_extauth_add() {   # [--append]   stdin: token
  dcvsimpleextauth add-user --session "$SESSION" --auth-dir "$DCV_EXTAUTH_DIR" --user ubuntu "$@" >/dev/null 2>&1
}

# Make a new token and add it to the external authenticator (--append: the current token stays valid), put it in SSM,
# and once it is there, keep only the new token (no --append = the old token is revoked). Until the SSM write works,
# the current token in SSM (the URL of desktop connect) stays valid.
# State $DESKTOP_RUN/dcv-token.state: "<time made> <accept count before the add> [<time of first use>]" (written only
# when every step is done).
# 1 = cannot make or add it, 2 = not stored in SSM, 3 = cannot revoke the old token (the new one is in SSM).
# Each leaves dcv-token.pending, and the watcher retries every minute (nobody knows a token that did not reach SSM,
# and the next success removes it).
# If this boot has not stored any token yet (no state), SSM has no valid token, so replace instead of add (the boot
# retries do not pile up tokens that never reached SSM).
desktop_issue_token() { desktop_secrets_locked _desktop_issue_token 6; }
_desktop_issue_token() {   # <SSM attempts>
  local tok n add=()
  _desktop_pending dcv-token - || return 1
  command -v dcvsimpleextauth >/dev/null 2>&1 || { _desktop_pending dcv-token 1; return 1; }
  tok=$(desktop_secret token) && [ "${#tok}" -ge 43 ] || { _desktop_pending dcv-token 1; return 1; }
  n=$(desktop_token_accepts)
  [ -s "$DESKTOP_RUN/dcv-token.state" ] && add=(--append)
  printf '%s\n' "$tok" | _desktop_extauth_add ${add[@]+"${add[@]}"} || { _desktop_pending dcv-token 1; return 1; }
  printf '%s' "$tok" | desktop_put_secret "$(desktop_param dcv-token)" "$1" || { _desktop_pending dcv-token 2; return 2; }
  printf '%s\n' "$tok" | _desktop_extauth_add || { _desktop_pending dcv-token 3; return 3; }
  echo "$(date +%s) $n" > "$DESKTOP_RUN/dcv-token.state" || { _desktop_pending dcv-token 3; return 3; }
  rm -f "$DESKTOP_RUN/dcv-token.pending"
}

# The meaning of a return code (for the log)
desktop_token_why() {   # <rc>
  case $1 in
    2) echo "the new DCV token could not be stored in SSM (the current one stays valid)" ;;
    3) echo "the new DCV token is stored but the previous one could not be revoked (dcvsimpleextauth)" ;;
    *) echo "could not register a new DCV token with dcvsimpleextauth (the current one stays valid)" ;;
  esac
}

# Whether the token expiry is on (DCV_TOKEN_TTL_MIN; 0 = no expiry = until the next boot or start).
desktop_token_ttl_on() { [ "${DCV_AUTH:-token}" = token ] && [ "$(desktop_token_ttl)" -gt 0 ]; }

# DCV_TOKEN_TTL_MIN as decimal minutes (a leading 0 is still decimal: $(( )) reads 08 as octal and fails). 0 if it is
# not a number.
desktop_token_ttl() {
  local ttl="${DCV_TOKEN_TTL_MIN:-10}"
  [[ "$ttl" =~ ^[0-9]{1,6}$ ]] && echo $(( 10#$ttl )) || echo 0
}

# session-watcher.sh calls this in each loop (DCV_AUTH=token): make again a token that could not be made or stored
# (pending). When the current token is first used (the authenticator's accept count went up, or a DCV client is
# connected), record the time, and replace the token DCV_TOKEN_TTL_MIN minutes later (a connected client stays
# connected; for a reconnect, desktop connect reads the current token from SSM). The connection count is a fallback
# in case the name or wording of the authenticator's log differs (then it warns once). While a client stays
# connected, the token changes every DCV_TOKEN_TTL_MIN minutes. 0 if a token was made or replaced.
desktop_token_tick() { desktop_secrets_locked _desktop_token_tick; }
_desktop_token_tick() {
  [ "${DCV_AUTH:-token}" = token ] || return 1
  local issued base used acc n now rc prev ttl
  if prev=$(cat "$DESKTOP_RUN/dcv-token.pending" 2>/dev/null); then
    _desktop_issue_token 1; rc=$?
    case $rc in
      0) logger "desktop: DCV token issued and stored after an earlier failure (\`desktop connect\` reads it)"; return 0 ;;
      "$prev") ;;   # log the same failure only once
      *) logger "desktop: WARNING: $(desktop_token_why "$rc") — retried every minute" ;;
    esac
    return 1
  fi
  desktop_token_ttl_on || return 1
  ttl=$(desktop_token_ttl)
  read -r issued base used < "$DESKTOP_RUN/dcv-token.state" 2>/dev/null || return 1
  [[ "$issued" =~ ^[0-9]+$ ]] && [[ "$base" =~ ^[0-9]+$ ]] || return 1
  now=$(date +%s)
  if [ -z "${used:-}" ]; then
    acc=$(desktop_token_accepts)
    [ "$acc" -lt "$base" ] && base=0   # the authenticator restarted and its log was truncated
    if [ "$acc" -le "$base" ]; then
      n=$(desktop_nconn)
      [ "$n" -gt 0 ] 2>/dev/null || return 1
      if [ "$acc" = 0 ] && [ ! -e "$DESKTOP_RUN/extauth-log.warned" ]; then
        : > "$DESKTOP_RUN/extauth-log.warned"
        logger "desktop: WARNING: a DCV client is connected but $DCV_EXTAUTH_LOG shows no accepted token (missing log or other wording) — the token's first use is taken from DCV's connection count"
      fi
    fi
    used=$now
    echo "$issued $base $used" > "$DESKTOP_RUN/dcv-token.state"
    logger "desktop: DCV token used — a new one replaces it in $ttl min (\`desktop connect\` reads the current one)"
  fi
  [[ "$used" =~ ^[0-9]+$ ]] && [ "$now" -ge $(( used + ttl * 60 )) ] || return 1
  _desktop_issue_token 1; rc=$?
  if [ "$rc" = 0 ]; then logger "desktop: DCV token replaced ($ttl min after its first use)"; return 0; fi
  logger "desktop: WARNING: $(desktop_token_why "$rc") — retried every minute"
  return 1
}

# In each watcher loop: retry the password and token, and apply the token expiry.
desktop_secrets_tick() { desktop_password_tick; desktop_token_tick; }

# How long the watcher waits for a connect or disconnect: 60 if a retry or the expiry of a used token is pending (to the
# minute), else <default>.
desktop_secrets_wait() {   # <default seconds>
  local used
  if [ -e "$DESKTOP_RUN/password.pending" ] \
     || { [ "${DCV_AUTH:-token}" = token ] && [ -e "$DESKTOP_RUN/dcv-token.pending" ]; } \
     || { desktop_token_ttl_on && read -r _ _ used < "$DESKTOP_RUN/dcv-token.state" 2>/dev/null && [ -n "${used:-}" ]; }; then
    echo 60
  else
    echo "$1"
  fi
}

# The authentication note in the DESKTOP READY line (bin/desktop.sh launch / connect reads it).
desktop_auth_note() {
  if [ "${DCV_AUTH:-token}" != token ]; then echo "DCV_AUTH=none: no DCV login"
  elif [ -s "$DESKTOP_RUN/dcv-token.state" ] && [ ! -e "$DESKTOP_RUN/dcv-token.pending" ]; then
    echo "DCV token: \`desktop connect\` prints the URL"
  else echo "DCV token not stored yet: the desktop retries every minute (journalctl -u desktop-session-watcher)"; fi
}

# The number of connected clients; -1 if the DCV CLI fails.
#   JSON (--json) first. For an unknown shape or an old CLI, count the "Connected client for user … (ID: …)" lines of
#   the text output.
desktop_nconn() {
  local out n
  if out=$(dcv list-connections --json "$SESSION" 2>/dev/null) \
     && n=$(jq -r 'if type == "array" then length
                    elif type == "object" and ((.connections // .clients) | type) == "array" then (.connections // .clients) | length
                    else empty end' \
            <<<"$out" 2>/dev/null) && [[ "$n" =~ ^[0-9]+$ ]]; then
    echo "$n"; return 0
  fi
  out=$(dcv list-connections "$SESSION" 2>/dev/null) || { echo -1; return 0; }
  grep -cE '^[[:space:]]*(Connected client|Connection ID)' <<<"$out" || true
}

# The reasons not to stop without a DCV connection (only for the idle stop; the hard limit = desktop-guard ignores
# them). If there is one, print it and return 0.
#   - the keep-until of pai-keepalive <minutes> (/run/desktop/keep-until, up to the hard limit)
#   - GPU use > BUSY_GPU_PCT (default 20 %)
#   - 15-minute load average > nproc / 4
#   - an SSH session of ubuntu ("sshd: ubuntu@…" of sshd, a pts in who). SSM's ssm-session-worker does not count.
#     An open SSH session (for example with the ServerAliveInterval of VS Code Remote-SSH) counts as in use also
#     without input, so the desktop does not stop before the hard limit (DESKTOP_HOURS; per start-instances with
#     PERSIST=1) (after it closes, the stop comes after IDLE_MINUTES)
#   - a tab on the operator's computer shows a desktop app (a connection from the SSM port forward to the app's port)
desktop_busy() {
  local now ku u ld np s
  now=$(date +%s)
  ku=$(cat "$DESKTOP_RUN/keep-until" 2>/dev/null)
  if [[ "$ku" =~ ^[0-9]+$ ]] && [ "$ku" -gt "$now" ]; then echo "keep-alive until $(date -d "@$ku" '+%T' 2>/dev/null || echo "$ku")"; return 0; fi
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | sort -n | tail -1)
  if [[ "$u" =~ ^[0-9]+$ ]] && [ "$u" -gt "${BUSY_GPU_PCT:-20}" ]; then echo "GPU ${u}% busy"; return 0; fi
  ld=$(awk '{print $3}' "${PAI_LOADAVG:-/proc/loadavg}" 2>/dev/null)
  np=${PAI_NPROC:-$(nproc 2>/dev/null || echo 4)}
  if [ -n "$ld" ] && awk -v l="$ld" -v n="$np" 'BEGIN {exit !(l > n / 4)}'; then echo "15-min load $ld > $np/4"; return 0; fi
  s=$(pgrep -f '^sshd: ubuntu' 2>/dev/null | head -1)
  [ -n "$s" ] && { echo "SSH session (sshd pid $s)"; return 0; }
  s=$(who 2>/dev/null | awk '$1 == "ubuntu" && $2 ~ /^pts\// && /\(/ {print $2; exit}')
  [ -n "$s" ] && { echo "interactive login on $s"; return 0; }
  # An app viewed through desktop app (FiftyOne's /events and ncore_vis's WebSocket stay connected while the tab is
  # open): count only connections from the SSM port forward (ssm-session-worker; ss -p cuts the name at 15
  # characters) to the app's port. Do not count the connection that FiftyOne's Session opens to its own /events (it
  # stays while FiftyOne runs) or a tab in the desktop's Firefox (with those, a running FiftyOne alone would prevent
  # the stop). A listening socket and an SSM shell session do not count either. This runs as root
  # (session-watcher.service), so ss -p names the process of every connection. CDS (8890) keeps no connection open
  # between requests, so only a request in progress counts.
  s=$(ss -Htnp state established 2>/dev/null | awk -v ports=" ${PAI_APP_PORTS:-5151 8888 8890} " \
    '/"ssm-session-wor/ {n = split($4, a, ":"); if (index(ports, " " a[n] " ")) {print a[n]; exit}}')
  [ -n "$s" ] && { echo "desktop web app open (port $s)"; return 0; }
  return 1
}

# --- desktop tools (the first desktop_setup.sh run and desktop refresh) ------------------------------------------
# What comes from s3://$BUCKET/code/scripts/: desktop/ -> /opt/desktop (replaced), its bin/* -> /usr/local/bin (0755) and
# lib/*.py -> /usr/local/lib/pai (0644), DESKTOP_TOOL_FILES -> /opt (pins.env = the pins from pins/; driver_plugin.py,
# the host key and mount rules that compose_guard.py reads, and layout.py with run_paths.sh, the run folders of either
# form for the tools, go to /usr/local/lib/pai), and the
# patches in the list of alpasim_patches.sh -> /opt/alpasim-patches (kept equal to the list: pai-install
# alpasim-scene-edit applies them). User data runs only at the first boot, so the copies on a stopped and started
# desktop stay old after a PhysicalAiAutoBase deploy. desktop refresh copies them again with this function of the deployed
# lib.sh. desktop refresh copies no systemd units, menus, patches applied to ~/alpasim or DCV: a new launch gets those.
# alpasim_dockerfile.py is not copied: only the first ~/alpasim setup uses it.
# PAI_TOOLS_ROOT is a path prefix for the tests (tests/test_desktop_tools.py; empty on a desktop = /).
DESKTOP_TOOL_FILES="hf_token.sh cache.sh own_scene.sh map_check.py scene_edit_usdz.py usdz_add_flat_ground.py driver_plugin.py fetch_verified.sh alpasim_patches.sh pins.env layout.py run_paths.sh"
desktop_tool_path() {
  case "$1" in driver_plugin.py|layout.py|run_paths.sh) echo "/usr/local/lib/pai/$1" ;; *) echo "/opt/$1" ;; esac
}

# Download the deployed files to <dir> (<dir>/desktop/, DESKTOP_TOOL_FILES and <dir>/alpasim-patches/). On a failure,
# print the reason and return 1.
desktop_tools_stage() {   # <dir>
  local f
  aws s3 cp --recursive --quiet "s3://$BUCKET/code/scripts/desktop/" "$1/desktop/" && [ -f "$1/desktop/lib.sh" ] \
    || { echo "cannot download s3://$BUCKET/code/scripts/desktop/"; return 1; }
  for f in $DESKTOP_TOOL_FILES; do
    aws s3 cp --quiet "s3://$BUCKET/code/scripts/$f" "$1/$f" || { echo "cannot download s3://$BUCKET/code/scripts/$f"; return 1; }
  done
  [ "$(tail -n 1 "$1/pins.env")" = PIN__END=1 ] \
    || { echo "s3://$BUCKET/code/scripts/pins.env is incomplete (run: pai infra deploy PhysicalAiAutoBase)"; return 1; }
  # The list (PIN_ALPASIM_PATCHES) comes from the pins.env and alpasim_patches.sh just downloaded. A subshell keeps the
  # caller's variables unchanged.
  ( PAI_PINS_ENV="$1/pins.env" desktop_pins_load && . "$1/alpasim_patches.sh" && alpasim_patches_fetch "$1/alpasim-patches" ) 2>&1
}

# Pairs of a downloaded file (in <dir>) and its place: "<downloaded> <place>"
_desktop_tools_pairs() {   # <dir>
  local d="$1" R="${PAI_TOOLS_ROOT:-}" f
  ( cd "$d/desktop" && find . -type f ! -path '*/__pycache__/*' | sed 's|^\./||' | sort ) \
    | while read -r f; do echo "$d/desktop/$f $R/opt/desktop/$f"; done
  for f in "$d"/desktop/bin/*; do echo "$f $R/usr/local/bin/${f##*/}"; done
  for f in "$d"/desktop/lib/*.py; do echo "$f $R/usr/local/lib/pai/${f##*/}"; done
  for f in $DESKTOP_TOOL_FILES; do echo "$d/$f $R$(desktop_tool_path "$f")"; done
  for f in "$d"/alpasim-patches/*; do [ ! -f "$f" ] || echo "$f $R/opt/alpasim-patches/${f##*/}"; done
  for f in "$d"/desktop/units/*; do [ ! -f "$f" ] || echo "$f $R/etc/systemd/system/${f##*/}"; done
}

# The differences between the installed files and <dir>, one per line (differs / missing / extra = gone from
# scripts/desktop/, so the replace removes it). Nothing if they match. Read-only (it also runs as ubuntu: pai-gui
# check).
desktop_tools_diff() {   # <dir>
  local s t f R="${PAI_TOOLS_ROOT:-}"
  _desktop_tools_pairs "$1" | while read -r s t; do
    if [ ! -f "$t" ]; then echo "missing: ${t#"$R"}"
    elif ! cmp -s "$s" "$t"; then echo "differs: ${t#"$R"}"; fi
  done
  [ -d "$R/opt/desktop" ] || return 0
  ( cd "$R/opt/desktop" && find . -type f ! -path '*/__pycache__/*' | sed 's|^\./||' | sort ) \
    | while read -r f; do [ -e "$1/desktop/$f" ] || echo "extra: /opt/desktop/$f"; done
}

# Install <dir> (from desktop_tools_stage) as root. /opt/desktop is replaced with mv from .new on the same file system.
desktop_tools_install() {   # <dir>
  local d="$1" R="${PAI_TOOLS_ROOT:-}" f
  rm -rf "$R/opt/desktop.new" && mv "$d/desktop" "$R/opt/desktop.new" \
    && rm -rf "$R/opt/desktop" && mv "$R/opt/desktop.new" "$R/opt/desktop" \
    && chmod 755 "$R"/opt/desktop/*.sh "$R"/opt/desktop/bin/* \
    && install -m 0755 "$R"/opt/desktop/bin/* "$R/usr/local/bin/" \
    && install -d "$R/usr/local/lib/pai" && install -m 0644 "$R"/opt/desktop/lib/*.py "$R/usr/local/lib/pai/" \
    || return 1
  for f in $DESKTOP_TOOL_FILES; do install -m 0644 "$d/$f" "$R$(desktop_tool_path "$f")" || return 1; done
  install -d "$R/opt/alpasim-patches" || return 1
  for f in "$d"/alpasim-patches/*; do [ ! -f "$f" ] || install -m 0644 "$f" "$R/opt/alpasim-patches/" || return 1; done
}

# The systemd units (both the first desktop_setup.sh run and desktop refresh): install /opt/desktop/units/* with 0644,
# daemon-reload, enable them, and restart the billing guard timer and the watcher (they then run the new units and
# scripts). desktop-session.service restarts only with --session (the first run): a restart cuts the operator's DCV
# session, so after a refresh it takes effect at the next start. Both the session and the watcher make the token and
# password, and desktop_secrets_locked runs them one at a time (a restart at the same time gives no mismatch).
# Returns 0 / 1 (cannot install the units) / 2 (the --session restart failed). PAI_TOOLS_ROOT is for the tests (empty
# on a desktop = /).
desktop_units_apply() {   # [--session]
  local R="${PAI_TOOLS_ROOT:-}"
  install -m 0644 "$R"/opt/desktop/units/* "$R/etc/systemd/system/" && systemctl daemon-reload || return 1
  # desktop-xorg: at every boot before GDM, rewrite the console xorg.conf if the GPUs changed (for a persistent desktop
  # that starts as another instance type; it does not run here). cleanup gets start, not restart (a restart would run
  # ExecStop = the workspace save).
  systemctl enable desktop-cleanup.service desktop-session.service desktop-session-watcher.service desktop-guard.timer \
    desktop-xorg.service >/dev/null 2>&1
  systemctl start desktop-cleanup.service; systemctl restart desktop-guard.timer
  if [ "${1:-}" = --session ]; then systemctl restart desktop-session.service || return 2; fi
  systemctl restart desktop-session-watcher.service
}

# --- runs (docs/design/s3-layout.md) -----------------------------------------------------------------------------------
# A run's folder is runs/stage=<stage>/dt=<dt>/run_id=<id>/: on the read-only runs mount
# (PAI_RUNS, /mnt/runs) or in S3. run_paths.sh and layout.py come with the tools (DESKTOP_TOOL_FILES), else the
# checkout's scripts/run_paths.sh (the tests).
PAI_RUNS="${PAI_RUNS:-/mnt/runs}"
pai_run_paths() {
  declare -F pai_run_dir >/dev/null && return 0
  local f
  for f in "${PAI_LIB:-/usr/local/lib/pai}/run_paths.sh" "${BASH_SOURCE[0]%/*}/../run_paths.sh"; do
    # shellcheck disable=SC1090
    [ -f "$f" ] && { . "$f"; return; }
  done
  echo "no run_paths.sh in ${PAI_LIB:-/usr/local/lib/pai}: deploy PhysicalAiAutoBase, then pai desktop refresh" >&2
  return 1
}

# The folder of <run> of <stage> on the runs mount: its path, else exit 1
pai_run_mounted() {   # <stage> <run>
  local k
  pai_run_paths || return 1
  k=$(pai_run_dir artifacts "$1" "$2" 2>/dev/null) || return 1
  k="$PAI_RUNS/${k#runs/}"
  [ -d "$k" ] && { echo "${k%/}"; return 0; }
  return 1
}

# The runs of <stage> on the runs mount, newest first: "<run-id> <folder>" a line
pai_stage_runs() {   # <stage>
  local d id
  # shellcheck disable=SC2012   # ls -t: the newest first
  ls -1td -- "$PAI_RUNS/stage=$1"/dt=*/run_id=*/ 2>/dev/null | while IFS= read -r d; do
    d=${d%/}; id=${d##*/}
    printf '%s %s\n' "${id#run_id=}" "$d"
  done
}

# The last.usdz of a NuRec run folder (it looks in artifacts/ and usd-out/, the folders of a NuRec run's USDZ files,
# as run_nurec.sh does)
pai_nurec_usdz_in() {   # <folder>
  local f
  for f in "$1"/output/*/artifacts/last.usdz "$1"/output/*/usd-out/last.usdz; do
    [ -f "$f" ] && { echo "$f"; return 0; }
  done
  return 1
}

# A NuRec run ID -> its last.usdz on /mnt/runs
pai_nurec_usdz() { local d; d=$(pai_run_mounted nurec "$1") && pai_nurec_usdz_in "$d"; }

# Where the workspace is saved: s3://<bucket>/desktop/workspace/<aws:userid>/ (aws:userid = <role ID>:<instance-id>).
# It is outside runs/ (the GPU runner role can read runs/*, and it does not show on /mnt/runs). The desktop role can
# write only its own prefix of the IAM policy variable ${aws:userid} (no read or delete; WORKSPACE_PREFIX in
# stacks/desktop_stack.py).
desktop_workspace_dst() {
  local uid
  uid=$(timeout 15 aws sts get-caller-identity --query UserId --output text 2>/dev/null) || return 1
  [[ "$uid" =~ ^[A-Z0-9]+:i-[0-9a-f]+$ ]] && [ "${uid#*:}" = "$DESKTOP_IID" ] || return 1
  echo "s3://$BUCKET/desktop/workspace/$uid"
}

# The files to save (a file that this run does not make becomes an empty file)
DESKTOP_WORKSPACE_FILES="repo.bundle repo.bundle.missing worktree.diff untracked.tgz status.txt"

# Save the work in ~/sample-physical-ai-autonomous-vehicle-toolchain (at every stop = ExecStop of
# desktop-cleanup.service; desktop pull)
#   repo.bundle (git bundle --all: every branch, tag and commit), worktree.diff (the uncommitted changes from HEAD,
#   with binaries), untracked.tgz (untracked files without the .gitignore ones; only if they total WORKSPACE_MAX_MB or
#   less, and within 60 s), status.txt
#   Each step has a timeout, so that the save fits in the stop time (TimeoutStopSec, the 2 minutes of a Spot stop).
desktop_backup_workspace() {
  local repo="${PAI_REPO_DIR:-/home/ubuntu/sample-physical-ai-autonomous-vehicle-toolchain}" t dst f kb
  local max="${WORKSPACE_MAX_MB:-200}"
  # No checkout at $repo (REPO_BUNDLE=0, or a checkout under another folder name): nothing to save, say so
  [ -d "$repo/.git" ] || { logger "desktop: WARNING: $repo is not a checkout — workspace not saved"; return 0; }
  dst=$(desktop_workspace_dst) || { logger "desktop: WARNING: cannot resolve the workspace prefix (sts get-caller-identity) — workspace not saved"; return 0; }
  t=$(mktemp -d) || return 0
  chown ubuntu:ubuntu "$t" 2>/dev/null   # git bundle writes as ubuntu
  sudo -u ubuntu -H timeout 60 git -C "$repo" bundle create "$t/repo.bundle" --all >/dev/null 2>&1 \
    || { rm -f "$t/repo.bundle"; echo "no commits to bundle (or git bundle took over 60 s)" > "$t/repo.bundle.missing"; }
  sudo -u ubuntu -H timeout 30 git -C "$repo" diff HEAD --binary > "$t/worktree.diff" 2>/dev/null || true
  [ -s "$t/worktree.diff" ] || rm -f "$t/worktree.diff"
  { date -u +%FT%TZ; sudo -u ubuntu -H git -C "$repo" status --short --branch 2>&1; } > "$t/status.txt"
  sudo -u ubuntu -H git -C "$repo" ls-files --others --exclude-standard -z 2>/dev/null > "$t/untracked.list"
  if [ -s "$t/untracked.list" ]; then
    # Add up the sizes before compressing (do not compress several GB within the stop time, TimeoutStopSec).
    kb=$(cd "$repo" && xargs -0 du -k -- < "$t/untracked.list" 2>/dev/null | awk '$1 ~ /^[0-9]+$/ {s += $1} END {print s + 0}')
    if [ "${kb:-0}" -gt $(( max * 1024 )) ]; then
      echo "untracked files ($(( kb / 1024 )) MB) over WORKSPACE_MAX_MB=$max MB: not uploaded" >> "$t/status.txt"
    elif ! (cd "$repo" && timeout 60 tar --null -T "$t/untracked.list" -czf "$t/untracked.tgz" 2>/dev/null); then
      rm -f "$t/untracked.tgz"; echo "untracked files: tar failed or took over 60 s: not uploaded" >> "$t/status.txt"
    elif [ "$(du -m "$t/untracked.tgz" 2>/dev/null | awk '{print $1}')" -gt "$max" ] 2>/dev/null; then
      rm -f "$t/untracked.tgz"; echo "untracked.tgz over WORKSPACE_MAX_MB=$max MB: not uploaded" >> "$t/status.txt"
    fi
  fi
  rm -f "$t/untracked.list"
  # Overwrite a file that this run did not make with an empty file. A persistent desktop keeps the same prefix, so an
  # old untracked.tgz or other file would stay and desktop pull would restore it. The role cannot delete: desktop pull
  # ignores empty files.
  for f in $DESKTOP_WORKSPACE_FILES; do [ -e "$t/$f" ] || : > "$t/$f"; done
  if timeout 90 aws s3 cp --recursive --quiet "$t/" "$dst/" 2>/dev/null; then
    logger "desktop: workspace saved to $dst/"
  else
    logger "desktop: WARNING: could not upload the workspace to $dst/"
  fi
  rm -rf "$t"
}

# Call this once at a stop (ExecStop of desktop-cleanup.service = cleanup.sh; the callers of shutdown do not call it).
# Record the kind of shutdown, delete the SSM parameters of the secrets (the DCV token, the OS password), upload the
# log first (so the last log stays even if the save uses up the stop time), then save the work. The next boot or start
# makes new secrets. The sum of the timeouts (5 + 10 + 30 + the save's 15 + 60 + 30 + 60 + 90 = 300 s) plus the git
# steps without a timeout is TimeoutStopSec (330). The diagnostics for the log (desktop_diag, up to 5 s) run next to
# the secret deletes (in parallel, up to 10 s), so the sum does not grow.
desktop_cleanup() {
  local dp
  desktop_record_shutdown || true   # first (it is fast): tell the next boot whether this was a reboot or a stop
  desktop_diag stop & dp=$!
  desktop_drop_secrets || true
  wait "$dp" 2>/dev/null
  timeout 30 aws s3 cp "$LOG" "$S3_LOG" --quiet 2>/dev/null || true
  desktop_backup_workspace || true
}
