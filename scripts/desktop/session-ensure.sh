#!/bin/bash
# =============================================================================
# session-ensure.sh: runs at every boot (desktop-session.service) and at the end of the first setup.
#
# A reboot removes the scheduled shutdown, so it schedules the hard limit again. It makes this boot's secrets, mounts
# the S3 Files cache and runs/ (nothing in fstab) and makes the DCV session. bin/desktop.sh waits for DESKTOP READY.
# =============================================================================
set -uo pipefail
. "${PAI_DESKTOP_LIB:-/opt/desktop/lib.sh}"
desktop_env_ok || { echo "desktop: /etc/default/desktop is not for this instance — nothing to do"; exit 0; }
umask 022

if desktop_renew_deadline; then
  desktop_phase "start: new per-session hard limit ${DESKTOP_HOURS} h (PERSIST=1)"
fi
if ! desktop_arm_deadline; then
  logger "desktop: hard limit ($DESKTOP_HOURS h) already passed — shutting down ($(desktop_stop_word))"
  shutdown -h now; exit 0   # desktop-cleanup.service saves the work
fi
mkdir -p "$DESKTOP_RUN"; chmod 755 "$DESKTOP_RUN"

# A failure does not stop the script: authentication stays closed, and the watcher tries again every minute.
desktop_issue_password; rc=$?
case $rc in
  0) echo "desktop: ubuntu password for this boot set (pai-password, \`desktop password\`)" ;;
  2) desktop_phase "WARNING: the ubuntu password could not be stored in SSM yet — retried every minute (pai-password in the desktop works meanwhile)" ;;
  *) desktop_phase "WARNING: could not set the ubuntu password for this boot (chpasswd failed) — retried every minute; password prompts in the desktop fail until then" ;;
esac
if [ "${DCV_AUTH:-token}" = token ]; then
  systemctl start dcvsimpleextauth.service >/dev/null 2>&1 || echo "desktop: WARNING: dcvsimpleextauth.service did not start"
  desktop_issue_token; rc=$?
  case $rc in
    0) echo "desktop: DCV token for this boot issued (\`desktop connect\`)" ;;
    *) desktop_phase "WARNING: $(desktop_token_why "$rc") — retried every minute; \`desktop connect\` has no token URL until then (journalctl -u desktop-session-watcher -u dcvsimpleextauth)" ;;
  esac
fi

# Mount after the secrets: the mount can take minutes, and desktop connect must not wait for it.
desktop_mount_cache
desktop_mount_runs || true
desktop_ensure_session || { echo "desktop: dcv create-session failed"; exit 1; }
echo "desktop: session '$SESSION' ($(desktop_session_type)) in place (deadline $(date -d "@$(desktop_deadline)" '+%F %T %Z' 2>/dev/null))"
# At the first boot, desktop_setup.sh writes READY itself.
if [ ! -e "$DESKTOP_RUN/setup-running" ]; then
  # Write READY also if the console is not ready (the session can still work), and name what is missing.
  nr=""
  desktop_console_ready || nr=" — console session not ready: $DESKTOP_CONSOLE_MISS"
  desktop_phase "DESKTOP READY (boot $(desktop_boot_id | cut -c1-8), $(desktop_session_type) session$nr; mounts, guards and session restored; $(desktop_auth_note))"
fi
