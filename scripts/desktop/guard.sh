#!/bin/bash
# guard.sh: stop the desktop after the hard limit, every minute (desktop-guard.timer). A reboot or shutdown -c removes
# the scheduled shutdown, so this is the last billing guard. It ignores pai-keepalive and the busy check.
set -uo pipefail
. "${PAI_DESKTOP_LIB:-/opt/desktop/lib.sh}"
desktop_env_ok || exit 0
# PERSIST=1: the limit is per start. Renew it here too, so that a start does not stop at the previous limit.
desktop_renew_deadline && logger "desktop: new per-session hard limit (${DESKTOP_HOURS} h, PERSIST=1)"
d=$(desktop_deadline) || exit 0
[ "$(date +%s)" -lt "$d" ] && exit 0
logger "desktop: hard limit reached ($(date -d "@$d" '+%F %T %Z')) — shutting down ($(desktop_stop_word))"
desktop_phase "hard limit reached — $(desktop_stop_word)"
# desktop-cleanup.service saves the work at the stop: a call here would do it twice.
shutdown -h now
