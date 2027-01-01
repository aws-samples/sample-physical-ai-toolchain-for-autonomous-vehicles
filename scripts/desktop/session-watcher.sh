#!/bin/bash
# =============================================================================
# session-watcher.sh: shut down after IDLE_MINUTES without a DCV connection, unless desktop_busy (lib.sh) finds the
# desktop in use. Each loop also makes a lost session again and retries the secrets.
#
# dcv on-client-connected / on-client-disconnected have no timeout and return 1 at once on an error: timeout wraps
# them, and a failure waits 5 s, so there is no busy loop. /run/desktop/last-seen survives a watcher restart.
# IDLE_STOP=0 turns off only the idle stop: the hard limit stays.
# =============================================================================
set -uo pipefail
. "${PAI_DESKTOP_LIB:-/opt/desktop/lib.sh}"
desktop_env_ok || { echo "desktop: /etc/default/desktop is not for this instance — watcher not started"; exit 0; }
# Not a number: use 30. A crash here would repeat at every systemd restart. A leading 0 is still decimal.
if ! [[ "${IDLE_MINUTES:-}" =~ ^[0-9]{1,6}$ ]]; then
  logger "desktop: WARNING: IDLE_MINUTES='${IDLE_MINUTES:-}' in $DESKTOP_ENV is not a number — using 30"
  IDLE_MINUTES=30
fi
IDLE_MINUTES=$(( 10#$IDLE_MINUTES ))
IDLE_S=$(( IDLE_MINUTES * 60 ))
IDLE_STOP="${IDLE_STOP:-1}"; [ "$IDLE_STOP" = 0 ] || IDLE_STOP=1   # only 0 turns it off
SLICE=300
mkdir -p "$DESKTOP_RUN"
LAST="$DESKTOP_RUN/last-seen"
seen() { date +%s > "$LAST"; }
[ -s "$LAST" ] || seen
last_seen() { local t; t=$(cat "$LAST" 2>/dev/null); [[ "$t" =~ ^[0-9]+$ ]] && echo "$t" || date +%s; }

stop_desktop() {
  [ "$IDLE_STOP" = 1 ] || return 0
  logger "desktop: no DCV connection for $IDLE_MINUTES min and nothing busy — shutting down ($(desktop_stop_word))"
  desktop_phase "idle: no DCV connection for $IDLE_MINUTES min — $(desktop_stop_word)"
  # desktop-cleanup.service saves the work.
  shutdown -h now
  exit 0
}

# desktop status reads the limits line.
LIMIT=$(date -u -d "@$(desktop_deadline)" '+%F %T UTC' 2>/dev/null || echo unknown)
if [ "$IDLE_STOP" = 0 ]; then
  logger "desktop: watcher started (idle stop off, hard limit $LIMIT, $(desktop_session_type) session)"
  desktop_phase "limits: idle stop: off, hard limit at $LIMIT"
else
  logger "desktop: watcher started (idle limit $IDLE_MINUTES min, $(desktop_session_type) session, on idle: $(desktop_stop_word))"
  desktop_phase "limits: idle stop after $IDLE_MINUTES min without a DCV connection, hard limit at $LIMIT"
fi
state=""; busy_was=""
while :; do
  desktop_secrets_tick
  s=$(desktop_secrets_wait "$SLICE")
  if ! dcv describe-session "$SESSION" >/dev/null 2>&1; then
    logger "desktop: DCV session '$SESSION' is gone — recreating it"
    if desktop_ensure_session >/dev/null 2>&1; then n=$(desktop_nconn); else n=-1; sleep 10; fi
  else
    n=$(desktop_nconn)
  fi
  now=$(date +%s)
  if [ "$n" -gt 0 ] 2>/dev/null; then
    [ "$state" = connected ] || logger "desktop: $n DCV client(s) connected"
    state=connected; seen
    timeout "$s" dcv on-client-disconnected "$SESSION" >/dev/null 2>&1
    rc=$?
    seen
    [ "$rc" -eq 0 ] || [ "$rc" -eq 124 ] || sleep 5
  elif [ "$n" = 0 ]; then
    if why=$(desktop_busy); then
      # In use (a job, SSH, keep-alive): stop the idle clock.
      [ "$busy_was" = "$why" ] || logger "desktop: no DCV client but busy ($why) — not counting as idle"
      busy_was="$why"; seen
    elif [ -n "$busy_was" ]; then
      logger "desktop: no longer busy ($busy_was) — idle countdown restarts"; busy_was=""
    fi
    left=$(( $(last_seen) + IDLE_S - now ))
    if [ "$state" != idle ]; then
      if [ "$IDLE_STOP" = 1 ]; then
        logger "desktop: no DCV client connected — $(desktop_stop_word) in $(( (left + 59) / 60 )) min unless someone connects or the desktop is busy"
      else
        logger "desktop: no DCV client connected — idle stop is off: it runs until the hard limit ($LIMIT)"
      fi
      state=idle
    fi
    # Without the idle stop, wait and do not count.
    [ "$IDLE_STOP" = 1 ] || left=$s
    if [ "$left" -le 0 ]; then
      # Count again: a client can connect during the wait. An unknown count (-1) also stops: no connection is confirmed.
      if [ "$(desktop_nconn)" -le 0 ] 2>/dev/null && ! desktop_busy >/dev/null; then stop_desktop; fi
      sleep 5; continue
    fi
    [ "$left" -gt "$s" ] && left=$s
    timeout "$left" dcv on-client-connected "$SESSION" >/dev/null 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || [ "$rc" -eq 124 ] || sleep 5
  else
    [ "$state" = unknown ] || logger "desktop: cannot count DCV connections (dcv list-connections failed)"
    state=unknown
    # Without the idle stop, do not count idle time.
    if [ "$IDLE_STOP" = 1 ] && [ $(( $(last_seen) + IDLE_S - now )) -le 0 ] && ! desktop_busy >/dev/null; then
      logger "desktop: no confirmed DCV connection for $IDLE_MINUTES min"
      stop_desktop
    fi
    sleep 5
  fi
done
