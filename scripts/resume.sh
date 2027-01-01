#!/bin/bash
# =============================================================================
# resume.sh — shared helpers so that the next attempt of the same run continues after a Spot interruption. Source it;
# the logic is in scripts/resume.py (docs/design/spot-resume.md). The records go through run_record (run_manifest.sh).
#   aws s3 cp "s3://$BUCKET/code/scripts/resume.sh" /opt/resume.sh --quiet && . /opt/resume.sh
# =============================================================================

RESUME_DIR="${RESUME_DIR:-/tmp/resume.$$}"
RESUME_SAVE_MIN="${RESUME_SAVE_MIN:-30}"   # minutes between two checkpoint uploads
RESUME_SYNC_S="${RESUME_SYNC_S:-60}"       # seconds between two uploads of the finished items

# RESUME_PY_TIMEOUT=<N>m (opt-in) limits one resume.py call: resume.py restore has no limit of its own
resume_py() { ${RESUME_PY_TIMEOUT:+timeout "$RESUME_PY_TIMEOUT"} python3 -I "$RESUME_DIR/resume.py" "$@"; }
_resume_record() { declare -F run_record >/dev/null && run_record resume "$@"; return 0; }

# <stage> <run-id> <s3://…/run folder> <s3://…/scripts> [items]: items = a stage of many items (reads their markers)
resume_begin() {
  RESUME_STAGE="$1" RESUME_RUN_ID="$2" RESUME_URI="${3%/}/" RESUME_SAVING=0 RESUME_ITEMS=""
  [ "${5:-}" = items ] && RESUME_ITEMS=1
  mkdir -p "$RESUME_DIR" && : > "$RESUME_DIR/identity.tsv" || return 1
  # layout.py next to resume.py: it names a run's folder (RESUME_FROM of another day)
  aws s3 cp "${4%/}/resume.py" "$RESUME_DIR/resume.py" --quiet \
    && aws s3 cp "${4%/}/layout.py" "$RESUME_DIR/layout.py" --quiet || return 1
  _resume_bg watch --watch
}

# <part> <value>: request values are KEY=VALUE. An empty value of another part is unresolved: no resume and no save.
resume_identity() { local v="${2//$'\t'/ }"; printf '%s\t%s\n' "$1" "${v//$'\n'/ }" >> "$RESUME_DIR/identity.tsv"; }
resume_fingerprint() { resume_py fingerprint "$1" 2>/dev/null; }

# [<RESUME_FROM>]: sets RESUME_SOURCE (own|from|none), RESUME_HAVE and RESUME_FRESH. 1 = stop the run (RESUME_ERROR).
resume_check() {
  RESUME_SOURCE=none RESUME_HAVE="" RESUME_FRESH="" RESUME_SET_FILE="" RESUME_ERROR="" RESUME_SAVING=0 RESUME_FROM_URI=""
  local out rc k v ident=""
  out=$(resume_py identity --parts "$RESUME_DIR/identity.tsv" --out "$RESUME_DIR/identity.json" 2>&1 \
    && resume_py begin --dir "$RESUME_DIR" --run-uri "$RESUME_URI" --stage "$RESUME_STAGE" \
         --run-id "$RESUME_RUN_ID" ${1:+--from "$1"} ${RESUME_ITEMS:+--items} 2> "$RESUME_DIR/begin.err"); rc=$?
  if [ "$rc" = 4 ]; then
    RESUME_ERROR="$(tail -n 1 "$RESUME_DIR/begin.err")"
    return 1
  elif [ "$rc" != 0 ]; then   # the helper itself failed: leave the state as it is, and neither resume nor save
    echo "[resume] WARNING: resume.py failed (rc=$rc): $(tail -n 1 "$RESUME_DIR/begin.err" 2>/dev/null)${out:+ $out}" \
      "— this run neither resumes nor saves"
    return 0
  fi
  while IFS='=' read -r k v; do
    case "$k" in
      source) RESUME_SOURCE="$v" ;; have) RESUME_HAVE="$v" ;; fresh) RESUME_FRESH="$v" ;;
      set_file) RESUME_SET_FILE="$v" ;; saving) RESUME_SAVING="$v" ;; identity) ident="$v" ;;
      from_uri) RESUME_FROM_URI="$v" ;;
    esac
  done <<< "$out"
  _resume_record source "$RESUME_SOURCE"
  [ -n "$RESUME_FRESH" ] && _resume_record fresh_reason "$RESUME_FRESH"
  # shellcheck disable=SC2086   # two fields: "<sha256> <0|1>"
  _resume_record identity $ident
  echo "[resume] source=$RESUME_SOURCE${RESUME_HAVE:+ saved=$RESUME_HAVE}${RESUME_FRESH:+ fresh: $RESUME_FRESH}"
  return 0
}

resume_has() { [[ ",$RESUME_HAVE," == *",$1,"* ]]; }

# <name> <dir>: 1 = the stage makes that phase again. For items, the stage checks the evidence (restored.json).
resume_restore() {
  resume_has "$1" || return 1
  if resume_py restore --dir "$RESUME_DIR" --run-uri "$RESUME_URI" --name "$1" --dest "$2"; then
    _resume_record restored "$1"
    return 0
  fi
  _resume_record fresh_reason "$1: restore failed"
  return 1
}

# <name> <prefix relative to the run> <dir> [<file>…]: record an uploaded prefix as a phase (a pointer)
resume_phase() {
  [ "$RESUME_SAVING" = 1 ] || return 0
  resume_py phase --dir "$RESUME_DIR" --run-uri "$RESUME_URI" --name "$1" --prefix "$2" --root "$3" "${@:4}" \
    || echo "[resume] WARNING: phase $1 not recorded (a later attempt redoes it)"
  return 0
}

# setsid: its own process group, so that a stop also stops its aws children. The subshell keeps it out of the
# runner's jobs, so that a bare wait does not wait for it.
_resume_bg() {   # <name> <loop arguments>…
  local name="$1"; shift
  ( setsid python3 -I "$RESUME_DIR/resume.py" loop --dir "$RESUME_DIR" --run-uri "$RESUME_URI" "$@" &
    echo $! > "$RESUME_DIR/$name.pid" )
}
_resume_kill() {   # <name>: first check the command line, so that a PID reused by another process is not killed
  local pid i
  pid=$(cat "$RESUME_DIR/$1.pid" 2>/dev/null) || return 0
  rm -f "$RESUME_DIR/$1.pid"
  # A loop started just before may not have run setsid yet: wait up to 2 s for its command line to name resume.py
  for i in 1 2 3 4 5 6 7 8 9 10; do
    grep -qaF resume.py "/proc/$pid/cmdline" 2>/dev/null && break
    kill -0 "$pid" 2>/dev/null && [ "$i" -lt 10 ] || return 0
    sleep 0.2
  done
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
  for i in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  kill -KILL -- "-$pid" 2>/dev/null || true
}

# <root> [<glob>] [<with-dir>] [<require>…]: ** in <glob> matches any depth. A directory checkpoint needs all its
# <require> globs. --since: only what this attempt's training wrote, not the restored files.
resume_saver_start() {
  [ "$RESUME_SAVING" = 1 ] || return 0
  local req=() r
  for r in "${@:4}"; do req+=(--require "$r"); done
  _resume_bg saver --root "$1" --pick "${2:-checkpoints/*.ckpt}" --with "${3-config}" ${req[@]+"${req[@]}"} \
    --since "$(date +%s)" --every-min "$RESUME_SAVE_MIN"
  echo "[resume] saving checkpoints of $1 every ${RESUME_SAVE_MIN} min and on a Spot interruption notice"
}
resume_saver_stop() { _resume_kill saver; }

# <root> <cmd>…: <cmd> prints one JSON {"item", "files", "evidence"} per line, relative to root
resume_items_start() {
  [ "$RESUME_SAVING" = 1 ] && [ -n "${RESUME_ITEMS:-}" ] || return 0
  printf '%s\0' "$@" > "$RESUME_DIR/items.args" || return 0
  _resume_bg items --items --every-s "$RESUME_SYNC_S"
  echo "[resume] saving the finished items under $1 every ${RESUME_SYNC_S} s and on a Spot interruption notice"
}
# One last pass after the loop stops (one uploader at a time). The markers are not declared outputs: a failure does
# not stop the run.
resume_items_stop() {
  [ -f "${RESUME_DIR:-}/items.args" ] || return 0
  _resume_kill items
  resume_py mark --dir "$RESUME_DIR" --run-uri "$RESUME_URI"
  rm -f "$RESUME_DIR/items.args"
  return 0
}

# The EXIT trap, before run_manifest_finish: it records the resume block of run.json
resume_stop() {
  [ -d "${RESUME_DIR:-}" ] && [ -f "$RESUME_DIR/resume.py" ] || return 0
  _resume_kill saver; _resume_kill items; _resume_kill watch
  local rec
  while IFS=$'\t' read -r -a rec; do
    [ "${#rec[@]}" -gt 0 ] && _resume_record "${rec[@]}"
  done < <(resume_py records --dir "$RESUME_DIR" --run-uri "$RESUME_URI" 2>/dev/null)
  : > "$RESUME_DIR/events.jsonl" 2>/dev/null || true   # a second call must not record the same events again
}

# Only after a success: empties resume/, deletes nothing
resume_release() {
  [ "$RESUME_SAVING" = 1 ] || return 0
  resume_py release --dir "$RESUME_DIR" --run-uri "$RESUME_URI" >/dev/null \
    && echo "[resume] released ${RESUME_URI}resume/ (emptied; the bucket's noncurrent-version rule removes the bytes)"
  return 0
}
