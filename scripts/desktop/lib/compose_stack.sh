#!/bin/bash
# compose_stack.sh: start a Docker Compose stack of the desktop (pai-cds, pai-cvat; bash 3.2 works).
# compose_stack_up blocks IMDS from the stack's bridge before any container runs: IMDS hop limit 2 would give a
# container the desktop role. It checks the block and the loopback-only ports. A reboot removes the rule, but restart
# is "no", so nothing runs until the next compose_stack_up (docs/design/desktop-search-and-labels.md D1, D2).

# The highest compute capability for CDS at its pinned commit: check it again when CDS_COMMIT moves.
CDS_MAX_COMPUTE_CAP=9.0

# 0 also when nvidia-smi gives no compute capability.
cds_gpu_check() {
  local cap name
  IFS=, read -r cap name <<<"$(nvidia-smi --query-gpu=compute_cap,name --format=csv,noheader 2>/dev/null | head -n 1)"
  cap=$(printf '%s' "$cap" | tr -d ' ')
  [[ "$cap" =~ ^[0-9]+(\.[0-9]+)?$ ]] || return 0
  awk -v c="$cap" -v m="$CDS_MAX_COMPUTE_CAP" 'BEGIN {exit !(c + 0 > m + 0)}' || return 0
  {
    echo "The GPU of this desktop is ${name# } (compute capability $cap)."
    echo "  pai-install cds and pai-cds up need a GPU of compute capability $CDS_MAX_COMPUTE_CAP or lower."
    echo "  Use CDS on a desktop with an older GPU, of type g6e, g6 or g5:"
    echo "  pai desktop launch --types g6e.4xlarge --types g6.4xlarge --types g5.4xlarge"
  } >&2
  return 1
}

# Exit 3 if IMDS answers, else 0 (as scripts/driver_plugin.sh).
COMPOSE_STACK_IMDS_PROBE='import socket, sys
s = socket.socket()
s.settimeout(3)
try:
    r = s.connect_ex(("169.254.169.254", 80))
except OSError:
    r = -1
sys.exit(3 if r == 0 else 0)'

compose_stack_down() {   # <project> <compose.json> [<down args>…]
  local p="$1" f="$2"
  shift 2
  docker compose -p "$p" -f "$f" down "$@"
}

# The logs stay in the file, off the terminal.
compose_stack_evidence() {   # <project> <compose.json>
  local p="$1" f="$2" log svc
  log="$(dirname "$f")/logs/up-failed.log"
  [ -d "${log%/*}" ] || return 0
  {
    echo "== $(date -u +%FT%TZ) $p: docker compose ps -a"
    docker compose -p "$p" -f "$f" ps -a
    for svc in $(docker compose -p "$p" -f "$f" ps -a --format '{{.Service}} {{.State}} {{.Health}}' \
                   | awk '$2 != "running" || ($3 != "" && $3 != "healthy") {print $1}'); do
      echo "== $svc: docker compose logs --tail 80"
      docker compose -p "$p" -f "$f" logs --no-color --tail 80 "$svc"
    done
  } > "$log" 2>&1
  echo "the state and the last log lines of the failed $p services: $log" >&2
}

compose_stack_fail() {   # <project> <compose.json> <reason>
  echo "FAIL: $3 — stopping $1" >&2
  compose_stack_evidence "$1" "$2"
  compose_stack_down "$1" "$2" >/dev/null 2>&1
  return 1
}

# Check both docker ps and the addresses that really listen.
compose_stack_binds() {   # <project>
  local p="$1" ports port lines
  ports=$(docker ps --filter "label=com.docker.compose.project=$p" --format '{{.Ports}}') || return 1
  if printf '%s\n' "$ports" | grep -Eq '0\.0\.0\.0:|\[::\]:|:::'; then
    echo "a $p container publishes beyond 127.0.0.1: $(printf '%s' "$ports" | tr '\n' ' ')" >&2; return 1
  fi
  for port in $(printf '%s\n' "$ports" | grep -oE '127\.0\.0\.1:[0-9]+->' | grep -oE '[0-9]+->' | tr -d '>-' | sort -u); do
    lines=$(ss -ltnH "sport = :$port")
    [ -n "$lines" ] || { echo "no listener for the published port $port (cannot confirm it is on 127.0.0.1)" >&2; return 1; }
    printf '%s\n' "$lines" | awk -v want="127.0.0.1:$port" '$4 != want {bad = 1} END {exit bad}' \
      || { echo "port $port listens beyond 127.0.0.1: $lines" >&2; return 1; }
  done
}

compose_stack_up() {   # <project> <compose.json> <probe-image>
  local p="$1" f="$2" probe="$3" net rc
  local rule="DOCKER-USER -i ${p}0 -d 169.254.169.254/32 -m comment --comment $p -j DROP"
  # shellcheck disable=SC2086
  sudo iptables -C $rule 2>/dev/null || sudo iptables -I $rule \
    || { echo "FAIL: cannot block IMDS for $p (iptables DOCKER-USER): nothing started" >&2; return 1; }
  docker compose -p "$p" -f "$f" up --no-start --quiet-pull \
    || { compose_stack_fail "$p" "$f" "docker compose up --no-start failed"; return 1; }
  net=$(docker network ls -q --filter "label=com.docker.compose.project=$p")
  [ "$(printf '%s\n' "$net" | grep -c .)" = 1 ] || { compose_stack_fail "$p" "$f" "expected one $p network, found: $net"; return 1; }
  docker run --rm --pull never --network "$net" --entrypoint python3 "$probe" -I -S -c "$COMPOSE_STACK_IMDS_PROBE" \
    </dev/null >/dev/null 2>&1
  rc=$?
  case "$rc" in
    0) ;;
    3) compose_stack_fail "$p" "$f" "a container on the $p network reaches IMDS (169.254.169.254) despite the drop"; return 1 ;;
    *) compose_stack_fail "$p" "$f" "cannot check that $p containers are cut off from IMDS (probe rc=$rc)"; return 1 ;;
  esac
  docker compose -p "$p" -f "$f" up -d --quiet-pull || { compose_stack_fail "$p" "$f" "docker compose up failed"; return 1; }
  compose_stack_binds "$p" || { compose_stack_fail "$p" "$f" "published ports are not loopback only"; return 1; }
  echo "$p: up; published on 127.0.0.1 only; its containers cannot reach IMDS (checked from its network)"
}
