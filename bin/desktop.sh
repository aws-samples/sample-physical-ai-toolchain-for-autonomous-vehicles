#!/bin/bash
# =============================================================================
# desktop.sh — launch, connect to and stop the GPU developer desktop (NICE DCV, AlpaSim manual driving)
#
#   launch     Spot → On-Demand over all types × AZs, then waits for DESKTOP READY. PERSIST=1 starts the stopped
#              persistent desktop, else launches one On-Demand (shutdown = stop).
#   connect    The SSM port forward localhost:8443 → DCV, and URLs with this boot's DCV token (OPEN=0: no browser).
#              The desktop replaces the token DCV_TOKEN_TTL_MIN minutes after the first connection: connect again.
#   password   This boot's ubuntu password to the clipboard (SHOW=1 prints it; CVAT=1: the CVAT admin's).
#   status     The desktops, their setup state and the EBS estimate of the persistent ones.
#   stop       Stops a persistent desktop, terminates any other, and waits (NO_WAIT=1: no wait).
#   terminate  The persistent desktops and their root volumes (CONFIRM=1; IID=<id> picks one).
#   pull       The work saved at each stop, to ./desktop-workspace/<id>/ (IID=<id>).
#   ssh-config ~/.ssh/pai-desktop.conf: SSM AWS-StartSSHSession with an EC2 Instance Connect key. ssh [ARGS] uses it.
#   image      An AMI of the running desktop (check → clean → create-image → restore); keeps the newest KEEP.
#   app        APP (fiftyone|fiftyone-review|ncore|cds; ncore needs FILE) on the desktop's 127.0.0.1, as ubuntu over
#              SSM Run Command (cds only with pai-cds up after
#              pai-install cds in the DCV session, for its licence terms). It keeps the SSM port forward
#              to 127.0.0.1:FWD_PORT open until Ctrl-C (bin/desktop_app.py).
#   refresh    Copies the desktop's tools that differ from s3://<artifacts-bucket>/code/scripts/ (DRY_RUN=1: compare).
#   open, logs A pai-gui app on the desktop's screen over ssh, or the log of GUI_APP's newest start.
#
# No public IP and no inbound rule: all access goes through SSM. The desktop stops after IDLE_MINUTES without a DCV
# connection or work (IDLE_STOP=0: off), and always at DESKTOP_HOURS (1-168). A failed setup terminates it, or stops a
# persistent one (KEEP_ON_FAIL=1 keeps it). DRY_RUN=1 (launch, stop, image, refresh) ends before any write.
# DCV_AUTH=none: the port forward is the only gate.
# =============================================================================
set -uo pipefail
. "$(dirname "$0")/lib/contract.sh"
. "$(dirname "$0")/lib/cost-tags.sh"
. "$(dirname "$0")/lib/launch.sh"
. "$(dirname "$0")/lib/secrets.sh"
. "$(dirname "$0")/lib/cli.sh"
CLI=$(pai_cli)   # the command name in the hint lines
die() { echo "ERROR: $*" >&2; exit 1; }
# Every text that a desktop or its role wrote goes through term_safe: no control characters, tokens masked
MASK_LINES="$(dirname "$0")/lib/mask_lines.py"
term_safe() { "${PYTHON:-python3}" -I "$MASK_LINES"; }
# A Spot reclaim (no capacity) is not a setup failure
instance_gone() {   # <instance-id> <state>
  local r
  r=$(aws ec2 describe-instances --instance-ids "$1" --query 'Reservations[0].Instances[0].StateReason.Code' \
    --output text 2>/dev/null) || r=""
  [ "$r" = None ] && r=""
  [ "$r" = Server.SpotInstanceTermination ] \
    && die "EC2 reclaimed the Spot instance $1 during setup (no Spot capacity): run $CLI desktop launch again, or $CLI desktop launch --persist (On-Demand)"
  die "instance $1 is $2${r:+ ($r)}"
}
USAGE="usage: desktop.sh launch|connect|password|status|stop|terminate|pull|ssh-config|ssh|image|app|refresh|open|logs"
CMD="${1:?$USAGE}"
# Checked before any AWS call. FILE has only the characters that pai-ui ncore allows, and it reaches the ubuntu shell
# only through printf %q and an environment variable.
APP_FILE_RE='^/mnt/(runs|cache)/[A-Za-z0-9._/@+=-]+\.json$'
if [ "$CMD" = app ]; then
  case "${APP:-}" in
    fiftyone|fiftyone-review) APP_PORT=5151 ;;
    ncore) APP_PORT=8888 ;;
    cds) APP_PORT=8890 ;;
    *) die "APP must be fiftyone, fiftyone-review, ncore or cds" ;;
  esac
  FILE="${FILE:-}"
  if [ "$APP" = ncore ]; then
    [[ "$FILE" =~ $APP_FILE_RE ]] && [[ "$FILE" != *..* ]] && [ "${#FILE}" -le 512 ] \
      || die "FILE must be an NCore v4 component group under /mnt/runs or /mnt/cache, e.g. /mnt/runs/stage=<dir>/dt=<dt>/run_id=<run>/…/pai_<clip>.json (letters, digits and ._/@+=- only, no ..)"
  else
    [ -z "$FILE" ] || die "FILE is for APP=ncore only"
  fi
  [[ "${FWD_PORT:-}" =~ ^[1-9][0-9]{3,4}$ ]] && [ "$FWD_PORT" -ge 1024 ] && [ "$FWD_PORT" -le 65535 ] \
    || die "FWD_PORT must be the local port of the forward, 1024-65535 ($CLI desktop app picks it)"
  APP_WAIT_S="${APP_WAIT_S:-300}"   # inside the 1800-second limit of SSM Run Command
  [[ "$APP_WAIT_S" =~ ^[1-9][0-9]{0,3}$ ]] && [ "$APP_WAIT_S" -le 1500 ] \
    || die "APP_WAIT_S must be 1-1500 seconds"
fi
# Checked before any AWS call: only these characters go into the script that is sent (GUI_REMOTE)
GUI_APPS="alpasim-drive nurec-view sim-auto-drive lichtblick rerun fiftyone browser"   # = APPS in scripts/desktop/bin/pai-gui (tested)
if [ "$CMD" = open ] || [ "$CMD" = logs ]; then
  GUI_APP="${GUI_APP:-}"; GUI_ARGS="${GUI_ARGS:-}"; GUI_FOLLOW="${GUI_FOLLOW:-0}"
  { [ "$CMD" = logs ] && [ -z "$GUI_APP" ]; } || [[ " $GUI_APPS " == *" $GUI_APP "* && -n "$GUI_APP" ]] \
    || die "GUI_APP must be one of: $GUI_APPS"
  [[ "$GUI_ARGS" =~ ^[A-Za-z0-9+/]*={0,2}$ ]] && [ "${#GUI_ARGS}" -le 65536 ] \
    || die "GUI_ARGS must be base64 of the app's NUL-separated words ($CLI desktop open builds it)"
  [ "$CMD" = open ] || [ -z "$GUI_ARGS" ] || die "GUI_ARGS is for open only"
  case "$GUI_FOLLOW" in 0|1) ;; *) die "GUI_FOLLOW must be 0 or 1" ;; esac
  [[ "$CLI" =~ ^[A-Za-z0-9._-]+$ ]] || CLI=pai
fi
REGION=$(pai_region)
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
# One GPU with RT cores is enough (no Alpamayo). Smallest first. gr6.4xlarge: g6.4xlarge's L4 with 128 GiB, for
# AlpaSim and Isaac Sim at the same time.
TYPES_GIVEN="${TYPES:-}"   # PERSIST=1 start: switch to these on a capacity error
TYPES="${TYPES:-g6.4xlarge gr6.4xlarge g5.4xlarge g6.8xlarge g5.8xlarge g6e.4xlarge g7e.4xlarge g6e.8xlarge}"
# A PERSIST=1 start applies only the given values
IDLE_GIVEN="${IDLE_MINUTES:-}"; HOURS_GIVEN="${DESKTOP_HOURS:-}"; IDLE_STOP_GIVEN="${IDLE_STOP:-}"
IDLE_MINUTES="${IDLE_MINUTES:-30}"
DESKTOP_HOURS="${DESKTOP_HOURS:-8}"
# DESKTOP_HOURS always stays: it has no 0 and no "none"
IDLE_STOP="${IDLE_STOP:-1}"
DESKTOP_HOURS_MAX=168
LOCAL_PORT="${LOCAL_PORT:-8443}"
PERSIST="${PERSIST:-${DESKTOP_PERSIST:-0}}"   # DESKTOP_PERSIST=1: the local default; an empty PERSIST= falls back too
case "$PERSIST" in 0|1) ;; *) die "PERSIST must be 0 or 1" ;; esac
# No leading 0: bash $(( )) reads 08 and 09 as octal, and the desktop's watcher fails.
[[ "$IDLE_MINUTES" =~ ^(0|[1-9][0-9]*)$ ]] && [[ "$DESKTOP_HOURS" =~ ^[1-9][0-9]*$ ]] \
  || die "IDLE_MINUTES and DESKTOP_HOURS must be whole numbers without a leading zero (DESKTOP_HOURS >= 1)"
[ "$DESKTOP_HOURS" -le "$DESKTOP_HOURS_MAX" ] \
  || die "DESKTOP_HOURS must be 1-$DESKTOP_HOURS_MAX: the hard limit always stays (it is never 0 or off; got $DESKTOP_HOURS)"
case "$IDLE_STOP" in 0|1) ;; *) die "IDLE_STOP must be 1 (idle stop on) or 0 (off; the hard limit stays)" ;; esac
# Only launch uses these; a PERSIST=1 start keeps the first setup's
DCV_AUTH_GIVEN="${DCV_AUTH:-}"; DCV_TTL_GIVEN="${DCV_TOKEN_TTL_MIN:-}"
DCV_AUTH="${DCV_AUTH:-token}"; DCV_TOKEN_TTL_MIN="${DCV_TOKEN_TTL_MIN:-10}"
case "$DCV_AUTH" in token|none) ;; *) die "DCV_AUTH must be token or none" ;; esac
[[ "$DCV_TOKEN_TTL_MIN" =~ ^(0|[1-9][0-9]*)$ ]] \
  || die "DCV_TOKEN_TTL_MIN must be a whole number of minutes without a leading zero (0: no expiry)"
SESSION_ID=desktop   # = SESSION in scripts/desktop_setup.sh
# gp3 USD per month: us-east-1 list prices (they differ by region)
EBS_GB_MONTH="${EBS_GB_MONTH:-0.08}"; EBS_IOPS_MONTH="${EBS_IOPS_MONTH:-0.005}"; EBS_MBPS_MONTH="${EBS_MBPS_MONTH:-0.04}"
PROJECT="${PROJECT:-$PAI_PROJECT}"   # the Project cost allocation tag

# Only what the command needs: ssh-proxy runs for each SSH connection
LT=""; BUCKET=""
case "$CMD" in ssh-config) ;; *)
  LT=$(pai_get desktop launch-template-id) \
    || die "PhysicalAiAutoDesktop not deployed in $REGION: $CLI infra deploy PhysicalAiAutoDesktop" ;;
esac
case "$CMD" in password|ssh-config|ssh|ssh-proxy|app|open|logs) ;; *)
  BUCKET=$(pai_get artifacts bucket) || die "PhysicalAiAutoBase not found in $REGION" ;;
esac
# The desktop last launched here: pull's default, because all desktops share the bucket
LAST_FILE="${PAI_DESKTOP_HOME:-$HOME/.cache/pai-desktop}/last-$REGION"
remember() { mkdir -p "$(dirname "$LAST_FILE")" 2>/dev/null && echo "$1" > "$LAST_FILE" 2>/dev/null; true; }
# = DESKTOP_WORKSPACE_FILES in scripts/desktop/lib.sh (tested)
WORKSPACE_FILES="repo.bundle repo.bundle.missing worktree.diff untracked.tgz status.txt"
running() {
  aws ec2 describe-instances --filters "Name=tag:aws:ec2launchtemplate:id,Values=$LT" "Name=instance-state-name,Values=pending,running" \
    --query "Reservations[].Instances[].InstanceId" --output text
}
# "<id> <state>" of each persistent desktop that is not terminated
persistent() {
  aws ec2 describe-instances --filters "Name=tag:aws:ec2launchtemplate:id,Values=$LT" "Name=tag:Persistent,Values=true" \
    "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query "Reservations[].Instances[].[InstanceId,State.Name]" --output text
}
is_persistent() { persistent | awk -v i="$1" '$1 == i {f = 1} END {exit !f}'; }
# Any desktop's role can write the setup log
desktop_log_uri() { echo "s3://$BUCKET/desktop/logs/$1/desktop.log"; }
desktop_log() { aws s3 cp "$(desktop_log_uri "$1")" - 2>/dev/null | term_safe; }
log_tail() { desktop_log "$1" | grep PHASE | tail -"${2:-1}"; }
# A changed PHASE line only, one per line: a \r overwrite of a wrapped line piles up at each poll
PROGRESS_LAST=""
show_progress() {   # <PHASE line>
  [ -n "$1" ] && [ "$1" != "$PROGRESS_LAST" ] || return 0
  PROGRESS_LAST=$1
  printf '%s\n' "$1"
}
ready_line() { desktop_log "$1" | grep 'PHASE.*DESKTOP READY' | tail -1; }
# desktop_auth_note in scripts/desktop/lib.sh. old: scripts older than the DCV token (treat it as none).
ready_auth() {   # <READY line>
  case "$1" in
    "") ;;
    *"DCV_AUTH=none"*) echo none ;;
    *"DCV token not stored yet"*) echo pending ;;
    *"DCV token"*) echo token ;;
    *) echo old ;;
  esac
}
auth_warning() {   # <instance-id> <READY line>
  case "$(ready_auth "$2")" in
    none) echo "WARNING: $1 runs with DCV_AUTH=none (no DCV login): while $CLI desktop connect runs, anything on this computer that can open localhost:$LOCAL_PORT gets the desktop as ubuntu" ;;
    old) echo "WARNING: $1 does not report its DCV authentication (set up by scripts older than the DCV token): treat it as DCV_AUTH=none — $CLI infra deploy PhysicalAiAutoBase, then terminate and relaunch it for the token" ;;
    pending) echo "note: $1 has not stored its DCV token in SSM yet; it retries every minute ($CLI desktop connect prints the URL once it has)" ;;
  esac
}
# DESKTOP_DIAG's output → the first matching cause and its fix, else wait
desktop_diag_fix() {
  awk -v cli="$CLI" -v region="$REGION" '
    function fix(cause, cmd) { if (!done) { print "cause: " cause; print "fix:   " cmd; done = 1 } }
    $1 == "unit" { u = $2; units[++n] = u; for (i = 3; i <= NF; i++) { split($i, kv, "="); v[u, kv[1]] = kv[2] } }
    $1 == "journal" { j[$2] = substr($0, length($1 " " $2 " ") + 1) }
    $1 == "missing" { miss = miss " " $2 }
    $1 == "sessions" { sess = substr($0, length("sessions ") + 1) }
    $1 == "pending" { pend = $2 }
    END {
      if (!n) fix("the diagnostic did not run (it needs ssm:SendCommand and ssm:GetCommandInvocation on the desktop)",
                  cli " desktop status --region " region)
      ssh = cli " desktop ssh --region " region " -- sudo systemctl restart "
      for (k = 1; k <= n; k++) {
        u = units[k]
        if (v[u, "status"] == 203 || v[u, "status"] == 126 || v[u, "status"] == 127 || miss != "" ||
            j[u] ~ /203\/EXEC|Failed to execute|No such file|Permission denied/)
          fix(u " cannot run its script" (miss != "" ? " (missing:" miss ")" : " (exit " v[u, "status"] ", restarted " v[u, "restarts"] " times): " j[u]) \
              ": the desktop'"'"'s tools need a refresh", cli " desktop refresh --yes --region " region)
      }
      for (k = 1; k <= n; k++) {
        u = units[k]
        if (v[u, "active"] != "active" || v[u, "restarts"] + 0 > 0)
          fix(u " is " v[u, "active"] (v[u, "restarts"] + 0 > 0 ? ", restarted " v[u, "restarts"] " times" : "") (j[u] != "" ? ": " j[u] : ""), ssh u)
      }
      if (sess !~ /'"'"'desktop'"'"'/) fix("no DCV session on the desktop (" sess ")", ssh "desktop-session.service")
      if (pend != "" && pend != "none")
        fix("the desktop could not store this launch'"'"'s DCV token in SSM yet (reason code " pend "); the desktop retries every minute",
            cli " desktop connect --region " region)
      fix("the session and its services run; the token is on its way: the desktop retries every minute",
          cli " desktop connect --region " region)
    }'
}
ready_count() { desktop_log "$1" | grep -c 'PHASE.*DESKTOP READY'; }
# ready / never (its first setup failed) / unknown (no log: try a start)
setup_state() {
  local l
  l=$(desktop_log "$1") || { echo unknown; return; }
  grep -q 'PHASE.*DESKTOP READY' <<<"$l" && echo ready || echo never
}
# The desktop deletes its secrets at each stop, and this side too, in case the stop was cut short. Only after EC2
# accepts the stop: after a refusal the desktop still runs, and nobody could log in.
secret_param() { echo "/pai-auto/desktop/$1/$2"; }   # <instance-id> <key>
drop_secrets() {   # <instance-id>...
  local i k
  for i in "$@"; do for k in $PAI_DESKTOP_SECRET_KEYS; do aws ssm delete-parameter --name "$(secret_param "$i" "$k")" >/dev/null 2>&1; done; done
  return 0
}
terminate_desktop() {
  aws ec2 terminate-instances --instance-ids "$@" --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' \
    --output text && drop_secrets "$@"
}
stop_desktop() {   # persistent: the EBS stays
  aws ec2 stop-instances --instance-ids "$@" --query 'StoppingInstances[].[InstanceId,CurrentState.Name]' --output text \
    && drop_secrets "$@"
}
# Retries on InsufficientInstanceCapacity, then tries the given TYPES that its AZ offers: the instance keeps the type
# that starts, else gets its old type back.
start_persistent() {   # <instance-id>
  local out n=0 max="${START_RETRIES:-4}" w t cur az
  while :; do
    out=$(aws ec2 start-instances --instance-ids "$1" --query 'StartingInstances[].[InstanceId,CurrentState.Name]' \
      --output text 2>&1) && { echo "$out"; return 0; }
    [[ "$out" == *InsufficientInstanceCapacity* ]] || { echo "$out" >&2; return 1; }
    n=$((n + 1)); [ "$n" -le "$max" ] || break
    w=$(( ${START_BACKOFF_S:-30} * n ))
    echo "no capacity for $1 right now — retry $n/$max in ${w}s"; sleep "$w"
  done
  if [ -z "$TYPES_GIVEN" ]; then
    echo "no capacity for $1 after $max retries. Retry later, or switch its instance type in the same AZ:" >&2
    echo "  $CLI desktop launch --persist --types '<type> …'   (e.g. --types 'g5.4xlarge g6e.4xlarge')" >&2
    return 1
  fi
  read -r cur az < <(aws ec2 describe-instances --instance-ids "$1" \
    --query 'Reservations[0].Instances[0].[InstanceType,Placement.AvailabilityZone]' --output text)
  [ -n "${az:-}" ] || { echo "cannot read the instance type / AZ of $1" >&2; return 1; }
  for t in $TYPES_GIVEN; do
    [ "$t" = "$cur" ] && continue
    aws ec2 describe-instance-type-offerings --location-type availability-zone \
      --filters "Name=instance-type,Values=$t" "Name=location,Values=$az" --query 'InstanceTypeOfferings[].InstanceType' \
      --output text 2>/dev/null | grep -qx "$t" || { echo "skip $t: not offered in $az"; continue; }
    echo "trying $1 as $t in $az (the instance keeps this type afterwards)"
    aws ec2 modify-instance-attribute --instance-id "$1" --instance-type "Value=$t" || continue
    out=$(aws ec2 start-instances --instance-ids "$1" --query 'StartingInstances[].[InstanceId,CurrentState.Name]' \
      --output text 2>&1) && { echo "$out"; echo "note: $1 is now $t (was $cur)"; return 0; }
    [[ "$out" == *InsufficientInstanceCapacity* ]] || { echo "$out" >&2; break; }
    echo "  no capacity for $t"
  done
  aws ec2 modify-instance-attribute --instance-id "$1" --instance-type "Value=$cur" >/dev/null 2>&1 \
    || echo "warning: could not set $1 back to $cur" >&2
  echo "no capacity for $1 as $cur or any of: $TYPES_GIVEN (in $az). Retry later." >&2
  return 1
}
# A persistent desktop's EBS bills while stopped too
ROOT_VOLUME="300 6000 400"   # ROOT_VOLUME_GB / _IOPS / _THROUGHPUT of stacks/desktop_stack.py (tested)
ebs_cost_calc() {   # stdin: "<GB> <IOPS> <MiB/s>" lines
  awk -v g="$EBS_GB_MONTH" -v i="$EBS_IOPS_MONTH" -v t="$EBS_MBPS_MONTH" '
    NF >= 3 {s += $1; c += $1 * g + ($2 > 3000 ? ($2 - 3000) * i : 0) + ($3 > 125 ? ($3 - 125) * t : 0)}
    END {printf "%d GB gp3, ~$%.0f/month while kept (storage + IOPS over 3000 + throughput over 125 MiB/s, us-east-1 list price)", s, c}'
}
ebs_cost() {   # <instance-id>
  local v
  v=$(aws ec2 describe-volumes --filters "Name=attachment.instance-id,Values=$1" \
    --query 'Volumes[].[Size,Iops,Throughput]' --output text 2>/dev/null)
  [ -n "$v" ] || { echo "?"; return; }
  ebs_cost_calc <<<"$v"
}
AMI_PARAM=/pai-auto/desktop/ami-id
# A script as root over SSM Run Command, as base64 to avoid quoting problems. Empty state reads are normal right after
# the send (InvocationDoesNotExist), so it fails only after SSM_RUN_EMPTY in a row.
SSM_RUN_TIMEOUT_S=1800 SSM_RUN_EMPTY=12
ssm_run() {
  local b64 cid st empty=0 end=$((SECONDS + SSM_RUN_TIMEOUT_S + 120))
  b64=$(printf '%s' "$2" | base64 | tr -d '\n')
  cid=$(aws ssm send-command --instance-ids "$1" --document-name AWS-RunShellScript --comment "desktop.sh $CMD" \
    --parameters "{\"commands\":[\"echo $b64 | base64 -d | bash\"],\"executionTimeout\":[\"$SSM_RUN_TIMEOUT_S\"]}" \
    --query Command.CommandId --output text) || return 1
  while :; do
    sleep "${PAI_SSM_POLL_S:-5}"
    st=$(aws ssm get-command-invocation --command-id "$cid" --instance-id "$1" --query Status --output text 2>/dev/null)
    case "$st" in
      Pending|InProgress|Delayed) empty=0 ;;
      "") empty=$((empty + 1))
          [ "$empty" -lt "$SSM_RUN_EMPTY" ] || { echo "ERROR: the state of Run Command $cid on $1 could not be read $empty times in a row (ssm:GetCommandInvocation, credentials or network); it may still run" >&2; return 1; } ;;
      *) break ;;
    esac
    [ "$SECONDS" -lt "$end" ] || { echo "ERROR: Run Command $cid on $1 did not end within $((SSM_RUN_TIMEOUT_S + 120)) s" >&2; return 1; }
  done
  # The desktop's text: every caller prints it
  aws ssm get-command-invocation --command-id "$cid" --instance-id "$1" --query '[StandardOutputContent,StandardErrorContent]' --output text \
    | term_safe
  [ "$st" = Success ]
}

# desktop image's clean step (root, over SSM): if it fails, no AMI. PAI_IMAGE_ROOT is a path prefix for tests.
# Not baked, even into a private AMI: the NGC (nvcr.io) images other than nvidia/cuda (and each
# image built on one of them), the NuRec images, model weights and dataset scenes (the licence notes of
# THIRD_PARTY_LICENSES.md), the local write layer of /mnt/cache, credentials, and the personal state of the person who
# made it: the AMI goes to the next person who launches it.
IMAGE_CLEAN=""
read -r -d '' IMAGE_CLEAN <<'CLEAN' || true   # bash 3.2 (macOS) misparses parentheses in $(cat <<…)
set -u
R="${PAI_IMAGE_ROOT:-}"
fail() { echo "FAIL: $*"; exit 1; }
TMPD=$(mktemp -d) || fail "mktemp"
trap 'rm -rf "$TMPD"' EXIT
U=/home/ubuntu
REF=$(sudo -u ubuntu git -C "$R$U/alpasim" rev-parse HEAD 2>/dev/null)
# Keep and record the original DLAMI. A rebake keeps the old driver and kernel, so make the AMI again from
# USE_AMI=0 from time to time.
DLAMI=$(sed -n "s/^dlami=//p" "$R/opt/desktop-image" 2>/dev/null)
if [ -z "$DLAMI" ]; then
  T=$(curl -sX PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
  DLAMI=$(curl -s -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/ami-id)
fi
# Also record the DCV server version. desktop_setup.sh on a desktop from the AMI compares it with DCV_VERSION, so
# it does not install the baked-in DCV again.
printf "created=%s\nsource_instance=%s\nalpasim_ref=%s\ndlami=%s\ndcv_version=%s\n" "$(date -u +%FT%TZ)" \
  "$(cat "$R/var/lib/cloud/data/instance-id" 2>/dev/null)" "$REF" "$DLAMI" \
  "$(dpkg-query -W -f='${Version}' nice-dcv-server 2>/dev/null)" > "$R/opt/desktop-image"
# If an app runs that writes back the personal state deleted below, stop and delete nothing. Do not kill it: that
# would lose unsaved work.
# The apps: Firefox, VS Code (the desktop app and the Remote-SSH server), the MongoDB of FiftyOne, Claude Code,
# Kiro CLI.
# The Claude Code of pai-install is the npm build (~/.local/bin/claude → node_modules/@anthropic-ai/claude-code/),
# and its process name can be node, so also search the command lines. The [.] and [e] in the patterns keep them
# from matching the pgrep process itself, which has the pattern as an argument.
BUSY=$( { pgrep -u ubuntu -l -x 'firefox|firefox-bin|code|mongod|claude|kiro-cli|kiro-cli-chat' 2>/dev/null \
            | awk '{print $2}'
          pgrep -u ubuntu -f '/[.]vscode-server/' >/dev/null 2>&1 && echo vscode-server
          pgrep -u ubuntu -f '@anthropic-ai/claude-cod[e]/|/[.]local/bin/claude( |$)' >/dev/null 2>&1 && echo claude
        } | sort -u | tr '\n' ' ')
[ -z "$BUSY" ] || fail "close these on the desktop first, they would write their state back into the image: $BUSY(FiftyOne: quit the app; VS Code Remote-SSH: close the window or pkill -u ubuntu -f .vscode-server)"
# The self-signed TLS certificate and key that DCV made (deleted below). Their place is not confirmed, so find every
# dcv.pem and dcv.key under /etc/dcv and the dcv user's home /var/lib/dcv (probably the configuration directory
# .config/NICE/dcv). dcvserver runs, so a key exists: if none is found, the guess is wrong, so stop and delete
# nothing (no AMI with the same key).
DCV_CERTS=$(find "$R/etc/dcv" "$R/var/lib/dcv" -type f \( -name dcv.pem -o -name dcv.key \) 2>/dev/null)
grep -q '/dcv[.]key$' <<<"$DCV_CERTS" || fail "no DCV TLS key (dcv.key) under /etc/dcv or /var/lib/dcv although dcvserver runs: find it (sudo find / -xdev -name dcv.key) and add its directory to IMAGE_CLEAN and desktop_setup.sh"

# --- NGC images: the reference name is not enough. An untagged <none> image, a retagged copy and an image built FROM
# it hold the same content. Find the nvcr.io images by repository name, tag and RepoDigests (which stay after an
# untag), and include the images whose layer list starts with theirs (derived images). Keep nvcr.io/nvidia/cuda and
# its derived images (NVIDIA Deep Learning Container License, THIRD_PARTY_LICENSES.md). Delete every other nvcr.io
# image and its derived images. Delete also the NuRec images of `pai cache fill --fill nurec` (pai-auto/cache/nurec-run
# and nurec-tools of any registry): no NuRec image goes into an AMI (THIRD_PARTY_LICENSES.md).
ngc_roots() {
  local ids p
  ids=$(docker images -aq --no-trunc | sort -u)
  {
    docker images -a --digests --no-trunc --format '{{.Repository}} {{.ID}}'
    [ -n "$ids" ] && docker image inspect --format \
      '{{range .RepoTags}}{{.}} {{$.Id}}{{"\n"}}{{end}}{{range .RepoDigests}}{{.}} {{$.Id}}{{"\n"}}{{end}}' $ids
    for p in 'nvcr.io/*' 'nvcr.io/*/*' 'nvcr.io/*/*/*' 'nvcr.io/*/*/*/*'; do
      docker images -a --no-trunc --filter "reference=$p" --format '{{.Repository}} {{.ID}}'
    done
  } 2>/dev/null | awk '($1 ~ /^nvcr\.io\// && $1 !~ /^nvcr\.io\/nvidia\/cuda([:@]|$)/ || $1 ~ /\/pai-auto\/cache\/nurec-(run|tools)([:@]|$)/) && $2 != "" {print $2}' \
    | sort -u
}
# The IDs of the NGC-derived images, one per line, most layers first (so the derived images are deleted first)
ngc_all() {
  local roots ids id layers nl
  roots=$(ngc_roots); [ -n "$roots" ] || return 0
  ids=$(docker images -aq --no-trunc | sort -u)
  docker image inspect --format '{{.Id}} {{range .RootFS.Layers}}{{.}},{{end}}' $ids $roots 2>/dev/null | sort -u > "$TMPD/layers"
  for id in $roots; do awk -v i="$id" '$1 == i {print $2}' "$TMPD/layers"; done | grep . | sort -u > "$TMPD/ngc-layers"
  { while read -r id layers; do
      grep -qxF "$id" <<<"$roots" && { echo "$id $layers"; continue; }
      while read -r nl; do [[ "$layers" == "$nl"* ]] && { echo "$id $layers"; break; }; done < "$TMPD/ngc-layers"
    done < "$TMPD/layers"
    for id in $roots; do grep -q "^$id " "$TMPD/layers" || echo "$id"; done
  } | awk '{n = gsub(/,/, ",", $2); print n, $1}' | sort -rn -k1,1 | awk '!seen[$2]++ {print $2}'
}
docker info >/dev/null 2>&1 || fail "docker is not running: cannot check the image for NGC content"
# --- The desktop's CDS (pai-install cds) and CVAT (pai-install cvat): if one of them runs, stop and delete nothing
# (it can be in the middle of writing an index or labels). If they are stopped, delete their containers first (the
# CDS images are built on an NGC base; they are deleted below).
STACKS="pai-cds:CDS pai-cvat:CVAT"   # <compose project>:<display name>
for st in $STACKS; do
  [ -z "$(docker ps -q --filter "label=com.docker.compose.project=${st%%:*}")" ] \
    || fail "the desktop ${st#*:} is running: run ${st%%:*} down on the desktop first"
done
for st in $STACKS; do
  docker ps -aq --filter "label=com.docker.compose.project=${st%%:*}" | xargs -r docker rm -f >/dev/null 2>&1
  [ -z "$(docker ps -aq --filter "label=com.docker.compose.project=${st%%:*}")" ] \
    || fail "cannot remove the ${st%%:*} containers"
done
NGC=$(ngc_all)
if [ -n "$NGC" ]; then
  for id in $NGC; do docker ps -aq --no-trunc --filter "ancestor=${id#sha256:}"; done | sort -u | xargs -r docker rm -f >/dev/null
  for id in $NGC; do docker rmi -f "$id" >/dev/null 2>&1; done
fi
docker images --format "{{.Repository}}:{{.Tag}}" | grep "dkr.ecr" | xargs -r docker rmi >/dev/null 2>&1
docker image prune -f >/dev/null 2>&1 || fail "docker image prune failed"   # dangling <none> images
# The build cache (the dcgm-exporter stage of AlpaSim can hold NGC layers). If it cannot be deleted, no AMI.
docker builder prune -af >/dev/null 2>&1 || fail "docker builder prune failed: the default builder's cache may hold NGC layers"
# docker builder prune cleans only the default builder. A builder with the docker-container driver (such as
# alpasim-builder of run_alpasim.sh) keeps its cache in its own container and volume (buildx_buildkit_*), so delete
# every builder except the default (the next run makes it again).
BUILDERS=$(docker buildx ls --format '{{.Name}}' 2>/dev/null \
  || docker buildx ls 2>/dev/null | grep -v '^[[:space:]]' | awk 'NR > 1 {sub(/\*$/, "", $1); print $1}')
for b in $BUILDERS; do
  [ "$b" = default ] && continue
  docker buildx rm -f "$b" >/dev/null 2>&1 || docker buildx prune --builder "$b" -af >/dev/null 2>&1
done
docker ps -aq --filter name=buildx_buildkit_ | xargs -r docker rm -f >/dev/null 2>&1
docker volume ls -q --filter name=buildx_buildkit_ | xargs -r docker volume rm -f >/dev/null 2>&1
[ -z "$(docker volume ls -q --filter name=buildx_buildkit_)" ] || fail "BuildKit builder state still present: $(docker volume ls -q --filter name=buildx_buildkit_ | tr '\n' ' ')"
# The CDS index (the named volumes of Milvus, etcd, the embedding cache and LocalStack), the CVAT database with its
# imported point clouds and labels, and the anonymous volumes that no container uses (from Docker 23, prune deletes
# only anonymous volumes)
for st in $STACKS; do
  docker volume ls -q --filter "label=com.docker.compose.project=${st%%:*}" | xargs -r docker volume rm -f >/dev/null 2>&1
done
docker volume prune -f >/dev/null 2>&1
for st in $STACKS; do
  left=$(docker volume ls -q --filter "label=com.docker.compose.project=${st%%:*}" | tr '\n' ' ')
  [ -z "$left" ] || fail "${st#*:} volumes still present: $left"
done
# The images that CDS built locally (on an NGC base; the tags find them even if the base is already gone). The list
# is local_images in /opt/desktop/compose_pins.json (no file = CDS is not installed on this desktop).
CDS_IMAGES=""
if [ -f "$R/opt/desktop/compose_pins.json" ]; then
  CDS_IMAGES=$("${PYTHON:-python3}" -I -c 'import json, sys
print("\n".join(json.load(open(sys.argv[1]))["cds"]["local_images"]))' "$R/opt/desktop/compose_pins.json") \
    || fail "cannot read the CDS image list in /opt/desktop/compose_pins.json"
fi
for t in $CDS_IMAGES; do
  id=$(docker image inspect --format '{{.Id}}' "$t" 2>/dev/null) || continue
  docker ps -aq --no-trunc --filter "ancestor=${id#sha256:}" | xargs -r docker rm -f >/dev/null 2>&1
  docker rmi -f "$id" >/dev/null 2>&1
done
for t in $CDS_IMAGES; do docker image inspect "$t" >/dev/null 2>&1 && fail "CDS image still present: $t"; done
LEFT=$(ngc_all)
[ -z "$LEFT" ] || fail "NGC or NuRec images still present: $(echo $LEFT)"
# The layer lists of the deleted NGC bases cannot be read any more, so also check that every ID found first is gone
# (in case only a derived image is left).
for id in $NGC; do docker image inspect "$id" >/dev/null 2>&1 && fail "NGC or NuRec images still present: $id"; done
# Also do not bake an image that contains NVIDIA dcgm-exporter (copied from the NGC dcgm-exporter image: the DCGM row
# of THIRD_PARTY_LICENSES.md). The scripts/alpasim_dockerfile.py build removes it,
# but an image built without that step can still have it.
# Do not run the image's content: docker create starts nothing, and docker cp only checks whether the files exist.
# This also works for an image with no shell or for another architecture. 0 = contains, 1 = does not contain,
# 2 = cannot check.
has_dcgm() {
  local c rc=1
  c=$(docker create --entrypoint /pai-no-exec "$1" 2>/dev/null) || return 2
  docker cp "$c:/usr/bin/dcgm-exporter" - >/dev/null 2>&1 && rc=0
  [ "$rc" = 0 ] || { docker cp "$c:/etc/dcgm-exporter" - >/dev/null 2>&1 && rc=0; }
  docker rm -f "$c" >/dev/null 2>&1
  return "$rc"
}
for id in $(docker images -q --no-trunc | sort -u); do
  has_dcgm "$id"; case $? in
    0) # A container that remains (also a stopped one) bakes its root FS, so delete the containers first (as for NGC)
       docker ps -aq --no-trunc --filter "ancestor=${id#sha256:}" | xargs -r docker rm -f >/dev/null 2>&1
       [ -z "$(docker ps -aq --filter "ancestor=${id#sha256:}")" ] || fail "cannot remove the containers of $id (dcgm-exporter)"
       docker rmi -f "$id" >/dev/null 2>&1 || fail "cannot remove image $id (dcgm-exporter)" ;;
    2) fail "cannot inspect image $id for dcgm-exporter" ;;
  esac
done
for id in $(docker images -q --no-trunc | sort -u); do
  has_dcgm "$id"; [ $? = 1 ] || fail "an image still contains NVIDIA dcgm-exporter (or cannot be inspected): $id"
done

# --- Local copies of model weights and dataset scenes (also the fallback places used when the shared cache is not
# writable) ---
#   The HF caches (ubuntu / root), the USDZ files that pai-usdz / own_scene.sh fetched from S3, and the downloads
#   under data/ of AlpaSim (drivers/vavam = the VaVAM weights, nre-artifacts = the scene cache, huggingface, …).
#   data/ also holds files that AlpaSim tracks (the ego-hoods images and others), so git clean deletes only the
#   untracked and ignored files.
for d in "$U/.cache/huggingface/hub" "$U/.cache/huggingface/xet" /root/.cache/huggingface/hub /root/.cache/huggingface/xet \
         "$U/own-usdz" "$U/.cache/pai-usdz" "$U/pai-fiftyone" "$U/pai-mcap" \
         "$U/alpasim-scene-edit" "$U/.cache/pai-scene-edit" "$U/pai-cds" "$U/src/cosmos-dataset-search" \
         "$U/.cache/cosmos-embed1" "$U/pai-cvat" "$U/.cache/pai-sim-auto" "$U/src/flashdreams" "$U/src/cosmos-framework"; do
  # pai-sim-auto: the Sim-Auto weights, NVIDIA's scenes and the guardrail models (pai-install sim-auto); flashdreams and
  # cosmos-framework: their checkouts with the venvs (made again at the next first start).
  # pai-fiftyone: clip frames, point clouds and search clips. pai-mcap: the MCAP of the same frames.
  # pai-cds: the CDS clip copies, state and logs.
  # cosmos-dataset-search: the CDS checkout (it binds the directories that the services write). cosmos-embed1: the
  # CE1 weights.
  # pai-cvat: the CVAT configuration and the database password (the database went with its volume above)
  rm -rf "$R$d" || fail "cannot remove $d"
done
# Remove the record of the scene edit worktree (pai-install alpasim-scene-edit; deleted whole above, because its
# data/ holds weights and scenes) from ~/alpasim.
[ -d "$R$U/alpasim/.git" ] && sudo -u ubuntu git -C "$R$U/alpasim" worktree prune >/dev/null 2>&1
AS_DATA=(data/drivers data/nre-artifacts data/huggingface data/vavam-driver data/trafficsim/unified_data_cache)
if [ -d "$R$U/alpasim/.git" ]; then
  sudo -u ubuntu git -C "$R$U/alpasim" clean -fdxq -- "${AS_DATA[@]}" || fail "git clean of ~/alpasim/data failed"
  [ -z "$(sudo -u ubuntu git -C "$R$U/alpasim" clean -ndx -- "${AS_DATA[@]}")" ] || fail "~/alpasim/data still has downloaded files"
  # AlpaSim tracks the CATK weights with Git LFS, so git clean does not delete them. Put the LFS pointers back and
  # delete the LFS downloads (.git/lfs, also those of worktrees). A pointer is smaller than 1024 bytes (the git-lfs
  # limit).
  TS=data/trafficsim-models
  if [ -e "$R$U/alpasim/$TS" ]; then
    rm -rf "$R$U/alpasim/$TS" && sudo -u ubuntu env GIT_LFS_SKIP_SMUDGE=1 git -C "$R$U/alpasim" checkout -q -- "$TS" \
      || fail "cannot put ~/alpasim/$TS back to its Git LFS pointers"
  fi
  rm -rf "$R$U/alpasim/.git/lfs" || fail "cannot remove ~/alpasim/.git/lfs"
  [ -z "$(find "$R$U/alpasim/$TS" -type f -size +1023c -print -quit 2>/dev/null)" ] \
    || fail "~/alpasim/$TS still holds the CATK weights"
elif [ -e "$R$U/alpasim/data" ]; then
  fail "~/alpasim is not a git checkout: cannot tell AlpaSim's own files from downloaded weights / scenes"
fi
rm -f "$R/root/.docker/config.json" "$R$U/.docker/config.json"
rm -rf "$R"/var/crash/* 2>/dev/null   # apport crash dumps (they can hold memory contents)
rm -f "$R$U/.cache/huggingface/token" "$R/root/.cache/huggingface/token" "$R$U/.bash_history" "$R/root/.bash_history"
# The Isaac Sim EULA acceptance belongs to the person who gave it. Do not pass it to the next user of the AMI.
rm -f "$R$U/.config/pai/isaacsim-eula-accepted" "$R$U/.config/pai/cds-licence-accepted"   # the same for the CDS licence

# --- The personal state of the person who made the image (not for the next person who launches from the AMI) ----------
#   Browser profiles (AWS console sessions, saved logins; Firefox is not pinned, so also the XDG ~/.config/mozilla
#   where a new Firefox puts its profile when there is no ~/.mozilla), caches and thumbnails; the FiftyOne MongoDB
#   (ground-truth cuboids, auto labels and captions of PhysicalAI-AV clips); HF stored_tokens (hf auth login);
#   the credentials of AWS (SSO, the CLI cache, keys; desktop_setup.sh sets the region at each launch), SSH, git,
#   GitHub CLI, GnuPG and the keyring; the git configuration (~/.gitconfig: the maker's name and email would go into
#   the next person's commits, and it can hold credential helpers or URLs with tokens); the VS Code and Kiro CLI
#   state; the Claude Code history (keep ~/.claude/settings.json = the Bedrock env of pai-install claude-code); the
#   trash (data and secrets deleted in the file manager); the histories of interactive shells, IPython / Jupyter,
#   vim and less; the recently used files list. Also the root copies (used through sudo).
PERSONAL=("$U/.mozilla" "$U/.config/mozilla" /root/.mozilla /root/.config/mozilla "$U/.cache/mozilla"
          "$U/.cache/thumbnails" "$U/.fiftyone"
          "$U/.cache/huggingface/stored_tokens" /root/.cache/huggingface/stored_tokens "$U/.aws" /root/.aws
          "$U/.ssh" /root/.ssh "$U/.git-credentials" /root/.git-credentials "$U/.gitconfig" /root/.gitconfig
          "$U/.config/gh" /root/.config/gh "$U/.netrc" /root/.netrc
          "$U/.gnupg" "$U/.local/share/keyrings"
          "$U/.config/Code" "$U/.vscode-server" "$U/.claude.json" "$U/.local/share/kiro-cli" "$U/.local/share/amazon-q"
          "$U/.kiro" "$U/.local/share/Trash" /root/.local/share/Trash "$U/.local/share/recently-used.xbel"
          "$U/.python_history" /root/.python_history "$U/.ipython" "$U/.jupyter" "$U/.node_repl_history"
          "$U/.sqlite_history" "$U/.zsh_history" "$U/.viminfo" /root/.viminfo "$U/.lesshst" /root/.lesshst)
for d in "${PERSONAL[@]}"; do rm -rf "$R$d" || fail "cannot remove $d"; done
[ -d "$R$U/.claude" ] && find "$R$U/.claude" -mindepth 1 -maxdepth 1 ! -name settings.json -exec rm -rf {} +
# The files uploaded through DCV (keep ~/Transfers, delete only its content)
[ -d "$R$U/Transfers" ] && find "$R$U/Transfers" -mindepth 1 -delete
# The ignored files that can hold secrets (.env* and cdk.context.json) in each folder directly under the home:
# the repository checkout under any folder name. The work itself stays.
[ -d "$R$U" ] && find "$R$U" -mindepth 2 -maxdepth 2 \
  \( -name .env -o -name '.env.*' -o -name cdk.context.json \) -exec rm -rf {} +
for d in "${PERSONAL[@]}"; do [ ! -e "$R$d" ] || fail "$d still present"; done
[ -z "$(find "$R$U/.claude" -mindepth 1 -maxdepth 1 ! -name settings.json -print -quit 2>/dev/null)" ] \
  || fail "~/.claude still holds more than settings.json"
[ -z "$(find "$R$U/Transfers" -mindepth 1 -print -quit 2>/dev/null)" ] || fail "~/Transfers is not empty"
[ -z "$(find "$R$U" -mindepth 2 -maxdepth 2 \( -name .env -o -name '.env.*' -o -name cdk.context.json \) \
         -print -quit 2>/dev/null)" ] || fail "a folder in the home folder still has .env* / cdk.context.json"

# --- S3 Files: stop if the mounts cannot be unmounted. In read-only cache mode, the HF, pip and torch caches are
# local in /var/lib/pai-cache, and the filled models in it are read-only bind mounts of their folders in
# /mnt/cache-shared (scripts/cache.sh cache_link_filled). They hold model weights, so the AMI must not keep them.
# Delete them only after the unmount, when nothing uses the cache. The bind mounts go first: rm -rf must not go into
# the shared cache ---
for d in "$R"/var/lib/pai-cache/hf/hub/*; do
  mountpoint -q "$d" || continue
  umount "$d" || fail "$d is busy (close AlpaSim, terminals or editors using it, then retry)"
done
umount /mnt/runs /mnt/cache 2>/dev/null; umount /mnt/cache-shared 2>/dev/null
if mountpoint -q /mnt/cache; then
  fail "/mnt/cache is busy (close AlpaSim, terminals or editors using it, then retry): $(fuser -vm /mnt/cache 2>&1 | tr '\n' ' ' | cut -c1-400)"
fi
rm -rf "$R/var/lib/pai-cache" || fail "cannot remove /var/lib/pai-cache"
# Files written straight into a mount point while nothing was mounted there (they are on the root disk)
for d in /mnt/cache /mnt/cache-shared; do
  mountpoint -q "$d" && continue
  [ -d "$R$d" ] || continue
  find "$R$d" -mindepth 1 -delete || fail "cannot empty the unmounted $d"
  [ -z "$(find "$R$d" -mindepth 1 -print -quit)" ] || fail "the unmounted $d is not empty"
done

# Do not bake the per-boot password. Replace the hash with '*' (passwd -l keeps "!<hash>"; never empty: with nullok,
# pam_unix accepts an empty password), and delete the shadow-utils backup /etc/shadow- (the old hash). Also delete
# the pai-password copy (tmpfs). The caller deletes the SSM …/password, and the restore (RESTORE) makes a new one.
usermod -p '*' ubuntu >/dev/null || fail "cannot lock the ubuntu password"
rm -f "$R/etc/shadow-"
rm -f "$R/run/desktop/password" "$R/run/desktop/password.pending"   # .pending: the watcher must not remake it
rm -f "$R/run/desktop/cvat-password"   # the next pai-cvat up makes a new password for a new CVAT database
# Do not bake the automatic login at boot. On a launch from the AMI, the GDM automatic login starts Xfce before
# desktop_setup.sh, and loads the old settings (the Xfce defaults, custom.conf) into the user manager and xfconfd of
# ubuntu. Record the current default target and whether gdm3 is enabled (/run is tmpfs, so the AMI does not get it;
# the restore RESTORE puts them back; a record that no restore used stays). Then disable gdm3 and set
# multi-user.target for the image (no --now: the current session goes on). On an instance from the AMI, gl.sh
# console sets graphical.target and gdm3 again after it has written the settings.
mkdir -p "$R/run/desktop" || fail "cannot create /run/desktop"
if [ ! -s "$R/run/desktop/image-display" ]; then
  printf "default_target=%s\ngdm3=%s\n" "$(systemctl get-default 2>/dev/null)" "$(systemctl is-enabled gdm3 2>/dev/null)" \
    > "$R/run/desktop/image-display" || fail "cannot record the boot target in /run/desktop/image-display"
fi
systemctl disable gdm3 >/dev/null 2>&1
systemctl set-default multi-user.target >/dev/null 2>&1 || fail "cannot make multi-user.target the image's default target"
# Do not bake the self-signed TLS certificate and key that DCV made (found above): every desktop from the same AMI
# would have the same key. This desktop does not install its own certificate. dcvserver makes a new one at start if
# there is none. Record each deleted file; the restore RESTORE restarts dcvserver, so the source instance gets a new
# one too. The running dcvserver can make them again before the snapshot, so desktop_setup.sh on an instance from
# the AMI also deletes them from the same places and then restarts dcvserver.
while IFS= read -r f; do
  [ -n "$f" ] || continue
  rm -f "$f" && [ ! -e "$f" ] || fail "cannot remove the DCV TLS certificate / key ${f#"$R"}"
  echo "${f#"$R"}" >> "$R/run/desktop/image-dcv-cert"
done <<<"$DCV_CERTS"
# Bake the desktop units disabled, so an instance from the AMI does not run them with the old settings
# (desktop_setup.sh enables them on the new instance; the restore enables them again here). One at a time: a desktop
# set up before desktop-xorg existed does not have that unit, and a missing unit must not skip the others.
for u in desktop-cleanup.service desktop-session.service desktop-session-watcher.service desktop-guard.timer \
         desktop-xorg.service; do
  systemctl disable "$u" >/dev/null 2>&1
done
sync; echo "cleaned: alpasim_ref=$REF; images: $(docker images --format "{{.Repository}}:{{.Tag}}" | tr "\n" " ")"
CLEAN

# desktop image's check, before the clean step. Each installed kernel needs its NVIDIA module: unattended-upgrades can
# install a kernel before DKMS builds it, and a launch from the AMI can boot that kernel.
IMAGE_CHECK=""
read -r -d '' IMAGE_CHECK <<'CHECK' || true
set -u
R="${PAI_IMAGE_ROOT:-}"
bad=0
ok() { echo "ok:   $*"; }
no() { echo "FAIL: $*"; bad=1; }
for p in nice-dcv-server nice-dcv-web-viewer nice-xdcv nice-dcv-simple-external-authenticator; do
  dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" && ok "$p" || no "package $p is not installed"
done
for b in dcv Xdcv code firefox docker nvidia-smi; do
  command -v "$b" >/dev/null 2>&1 && ok "$b" || no "$b not found"
done
docker info >/dev/null 2>&1 && ok "docker daemon" || no "docker daemon is not running"
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
[ -n "$DRV" ] && ok "NVIDIA driver $DRV" || no "nvidia-smi failed (driver not loaded, or a driver / library version mismatch)"
K=$(uname -r)
modinfo -k "$K" nvidia >/dev/null 2>&1 && ok "nvidia module for the running kernel $K" \
  || no "no nvidia module for the running kernel $K"
for d in "$R"/lib/modules/*/; do
  k=$(basename "$d"); [ "$k" = "$K" ] && continue
  [ -e "$R/boot/vmlinuz-$k" ] || continue
  modinfo -k "$k" nvidia >/dev/null 2>&1 && ok "nvidia module for the installed kernel $k" \
    || no "installed kernel $k has no nvidia module (an AMI launch may boot it without the GPU driver): reboot the desktop so DKMS builds it, or remove that kernel, then retry"
done
[ "$bad" = 0 ] && echo "image check passed (kernel $K, driver ${DRV:-?})"
exit "$bad"
CHECK

# The given IDLE_MINUTES / DESKTOP_HOURS / IDLE_STOP for a running desktop (root, after the IM= / DH= / IS= / CLI=
# lines; empty changes nothing). It checks the watcher before any write, so it never stops half way. The restarted
# watcher writes the limit line that status reads.
PERSIST_APPLY=""
read -r -d '' PERSIST_APPLY <<'APPLY' || true
set -u
. "${PAI_DESKTOP_LIB:-/opt/desktop/lib.sh}" && desktop_env_ok || { echo "FAIL: /etc/default/desktop is not for this instance"; exit 1; }
PROFILE="${PAI_PROFILE:-/etc/profile.d/pai.sh}"
IS="${IS:-}"; CLI="${CLI:-pai}"
if [ -n "$IS" ]; then
  W="$(dirname "${PAI_DESKTOP_LIB:-/opt/desktop/lib.sh}")/session-watcher.sh"   # its idle watcher: IDLE_STOP
  grep -q 'IDLE_STOP' "$W" 2>/dev/null \
    || { echo "FAIL: $W differs from this checkout: deploy PhysicalAiAutoBase, then $CLI desktop refresh; nothing was changed"; exit 1; }
fi
if [ -n "$IM" ]; then
  sed -i.bak "s/^IDLE_MINUTES=.*/IDLE_MINUTES=$IM/" "$DESKTOP_ENV" && rm -f "$DESKTOP_ENV.bak"
  [ -f "$PROFILE" ] && sed -i.bak "s/IDLE_MINUTES=[0-9]*/IDLE_MINUTES=$IM/" "$PROFILE" && rm -f "$PROFILE.bak"
fi
if [ -n "$DH" ]; then
  sed -i.bak "s/^DESKTOP_HOURS=.*/DESKTOP_HOURS=$DH/" "$DESKTOP_ENV" && rm -f "$DESKTOP_ENV.bak"
fi
if [ -n "$IS" ]; then
  if grep -q '^IDLE_STOP=' "$DESKTOP_ENV"; then sed -i.bak "s/^IDLE_STOP=.*/IDLE_STOP=$IS/" "$DESKTOP_ENV" && rm -f "$DESKTOP_ENV.bak"
  else echo "IDLE_STOP=$IS" >> "$DESKTOP_ENV"; fi
  if [ -f "$PROFILE" ] && grep -q 'IDLE_STOP=' "$PROFILE"; then sed -i.bak "s/IDLE_STOP=[01]/IDLE_STOP=$IS/" "$PROFILE" && rm -f "$PROFILE.bak"
  elif [ -f "$PROFILE" ]; then echo "export IDLE_STOP=$IS" >> "$PROFILE"; fi
fi
. "$DESKTOP_ENV"
if [ -n "$DH" ]; then
  desktop_set_deadline $(( $(date +%s) + DH * 3600 ))
  desktop_arm_deadline || true
fi
[ -n "$IM$IS$DH" ] && { systemctl restart desktop-session-watcher.service || echo "WARNING: could not restart the idle watcher"; }
LIMIT=$(date -u -d "@$(desktop_deadline)" '+%F %T UTC' 2>/dev/null || desktop_deadline)
if [ "${IDLE_STOP:-1}" = 0 ]; then echo "applied: idle stop: off, hard limit at $LIMIT"
else echo "applied: idle stop after ${IDLE_MINUTES} min, hard limit at $LIMIT"; fi
APPLY

# desktop app's start (root, after the APP= / FILE= / PORT= / WAIT_S= lines): pai-ui's commands (tested) in a login
# shell of ubuntu, for /etc/profile.d/pai.sh. A FiftyOne started on the desktop is used as it is: the work on the
# screen must not stop.
# cds: it does not run pai-install cds, because that asks the operator to accept licence terms (and builds for a long
# time). Root stops and reads only as ubuntu: the signals reach only ubuntu's processes, and a log replaced with a link
# cannot leak a root-only file.
APP_START=""
read -r -d '' APP_START <<'START' || true
set -u
H="${PAI_APP_HOME:-/home/ubuntu}"
LOG="$H/.cache/pai-app-$APP.log"
RUNF="$H/.cache/pai-app-$PORT.run"   # what desktop app started: "<app> <pid> <boot id>"
BOOT=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)
fail() { echo "FAIL: $*"; exit 1; }
fail_log() { echo "FAIL: $*; the end of ~/.cache/pai-app-$APP.log:"; sudo -u ubuntu tail -n 30 "$LOG" 2>/dev/null | sed 's/^/  | /'; exit 1; }
as_ubuntu_kill() { sudo -u ubuntu kill -s "$1" -- "${@:2}" 2>/dev/null; }   # <signal> <pid|-pgid>...
RE='^/mnt/(runs|cache)/[A-Za-z0-9._/@+=-]+\.json$'
case "$APP" in fiftyone|fiftyone-review|ncore|cds) ;; *) fail "unknown app $APP" ;; esac
if [ "$APP" = ncore ]; then
  [[ "$FILE" =~ $RE ]] && [[ "$FILE" != *..* ]] || fail "not an NCore v4 component group path: $FILE"
  sudo -u ubuntu -H test -r "$FILE" || fail "ubuntu cannot read $FILE on the desktop (is /mnt/runs mounted? is the name right?)"
fi
command -v pai-install >/dev/null 2>&1 || fail "pai-install not found: the desktop has not finished its setup"
if [ "$APP" = cds ]; then
  # The files of pai-install cds: the rendered stack and the licence acknowledgement
  sudo -u ubuntu -H test -s "$H/pai-cds/compose.json" && sudo -u ubuntu -H test -f "$H/.config/pai/cds-licence-accepted" \
    || fail "CDS is not installed on the desktop. Install it once in the DCV session, where you read and accept its licence terms: the Cosmos Dataset Search icon, or pai-install cds in a terminal there. Then open it again"
fi
# CDS's API answers through its proxy (pai-proxy routes only Host: localhost)
cds_ready() { [ "$(curl -s --noproxy '*' -m 10 -o /dev/null -w '%{http_code}' -H 'Host: localhost' "http://127.0.0.1:$PORT/health" 2>/dev/null)" = 200 ]; }
# The process that listens on PORT (ss -p as root shows the processes of all users)
lpid() { ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }
listening() { [ -n "$(ss -ltnH "sport = :$PORT" 2>/dev/null)" ]; }
# The record of desktop app ("<app> <pid> <boot id>"). Only a record of this boot counts; read it once.
RA=""; RP=""
if read -r ra rp rb 2>/dev/null < "$RUNF" && [ "$rb" = "$BOOT" ] && [[ "$rp" =~ ^[0-9]+$ ]]; then RA="$ra"; RP="$rp"; fi
# Did desktop app start <pid> (the pid of the record, or a descendant of it)?
ours() {
  local p="$1" n=0
  [ -n "$RP" ] || return 1
  while [[ "$p" =~ ^[0-9]+$ ]] && [ "$p" -gt 1 ] && [ "$n" -lt 32 ]; do
    [ "$p" = "$RP" ] && return 0
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' '); n=$((n + 1))
  done
  return 1
}
# Stop the listening app (TERM, then KILL after 20 seconds). For an app that desktop app started, also the pid of
# the record (the FiftyOne CLI).
stop_app() {   # <listener pid>
  local rp="" i
  ours "$1" && rp="$RP"
  as_ubuntu_kill TERM "$1" ${rp:+"$rp"}
  for i in $(seq 1 20); do listening || return 0; sleep 1; done
  as_ubuntu_kill KILL "$1" ${rp:+"$rp"}
  for i in $(seq 1 5); do listening || return 0; sleep 1; done
  fail "could not stop the app on 127.0.0.1:$PORT (pid $1)"
}
# Another program uses PORT: print only its pid and executable name. The command line can hold a token, and SSM
# keeps the command output.
other() {   # <pid>
  local c; c=$(ps -o comm= -p "$1" 2>/dev/null | tr -cd 'A-Za-z0-9._+-' | cut -c1-32)
  fail "127.0.0.1:$PORT on the desktop is used by another program (pid $1${c:+, $c}): stop it there first (sudo ss -ltnp 'sport = :$PORT' on the desktop shows it)"
}
# Stop what this run started that did not listen (with setsid, the pid of the record leads the process group). If it
# stays, the next run starts a second one, and the record points to a pid that is gone.
abandon() {
  local ra rp rb i
  if read -r ra rp rb 2>/dev/null < "$RUNF" && [[ "$rp" =~ ^[0-9]+$ ]] && [ "$rp" -gt 1 ]; then
    as_ubuntu_kill TERM "-$rp" "$rp"
    for i in 1 2 3 4 5; do kill -0 -- "-$rp" 2>/dev/null || kill -0 "$rp" 2>/dev/null || break; sleep 1; done
    { kill -0 -- "-$rp" || kill -0 "$rp"; } 2>/dev/null && as_ubuntu_kill KILL "-$rp" "$rp"
  fi
  rm -f "$RUNF"
}
REUSE=""
if listening; then
  L=$(lpid)
  [ -n "$L" ] || fail "something listens on 127.0.0.1:$PORT on the desktop but ss shows no process"
  A=$(ps -ww -o args= -p "$L" 2>/dev/null)
  case "$APP" in
    ncore)
      case "$A" in *tools/ncore_vis/cli.py*) ;; *) other "$L" ;; esac
      if [[ " $A " == *" --component-group $FILE "* ]]; then REUSE="ncore_vis already shows $FILE"
      else echo "app: ncore_vis on 127.0.0.1:$PORT shows another file: restarting it with $FILE"; stop_app "$L"; fi ;;
    cds)
      # Docker publishes the stack's port through docker-proxy. A stack that is not ready yet: pai-cds up below
      case "$A" in *docker-proxy*) ;; *) other "$L" ;; esac
      cds_ready && REUSE="CDS already runs (pai-cds)" ;;
    *)
      case "$A" in *fiftyone*) ;; *) other "$L" ;; esac
      if ! ours "$L"; then
        REUSE="FiftyOne already runs (started on the desktop): using it as it is"
        [ "$APP" = fiftyone-review ] && REUSE="$REUSE; the review plugin is there only if it was started as FiftyOne review (quit it on the desktop to switch)"
      elif [ "$RA" = "$APP" ]; then REUSE="$APP already runs"
      else echo "app: FiftyOne on 127.0.0.1:$PORT runs as $RA: restarting it as $APP"; stop_app "$L"; fi ;;
  esac
fi
[ -z "$REUSE" ] || { echo "app: $REUSE on 127.0.0.1:$PORT"; exit 0; }
if [ "$APP" = cds ]; then
  # The containers keep running under Docker (restart "no"); pai-cds down on the desktop stops them
  echo "app: pai-cds up (it waits for the API and Cosmos Embed, up to 15 minutes)"
  sudo -u ubuntu -H bash -lc 'mkdir -p "$HOME/.cache" && exec pai-cds up > "$HOME/.cache/pai-app-cds.log" 2>&1' \
    || fail_log "pai-cds up failed"
  listening || fail_log "pai-cds up ended, but nothing listens on 127.0.0.1:$PORT"
  echo "app: cds listens on 127.0.0.1:$PORT (log ~/.cache/pai-app-cds.log; it keeps running on the desktop after you disconnect: pai-cds down there stops it)"
  exit 0
fi
echo "app: pai-install $APP (the first use installs it, which takes minutes)"
sudo -u ubuntu -H bash -lc 'mkdir -p "$HOME/.cache" && pai-install "$1" > "$HOME/.cache/pai-app-$1.log" 2>&1' _ "$APP" \
  || fail_log "pai-install $APP failed"
# The body of the ubuntu shell is fixed text (the values come only in the environment variables PAI_APP /
# PAI_APP_FILE / PAI_APP_PORT). It records its own pid and the boot ID.
RUN='exec >>"$HOME/.cache/pai-app-$PAI_APP.log" 2>&1 </dev/null
printf "%s %s %s\n" "$PAI_APP" "$$" "$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)" > "$HOME/.cache/pai-app-$PAI_APP_PORT.run"
echo "--- $(date -u +%FT%TZ) $PAI_APP on 127.0.0.1:$PAI_APP_PORT"
case "$PAI_APP" in
  fiftyone)
    export FIFTYONE_DATABASE_DIR="$HOME/.fiftyone/var/lib/mongo"
    exec "$HOME/venvs/fiftyone/bin/fiftyone" app launch --remote --address 127.0.0.1 --port 5151 --wait -1 ;;
  fiftyone-review)
    exec pai-fiftyone app ;;
  ncore)
    cd "$HOME/src/ncore" || exit 1
    export PYTHONPATH="$HOME/src/ncore${PYTHONPATH:+:$PYTHONPATH}"
    exec "$HOME/venvs/ncore/bin/python" tools/ncore_vis/cli.py --host 127.0.0.1 --port 8888 v4 --component-group "$PAI_APP_FILE" ;;
esac
exit 1'
rm -f "$RUNF"
sudo -u ubuntu -H env PAI_APP="$APP" PAI_APP_FILE="$FILE" PAI_APP_PORT="$PORT" \
  setsid nohup bash -lc "$RUN" </dev/null >/dev/null 2>&1 &
i=0
until listening; do
  if read -r ra rp rb 2>/dev/null < "$RUNF" && ! kill -0 "$rp" 2>/dev/null; then
    fail_log "$APP ended before it listened on 127.0.0.1:$PORT"
  fi
  [ "$i" -lt "$WAIT_S" ] || { abandon; fail_log "$APP did not listen on 127.0.0.1:$PORT within $WAIT_S s (stopped it)"; }
  sleep 2; i=$((i + 2))
done
echo "app: $APP listens on 127.0.0.1:$PORT (log ~/.cache/pai-app-$APP.log; it keeps running on the desktop after you disconnect)"
START

# desktop refresh (root, after the BUCKET= / CLI= lines). The deployed lib.sh, not the desktop's old one, installs
# with the same functions as desktop_setup.sh.
REFRESH=""
read -r -d '' REFRESH <<'TOOLS' || true
set -u
fail() { echo "FAIL: $*"; exit 1; }
T=$(mktemp -d "${PAI_TOOLS_ROOT:-}/opt/.desktop-tools.XXXXXX") || fail "mktemp -d under /opt"
trap 'rm -rf "$T"' EXIT
aws s3 cp --quiet "s3://$BUCKET/code/scripts/desktop/lib.sh" "$T/lib.sh" || fail "cannot download s3://$BUCKET/code/scripts/desktop/lib.sh"
. "$T/lib.sh"
declare -F desktop_tools_install >/dev/null \
  || fail "s3://$BUCKET/code/scripts/desktop/lib.sh differs from this checkout: deploy PhysicalAiAutoBase ($CLI infra deploy PhysicalAiAutoBase)"
OUT=$(desktop_tools_stage "$T") || fail "$OUT"
D=$(desktop_tools_diff "$T")
[ -n "$D" ] || { echo "refresh: the desktop's tools are the same as s3://$BUCKET/code/scripts/"; exit 0; }
echo "refresh: $(grep -c . <<<"$D") file(s) differ from s3://$BUCKET/code/scripts/:"
printf '%s\n' "$D" | sed 's/^/  /'
desktop_tools_install "$T" || fail "could not install every file (see above): run refresh again"
# The units and their scripts: install them again, daemon-reload, and restart the watcher and the billing guard timer
# (only if the deployed lib.sh has desktop_units_apply). Do not restart the session unit: that would cut the
# operator's DCV session.
if declare -F desktop_units_apply >/dev/null; then
  desktop_units_apply || fail "could not install the systemd units or restart the watcher (journalctl -u desktop-session-watcher)"
  echo "refresh: units installed (daemon-reload); restarted desktop-session-watcher.service and desktop-guard.timer"
  if grep -qE '(/desktop-session\.service|/session-ensure\.sh)$' <<<"$D"; then
    echo "refresh: the session unit changed: it applies at the next desktop start ($CLI desktop stop / launch)"
  fi
fi
echo "refresh: installed; apps that run keep their old copy until they start again"
TOOLS

# refresh's plan only reads, as ubuntu over ssh. The local lib.sh places the files, so no script from S3 runs here.
# PAI_TOOLS_ROOT is a path prefix for tests.
TOOLS_READ='tr "\n" "\0" | xargs -0 -r sha256sum 2>/dev/null; echo ==; [ ! -d "$R/opt/desktop" ] || find "$R/opt/desktop" -type f ! -path "*/__pycache__/*" | sort'
# macOS may have no sha256sum
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | cut -c1-64; }
refresh_plan() {   # <instance-id>
  local L T R="${PAI_TOOLS_ROOT:-}" s t out D
  command -v session-manager-plugin >/dev/null 2>&1 \
    || die "session-manager-plugin not found (the plan reads the desktop over SSH through SSM: https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)"
  L="$(cd "$(dirname "$0")/.." && pwd)/scripts"
  T=$(mktemp -d) || die "mktemp -d"
  # Expand T now: the EXIT trap runs after this function returns (set -u)
  trap "rm -rf '$T'" EXIT
  echo "desktop $1: comparing its tools with s3://$BUCKET/code/scripts/ (reads only: the deployed files here, the desktop's copies as ubuntu over SSH) …"
  # A subshell keeps lib.sh's names out of this script
  ( . "$L/desktop/lib.sh" && . "$L/alpasim_patches.sh" || exit 1
    aws s3 cp --recursive --quiet "s3://$BUCKET/code/scripts/desktop/" "$T/s3/desktop/" && [ -f "$T/s3/desktop/lib.sh" ] || exit 1
    for f in $DESKTOP_TOOL_FILES; do aws s3 cp --quiet "s3://$BUCKET/code/scripts/$f" "$T/s3/$f" || exit 1; done
    alpasim_patches_fetch "$T/s3/alpasim-patches" >&2 || exit 1
    _desktop_tools_pairs "$T/s3" ) > "$T/pairs" \
    || die "cannot download s3://$BUCKET/code/scripts/ (deploy PhysicalAiAutoBase: $CLI infra deploy PhysicalAiAutoBase)"
  grep -q '^desktop_tools_install()' "$T/s3/desktop/lib.sh" \
    || die "s3://$BUCKET/code/scripts/desktop/lib.sh differs from this checkout: deploy PhysicalAiAutoBase ($CLI infra deploy PhysicalAiAutoBase)"
  while read -r s t; do echo "$(sha256 < "$s")  $t"; done < "$T/pairs" > "$T/want"
  write_ssh_conf
  out=$(awk '{print $2}' "$T/want" | ssh -F "$CONF" pai-desktop "R=$(printf %q "$R"); $TOOLS_READ")
  case $'\n'"$out"$'\n' in *$'\n==\n'*) ;; *) die "could not read the desktop's tools over SSH as ubuntu (see above)" ;; esac
  # extra: /opt/desktop files that the install removes
  D=$(printf '%s\n' "$out" | awk -v R="$R" '
    NR == FNR {want[++n] = $2; sum[$2] = $1; if (index($2, R "/opt/desktop/") == 1) dep[$2] = 1; next}
    $0 == "==" {listed = 1; next}
    !listed {got[$2] = $1; next}
    $0 != "" && !($0 in dep) {extra[++m] = $0}
    END {
      for (i = 1; i <= n; i++) {
        if (!(want[i] in got)) print "missing: " substr(want[i], length(R) + 1)
        else if (got[want[i]] != sum[want[i]]) print "differs: " substr(want[i], length(R) + 1)
      }
      for (i = 1; i <= m; i++) print "extra: " substr(extra[i], length(R) + 1)
    }' "$T/want" -)
  if [ -z "$D" ]; then echo "refresh: the desktop's tools are the same as s3://$BUCKET/code/scripts/"; return 0; fi
  echo "refresh: $(grep -c . <<<"$D") file(s) differ from s3://$BUCKET/code/scripts/:"
  printf '%s\n' "$D" | term_safe | sed 's/^/  /'   # extra: names come from the desktop
}

# ssh runs ProxyCommand with sh -c: a path with spaces must not break
sq() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

# The URL form of DCV external authentication: <https|dcv>://<host>:<port>/?authToken=<token>#<session>
dcv_url() {   # <https|dcv> <token (empty if none)>
  local q=""
  [ -n "$2" ] && q="?authToken=$2"
  echo "$1://localhost:$LOCAL_PORT/$q#$SESSION_ID"
}
# Makes the key if there is none and writes ~/.ssh/pai-desktop.conf. Sets KEY / CONF / SELF. No AWS call.
write_ssh_conf() {
  KEY="${SSH_KEY:-$HOME/.ssh/pai-desktop_ed25519}"
  [ -f "$KEY" ] || { mkdir -p "$(dirname "$KEY")"; ssh-keygen -q -t ed25519 -N "" -C "pai-desktop" -f "$KEY" || die "ssh-keygen failed"; }
  CONF="${SSH_CONF:-$HOME/.ssh/pai-desktop.conf}"
  SELF="$(cd "$(dirname "$0")" && pwd)/desktop.sh"
  [ -d "$(dirname "$CONF")" ] || { mkdir -p "$(dirname "$CONF")" && chmod 700 "$(dirname "$CONF")"; }
  cat > "$CONF" <<EOF
# Physical AI GPU desktop over SSM (written by bin/desktop.sh ssh-config; REGION=$REGION). Use: ssh pai-desktop
Host pai-desktop
  HostName pai-desktop
  User ubuntu
  IdentityFile "$KEY"
  IdentitiesOnly yes
  # A new desktop (another instance ID) has a new host key: ssh-proxy sees the ID change and removes the old key.
  StrictHostKeyChecking accept-new
  UserKnownHostsFile ~/.ssh/pai-desktop.known_hosts
  ServerAliveInterval 30
  ProxyCommand env REGION=$(sq "$REGION") SSH_KEY=$(sq "$KEY") $(sq "$SELF") ssh-proxy ubuntu %p
EOF
  chmod 600 "$CONF"
}
# Another listener would get the URL with the token (and keep it in its log)
local_port_busy() {
  local a
  for a in 127.0.0.1 ::1; do (exec 3<>"/dev/tcp/$a/$LOCAL_PORT") 2>/dev/null && return 0; done
  return 1
}
# The token URL never goes into argv. The HTML file is in a visible $HOME directory: snap browsers cannot read /tmp or
# hidden directories.
open_when_forwarded() {   # <url> <pid>
  local i=0 d
  while :; do
    kill -0 "$2" 2>/dev/null || return 0
    (exec 3<>"/dev/tcp/127.0.0.1/$LOCAL_PORT") 2>/dev/null && break
    [ "$i" -lt "${PAI_OPEN_WAIT_S:-60}" ] || return 0
    sleep 1; i=$((i + 1))
  done
  if [ "$(uname -s)" = Darwin ]; then
    printf 'open location "%s"\n' "$1" | osascript - >/dev/null 2>&1
  elif command -v xdg-open >/dev/null 2>&1 && d=$(mktemp -d "$HOME/pai-desktop-open.XXXXXX" 2>/dev/null || mktemp -d); then
    trap "rm -rf '$d'" EXIT HUP TERM   # HUP: the terminal closes
    (umask 077; printf '<!doctype html><meta http-equiv="refresh" content="0;url=%s">\n' "$1" > "$d/dcv.html")
    xdg-open "$d/dcv.html" >/dev/null 2>&1
    sleep "${PAI_OPEN_KEEP_S:-30}"; rm -rf "$d"
  fi
}

# connect's diagnostic (root) when a token desktop has no token. It only reads (tested) and reads no secret.
DESKTOP_DIAG=""
read -r -d '' DESKTOP_DIAG <<'DIAG' || true
set -u
for u in desktop-session.service desktop-session-watcher.service dcvserver.service; do
  a=$(systemctl is-active "$u" 2>/dev/null); f=$(systemctl is-failed "$u" 2>/dev/null)
  n=$(systemctl show -p NRestarts --value "$u" 2>/dev/null); s=$(systemctl show -p ExecMainStatus --value "$u" 2>/dev/null)
  echo "unit $u active=${a:-unknown} failed=${f:-unknown} restarts=${n:-0} status=${s:-0}"
  if [ "${a:-}" != active ] || [ "${n:-0}" != 0 ]; then
    echo "journal $u $(journalctl -u "$u" -n 1 --no-pager -o cat 2>/dev/null | tr -d '\000-\037' | cut -c1-300)"
  fi
done
echo "sessions $(dcv list-sessions 2>&1 | tr -d '\000-\011\013-\037' | tr '\n' ';' | cut -c1-300)"
if [ -f /run/desktop/dcv-token.pending ]; then echo "pending $(head -c 16 /run/desktop/dcv-token.pending | tr -cd '0-9-')"
else echo "pending none"; fi
for f in /opt/desktop/session-ensure.sh /opt/desktop/session-watcher.sh /opt/desktop/lib.sh; do
  [ -f "$f" ] || echo "missing $f"
done
DIAG

# open / logs: bash -s on the desktop, after 5 value lines. One function, so bash reads it all before a command can
# eat stdin. The app arguments go from base64 to argv by NUL: never shell text.
read -r -d '' GUI_REMOTE <<'REMOTE'
gui_main() {
  exec 2>&1
  local A=() w out rc log
  while IFS= read -r -d '' w; do A+=("$w"); done < <(printf '%s' "$GUI_ARGS" | base64 -d)
  command -v pai-gui >/dev/null 2>&1 \
    || { echo "pai-gui: not on the desktop: its tools differ from this checkout: deploy PhysicalAiAutoBase, then $CLI desktop refresh"; return 127; }
  case "$MODE" in
    check) pai-gui check "$GUI_APP" ${A[@]+"${A[@]}"} ;;
    logs) pai-gui logs ${GUI_APP:+"$GUI_APP"} $([ "$GUI_FOLLOW" = 1 ] && echo --follow) ;;
    open)
      out=$(pai-gui "$GUI_APP" ${A[@]+"${A[@]}"}); rc=$?
      printf '%s\n' "$out"
      [ "$rc" = 0 ] || return "$rc"
      log=$(printf '%s\n' "$out" | sed -n 's|^pai-gui: .*, log \(/[A-Za-z0-9._/-]*\.log\)$|\1|p' | tail -n 1)
      [ -n "$log" ] || return 0
      # the follow of the CLI withholds AlpaSim's result lines (R-CONF); desktop ssh would print them
      echo "log: $log (on the desktop, as ubuntu); follow it: $CLI desktop logs --app $GUI_APP --follow"
      [ "$GUI_FOLLOW" = 1 ] || return 0
      echo "following it here (Ctrl-C stops following; $GUI_APP keeps running)"
      pai-gui logs "$GUI_APP" --follow --log "$log" ;;
    *) echo "unknown mode $MODE"; return 1 ;;
  esac
}
gui_main </dev/null
REMOTE
case "$CMD" in
launch)
  # A running desktop: apply only the given limits (PERSIST_APPLY)
  if [ -n "$(running)" ]; then
    RIID=$(running | awk '{print $1}')
    [ -n "$IDLE_GIVEN$HOURS_GIVEN$IDLE_STOP_GIVEN" ] \
      || die "a desktop is already running: $(running) ($CLI desktop connect | stop; $CLI desktop launch --idle-minutes, --hours and --no-idle-stop change its limits)"
    WHAT="$( [ -n "$IDLE_GIVEN" ] && echo " IDLE_MINUTES=$IDLE_GIVEN")$( [ -n "$IDLE_STOP_GIVEN" ] && echo " IDLE_STOP=$IDLE_STOP")$( [ -n "$HOURS_GIVEN" ] && echo " DESKTOP_HOURS=$HOURS_GIVEN (counted from now)")"
    if [ "${DRY_RUN:-0}" = 1 ]; then
      echo "DRY_RUN: would apply$WHAT to the running desktop $RIID (SSM Run Command, as root); the hard limit stays; nothing was changed"
      exit 0
    fi
    echo "applying$WHAT to the running desktop $RIID over SSM …"
    OUT=$(ssm_run "$RIID" "$(printf 'IM=%q\nDH=%q\nIS=%q\nCLI=%q\n' "$IDLE_GIVEN" "$HOURS_GIVEN" "${IDLE_STOP_GIVEN:+$IDLE_STOP}" "$CLI")
$PERSIST_APPLY")
    printf '%s\n' "$OUT" | grep -E '^(applied|FAIL|WARNING)'
    grep -q '^applied' <<<"$OUT" || die "could not apply the new limits to $RIID (see above): it keeps its limits"
    exit 0
  fi
  # Before billing: the HF token and the GPU subnets' network. Not the NGC key: only pai-install cds reads it.
  # DRY_RUN=1 skips the check, because it calls the Lambda.
  DRY=(); [ "${DRY_RUN:-0}" = 1 ] && DRY=(--dry-run)
  [ "${DRY_RUN:-0}" = 1 ] || pai_launch_check "$CLI desktop launch" hf || exit 1
  # Never start one whose first setup failed: it would bill the GPU START_WAIT_MIN minutes for nothing
  P=$(persistent)
  PIID=""; PST=""
  if [ -n "$P" ] && [ "$PERSIST" = 1 ]; then
    while read -r i st; do
      [ -n "$i" ] || continue
      if [ "$(setup_state "$i")" = never ]; then
        echo "note: the persistent desktop $i ($st) never finished its first setup — not starting it"
        echo "      (log: $(desktop_log_uri "$i"); $CLI desktop terminate --iid $i deletes it)"
        continue
      fi
      PIID="$i"; PST="$st"; break
    done <<<"$P"
    [ -n "$PIID" ] || echo "      launching a new persistent desktop instead."
  fi
  if [ -n "$PIID" ]; then
    if [ "${DRY_RUN:-0}" = 1 ]; then
      echo "DRY_RUN: would start the persistent desktop $PIID ($PST, disk kept) and wait for DESKTOP READY; nothing was started"
      exit 0
    fi
    if [ "$PST" = stopping ]; then echo "waiting for $PIID to finish stopping …"; aws ec2 wait instance-stopped --instance-ids "$PIID"; fi
    BEFORE=$(ready_count "$PIID"); BEFORE=${BEFORE:-0}
    start_persistent "$PIID" || die "start-instances $PIID failed"
    remember "$PIID"
    echo "starting the persistent desktop $PIID (disk kept; mounts, guards and the DCV session come back in ~2-5 min)"
    # Settings that the first setup fixes and a start does not change
    KEPT=""
    for v in DCV_SESSION DCV_GL DCV_MAX_RES DCV_IDLE_TIMEOUT DESKTOP_JP_INPUT DCV_VERSION DCV_SHA256 SRC_REGION RUN_TAG; do
      [ -n "${!v:-}" ] && KEPT="$KEPT $v"
    done
    [ -n "$DCV_AUTH_GIVEN" ] && KEPT="$KEPT DCV_AUTH"
    [ -n "$DCV_TTL_GIVEN" ] && KEPT="$KEPT DCV_TOKEN_TTL_MIN"
    [ -z "$KEPT" ] || echo "note: ignored on start (kept from the first setup of $PIID):$KEPT — terminate and relaunch to change them"
    for i in $(seq 1 $(( ${START_WAIT_MIN:-20} * 3 ))); do
      sleep "${POLL_S:-20}"
      if [ "$(ready_count "$PIID")" -gt "$BEFORE" ] 2>/dev/null; then
        show_progress "$(log_tail "$PIID")"; auth_warning "$PIID" "$(ready_line "$PIID")"
        if [ -n "$IDLE_GIVEN$HOURS_GIVEN$IDLE_STOP_GIVEN" ]; then
          echo "applying$( [ -n "$IDLE_GIVEN" ] && echo " IDLE_MINUTES=$IDLE_GIVEN")$( [ -n "$IDLE_STOP_GIVEN" ] && echo " IDLE_STOP=$IDLE_STOP")$( [ -n "$HOURS_GIVEN" ] && echo " DESKTOP_HOURS=$HOURS_GIVEN (counted from now)") to $PIID over SSM …"
          ssm_run "$PIID" "$(printf 'IM=%q\nDH=%q\nIS=%q\nCLI=%q\n' "$IDLE_GIVEN" "$HOURS_GIVEN" "${IDLE_STOP_GIVEN:+$IDLE_STOP}" "$CLI")
$PERSIST_APPLY" | grep -E '^(applied|FAIL|WARNING)' \
            || echo "warning: could not apply the new limits — the desktop keeps the values from its first boot (pai-extend <minutes> moves the hard limit)"
        fi
        echo "ready. next: $CLI desktop connect --region $REGION"; exit 0
      fi
      show_progress "$(log_tail "$PIID")"
      S=$(aws ec2 describe-instances --instance-ids "$PIID" --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null) || S=""
      [ -z "$S" ] || [ "$S" = running ] || [ "$S" = pending ] || instance_gone "$PIID" "$S"   # no answer: a network blip, poll again
    done
    echo; echo "--- $(desktop_log_uri "$PIID") (last 15 lines) ---"
    desktop_log "$PIID" | tail -15
    if [ "${KEEP_ON_FAIL:-0}" = 1 ]; then die "$PIID did not report DESKTOP READY in ${START_WAIT_MIN:-20} min — KEEP_ON_FAIL=1: left running"; fi
    # Stop, never terminate: keep the disk
    stop_desktop "$PIID" \
      || die "$PIID did not report DESKTOP READY in ${START_WAIT_MIN:-20} min and stop-instances failed (see above): it is still running ($CLI desktop stop)"
    die "$PIID did not report DESKTOP READY in ${START_WAIT_MIN:-20} min — stopped it again (KEEP_ON_FAIL=1 keeps it running; $CLI desktop terminate deletes it)"
  fi
  if [ -n "$P" ] && [ "$PERSIST" != 1 ]; then
    echo "note: a persistent desktop exists ($(awk 'NR == 1 {print $1 ", " $2}' <<<"$P")): $CLI desktop launch --persist starts it; $CLI desktop terminate deletes it."
    echo "      launching a new non-persistent desktop (PERSIST=0)."
  fi
  # Also catches an export left in the environment
  [ "$DCV_AUTH" = none ] && echo "WARNING: DCV_AUTH=none: the new desktop takes no DCV token (unset DCV_AUTH for the default token)"
  SECRET_ARN=$(pai_get base ngc-secret-arn) \
    || die "NGC secret ARN not found (/pai-auto/base/ngc-secret-arn: deploy PhysicalAiAutoBase)"
  VPC=$(pai_get base vpc-id) || die "PhysicalAiAutoBase VPC not found in $REGION"
  SUBNET_IDS=$(pai_get base private-subnet-ids) || SUBNET_IDS=""
  SNAZ=$(pai_private_subnets "$VPC" "$SUBNET_IDS")
  OFFER=$(pai_offerings "$TYPES")
  IMG=()
  if [ "${USE_AMI:-1}" = 1 ]; then
    AMI=$(aws ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text 2>/dev/null)
    # Only an AMI of this account, if someone rewrites the parameter
    if [ -n "$AMI" ] && [ "$(aws ec2 describe-images --owners self --image-ids "$AMI" --query 'Images[0].State' --output text 2>/dev/null)" = available ]; then
      IMG=(--image-id "$AMI"); echo "image: $AMI (desktop AMI; USE_AMI=0 starts from the plain DLAMI)"
    fi
  fi
  # The desktop cannot reach origin. One bundle key per launch, so a desktop never unpacks another launch's HEAD.
  RKEY=""
  RKEY_NEW="desktop/repo-$(date -u +%Y%m%dT%H%M%SZ)-$$.bundle"
  if [ "${REPO_BUNDLE:-1}" = 1 ] && [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY_RUN: would upload a bundle of this checkout's HEAD to s3://$BUCKET/desktop/"
  elif [ "${REPO_BUNDLE:-1}" = 1 ] && ROOT=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel 2>/dev/null); then
    # Only the tree of HEAD as one commit, made in a temporary directory: the local repository is not touched
    RB=$(mktemp -d); SHA=$(git -C "$ROOT" rev-parse HEAD)
    mkdir -p "$RB/src"
    if git -C "$ROOT" archive HEAD | tar -x -C "$RB/src" \
       && git -C "$RB/src" init -q && git -C "$RB/src" add -A \
       && git -C "$RB/src" -c user.name=pai-auto-desktop -c user.email=desktop@localhost \
            commit -q -m "snapshot of $SHA" \
       && git -C "$RB/src" bundle create "$RB/repo.bundle" HEAD >/dev/null 2>&1 \
       && aws s3 cp "$RB/repo.bundle" "s3://$BUCKET/$RKEY_NEW" --quiet; then
      RKEY="$RKEY_NEW"; echo "repository: $(git -C "$ROOT" rev-parse --short HEAD) → s3://$BUCKET/$RKEY"
    else
      echo "warning: could not upload the repository bundle — the desktop starts without a checkout"
    fi
    rm -rf "$RB"
  fi
  UD=$(mktemp); trap 'rm -f "$UD"; [ -z "$RKEY" ] || aws s3 rm "s3://$BUCKET/$RKEY" --quiet' EXIT
  {
    echo '#!/bin/bash'
    printf 'B=%q\nSA=%q\nIM=%q\nDH=%q\nIS=%q\n' "$BUCKET" "$SECRET_ARN" "$IDLE_MINUTES" "$DESKTOP_HOURS" "$IDLE_STOP"
    printf 'GL=%q\nDIT=%q\nKOF=%q\nSRCR=%q\nRB=%q\n' "${DCV_GL:-0}" "${DCV_IDLE_TIMEOUT:-120}" "${KEEP_ON_FAIL:-0}" \
      "${SRC_REGION:-$REGION}" "$RKEY"
    printf 'PS=%q\nDS=%q\nDMR=%q\nDV=%q\nDSHA=%q\nJP=%q\n' "$PERSIST" "${DCV_SESSION:-console}" "${DCV_MAX_RES:-3840x2160}" \
      "${DCV_VERSION:-}" "${DCV_SHA256:-}" "${DESKTOP_JP_INPUT:-0}"
    printf 'DA=%q\nDTT=%q\n' "$DCV_AUTH" "$DCV_TOKEN_TTL_MIN"
    cat <<'EOF'
set -uo pipefail
shutdown -h +720   # a safety limit (the setup replaces it with DESKTOP_HOURS)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/code/scripts/desktop_setup.sh" /opt/desktop_setup.sh || { shutdown -h +2; exit 1; }
setsid nohup env BUCKET="$B" SECRET_ARN="$SA" IDLE_MINUTES="$IM" IDLE_STOP="$IS" DESKTOP_HOURS="$DH" AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" \
  DCV_GL="$GL" DCV_IDLE_TIMEOUT="$DIT" KEEP_ON_FAIL="$KOF" SRC_REGION="$SRCR" REPO_KEY="$RB" \
  PERSIST="$PS" DCV_SESSION="$DS" DCV_MAX_RES="$DMR" ${DV:+DCV_VERSION="$DV"} ${DSHA:+DCV_SHA256="$DSHA"} DESKTOP_JP_INPUT="$JP" \
  DCV_AUTH="$DA" DCV_TOKEN_TTL_MIN="$DTT" bash /opt/desktop_setup.sh > /var/log/desktop.launch.log 2>&1 &
EOF
  } > "$UD"
  # All cost-allocation keys, also the stack keys of the launch template (docs/cost-model.md)
  pai_run_tag desktop
  pai_cost_tags "$PROJECT" desktop desktop "$RUN_TAG" "$LT" || die "invalid cost-allocation tag value"
  # PERSIST=1: On-Demand only, because a one-time Spot instance cannot stop
  MARKETS="spot on-demand"; PERSIST_ARGS=()
  if [ "$PERSIST" = 1 ]; then
    MARKETS="on-demand"
    PERSIST_ARGS=(--instance-initiated-shutdown-behavior stop)
    PAI_TAG_ARGS=(--tag-specifications "$(pai_tag_spec instance Persistent=true)" "$(pai_tag_spec volume Persistent=true)")
    echo "PERSIST=1: On-Demand, shutdown = stop (the volume is kept while stopped: $(echo "$ROOT_VOLUME" | ebs_cost_calc))"
  fi
  # DRY_RUN=1: pai_launch_first exits 0 at the first DryRunOperation
  [ "${DRY_RUN:-0}" = 1 ] && echo "DRY_RUN: would launch a desktop ($MARKETS; $TYPES); run-instances --dry-run checks the request:"
  pai_launch_first "$MARKETS" "$TYPES" "$SNAZ" "$OFFER" "$LT" -- \
    ${DRY[@]+"${DRY[@]}"} ${IMG[@]+"${IMG[@]}"} --user-data "file://$UD" ${PERSIST_ARGS[@]+"${PERSIST_ARGS[@]}"} \
    || die "no capacity for: $TYPES. Retry later."
  remember "$IID"
  echo "launched $IID ($t, $market, RunId=$RUN_TAG$( [ "$PERSIST" = 1 ] && echo ", persistent")) — setting up the desktop (~15 min); idle $( [ "$PERSIST" = 1 ] && echo stop || echo shutdown) $( [ "$IDLE_STOP" = 0 ] && echo off || echo "${IDLE_MINUTES} min"), limit ${DESKTOP_HOURS} h"
  # Terminate, so the GPU does not bill until the hard limit. A failed first setup has no data to keep, also if
  # persistent.
  give_up() {
    echo; echo "--- $(desktop_log_uri "$IID") (last 25 lines) ---"
    desktop_log "$IID" | tail -25
    if [ "${KEEP_ON_FAIL:-0}" = 1 ]; then
      die "$1 — KEEP_ON_FAIL=1: $IID keeps running until its hard limit ($CLI desktop stop when done)"
    fi
    terminate_desktop "$IID" \
      || die "$1 — terminate-instances $IID failed (see above): it runs until its hard limit unless you stop it ($CLI desktop stop)"
    die "$1 — terminated $IID (KEEP_ON_FAIL=1 keeps it for debugging)"
  }
  # From the plain DLAMI, setup can take more than 30 minutes (from the desktop AMI, about 2)
  for i in $(seq 1 $(( ${SETUP_WAIT_MIN:-75} * 3 ))); do
    sleep "${POLL_S:-20}"
    L=$(log_tail "$IID"); show_progress "$L"
    [[ "$L" == *"DESKTOP READY"* ]] && { auth_warning "$IID" "$L"; echo "ready. next: $CLI desktop connect --region $REGION"; exit 0; }
    [[ "$L" == *FAIL* ]] && give_up "setup failed"
    S=$(aws ec2 describe-instances --instance-ids "$IID" --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null) || S=""
    [ -z "$S" ] || [ "$S" = running ] || [ "$S" = pending ] || instance_gone "$IID" "$S"   # no answer: a network blip, poll again
  done
  give_up "setup not finished after ${SETUP_WAIT_MIN:-75} min" ;;
connect)
  IID=$(running | awk '{print $1}')
  if [ -z "$IID" ]; then
    P=$(persistent); [ -n "$P" ] && die "the persistent desktop $(awk 'NR == 1 {print $1, "is", $2}' <<<"$P"): $CLI desktop launch --persist --region $REGION starts it"
    die "no desktop running ($CLI desktop launch --region $REGION)"
  fi
  command -v session-manager-plugin >/dev/null || die "install the Session Manager plugin first: https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html"
  # Else the port forward fails and the browser sends the token URL to the server on that port
  local_port_busy && die "localhost:$LOCAL_PORT is already in use (another $CLI desktop connect, or a local server: lsof -nP -iTCP:$LOCAL_PORT -sTCP:LISTEN) — stop it or pick a free port (--local-port <port>)"
  RL=$(ready_line "$IID")
  [ -n "$RL" ] || echo "warning: setup not finished yet — $(log_tail "$IID")"
  echo "desktop $IID$(is_persistent "$IID" && echo " (persistent: $CLI desktop stop keeps the disk)")"
  # Read with the operator's credentials (the desktop's role cannot). The value stays in a shell variable, never in argv
  # or the environment.
  read_token() {
    TOK=$(aws ssm get-parameter --name "$(secret_param "$IID" dcv-token)" --with-decryption \
      --query Parameter.Value --output text 2>/dev/null) || TOK=""
    [[ "$TOK" =~ ^[A-Za-z0-9_-]{32,}$ ]] || TOK=""
  }
  read_token
  # No token yet: wait once, because the desktop retries every minute
  case "$(ready_auth "$RL")" in
    token|pending)
      if [ -z "$TOK" ]; then
        echo "  no DCV token in SSM yet: waiting ${TOKEN_WAIT_S:-30} s for the desktop's next try …"
        sleep "${TOKEN_WAIT_S:-30}"
        read_token
      fi ;;
  esac
  URL=$(dcv_url https "$TOK")
  echo "  browser:        $URL   (self-signed certificate — accept it in the browser)"
  echo "  native client:  $(dcv_url dcv "$TOK")     (Amazon DCV client)"
  echo "  native client: protocol Automatic or WebSocket (QUIC can't cross the SSM port forward)"
  if [ -n "$TOK" ]; then
    echo "  the DCV token is this launch's; the desktop replaces it a few minutes after its first use (DCV_TOKEN_TTL_MIN):"
    echo "  to reconnect later, run $CLI desktop connect again. Keep the URL to yourself (it stays in the browser history)"
  else
    case "$(ready_auth "$RL")" in
      none) echo "  no DCV token for $IID: a DCV_AUTH=none desktop (no DCV login: anything on THIS computer that can open"
            echo "  localhost:$LOCAL_PORT gets the desktop as ubuntu, so use a single-user machine)" ;;
      old) echo "  no DCV token for $IID: $(auth_warning "$IID" "$RL")" ;;
      "") echo "  no DCV token for $IID yet: its setup has not finished (run $CLI desktop connect again once it has)" ;;
      *) echo "  no DCV token for $IID in SSM yet: the desktop retries every minute; checking its session and services (one"
         echo "  read-only SSM Run Command: systemctl and dcv list-sessions; it changes nothing and reads no secret) …"
         D=$(ssm_run "$IID" "$DESKTOP_DIAG" 2>&1) || D="$D"$'\n'"diag-failed"
         printf '%s\n' "$D" | desktop_diag_fix | term_safe | sed 's/^/  /' ;;
    esac
  fi
  echo "  access is this SSM port forward (your IAM ssm:StartSession); stop it (Ctrl-C) when you are done. File transfer: upload into ~/Transfers"
  echo "  DCV accepts only localhost origins: pages of other sites open in your browser cannot take the session"
  echo "  in the desktop: the Physical AI menu / desktop icons, or a terminal: alpasim-drive, nurec-view, pai-status, pai-run"
  if [ "${OPEN:-1}" != 0 ]; then
    open_when_forwarded "$URL" "$$" >/dev/null 2>&1 &   # $$ = the aws process after exec
    echo "  the browser opens the URL once this forward is up (OPEN=0 only prints it)"
  fi
  echo "port forwarding until Ctrl-C …"
  exec aws ssm start-session --target "$IID" --document-name AWS-StartPortForwardingSession \
    --parameters "{\"portNumber\":[\"8443\"],\"localPortNumber\":[\"$LOCAL_PORT\"]}" ;;
app)
  # The operator's IAM: ssm:SendCommand (instance + AWS-RunShellScript), ssm:GetCommandInvocation, ssm:StartSession
  # (instance + AWS-StartPortForwardingSession)
  IID=$(running | awk '{print $1}')
  if [ -z "$IID" ]; then
    P=$(persistent); [ -n "$P" ] && die "the persistent desktop $(awk 'NR == 1 {print $1, "is", $2}' <<<"$P"): $CLI desktop launch --persist --region $REGION starts it"
    die "no desktop running ($CLI desktop launch --region $REGION)"
  fi
  command -v session-manager-plugin >/dev/null || die "install the Session Manager plugin first: https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html"
  LOCAL_PORT="$FWD_PORT"
  local_port_busy && die "127.0.0.1:$FWD_PORT is already in use (FWD_PORT): pick another"
  if [ "$APP" = cds ]; then FIRST="pai-cds up waits for the API and its embedding model, which can take minutes"
  else FIRST="the first use installs it, which takes minutes"; fi
  echo "desktop $IID: starting $APP${FILE:+ on $FILE} on its 127.0.0.1:$APP_PORT unless it already runs (SSM Run Command; $FIRST, and its output appears when it is done) …"
  OUT=$(ssm_run "$IID" "$(printf 'APP=%q\nFILE=%q\nPORT=%q\nWAIT_S=%q\n' "$APP" "$FILE" "$APP_PORT" "$APP_WAIT_S")
$APP_START"); RC=$?
  printf '%s\n' "$OUT" | grep -v '^[[:space:]]*$'
  [ "$RC" = 0 ] || die "$APP did not start on $IID (see above)"
  # The idle stop's rule (desktop_busy in scripts/desktop/lib.sh), one line each: the UI's narrow panel cuts sentences
  if [ "$APP" = cds ]; then
    echo "  CDS keeps no connection open between requests, so an open tab does not hold off the idle stop: without a DCV connection the desktop stops after IDLE_MINUTES (pai-keepalive <minutes> on the desktop holds it; DESKTOP_HOURS still applies)"
  else
    echo "  while a browser tab shows the app the desktop counts as busy (idle stop waits; DESKTOP_HOURS still applies); with no tab open it stops after IDLE_MINUTES without a DCV connection"
  fi
  echo "port forwarding 127.0.0.1:$FWD_PORT → $IID 127.0.0.1:$APP_PORT until Ctrl-C …"
  exec aws ssm start-session --target "$IID" --document-name AWS-StartPortForwardingSession \
    --parameters "{\"portNumber\":[\"$APP_PORT\"],\"localPortNumber\":[\"$FWD_PORT\"]}" ;;
refresh)
  # IAM: the plan needs s3:GetObject on scripts/ and that of ssh; the copy that of app
  IID=$(running | awk '{print $1}')
  if [ -z "$IID" ]; then
    P=$(persistent); [ -n "$P" ] && die "the persistent desktop $(awk 'NR == 1 {print $1, "is", $2}' <<<"$P"): $CLI desktop launch --persist --region $REGION starts it"
    die "no desktop running ($CLI desktop launch --region $REGION)"
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    refresh_plan "$IID"
    echo "DRY_RUN: nothing was copied"; exit 0
  fi
  echo "desktop $IID: copying the tools that differ from s3://$BUCKET/code/scripts/ (SSM Run Command, as root) …"
  OUT=$(ssm_run "$IID" "$(printf 'BUCKET=%q\nCLI=%q\n' "$BUCKET" "$CLI")
$REFRESH"); RC=$?
  printf '%s\n' "$OUT" | grep -v '^[[:space:]]*$'
  [ "$RC" = 0 ] || die "refresh did not finish on $IID (see above)" ;;
password)
  # The desktop's role cannot read it. The value goes only into a shell variable and the clipboard tool's stdin, never
  # into argv.
  IID=$(running | awk '{print $1}')
  [ -n "$IID" ] || die "no desktop running in $REGION ($CLI desktop launch --region $REGION)"
  KEY=password
  [ "${CVAT:-0}" = 1 ] && KEY=cvat-password
  PW=$(aws ssm get-parameter --name "$(secret_param "$IID" "$KEY")" --with-decryption \
    --query Parameter.Value --output text 2>/dev/null) || PW=""
  if [ -z "$PW" ] || [ "$PW" = None ]; then
    [ "$KEY" = password ] || die "no CVAT password for $IID: run pai-cvat up on the desktop first"
    die "no password for $IID yet (setup still running? the desktop log names why: $CLI desktop status)"
  fi
  # The format of desktop_secret (scripts/desktop/lib.sh), also the CVAT password's. Any desktop's role can overwrite
  # …/<key>: no control character may reach the terminal or the clipboard.
  A='[abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789]'; RE="^$A{6}(-$A{6}){3}$"
  [[ "$PW" =~ $RE ]] || die "the stored password for $IID is not in the desktop's format (another desktop can overwrite it): not shown or copied"
  if [ "${SHOW:-0}" = 1 ]; then printf '%s\n' "$PW"; exit 0; fi
  if command -v pbcopy >/dev/null 2>&1; then clip_copy() { pbcopy; }; clip_read() { pbpaste; }
  elif [ -n "${WAYLAND_DISPLAY:-}" ] && command -v wl-copy >/dev/null 2>&1; then clip_copy() { wl-copy; }; clip_read() { wl-paste -n; }
  elif command -v xclip >/dev/null 2>&1; then clip_copy() { xclip -selection clipboard; }; clip_read() { xclip -selection clipboard -o; }
  elif command -v xsel >/dev/null 2>&1; then clip_copy() { xsel --clipboard --input; }; clip_read() { xsel --clipboard --output; }
  else die "no clipboard tool (pbcopy, wl-copy, xclip, xsel): SHOW=1 prints the password"; fi
  CLEAR_S="${PAI_PASSWORD_CLEAR_S:-60}"; [[ "$CLEAR_S" =~ ^[0-9]{1,5}$ ]] || CLEAR_S=60
  printf '%s' "$PW" | clip_copy || die "could not copy to the clipboard (SHOW=1 prints the password)"
  # Clear only if the clipboard still holds this password
  ( trap '' HUP; sleep "$CLEAR_S"; [ "$(clip_read 2>/dev/null)" = "$PW" ] && printf '' | clip_copy ) </dev/null >/dev/null 2>&1 &
  if [ "$KEY" = password ]; then
    echo "password of ubuntu on $IID (this launch) copied to the clipboard for ${CLEAR_S} s: paste it into the sudo /"
    echo "polkit / app prompt in the desktop. Inside the desktop: pai-password or the \"Copy sudo password\" icon."
  else
    echo "CVAT password of pai-admin on $IID (this launch) copied to the clipboard for ${CLEAR_S} s: paste it into the"
    echo "CVAT login in the desktop's browser (http://localhost:8080). Inside the desktop: pai-cvat password."
  fi
  exit 0 ;;
ssh-config)
  # EC2 Instance Connect puts the key on the desktop for 60 s per connection. IAM: ssm:StartSession
  # (AWS-StartSSHSession) and ec2-instance-connect:SendSSHPublicKey (condition ec2:osuser=ubuntu).
  write_ssh_conf
  echo "wrote $CONF (key $KEY.pub). Add this line near the top of ~/.ssh/config once:"
  echo "  Include $CONF"
  echo "then: ssh pai-desktop   (VS Code: Remote-SSH → pai-desktop; or $CLI desktop ssh without the Include). Needs"
  echo "ec2-instance-connect:SendSSHPublicKey and ssm:StartSession (document AWS-StartSSHSession) on the desktop instance"
  echo "for your IAM identity." ;;
ssh)
  command -v session-manager-plugin >/dev/null 2>&1 \
    || die "session-manager-plugin not found (SSM needs it: https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)"
  IID=$(running | awk '{print $1}'); [ -n "$IID" ] || die "no desktop running in $REGION ($CLI desktop launch)"
  write_ssh_conf
  echo "ssh ubuntu@$IID over SSM (no inbound port)" >&2
  shift
  exec ssh -F "$CONF" pai-desktop "$@" ;;
open|logs)
  # The only remote command is bash -s: 5 checked value lines, then the fixed GUI_REMOTE
  command -v session-manager-plugin >/dev/null 2>&1 \
    || die "session-manager-plugin not found (SSM needs it: https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)"
  IID=$(running | awk '{print $1}'); [ -n "$IID" ] || die "no desktop running in $REGION ($CLI desktop launch)"
  write_ssh_conf
  MODE="$CMD"; [ "$CMD" = open ] && [ "${DRY_RUN:-0}" = 1 ] && MODE=check
  echo "ssh ubuntu@$IID over SSM (no inbound port): pai-gui ${MODE/open/start} ${GUI_APP:-(newest)}" >&2
  { printf 'MODE=%s\nGUI_APP=%s\nGUI_ARGS=%s\nGUI_FOLLOW=%s\nCLI=%s\n' "$MODE" "$GUI_APP" "$GUI_ARGS" "$GUI_FOLLOW" "$CLI"
    printf '%s\n' "$GUI_REMOTE"; } | ssh -F "$CONF" pai-desktop -- bash -s ;;
ssh-proxy)
  # The config passes the fixed user ubuntu, not %r: ssh puts %r unquoted into the ProxyCommand's sh -c text, so a user
  # name from a URL could run commands here.
  OS_USER="${2:-ubuntu}"; PORT="${3:-22}"; KEY="${SSH_KEY:-$HOME/.ssh/pai-desktop_ed25519}"
  [[ "$OS_USER" =~ ^[a-z_][a-z0-9_-]*$ && "$PORT" =~ ^[0-9]{1,5}$ ]] || die "ssh-proxy: bad user or port"
  IID=$(running | awk '{print $1}'); [ -n "$IID" ] || die "no desktop running in $REGION ($CLI desktop launch)"
  # A new instance drops the old key (accept-new: IAM picks the target over SSM). The same instance keeps it, so ssh
  # stops if the key changes.
  KH="${PAI_KNOWN_HOSTS:-$HOME/.ssh/pai-desktop.known_hosts}"
  if [ "$(cat "$KH.instance" 2>/dev/null)" != "$IID" ]; then
    [ -f "$KH" ] && ssh-keygen -R pai-desktop -f "$KH" >/dev/null 2>&1
    mkdir -p "$(dirname "$KH")" && echo "$IID" > "$KH.instance"
  fi
  aws ec2-instance-connect send-ssh-public-key --instance-id "$IID" --instance-os-user "$OS_USER" \
    --ssh-public-key "file://$KEY.pub" >/dev/null || die "ec2-instance-connect send-ssh-public-key failed"
  exec aws ssm start-session --target "$IID" --document-name AWS-StartSSHSession --parameters "portNumber=$PORT" ;;
image)
  IID=$(running | awk '{print $1}'); [ -n "$IID" ] || die "no desktop running in $REGION ($CLI desktop launch first)"
  [[ "$(log_tail "$IID")" == *"DESKTOP READY"* ]] || die "desktop $IID has not finished its setup"
  # On a persistent desktop the clean step deletes data that its disk keeps; the restore brings back only units and
  # mounts.
  if is_persistent "$IID" && { [ "${CONFIRM:-0}" != 1 ] || [ "${DRY_RUN:-0}" = 1 ]; }; then
    echo "$IID is a persistent desktop. $CLI desktop image cleans it before imaging and these are deleted from its disk"
    echo "(they do not come back after stop / start; the units and S3 Files mounts are restored):"
    echo "  - NGC (nvcr.io) images other than nvidia/cuda, and images built on them, NVIDIA dcgm-exporter images, ECR images,"
    echo "    BuildKit builders and caches"
    echo "  - Hugging Face caches and tokens (ubuntu, root), ~/own-usdz, ~/.cache/pai-usdz, ~/pai-fiftyone, ~/pai-mcap,"
    echo "    ~/alpasim-scene-edit, ~/.cache/pai-scene-edit, downloaded files under ~/alpasim/data, the CATK weights"
    echo "    (Git LFS, back to their pointers) and ~/alpasim/.git/lfs"
    echo "  - docker registry logins, shell history, /var/crash, the Isaac Sim EULA acceptance, /var/lib/pai-cache"
    echo "  - the desktop CDS: its containers, its volumes (the index) and the images it built, ~/pai-cds (clip copies),"
    echo "    ~/src/cosmos-dataset-search, ~/.cache/cosmos-embed1 and its licence acknowledgement"
    echo "  - the desktop CVAT: its containers and volumes (its database, uploaded point clouds and labels), ~/pai-cvat"
    echo "  - personal state: ~/.mozilla and ~/.config/mozilla (browser), ~/.fiftyone (FiftyOne datasets), ~/Transfers uploads,"
    echo "    ~/.aws, ~/.ssh, ~/.gitconfig, git / gh / GnuPG / keyring credentials, ~/.config/Code, ~/.vscode-server,"
    echo "    Claude Code history (not settings.json), Kiro CLI data, ~/.cache/huggingface/stored_tokens, the Trash,"
    echo "    IPython / Jupyter / vim / less history (root's too), .env* and cdk.context.json in each folder directly"
    echo "    under the home folder (the repository checkout under any name)"
    if [ "${DRY_RUN:-0}" != 1 ]; then
      echo "$CLI desktop pull keeps only the repository workspace. Re-run with CONFIRM=1 to clean and image $IID,"
      echo "or image a non-persistent desktop instead ($CLI desktop launch, then $CLI desktop image)."
      exit 1
    fi
  fi
  # The plan runs no check either: an SSM Run Command is also a write
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY_RUN: would check, clean and image $IID (no reboot), restore it and keep the newest ${KEEP:-2} desktop AMIs; nothing was changed"
    exit 0
  fi
  NAME="pai-auto-desktop-$(date -u +%Y%m%d-%H%M)"
  # Runs also after a failure or an interruption. The new ubuntu password goes only to SSM and the pai-password copy.
  RESTORE='
set -u
R="${PAI_IMAGE_ROOT:-}"   # for tests (tests/test_desktop_tools.py; empty in real use = /)
for u in desktop-cleanup.service desktop-session.service desktop-session-watcher.service desktop-guard.timer \
         desktop-xorg.service; do
  systemctl enable "$u" >/dev/null 2>&1
done
pw=locked; disp="unchanged"
# Put back the default target and the gdm3 state that the clean step recorded (if the clean step did not get that
# far, there is no record and nothing changes). A virtual-session desktop (display manager masked,
# multi-user.target) stays as it is.
f="$R/run/desktop/image-display"
if [ -r "$f" ]; then
  t=$(sed -n "s/^default_target=//p" "$f"); g=$(sed -n "s/^gdm3=//p" "$f")
  [ -z "$t" ] || systemctl set-default "$t" >/dev/null 2>&1
  [ "$g" != enabled ] || systemctl enable gdm3 >/dev/null 2>&1
  rm -f "$f"; disp="${t:-default target unchanged}, gdm3 ${g:-not installed}"
fi
# If the clean step deleted the DCV TLS certificate, restart dcvserver so it makes a new one (the DCV session closes
# and the watcher makes it again; the client reconnects with desktop connect).
cert="unchanged"
if [ -e "$R/run/desktop/image-dcv-cert" ]; then
  if systemctl restart dcvserver >/dev/null 2>&1; then cert="new"; else cert="not regenerated (systemctl restart dcvserver failed)"; fi
  rm -f "$R/run/desktop/image-dcv-cert"
fi
. "$R/opt/desktop/lib.sh" && desktop_env_ok && { desktop_mount_cache >/dev/null; desktop_mount_runs >/dev/null
  desktop_issue_password >/dev/null 2>&1 && pw="new ($CLI desktop password)"; }
echo "restored: $(mountpoint -q /mnt/cache && echo cache) $(mountpoint -q /mnt/runs && echo runs); ubuntu password: $pw; boot: $disp; DCV certificate: $cert"'
  echo "0/4 checking $IID over SSM (DCV, VS Code, Firefox, Docker, NVIDIA driver for every installed kernel)"
  ssm_run "$IID" "$IMAGE_CHECK" || die "image check failed on $IID — nothing was cleaned or imaged (fix the FAIL lines above)"
  restore() {
    trap - EXIT INT TERM
    ssm_run "$IID" "$RESTORE" \
      || echo "warning: restore on $IID failed — run $CLI desktop stop and $CLI desktop launch again if the session misbehaves"
  }
  trap 'restore' EXIT
  trap 'restore; exit 130' INT TERM
  echo "1/4 cleaning $IID over SSM (NGC images, model weights / scenes, registry logins, tokens, browser / FiftyOne / editor state, uploads, crash dumps; lock the ubuntu password; unmount S3 Files)"
  # create-image --no-reboot takes the live disk: an app opened after the clean step goes into the image
  echo "    do not open Firefox, VS Code, FiftyOne, Claude Code or Kiro CLI on the desktop until 3/4: the snapshot is taken live"
  # Do not bake NGC images (but nvidia/cuda), model weights or dataset scenes, also not into a private AMI (the licence
  # notes of THIRD_PARTY_LICENSES.md). Keep no secrets either. The code is IMAGE_CLEAN (above).
  ssm_run "$IID" "$IMAGE_CLEAN" || die "cleanup failed on $IID (nothing was imaged; the desktop is restored)"
  # The locked password's parameter: the restore puts a new one
  aws ssm delete-parameter --name "$(secret_param "$IID" password)" >/dev/null 2>&1
  echo "2/4 creating $NAME (no reboot; your session keeps running)"
  # RunId = the AMI name (bin/lib/cost-tags.sh)
  pai_cost_tags "$PROJECT" desktop desktop-image "$NAME" "$LT" >/dev/null || die "invalid cost-allocation tag value"
  AMI=$(aws ec2 create-image --instance-id "$IID" --name "$NAME" --no-reboot \
    --description "Physical AI GPU desktop (DCV, AlpaSim, alpasim-base) from $IID" \
    --tag-specifications "$(pai_tag_spec image "Name=$NAME")" "$(pai_tag_spec snapshot "Name=$NAME")" \
    --query ImageId --output text) || die "create-image failed"
  echo "3/4 restoring $IID (units, boot target and GDM, S3 Files mounts) — the snapshot is already point-in-time"
  restore
  echo "4/4 waiting for $AMI to become available (snapshot of the used blocks, typically 10–30 min) …"
  aws ec2 wait image-available --image-ids "$AMI" || die "$AMI did not become available (check the EC2 console)"
  aws ssm put-parameter --name "$AMI_PARAM" --type String --overwrite --value "$AMI" >/dev/null
  echo "desktop AMI: $AMI (stored in $AMI_PARAM; $CLI desktop launch now starts from it)"
  # Keep the newest KEEP AMIs and their snapshots
  aws ec2 describe-images --owners self --filters "Name=name,Values=pai-auto-desktop-*" \
    --query 'sort_by(Images,&CreationDate)[].[ImageId,join(`,`,BlockDeviceMappings[].Ebs.SnapshotId)]' --output text \
    | awk -v k="${KEEP:-2}" '{l[NR] = $0} END {for (i = 1; i <= NR - k; i++) print l[i]}' | while read -r old snaps; do
        [ "$old" = "$AMI" ] && continue
        aws ec2 deregister-image --image-id "$old" && echo "deregistered $old"
        for sn in ${snaps//,/ }; do aws ec2 delete-snapshot --snapshot-id "$sn" && echo "  deleted $sn"; done
      done ;;
status)
  IID=$(running); P=$(persistent)
  [ -n "$IID" ] || [ -n "$P" ] || { echo "no desktop in $REGION"; exit 0; }
  for i in $IID; do
    echo "$i running $(aws ec2 describe-instances --instance-ids "$i" --query 'Reservations[0].Instances[0].[InstanceType,InstanceLifecycle,LaunchTime]' --output text)$(is_persistent "$i" && echo " persistent")"
    log_tail "$i" 3
    # The watcher's limits line of the newest start
    L=$(desktop_log "$i" | sed -n 's/^\[PHASE [^]]*\] limits: //p' | tail -1)
    [ -z "$L" ] || echo "  $L"
  done
  while read -r i st; do
    [ -n "$i" ] || continue
    [ "$st" = running ] || [ "$st" = pending ] || echo "$i $st persistent — $CLI desktop launch --persist starts it; $CLI desktop terminate deletes it"
    echo "  EBS: $(ebs_cost "$i")"
  done <<<"$P" ;;
stop)
  IID=$(running); [ -n "$IID" ] || { echo "no desktop running in $REGION"; exit 0; }
  if [ "${DRY_RUN:-0}" = 1 ]; then
    for i in $IID; do
      if is_persistent "$i"; then echo "DRY_RUN: would stop $i (persistent: its disk is kept)"
      else echo "DRY_RUN: would terminate $i (not persistent: its disk goes with it)"; fi
    done
    exit 0
  fi
  # The desktop saves the workspace during the OS shutdown (desktop-cleanup.service, up to 5 min): wait for it
  W_STOP=""; W_TERM=""; FAILED=""
  for i in $IID; do
    if is_persistent "$i"; then
      if stop_desktop "$i"; then W_STOP="$W_STOP $i"; echo "$i: stopping (persistent; disk kept — $CLI desktop launch --persist starts it again)"
      else FAILED="$FAILED $i"; fi
    elif terminate_desktop "$i"; then W_TERM="$W_TERM $i"
    else FAILED="$FAILED $i"; fi
  done
  [ -z "$FAILED" ] || echo "ERROR: EC2 refused to stop$FAILED (see above): still running, its token and password kept" >&2
  [ -n "$W_STOP$W_TERM" ] || exit 1
  if [ "${NO_WAIT:-0}" = 1 ]; then
    echo "the workspace is saved while the desktop shuts down (up to ~5 min): run $CLI desktop pull after it has stopped"
    [ -z "$FAILED" ]; exit
  fi
  echo "waiting for the shutdown to finish (the workspace is saved on the way down; NO_WAIT=1 skips this) …"
  OK=1
  # shellcheck disable=SC2086
  [ -z "$W_STOP" ] || aws ec2 wait instance-stopped --instance-ids $W_STOP || OK=0
  # shellcheck disable=SC2086
  [ -z "$W_TERM" ] || aws ec2 wait instance-terminated --instance-ids $W_TERM || OK=0
  if [ "$OK" = 1 ]; then
    for i in $IID; do echo "$i: workspace saved on shutdown: $CLI desktop pull --iid $i"; done
  else
    echo "warning: gave up waiting for the shutdown — check $CLI desktop status, then $CLI desktop pull --iid <id> once it has stopped"
  fi
  [ -z "$FAILED" ] ;;
terminate)
  # Default: only the persistent desktops (desktop stop ends the others)
  P=$(persistent)
  if [ -n "${IID:-}" ]; then
    [[ "$IID" =~ ^i-[0-9a-f]+$ ]] || die "IID must be an instance ID (i-…)"
    is_persistent "$IID" || running | tr '\t' '\n' | grep -qx "$IID" || die "$IID is not a desktop of this launch template in $REGION"
    ALL="$IID"
  else
    ALL=$(awk '{print $1}' <<<"$P" | grep . | sort -u)
    R=$(for i in $(running); do is_persistent "$i" || echo "$i"; done)
    [ -z "$R" ] || echo "not touched (non-persistent, running): $(echo $R) — $CLI desktop stop ends it (--iid <id> to terminate it here)"
  fi
  [ -n "$ALL" ] || { echo "no persistent desktop in $REGION"; exit 0; }
  if [ "${CONFIRM:-0}" != 1 ]; then
    echo "would terminate (and delete the root volume of): $(echo $ALL)"
    for i in $ALL; do is_persistent "$i" && echo "  $i: persistent, $(ebs_cost "$i")" || echo "  $i: non-persistent"; done
    echo "re-run with CONFIRM=1 (pull the workspace first: $CLI desktop pull --iid <id>)"
    exit 0
  fi
  # shellcheck disable=SC2086
  terminate_desktop $ALL || die "terminate-instances failed (see above): nothing was terminated, the secrets are kept"
  echo "terminated: $(echo $ALL) (root volumes are DeleteOnTermination=true in the launch template)" ;;
pull)
  # Without IID: the desktop of LAST_FILE, else the only one with saved work, else the list and a stop
  IID="${IID:-}"
  [ -z "$IID" ] || [[ "$IID" =~ ^i-[0-9a-f]+$ ]] || die "IID must be an instance ID (i-…)"
  cands() {   # <prefix> <key filter (JMESPath)> → "<LastModified> <Key>" (newest first)
    aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$1" \
      --query "Contents[?$2].[LastModified,Key]" --output text 2>/dev/null | grep -v '^None$' | sort -r
  }
  F="ends_with(Key, \`/status.txt\`)"
  # Only the exact key form counts: a desktop can write nested keys such as …:<own-id>/x:<other-id>/status.txt. The
  # split is on the tab, so a key with spaces is checked whole.
  ALLC=$(cands desktop/workspace/ "$F${IID:+ && contains(Key, \`:$IID/\`)}" \
    | awk -F '\t' 'NF <= 2 && $NF ~ /^desktop\/workspace\/[A-Z0-9]+:i-[0-9a-f]+\/status\.txt$/ {
             k = $NF; i = k; sub(/\/status\.txt$/, "", i); sub(/.*:/, "", i); print i, k}' \
    | awk 'NF == 2 && $1 ~ /^i-[0-9a-f]+$/ && !seen[$1]++')
  if [ -z "$IID" ]; then
    MINE=$(cat "$LAST_FILE" 2>/dev/null)
    if [[ "$MINE" =~ ^i-[0-9a-f]+$ ]] && awk -v i="$MINE" '$1 == i {f = 1} END {exit !f}' <<<"$ALLC"; then
      IID="$MINE"; echo "your last desktop in $REGION: $IID ($LAST_FILE)"
    elif [ "$(grep -c . <<<"$ALLC")" -gt 1 ]; then
      echo "saved workspaces in s3://$BUCKET (newest first; the bucket is shared by every desktop of the account):"
      awk '{print "  " $1}' <<<"$ALLC" | head -20
      die "more than one desktop has a saved workspace and none was launched from here: $CLI desktop pull --iid <instance-id>"
    fi
  fi
  K=$(awk -v i="$IID" 'NF == 2 && (i == "" || $1 == i) {print $2; exit}' <<<"$ALLC")
  [ -n "$K" ] || die "no saved workspace found under s3://$BUCKET/desktop/workspace/${IID:+ for $IID} (IID=<instance-id>)"
  SRC="${K%/status.txt}"; IID=$(awk -v k="$K" '$2 == k {print $1; exit}' <<<"$ALLC")
  DST="${DEST:-./desktop-workspace/$IID}"
  # No file of an earlier pull mixes in. Only top-level names: a nested key must not land in DEST's folders (DEST can
  # be a checkout).
  INC=(--exclude '*'); for f in $WORKSPACE_FILES; do INC+=(--include "$f"); done
  mkdir -p "$DST" && for f in $WORKSPACE_FILES; do rm -f "$DST/$f"; done \
    && aws s3 cp --recursive --quiet "s3://$BUCKET/$SRC/" "$DST/" "${INC[@]}" \
    || die "cannot download s3://$BUCKET/$SRC/"
  # An empty file = not in this save: the desktop cannot delete
  for f in $WORKSPACE_FILES; do [ "$f" = status.txt ] || [ -s "$DST/$f" ] || rm -f "$DST/$f"; done
  echo "workspace of $IID → $DST"
  # The desktop wrote this text
  head -20 "$DST/status.txt" 2>/dev/null | term_safe
  [ -f "$DST/repo.bundle" ] && echo "restore: git clone $DST/repo.bundle <dir> (or git fetch $DST/repo.bundle 'refs/heads/*:refs/remotes/desktop/*')"
  [ -f "$DST/worktree.diff" ] && echo "         uncommitted changes: git apply --binary $DST/worktree.diff"
  [ -f "$DST/untracked.tgz" ] && echo "         untracked files: tar xzf $DST/untracked.tgz (review it first: tar tzf)"
  true ;;
*) die "$USAGE" ;;
esac
