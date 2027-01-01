#!/bin/bash
# =============================================================================
# run_nurec_serve.sh: the NuRec render service (launch nurec-serve; docs/nurec-alpasim-extras.md,
# docs/design/byo-models.md D15)
#
# Serves operator-data scenes with AlpaSim's renderer on 127.0.0.1 of the instance only, for an SSM port forward with
#   the operator's IAM credentials. The renderer gets its scenes read-only, no IMDS and no secret. It keeps no render.
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
NUREC_RUN="${NUREC_RUN:-}" NUREC_RUNS="${NUREC_RUNS:-}"
IDLE_MINUTES="${IDLE_MINUTES:-30}" HOURS="${HOURS:-}"
RUN_ID="${RUN_ID:-}"
# = stacks/sfn_runner/stages.py NUREC_SERVE_PORT, NUREC_SERVE_MAX_SCENES, NUREC_SERVE_IDLE_RANGE (a test compares them)
PORT=50051 MAX_SCENES=4 IDLE_LO=5 IDLE_HI=240
READY_MIN=20   # minutes to listen after the start
CNAME=pai-nurec-serve
# the NVMe instance store, else /opt
W="${PAI_SCRATCH:-/opt}/nurec-serve"
TOOLS=$W/tools SCENES=$W/scenes
mkdir -p "$W" "$TOOLS/nurec_serve" "$TOOLS/lineage"
LOG=$W/nurec-serve.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard, 10 minutes before the user data's shutdown -h +N ([stages.nurec-serve] guard_min of pai.toml)
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch nurec-serve)"; sudo shutdown -h +2; exit 1; }
GUARD_MIN=$(( UD_GUARD_MIN - 10 ))
sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true
GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch nurec-serve)"; sudo shutdown -h +2; exit 1; }
# The only folder its role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts nurec-serve "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/ scenes=${NUREC_RUN}${NUREC_RUNS} idle_minutes=$IDLE_MINUTES hours=${HOURS:-guard}"
# run.json (scripts/lineage/run_manifest.sh; optional)
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin nurec-serve "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/nurec-serve.log" --quiet || true; }
fail() { phase "FAIL: $*"; exit 1; }
( while sleep 60; do aws s3 cp "$LOG" "$S3/nurec-serve.log" --quiet; done ) &
LOOP_PID=$!
# The renderer first (then no client reaches the port), then run.json, the logs and the shutdown
renderer_stop() {
  sudo docker logs "$CNAME" > "$W/renderer.log" 2>&1 && aws s3 cp "$W/renderer.log" "$S3/renderer.log" --quiet
  sudo docker rm -f "$CNAME" >/dev/null 2>&1 || true
}
trap 'RC_EXIT=$?; kill $LOOP_PID 2>/dev/null; renderer_stop; phase "EXIT trap: syncing logs"; run_manifest_finish "$RC_EXIT"; aws s3 cp "$LOG" "$S3/nurec-serve.log" --quiet; sudo shutdown -h +2' EXIT
# The pins, generated from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
# NuRec 26.10 needs NVIDIA driver R580 or later (NuRec's skills/nurec/SKILL.md): stop before the scenes and the pull
NV_DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
[ -n "$NV_DRV" ] || NV_DRV=$(grep -oE '[0-9]{3}\.[0-9]+(\.[0-9]+)?' /proc/driver/nvidia/version 2>/dev/null | head -1)
[[ "${NV_DRV%%.*}" =~ ^[0-9]+$ ]] && [ "${NV_DRV%%.*}" -ge 580 ] \
  || fail "NVIDIA driver '${NV_DRV:-none}' is below R580, which NuRec needs: redeploy the stack of the launch template for the current DLAMI"

# After the trap (a bad value still shuts down), with the rules of stacks/sfn_runner/stages.py
[ -n "$NUREC_RUN" ] && [ -n "$NUREC_RUNS" ] && fail "set only one of NUREC_RUN, NUREC_RUNS"
RUNS="$NUREC_RUN"; [ -n "$NUREC_RUNS" ] && RUNS="${NUREC_RUNS//,/ }"
[ -n "$RUNS" ] || fail "NUREC_RUN=<nurec run ID> or NUREC_RUNS=<run ID>,<run ID> is required"
N_SCENES=0
for r in $RUNS; do
  [[ "$r" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || fail "NUREC_RUN / NUREC_RUNS: '$r' is not a run ID"
  N_SCENES=$(( N_SCENES + 1 ))
done
[ "$N_SCENES" -le "$MAX_SCENES" ] && [ "$(printf '%s\n' $RUNS | sort -u | wc -l)" -eq "$N_SCENES" ] \
  || fail "NUREC_RUNS takes up to $MAX_SCENES different nurec runs"
[[ "$IDLE_MINUTES" =~ ^[1-9][0-9]{0,2}$ ]] && [ "$IDLE_MINUTES" -ge "$IDLE_LO" ] && [ "$IDLE_MINUTES" -le "$IDLE_HI" ] \
  || fail "IDLE_MINUTES must be $IDLE_LO to $IDLE_HI minutes (got '$IDLE_MINUTES')"
[ -z "$HOURS" ] || [[ "$HOURS" =~ ^[1-9][0-9]?$ ]] || fail "HOURS must be 1 to 99 hours (got '$HOURS')"
[ "$GUARD_END" -gt "$(( $(date +%s) + 600 ))" ] || fail "the billing guard (UD_GUARD_MIN) leaves no time to serve"
# A relaunch takes these
[ -z "$NUREC_RUN" ] || run_record param nurec_run "$NUREC_RUN"
[ -z "$NUREC_RUNS" ] || run_record param nurec_runs "$NUREC_RUNS"
run_record param idle_minutes "$IDLE_MINUTES"; [ -z "$HOURS" ] || run_record param hours "$HOURS"
run_record param port "$PORT"

# --- 1. Operator data only (docs/design/byo-models.md D1): the client is outside the account's buckets and desktop --
for f in nurec_serve/scenes.py lineage/sources.py; do
  aws s3 cp "s3://$BUCKET/code/scripts/$f" "$TOOLS/$f" --quiet || fail "cannot load scripts/$f (pai infra deploy PhysicalAiAutoBase)"
done
cp "$LAYOUT_PY" "$TOOLS/layout.py" || fail "no layout.py (scripts/run_paths.sh)"
phase "operator data: the runs that the data of each scene came from"
# shellcheck disable=SC2086  # $RUNS: run IDs, checked above
python3 -I "$TOOLS/nurec_serve/scenes.py" check --bucket "$BUCKET" --region "${AWS_DEFAULT_REGION:-}" $RUNS \
  || fail "a scene is not operator data or its records do not read (above): the render service takes operator data only"

# --- 2. The scenes, prepared as for an AlpaSim run (scripts/own_scene.sh) ---------------------------------------------
for f in own_scene.sh usdz_add_flat_ground.py scene_edit_usdz.py; do
  aws s3 cp "s3://$BUCKET/code/scripts/$f" "$TOOLS/$f" --quiet || fail "cannot load scripts/$f (pai infra deploy PhysicalAiAutoBase)"
done
. "$TOOLS/own_scene.sh" || fail "cannot load own_scene.sh"
mkdir -p "$SCENES" "$W/ego-hoods"
SCENE_ROWS=() IDS=() i=0
for r in $RUNS; do
  i=$(( i + 1 ))
  NR_DIR=$(pai_find_run artifacts nurec "$r" "$BUCKET") || fail "nurec run $r: no folder of that run in s3://$BUCKET/"
  # awk reads the whole listing: an early exit breaks the pipe of aws
  K=$(aws s3 ls "s3://$BUCKET/${NR_DIR}output/" --recursive \
    | awk '!k && /(artifacts|usd-out)\/last\.usdz$/ {k = $4} END {if (k) print k}')
  [ -n "$K" ] || fail "no artifacts/ or usd-out/last.usdz under s3://$BUCKET/${NR_DIR}output/"
  run_record parent nurec "$r" "s3://$BUCKET/$NR_DIR"
  # the rollout start of an AlpaSim run does not apply: a client asks for each frame's time
  unset START_OFFSET_US
  prepare_own_scene "s3://$BUCKET/$K" "$SCENES/$i" || fail "the scene of nurec run $r (above)"
  # the wizard's clip catalog and suite: no wizard runs here, and the renderer gets the scenes only
  rm -r -- "$SCENES/$i.pai-own-scene"
  run_record input "s3://$BUCKET/$K" scene_usdz "sha256:$SCENE_SHA256_GOT"   # as run_alpasim.sh names it
  for id in ${IDS[@]+"${IDS[@]}"}; do [ "$id" != "$OWN_ID" ] || fail "two scenes have the scene_id $OWN_ID"; done
  # scene_url: a client names it in the x-nre-scene-url header of its requests
  IDS+=("$OWN_ID") SCENE_ROWS+=("$r $OWN_ID $SCENE_SHA256_GOT /mnt/nre-data/$i/scene.usdz")
done
run_record param scenes "$(IFS=,; echo "${IDS[*]}")"
phase "scenes: ${IDS[*]}"

# --- 3. The renderer image: the NuRec run image (private ECR) -------------------------------------------------------
aws s3 cp "s3://$BUCKET/code/scripts/nurec_images.sh" "$TOOLS/nurec_images.sh" --quiet && . "$TOOLS/nurec_images.sh" \
  || fail "no code/scripts/nurec_images.sh (pai infra deploy PhysicalAiAutoBase)"
phase "pull the NuRec run image (private ECR)"
nurec_images_pull run || fail "$NUREC_IMAGES_ERR"
NUREC_IMAGE="$NUREC_RUN_IMAGE"
run_record image "$NUREC_IMAGE"

# --- 4. No instance metadata service for the containers (the rule of DRIVER_PLUGIN_IMDS_RULE, scripts/driver_plugin.sh)
# A client's request reaches the renderer, so it must reach no credential: with the IMDS hop limit 2, a container
# could get the instance role's. The host's OUTPUT chain stays open. The rule stays until the instance terminates.
IMDS_RULE=(DOCKER-USER -d 169.254.169.254/32 -m comment --comment pai-nurec-serve -j DROP)
sudo iptables -C "${IMDS_RULE[@]}" 2>/dev/null || sudo iptables -I "${IMDS_RULE[@]}" \
  || fail "cannot block the instance metadata service for the containers (iptables DOCKER-USER)"
# Exits 3 if it reaches IMDS (python -S reads no site and no .pth files)
IMDS_PROBE='import socket, sys
s = socket.socket()
s.settimeout(3)
try:
    r = s.connect_ex(("169.254.169.254", 80))
except OSError:
    r = -1
sys.exit(3 if r == 0 else 0)'
timeout 2m sudo docker run --rm --network bridge --entrypoint python3 "$NUREC_IMAGE" -I -S -c "$IMDS_PROBE" \
  < /dev/null >/dev/null 2>&1; RC=$?
case "$RC" in
  0) phase "containers cannot reach the instance metadata service (checked from a bridge container)" ;;
  3) fail "a container still reaches the instance metadata service (169.254.169.254) with the DOCKER-USER drop" ;;
  *) fail "cannot check that the containers are cut off from the instance metadata service (probe rc=$RC)" ;;
esac

# --- 5. AlpaSim's renderer service, on the loopback of the instance only ---------------------------------------------
# services.renderer of src/wizard/configs/base_config.yaml at ALPASIM_REF (1gpu), as the wizard resolves it for a
# NuRec scene (tests/test_nurec_serve.py compares them). --host 0.0.0.0 is inside the container: the publish on
# 127.0.0.1 is the boundary. The ego-hood folder is empty: the ego mask is off for such scenes.
RENDERER_CMD=(/app/run serve-grpc "--port=$PORT" --host=0.0.0.0 --egocar-hood-dir=/mnt/ego-hoods
  --download-cache-dir /tmp/nre-cache-dir --cache-size=5 --max-workers=4 --enable-editing-actors)
sudo docker rm -f "$CNAME" >/dev/null 2>&1 || true
phase "renderer: NuRec serve-grpc on 127.0.0.1:$PORT of the instance"
sudo docker run -d --name "$CNAME" --gpus device=0 --network bridge -p "127.0.0.1:$PORT:$PORT" \
  --security-opt no-new-privileges -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/.cache -e OMP_NUM_THREADS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9 \
  -v "$SCENES":/mnt/nre-data:ro -v "$W/ego-hoods":/mnt/ego-hoods:ro \
  --entrypoint "${RENDERER_CMD[0]}" "$NUREC_IMAGE" "${RENDERER_CMD[@]:1}" >/dev/null \
  || fail "the renderer did not start"
running() { [ "$(sudo docker inspect -f '{{.State.Running}}' "$CNAME" 2>/dev/null)" = true ]; }
# Ready = listening inside the container (the published port of docker-proxy accepts earlier)
CPID=$(sudo docker inspect -f '{{.State.Pid}}' "$CNAME" 2>/dev/null)
[[ "$CPID" =~ ^[1-9][0-9]*$ ]] || fail "no process of the renderer container"
DEADLINE=$(( $(date +%s) + READY_MIN * 60 ))
until sudo nsenter -t "$CPID" -n ss -Hltn "( sport = :$PORT )" 2>/dev/null | grep -q .; do
  running || fail "the renderer ended before it listened on its port (renderer.log)"
  [ "$(date +%s)" -lt "$DEADLINE" ] || fail "the renderer does not listen on port $PORT after $READY_MIN minutes (renderer.log)"
  sleep 10
done
# Fail closed: the port is published on 127.0.0.1 only, and nothing else of the instance listens on it
PUB=$(sudo docker port "$CNAME" 2>/dev/null)
[ "$PUB" = "$PORT/tcp -> 127.0.0.1:$PORT" ] || fail "the renderer's port is published as '$PUB', not on 127.0.0.1 only"
WIDE=$(ss -Hltn "( sport = :$PORT )" 2>/dev/null | awk '$4 != "127.0.0.1:'"$PORT"'" {print $4}')
[ -z "$WIDE" ] || fail "a listener on port $PORT beyond the loopback: $WIDE"

# --- 6. Serve: the port-forward line, serve.json, and the stops -------------------------------------------------------
# = stacks/sfn_runner/stages.py serve_forward. bin/run-gpu.sh prints it with the instance ID.
PF="aws ssm start-session --region ${AWS_DEFAULT_REGION:-<region>} --target <instance-id> --document-name AWS-StartPortForwardingSession --parameters '{\"portNumber\":[\"$PORT\"],\"localPortNumber\":[\"$PORT\"]}'"
T_READY=$(date +%s) LAST=$(date +%s) CONNECTED_S=0 PEAK=0 SERVE_STATE=serving REASON="" T_END=""
END_BY=$(( GUARD_END - 600 ))   # 10 minutes before the runner's guard: run.json and the logs go up first
[ -z "$HOURS" ] || [ $(( T_READY + HOURS * 3600 )) -ge "$END_BY" ] || END_BY=$(( T_READY + HOURS * 3600 ))
# A setup that used up the guard leaves no service: a failure, not a success that served nothing
[ "$END_BY" -gt "$T_READY" ] \
  || fail "no time left to serve: the renderer was ready 10 minutes or less before the runner's billing guard ([stages.nurec-serve] guard_min of pai.toml)"
iso() { date -u -d "@$1" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$1" +%Y-%m-%dT%H:%M:%SZ; }
write_serve() {   # serve.json: what the run page and a client need (no frame, no result value)
  printf '%s\n' "${SCENE_ROWS[@]}" | python3 -I -c 'import json, sys
a = dict(zip(sys.argv[2::2], sys.argv[3::2]))
scenes = [dict(zip(("nurec_run", "scene_id", "sha256", "scene_url"), line.split())) for line in sys.stdin.read().splitlines()]
num = ("port", "idle_minutes", "connected_s", "connections_peak")
doc = {"schema": "nurec-serve/1", **{k: int(v) if k in num else (v or None) for k, v in a.items()}, "scenes": scenes}
with open(sys.argv[1], "w") as f:
    json.dump(doc, f, indent=1)' "$W/serve.json" state "$SERVE_STATE" region "${AWS_DEFAULT_REGION:-}" port "$PORT" port_forward "$PF" image "$NUREC_IMAGE" \
    idle_minutes "$IDLE_MINUTES" hours "$HOURS" ready_at "$(iso "$T_READY")" ends_by "$(iso "$END_BY")" \
    ended_at "${T_END:+$(iso "$T_END")}" end_reason "$REASON" connected_s "$CONNECTED_S" connections_peak "$PEAK" \
    && aws s3 cp "$W/serve.json" "$S3/serve.json" --quiet --content-type application/json
}
write_serve || phase "WARNING: serve.json not written"
phase "serving ${IDS[*]} on 127.0.0.1:$PORT until $(iso "$END_BY") or $IDLE_MINUTES minutes without a connection. Port forward (the operator's terminal): $PF"
# The SSM agent's side of each port-forward connection (docker-proxy's sockets have other addresses). A connection
# that opens and closes between two counts is not seen, so a client keeps its connection open.
connections() { ss -Htn state established "( dst 127.0.0.1:$PORT )" 2>/dev/null | grep -c .; }
while :; do
  sleep 10
  NOW=$(date +%s)
  running || { REASON=renderer; break; }
  N=$(connections)
  [[ "$N" =~ ^[0-9]+$ ]] || N=0
  [ "$N" -le "$PEAK" ] || { PEAK=$N; write_serve; }
  if [ "$N" -gt 0 ]; then
    CONNECTED_S=$(( CONNECTED_S + 10 )) LAST=$NOW
  fi
  [ $(( NOW - LAST )) -lt $(( IDLE_MINUTES * 60 )) ] || { REASON=idle; break; }
  [ "$NOW" -lt "$END_BY" ] || { REASON=$([ -n "$HOURS" ] && [ "$END_BY" = $(( T_READY + HOURS * 3600 )) ] && echo hours || echo guard); break; }
done
T_END=$(date +%s) SERVE_STATE=ended
renderer_stop
write_serve && run_record output "$S3/serve.json" serve "sha256:$(sha256sum "$W/serve.json" | cut -c1-64)"
run_record param end_reason "$REASON"; run_record param connected_s "$CONNECTED_S"; run_record param connections_peak "$PEAK"
run_record param served_s "$(( T_END - T_READY ))"
[ "$REASON" != renderer ] || fail "the renderer ended while it served (renderer.log)"
phase "SUCCESS: served ${IDS[*]} for $(( (T_END - T_READY) / 60 )) minutes, connected ${CONNECTED_S} s, stop: $REASON"
# the trap does the last log sync and the shutdown
