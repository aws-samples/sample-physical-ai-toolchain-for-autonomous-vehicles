#!/bin/bash
# =============================================================================
# driver_plugin.sh — shared functions for a custom AlpaSim driver (launch alpasim --driver-plugin …, opt-in).
#   run_alpasim.sh sources it only with the option. scripts/driver_plugin.py holds the checks.
#   The wheel goes only into a derived image of alpasim-base (local, never pushed). The wizard on the host gets only
#   its YAML: the alpasim.configs pkg:// lookup would import the package. The driver gets no HF_TOKEN or HF cache, and
#   after the image build no container reaches IMDS (docs/nurec-alpasim-extras.md).
# =============================================================================
DRIVER_PLUGIN_ROOT="${DRIVER_PLUGIN_ROOT:-/opt/pai-plugin}"
DRIVER_PLUGIN_WEIGHTS_MOUNT=/mnt/drivers/pai-weights   # the wizard mounts defines.drivers (data/drivers) there
DRIVER_PLUGIN_DATA_MOUNT=/mnt/drivers/pai-data
DRIVER_PLUGIN_IMDS_RULE=(DOCKER-USER -d 169.254.169.254/32 -m comment --comment pai-driver-plugin -j DROP)
DRIVER_PLUGIN_ACTIVE=0 DRIVER_PLUGIN_BUILTIN=""
DRIVER_PLUGIN_WIZ_DRIVER=""   # the wizard's driver=<name>: DRIVER, or the plugin's config name of a built-in driver
PLUGIN_DIR=""
DRIVER_PLUGIN_POST_EVAL_READY=0
DRIVER_PLUGIN_POST_EVAL_MIN=30   # min per hook, less before the billing guard's deadline
# from the SIGTERM at the limit to the SIGKILL of a docker CLI that still runs
DRIVER_PLUGIN_KILL_AFTER=30s
DRIVER_PLUGIN_POST_EVAL_OUT=64m  # one hook's /mnt/out tmpfs, so the limit of its output JSON
# min: the two 5-minute reads of a run without a plugin. Less before the billing guard's deadline.
DRIVER_PLUGIN_MEASURE_MIN=10
# /bin/sh of the derived image as uid 65534: run_alpasim.sh's commands of a run without a plugin. $1 is /mnt/rollouts
# if mounted. The host checks each output file.
DRIVER_PLUGIN_MEASURE='py=/repo/.venv/bin/python pq=/mnt/in/metrics_unprocessed.parquet
"$py" -I /mnt/code/metric_contract.py aggregations "$pq" > /mnt/out/time_aggregation.txt \
  || echo "pai-measure: metric_contract.py aggregations exit $?" >&2
"$py" -I /mnt/code/rollout_facts.py "$pq" /mnt/out/rollout-facts.json ${1:+"$1"} \
  || echo "pai-measure: rollout_facts.py exit $?" >&2
exit 0'
# flat in one folder, as rollout_facts.py finds them
DRIVER_PLUGIN_MEASURE_CODE=(metric_contract.py metric_contract.json rollout_facts.py ego_motion.py)
# Also no GPU and no environment variables (credentials, HF token). Only /tmp and /mnt/out are writable.
DRIVER_PLUGIN_SANDBOX=(--network none --cap-drop ALL --security-opt no-new-privileges --user 65534:65534 --read-only
                       --tmpfs /tmp:rw,nosuid,nodev,size=8g --pids-limit 512 --memory 32g)
# walk <absolute path>: resolve it one component at a time as the kernel does (at most 40 links, .. after the links).
# It calls step <directory> <path of the name in it> on each component and stops when step fails.
DRIVER_PLUGIN_WALK='walk() { wr=${1#/} wd= wn=0; \
  while [ -n "$wr" ]; do wx=${wr%%/*}; case "$wr" in */*) wr=${wr#*/} ;; *) wr= ;; esac; \
    case "$wx" in ""|.) continue ;; ..) wd=${wd%/*}; continue ;; esac; \
    step "${wd:-/}" "$wd/$wx" || return 1; \
    if [ -L "$wd/$wx" ]; then wn=$((wn + 1)); [ "$wn" -le 40 ] || return 1; wt=$(readlink "$wd/$wx") || return 1; \
      case "$wt" in /*) wd= ;; esac; wr=${wt#/}${wr:+/$wr}; else wd=$wd/$wx; fi; \
  done; }'
# RUN step that lets uid 65534 (measures, hooks) run the venv's Python: in alpasim-base it links to a uv CPython under
# /root (0700). o+rX only in the venv and uv's interpreter directory, never in /usr or on setuid and setgid files. Only
# o+x on the directories above them and on the interpreter's lookup. The base image's links select the targets: a
# requirements wheel can write pyvenv.cfg and .pth files. It runs no plugin code. A failure does not stop the build:
# the sandbox check after it decides.
DRIVER_PLUGIN_PERMS="$DRIVER_PLUGIN_WALK"'; \
    step() { if [ -n "$(find "$1" -prune ! -perm -o=x)" ]; then \
      chmod o+x "$1" && echo "pai-plugin: o+x (traverse only) on $1"; fi; return 0; }; \
    v=$(readlink -f /repo/.venv); [ -d "$v" ] || exit 0; \
    py=$(readlink -f "$v/bin/python"); pre=${py%/bin/*}; set -- "$v"; \
    case "${pre##*/}" in cpython-*|pypy-*|graalpy-*) set -- "$v" "$pre" ;; esac; \
    for t; do \
      n=$(find "$t" \( -type d -o -type f ! -perm -u=s ! -perm -g=s \) \
          \( ! -perm -o=r -o \( -type d -o -perm -u=x -o -perm -g=x \) ! -perm -o=x \) -exec chmod o+rX {} + -print | wc -l); \
      echo "pai-plugin: o+rX on $((n)) entries under $t"; walk "$t"; \
    done; walk /repo/.venv/bin/python; :'
# After a failed sandbox check: each component of <path> and its links as uid 65534 sees them, up to the first that
# it cannot enter. walk and ls -ld stand in for a missing namei -l.
DRIVER_PLUGIN_PATH_CHAIN="$DRIVER_PLUGIN_WALK"'
step() { ls -ld "$2" 2>&1 || exit 0; }
echo "as uid $(id -u):"
command -v namei >/dev/null 2>&1 && exec namei -l "$1"
echo "f: $1"
ls -ld / 2>&1
walk "$1"'
PLUGIN_IMG=""
PAI_DRIVER_WEIGHTS=""
DRIVER_PLUGIN_WEIGHTS_DIR=""
PAI_DRIVER_DATA=""
DRIVER_PLUGIN_DATA_DIR=""
DRIVER_PLUGIN_REQUIREMENTS=""
type phase >/dev/null 2>&1 || phase() { echo "[driver-plugin] $*"; }
type run_record >/dev/null 2>&1 || run_record() { :; }

# Paths and names inside Hydra quotes: stop on other characters in RUN_ID or the AlpaSim location.
DRIVER_PLUGIN_PATH_RE='^[A-Za-z0-9/._-]+$'

driver_plugin_enabled() { [ "$DRIVER_PLUGIN_ACTIVE" = 1 ]; }

driver_plugin_info() {   # <info.json key> (a list, or a dict's keys, print comma-separated)
  python3 -I -c 'import json, sys
v = json.load(open(sys.argv[1]))[sys.argv[2]]
print(",".join(v) if isinstance(v, (list, dict)) else v)' "$PLUGIN_DIR/check/info.json" "$1"
}

driver_plugin_sha() { sha256sum "$1" 2>/dev/null | cut -c1-64; }

# --init: a python PID 1 without a handler ignores timeout's SIGTERM, and the CLI waits forever. The last rm -f: a
# container keeps running after its CLI stops. rc 124 = the limit, 137 = a SIGKILL.
driver_plugin_run() {   # <limit (timeout format)> <container name> <arguments for run…>
  local limit="$1" name="$2" rc
  shift 2
  sudo docker rm -f "$name" >/dev/null 2>&1
  timeout -k "$DRIVER_PLUGIN_KILL_AFTER" "$limit" sudo docker run --rm --init --name "$name" "$@"
  rc=$?
  sudo docker rm -f "$name" >/dev/null 2>&1
  return "$rc"
}

# The log holds plugin output: drop control characters (terminal escapes) but newline and tab.
driver_plugin_show() { tail -n "$1" "$2" 2>/dev/null | LC_ALL=C tr -d '\000-\010\013-\037\177'; }

driver_plugin_validate() {   # <driver_plugin.py>
  local py="$1" whl got req_uri lic extra hooks
  python3 -I "$py" validate --bucket "$BUCKET" ${AWS_BATCH_JOB_ID:+--batch} \
    || { phase "FAIL: driver plugin parameters (errors above; the same rules as Step Functions)"; return 1; }
  [ -n "${DRIVER_PLUGIN:-}" ] || return 0
  [[ "${RUN_ID:-}" =~ ^[A-Za-z0-9._-]{1,128}$ ]] || { phase "FAIL: RUN_ID='${RUN_ID:-}' is not a run ID"; return 1; }
  PLUGIN_DIR="$DRIVER_PLUGIN_ROOT/$RUN_ID"
  [[ "$PLUGIN_DIR" =~ $DRIVER_PLUGIN_PATH_RE ]] || { phase "FAIL: plugin directory $PLUGIN_DIR"; return 1; }
  DRIVER_PLUGIN_ACTIVE=1   # from here on, driver_plugin_cleanup cleans up
  rm -rf "$PLUGIN_DIR" && mkdir -p "$PLUGIN_DIR/wheel" "$PLUGIN_DIR/check" "$PLUGIN_DIR/hf-empty" "$PLUGIN_DIR/dryrun" \
    && cp "$py" "$PLUGIN_DIR/check/driver_plugin.py" || { phase "FAIL: cannot create $PLUGIN_DIR"; return 1; }
  PLUGIN_PY="$PLUGIN_DIR/check/driver_plugin.py"
  whl="${DRIVER_PLUGIN##*/}"
  DRIVER_PLUGIN_WHEEL="$PLUGIN_DIR/wheel/$whl"
  phase "driver plugin: $DRIVER_PLUGIN"
  aws s3 cp "$DRIVER_PLUGIN" "$DRIVER_PLUGIN_WHEEL" --quiet \
    || { phase "FAIL: cannot download $DRIVER_PLUGIN (upload it first: docs/nurec-alpasim-extras.md §6)"; return 1; }
  # This sha256 decides: the S3 checksum is only an early check before the launch.
  got=$(driver_plugin_sha "$DRIVER_PLUGIN_WHEEL")
  [ -n "$got" ] && [ "$got" = "$DRIVER_PLUGIN_SHA256" ] \
    || { phase "FAIL: $whl has sha256 ${got:-?}, not DRIVER_PLUGIN_SHA256=$DRIVER_PLUGIN_SHA256 (wrong pin or a replaced wheel)"; return 1; }
  run_record input "$DRIVER_PLUGIN" driver_plugin "sha256:$got"
  run_record param driver_source plugin
  run_record param driver_plugin_sha256 "$got"
  if [ -n "${DRIVER_PLUGIN_REQUIREMENTS_SHA256:-}" ]; then
    req_uri="${DRIVER_PLUGIN%.whl}.requirements.txt"
    DRIVER_PLUGIN_REQUIREMENTS="$PLUGIN_DIR/wheel/requirements.txt"
    aws s3 cp "$req_uri" "$DRIVER_PLUGIN_REQUIREMENTS" --quiet || { phase "FAIL: cannot download $req_uri"; return 1; }
    got=$(driver_plugin_sha "$DRIVER_PLUGIN_REQUIREMENTS")
    [ -n "$got" ] && [ "$got" = "$DRIVER_PLUGIN_REQUIREMENTS_SHA256" ] \
      || { phase "FAIL: ${req_uri##*/} has sha256 ${got:-?}, not DRIVER_PLUGIN_REQUIREMENTS_SHA256=$DRIVER_PLUGIN_REQUIREMENTS_SHA256"; return 1; }
    python3 -I "$PLUGIN_PY" requirements "$DRIVER_PLUGIN_REQUIREMENTS" \
      || { phase "FAIL: ${req_uri##*/} is refused (errors above)"; return 1; }
    run_record input "$req_uri" driver_plugin_requirements "sha256:$got"
    run_record param driver_plugin_requirements_sha256 "$got"
  fi
  python3 -I "$PLUGIN_PY" inspect "$DRIVER_PLUGIN_WHEEL" --out "$PLUGIN_DIR/check/info.json" \
    || { phase "FAIL: the plugin wheel is refused (errors above)"; return 1; }
  DRIVER_PLUGIN_DIST="$(driver_plugin_info dist)==$(driver_plugin_info version)"
  lic=$(driver_plugin_info license)
  run_record param driver_plugin_dist "$DRIVER_PLUGIN_DIST"
  run_record param driver_plugin_license "$lic"
  run_record param driver_plugin_scorers "$(driver_plugin_info scorers)"
  hooks=$(driver_plugin_info post_eval)
  if [ -n "$hooks" ]; then
    run_record param driver_plugin_post_eval "$hooks"
    phase "driver plugin: post_eval hooks $hooks (after the simulation and AlpaSim's eval; warnings only)"
  fi
  run_record model "$DRIVER_PLUGIN_DIST:$DRIVER" "sha256:$DRIVER_PLUGIN_SHA256" alpasim-plugin
  for extra in mpc tools; do
    [ -z "$(driver_plugin_info "$extra")" ] \
      || phase "WARNING: the plugin registers alpasim.$extra entries ($(driver_plugin_info "$extra")): only the driver gets the wheel"
  done
  phase "driver plugin: $DRIVER from $DRIVER_PLUGIN_DIST (sha256 ${DRIVER_PLUGIN_SHA256:0:12}, licence: $lic)"
}

# A driver of this repository as a plugin (scripts/alpasim_a2e*_driver/). Its wheel is built on this host from the
# deployed scripts/: no S3 object, no sha256 pin. All later steps of a custom driver apply. configs --builtin allows
# only its own driver names (BUILTIN_PLUGINS of driver_plugin.py).
driver_plugin_builtin() {   # <driver_plugin.py> <wheel>
  local py="$1" whl="$2"
  [[ "${RUN_ID:-}" =~ ^[A-Za-z0-9._-]{1,128}$ ]] || { phase "FAIL: RUN_ID='${RUN_ID:-}' is not a run ID"; return 1; }
  [ -f "$whl" ] || { phase "FAIL: no wheel $whl"; return 1; }
  PLUGIN_DIR="$DRIVER_PLUGIN_ROOT/$RUN_ID"
  [[ "$PLUGIN_DIR" =~ $DRIVER_PLUGIN_PATH_RE ]] || { phase "FAIL: plugin directory $PLUGIN_DIR"; return 1; }
  DRIVER_PLUGIN_ACTIVE=1 DRIVER_PLUGIN_BUILTIN=1   # from here on, driver_plugin_cleanup cleans up
  # = BUILTIN_PLUGIN_CONFIGS of driver_plugin.py
  case "$DRIVER" in alpamayo2_edge) DRIVER_PLUGIN_WIZ_DRIVER=pai_alpamayo2_edge ;; *) DRIVER_PLUGIN_WIZ_DRIVER="$DRIVER" ;; esac
  rm -rf "$PLUGIN_DIR" && mkdir -p "$PLUGIN_DIR/wheel" "$PLUGIN_DIR/check" "$PLUGIN_DIR/hf-empty" "$PLUGIN_DIR/dryrun" \
    && cp "$py" "$PLUGIN_DIR/check/driver_plugin.py" && cp "$whl" "$PLUGIN_DIR/wheel/" \
    || { phase "FAIL: cannot create $PLUGIN_DIR"; return 1; }
  PLUGIN_PY="$PLUGIN_DIR/check/driver_plugin.py"
  DRIVER_PLUGIN_WHEEL="$PLUGIN_DIR/wheel/${whl##*/}"
  DRIVER_PLUGIN_SHA256=$(driver_plugin_sha "$DRIVER_PLUGIN_WHEEL")
  python3 -I "$PLUGIN_PY" inspect "$DRIVER_PLUGIN_WHEEL" --out "$PLUGIN_DIR/check/info.json" \
    || { phase "FAIL: the wheel of the built-in driver $DRIVER is refused (errors above)"; return 1; }
  DRIVER_PLUGIN_DIST="$(driver_plugin_info dist)==$(driver_plugin_info version)"
  run_record param driver_source builtin-plugin
  run_record param driver_plugin_sha256 "$DRIVER_PLUGIN_SHA256"
  run_record param driver_plugin_dist "$DRIVER_PLUGIN_DIST"
  phase "driver: $DRIVER runs as a plugin built from scripts/ ($DRIVER_PLUGIN_DIST, sha256 ${DRIVER_PLUGIN_SHA256:0:12})"
}

driver_plugin_configs() {   # <AlpaSim directory> (after setup_local_env.sh)
  local dir="$1" out
  : "${PIN_DRIVER_PLUGIN_PIP:?pins.env not loaded (the runner loads it before sourcing driver_plugin.sh)}"
  phase "driver plugin: driver/*.yaml from the wheel (no plugin code runs on the host)"
  # The GPU instance's python3 has no PyYAML. uv --with takes a comma-separated list.
  out=$(cd "$dir" && "$HOME/.local/bin/uv" run --with "${PIN_DRIVER_PLUGIN_PIP// /,}" python -I "$PLUGIN_PY" configs "$DRIVER_PLUGIN_WHEEL" \
      --info "$PLUGIN_DIR/check/info.json" --dest "$PLUGIN_DIR/configs" --driver "$DRIVER" \
      --pinned-configs "$dir/src/wizard/configs" --driver-pyproject "$dir/src/driver/pyproject.toml" \
      ${DRIVER_PLUGIN_BUILTIN:+--builtin} \
      2>"$PLUGIN_DIR/configs.err") \
    || { driver_plugin_show 100 "$PLUGIN_DIR/configs.err"; phase "FAIL: the plugin's driver configs are refused (errors above)"; return 1; }
  DRIVER_PLUGIN_MODEL=$(printf '%s\n' "$out" | tail -1)
  [[ "$DRIVER_PLUGIN_MODEL" =~ ^[a-z][a-z0-9_]{0,63}$ ]] || { phase "FAIL: no model_type from the plugin configs"; return 1; }
  run_record param driver_plugin_model_type "$DRIVER_PLUGIN_MODEL"
  phase "driver plugin: driver=$DRIVER (model $DRIVER_PLUGIN_MODEL)"
}

# Sets DRIVER_PLUGIN_FETCHED, the path in the container: for a prefix (trailing '/') the directory, also for one file.
driver_plugin_fetch() {   # <weights|data> <S3 URI> <pinned sha256> <host dir> <container dir>
  local kind="$1" uri="$2" pin="$3" dir="$4" mount="$5" var base got
  var="DRIVER_$(printf '%s' "$kind" | tr '[:lower:]' '[:upper:]')"
  DRIVER_PLUGIN_FETCHED=""
  [[ "$dir" =~ $DRIVER_PLUGIN_PATH_RE ]] || { phase "FAIL: $kind directory $dir"; return 1; }
  rm -rf "$dir" && mkdir -p "$dir" || { phase "FAIL: cannot create $dir"; return 1; }
  [ -n "$uri" ] || return 0
  if [[ "$uri" == */ ]]; then
    phase "download driver $kind (prefix) $uri"
    timeout 60m aws s3 sync "$uri" "$dir/" --quiet && [ -n "$(ls -A "$dir" 2>/dev/null)" ] \
      || { phase "FAIL: no driver $kind under $uri"; return 1; }
    DRIVER_PLUGIN_FETCHED="$mount"
    run_record input "$uri" "driver_$kind"
    return 0
  fi
  base="${uri##*/}"
  phase "download driver $kind $uri"
  timeout 60m aws s3 cp "$uri" "$dir/$base" --quiet || { phase "FAIL: cannot download $uri"; return 1; }
  if [ -n "$pin" ]; then
    got=$(driver_plugin_sha "$dir/$base")
    [ -n "$got" ] && [ "$got" = "$pin" ] || { phase "FAIL: $base has sha256 ${got:-?}, not ${var}_SHA256=$pin"; return 1; }
    run_record input "$uri" "driver_$kind" "sha256:$got"
    run_record param "driver_${kind}_sha256" "$got"
  else
    run_record input "$uri" "driver_$kind"
    phase "WARNING: $var is not pinned (${var}_SHA256); pickled files run code when loaded"
  fi
  DRIVER_PLUGIN_FETCHED="$mount/$base"
}

driver_plugin_weights() {   # <AlpaSim directory>
  DRIVER_PLUGIN_WEIGHTS_DIR="$1/data/drivers/pai-weights"
  [ -n "${DRIVER_WEIGHTS:-}" ] \
    || phase "driver plugin: no DRIVER_WEIGHTS (the driver config's model.checkpoint_path is used as is)"
  driver_plugin_fetch weights "${DRIVER_WEIGHTS:-}" "${DRIVER_WEIGHTS_SHA256:-}" "$DRIVER_PLUGIN_WEIGHTS_DIR" \
    "$DRIVER_PLUGIN_WEIGHTS_MOUNT" || return 1
  PAI_DRIVER_WEIGHTS="$DRIVER_PLUGIN_FETCHED"
  run_record param driver_weights_path "$PAI_DRIVER_WEIGHTS"
  phase "WARNING: driver $DRIVER is a plugin ($DRIVER_PLUGIN_DIST, licence: $(driver_plugin_info license)): its code, weights and licence terms are its author's"
}

driver_plugin_data() {   # <AlpaSim directory> (no DRIVER_DATA: an empty directory)
  DRIVER_PLUGIN_DATA_DIR="$1/data/drivers/pai-data"
  driver_plugin_fetch data "${DRIVER_DATA:-}" "${DRIVER_DATA_SHA256:-}" "$DRIVER_PLUGIN_DATA_DIR" \
    "$DRIVER_PLUGIN_DATA_MOUNT" || return 1
  PAI_DRIVER_DATA="$DRIVER_PLUGIN_FETCHED"
  [ -z "$PAI_DRIVER_DATA" ] || run_record param driver_data_path "$PAI_DRIVER_DATA"
}

# "a,b" -> a Hydra list of strings (the values are checked: no quotes, no commas)
driver_plugin_hydra_list() { local IFS=, x out=""; for x in $1; do out+="${out:+,}'$x'"; done; echo "[$out]"; }

driver_plugin_wizard_args() {   # <AlpaSim directory>
  local dir="$1" envs
  DRIVER_PLUGIN_ARGS=()
  [[ "$dir" =~ $DRIVER_PLUGIN_PATH_RE ]] && [[ "$PLUGIN_DIR" =~ $DRIVER_PLUGIN_PATH_RE ]] \
    || { phase "FAIL: unexpected characters in $dir / $PLUGIN_DIR"; return 1; }
  # hydra.searchpath=[…] replaces the whole list without a message. The pinned AlpaSim sets none: it uses the
  # SearchPathPlugin of hydra_plugins/alpasim_config_discovery.
  if grep -rqsE '^[[:space:]]*searchpath[[:space:]]*:' "$dir/src/wizard/configs"; then
    phase "FAIL: the pinned AlpaSim configs set hydra.searchpath, which the plugin's override would replace"; return 1
  fi
  # no secrets, no HF_TOKEN
  envs="PAI_DRIVER_NAME=$DRIVER,PAI_DRIVER_WEIGHTS_DIR=$DRIVER_PLUGIN_WEIGHTS_MOUNT,PAI_DRIVER_DATA_DIR=$DRIVER_PLUGIN_DATA_MOUNT"
  [ -n "$PAI_DRIVER_WEIGHTS" ] && envs+=",PAI_DRIVER_WEIGHTS=$PAI_DRIVER_WEIGHTS"
  [ -n "$PAI_DRIVER_DATA" ] && envs+=",PAI_DRIVER_DATA=$PAI_DRIVER_DATA"
  DRIVER_PLUGIN_ARGS+=("hydra.searchpath=['file://$PLUGIN_DIR/configs']"
                       "++services.driver.environments=$(driver_plugin_hydra_list "$envs")"
                       "defines.drivers='$dir/data/drivers'"
                       # no shared HF cache and no token for the plugin
                       "defines.hf_cache='$PLUGIN_DIR/hf-empty'")
  # WIZ_EXTRA comes later and can override it
  [ -n "$PAI_DRIVER_WEIGHTS" ] && DRIVER_PLUGIN_ARGS+=("++driver.model.checkpoint_path='$PAI_DRIVER_WEIGHTS'")
  return 0
}

# Exits 3 if it reaches IMDS, and 0 if not (timeout, refused, no route)
DRIVER_PLUGIN_IMDS_PROBE='import socket, sys
s = socket.socket()
s.settimeout(3)
try:
    r = s.connect_ex(("169.254.169.254", 80))
except OSError:
    r = -1
sys.exit(3 if r == 0 else 0)'

driver_plugin_block_imds() {   # <base image> (the probe container: no plugin code)
  local base="$1" rc
  # With hop limit 2 of the launch template, a container can get the instance role's credentials. The host's aws CLI
  # uses the OUTPUT chain, so the rule does not affect it.
  sudo iptables -C "${DRIVER_PLUGIN_IMDS_RULE[@]}" 2>/dev/null \
    || sudo iptables -I "${DRIVER_PLUGIN_IMDS_RULE[@]}" \
    || { phase "FAIL: cannot block IMDS for the containers (iptables DOCKER-USER)"; return 1; }
  # DOCKER-USER sees only forwarded traffic: probe from a bridge container, as on the compose network. -S: no site
  # and no .pth files.
  driver_plugin_run 2m pai-plugin-imds-probe --network bridge --entrypoint /repo/.venv/bin/python "$base" -I -S \
      -c "$DRIVER_PLUGIN_IMDS_PROBE" < /dev/null >/dev/null 2>&1
  rc=$?
  case "$rc" in
    0) ;;
    3) phase "FAIL: a container still reaches IMDS (169.254.169.254) with the DOCKER-USER drop in place"; return 1 ;;
    *) phase "FAIL: cannot check that containers are cut off from IMDS (probe container rc=$rc)"; return 1 ;;
  esac
  phase "driver plugin: containers cannot reach IMDS (169.254.169.254) until the instance terminates (checked from a bridge container)"
}

driver_plugin_image() {   # <AlpaSim directory> <base image alpasim-base:<version>> <cache tag>
  local dir="$1" base="$2" tag="$3" base_id req_tag="" ctx="$PLUGIN_DIR/image" whl="${DRIVER_PLUGIN_WHEEL##*/}" scorers
  local install="$PLUGIN_DIR/requirements.install.txt" n hooks
  hooks=$(driver_plugin_info post_eval)
  base_id=$(sudo docker image inspect --format '{{.Id}}' "$base" 2>/dev/null) \
    || { phase "FAIL: $base is not available locally (the plugin image starts from it)"; return 1; }
  [ -n "$DRIVER_PLUGIN_REQUIREMENTS" ] && req_tag="-r${DRIVER_PLUGIN_REQUIREMENTS_SHA256:0:12}"
  PLUGIN_IMG="pai-alpasim-driver:${tag}-p${DRIVER_PLUGIN_SHA256:0:12}$req_tag"
  # base_check of driver_plugin.py. stdout = the lines to install.
  phase "driver plugin: checking $whl against $base (no network)"
  driver_plugin_run 10m pai-plugin-base-check --network none --entrypoint /repo/.venv/bin/python \
      -v "$PLUGIN_DIR/check:/pai-check:ro" -v "$PLUGIN_DIR/wheel:/pai-wheel:ro" "$base" \
      -I /pai-check/driver_plugin.py base-check --info /pai-check/info.json \
      ${DRIVER_PLUGIN_REQUIREMENTS:+--requirements /pai-wheel/requirements.txt} < /dev/null > "$install" \
      2> "$PLUGIN_DIR/base-check.log" \
    || { driver_plugin_show 20 "$PLUGIN_DIR/base-check.log"; phase "FAIL: the plugin overlaps alpasim-base (errors above)"; return 1; }
  if [ -n "$DRIVER_PLUGIN_REQUIREMENTS" ]; then
    n=$(grep -c . "$install")
    run_record param driver_plugin_requirements_installed "$n"
    phase "driver plugin: requirements: $n to install (the others are in alpasim-base at that version or not for this platform)"
  fi
  # Before the build: its RUN steps (default bridge) and every later container run plugin or requirement code.
  driver_plugin_block_imds "$base" || return 1
  # /repo/.venv is the driver's uv venv. Not /repo/plugins: a host mount hides it.
  mkdir -p "$ctx" && cp -R "$PLUGIN_DIR/wheel" "$ctx/" && cp "$install" "$ctx/wheel/requirements.install.txt" \
    || { phase "FAIL: cannot stage the plugin image"; return 1; }
  {
    echo "FROM $base"
    echo "ENV UV_NO_SYNC=1"
    echo "COPY wheel/ /opt/pai-plugin/"
    echo "RUN uv pip install --python /repo/.venv/bin/python --no-deps --no-index --only-binary :all: /opt/pai-plugin/$whl"
    [ -s "$install" ] && echo "RUN uv pip install --python /repo/.venv/bin/python --no-deps --require-hashes --only-binary :all: -r /opt/pai-plugin/requirements.install.txt"
    # after the installs, so it covers their files
    printf 'RUN %s\n' "$DRIVER_PLUGIN_PERMS"
    echo "LABEL pai.plugin.sha256=$DRIVER_PLUGIN_SHA256 pai.plugin.requirements.sha256=${DRIVER_PLUGIN_REQUIREMENTS_SHA256:-none} pai.base.image=$base_id"
  } > "$ctx/Dockerfile"
  phase "driver plugin: building $PLUGIN_IMG (local only, never pushed)"
  timeout 20m sudo docker build -t "$PLUGIN_IMG" "$ctx" > "$PLUGIN_DIR/image-build.log" 2>&1 \
    || { driver_plugin_show 30 "$PLUGIN_DIR/image-build.log"; phase "FAIL: plugin image build (log above)"; return 1; }
  run_record image "$PLUGIN_IMG"
  # The echo of the RUN command itself contains $, so the grep skips it
  phase "driver plugin: modes the permission step (DRIVER_PLUGIN_PERMS) changed for uid 65534:"
  grep -o 'pai-plugin: o+[^$"]*$' "$PLUGIN_DIR/image-build.log" | head -n 40 | LC_ALL=C tr -d '\000-\010\013-\037\177'
  driver_plugin_post_eval_check "$hooks"
  # Without external_image=true, the wizard builds alpasim-base from the upstream Dockerfile
  DRIVER_PLUGIN_IMAGE_ARGS=("++services.driver.image='$PLUGIN_IMG'" "++services.driver.external_image=true"
                            "++services.driver.pull_policy=never")
  # Scorers run in the runtime process: it gets the derived image only if the pinned AlpaSim reads them. tests/ is
  # skipped: its conftest.py replaces alpasim_plugins. prometheus inherits ${services.runtime.image}.
  scorers=$(driver_plugin_info scorers)
  DRIVER_PLUGIN_SCORERS_LOADED=false
  if [ -n "$scorers" ]; then
    if grep -rqsE --include='*.py' --exclude-dir=tests --exclude='test_*.py' --exclude=conftest.py \
        'alpasim\.scorers|alpasim_plugins.*[^A-Za-z0-9_]scorers([^A-Za-z0-9_]|$)' "$dir/src/runtime" "$dir/src/eval"; then
      DRIVER_PLUGIN_IMAGE_ARGS+=("++services.runtime.image='$PLUGIN_IMG'" "++services.runtime.external_image=true"
                                 "++services.runtime.pull_policy=never" "++services.prometheus.image='$base'")
      DRIVER_PLUGIN_SCORERS_LOADED=true
      phase "driver plugin: the runtime (and the eval it runs) also runs in $PLUGIN_IMG (scorers $scorers)"
    else
      phase "WARNING: the plugin registers alpasim.scorers ($scorers): this run does not load them, so they do not run (driver_plugin_scorers_loaded false in run.json)"
    fi
  fi
  run_record param driver_plugin_scorers_loaded "$DRIVER_PLUGIN_SCORERS_LOADED"
}

# One "name module" line per hook (inspect checked both)
driver_plugin_hooks() {
  python3 -I -c 'import json, sys
for k, v in sorted(json.load(open(sys.argv[1])).get("post_eval", {}).items()):
    print(k, v.split(":")[0])' "$PLUGIN_DIR/check/info.json"
}

# A hook's /mnt/out: a host tmpfs that only uid 65534 can write. It cannot fill the disk, and no file in it runs on
# the host or as setuid.
driver_plugin_out_dir() {   # <dir>
  [[ "$1" =~ $DRIVER_PLUGIN_PATH_RE ]] && sudo mkdir -p "$1" \
    && sudo mount -t tmpfs -o "size=$DRIVER_PLUGIN_POST_EVAL_OUT,mode=0700,uid=65534,gid=65534,nosuid,nodev,noexec" \
         pai-post-eval "$1"
}

driver_plugin_out_drop() {   # <dir>
  sudo umount "$1" 2>/dev/null
  sudo rm -rf "$1"
}

# The measures of a run without a plugin. Plugin code can write the parquet, the rollout logs and the AlpaSim checkout,
# so the host neither parses them nor runs AlpaSim's venv: a sandboxed container does, after driver_plugin_stop so
# that nothing changes the inputs between the checks and the mounts. The host reads only its regular output files,
# through metric_contract.py line and rollout_facts.py check. A failure only warns: without time_aggregation.txt the
# gates fail closed. With less than a minute before the deadline (the billing guard less the upload margin), it returns
# 3 and the gates count the launch as not checked.
driver_plugin_measure() {   # <log_dir> <code dir> <dest dir> <deadline (epoch s)>
  local log="$1" code="$2" dest="$3" until="${4:-}" od="$PLUGIN_DIR/measure" pq ro=() f rc tmo
  driver_plugin_enabled || return 0
  pq="$log/aggregate/metrics_unprocessed.parquet"
  if ! [[ "$log" =~ $DRIVER_PLUGIN_PATH_RE && "$code" =~ $DRIVER_PLUGIN_PATH_RE ]] || [ -L "$log" ] \
      || [ ! -d "$log/aggregate" ] || [ -L "$log/aggregate" ] || [ -L "$pq" ] || [ ! -f "$pq" ]; then
    phase "WARNING: plugin measures: no regular $pq (or an unexpected path): no time_aggregation, no rollout-facts.json"
    return 0
  fi
  for f in "${DRIVER_PLUGIN_MEASURE_CODE[@]}"; do
    [ -f "$code/$f" ] && [ ! -L "$code/$f" ] || { phase "WARNING: plugin measures: no $code/$f"; return 0; }
  done
  [[ "$until" =~ ^[0-9]{1,12}$ ]] || until=0
  tmo=$(( until - $(date +%s) ))
  [ "$tmo" -gt $(( DRIVER_PLUGIN_MEASURE_MIN * 60 )) ] && tmo=$(( DRIVER_PLUGIN_MEASURE_MIN * 60 ))
  if [ "$tmo" -lt 60 ]; then
    phase "WARNING: plugin measures skipped: less than a minute left before the billing guard: no time_aggregation (the gates count the launch as not checked), no rollout-facts.json"
    return 3
  fi
  # the run's own folder only (rollout_facts.py follows no link below it either)
  if [ -d "$log/rollouts" ] && [ ! -L "$log/rollouts" ]; then
    ro=(-v "$log/rollouts:/mnt/rollouts:ro")
  else
    phase "WARNING: plugin measures: no regular $log/rollouts/: no kinematics in rollout-facts.json"
  fi
  mkdir -p "$dest" || return 0
  if ! driver_plugin_out_dir "$od"; then
    phase "WARNING: plugin measures: cannot mount the output directory $od: no time_aggregation, no rollout-facts.json"
    return 0
  fi
  phase "plugin measures: metric_contract.py and rollout_facts.py in $PLUGIN_IMG (no network, read-only inputs, limit ${tmo}s)"
  driver_plugin_run "${tmo}s" pai-plugin-measure "${DRIVER_PLUGIN_SANDBOX[@]}" --entrypoint /bin/sh \
      -v "$pq:/mnt/in/metrics_unprocessed.parquet:ro" ${ro[@]+"${ro[@]}"} -v "$code:/mnt/code:ro" -v "$od:/mnt/out" \
      "$PLUGIN_IMG" -c "$DRIVER_PLUGIN_MEASURE" pai ${ro[@]+/mnt/rollouts} < /dev/null > "$PLUGIN_DIR/measure.log" 2>&1
  rc=$?
  # With the container gone, nothing can swap in a link between the checks and the host's reads
  if [ -n "$(driver_plugin_containers)" ]; then
    phase "WARNING: plugin measures: a container of $PLUGIN_IMG remains after docker rm -f: no time_aggregation, no rollout-facts.json"
    driver_plugin_out_drop "$od"
    return 0
  fi
  if [ -f "$od/time_aggregation.txt" ] && [ ! -L "$od/time_aggregation.txt" ] \
      && python3 -I "$code/metric_contract.py" line "$od/time_aggregation.txt" > "$dest/time_aggregation.txt" \
        2> "$PLUGIN_DIR/measure-agg.err"; then
    phase "plugin measures: time_aggregation read in the sandbox and checked on the host"
  else
    rm -f "$dest/time_aggregation.txt"
    driver_plugin_show 1 "$PLUGIN_DIR/measure-agg.err"
    phase "WARNING: plugin measures: no readable time_aggregation from the sandbox"
  fi
  if [ -f "$od/rollout-facts.json" ] && [ ! -L "$od/rollout-facts.json" ] \
      && f=$(python3 -I "$code/rollout_facts.py" check "$od/rollout-facts.json" "$dest/rollout-facts.json" \
        2> "$PLUGIN_DIR/measure-facts.err"); then
    phase "plugin measures: $f (checked on the host)"
  else
    rm -f "$dest/rollout-facts.json"
    driver_plugin_show 1 "$PLUGIN_DIR/measure-facts.err"
    phase "WARNING: plugin measures: no readable rollout-facts.json from the sandbox"
  fi
  if [ "$rc" != 0 ] || [ ! -s "$dest/time_aggregation.txt" ] || [ ! -s "$dest/rollout-facts.json" ]; then
    local why="see the measures above"
    { [ "$rc" = 124 ] || [ "$rc" = 137 ]; } && why="the limit ${tmo}s"
    phase "WARNING: plugin measures: the container exited $rc ($why); the end of its log:"
    driver_plugin_show 10 "$PLUGIN_DIR/measure.log"
  fi
  driver_plugin_out_drop "$od"
  return 0
}

DRIVER_PLUGIN_POST_EVAL_PROBE='import tempfile
import eval, omegaconf, numpy
for d in ("/mnt/out", "/tmp"):
    with tempfile.NamedTemporaryFile(dir=d) as f:
        f.write(b"pai")'

# Can the hooks run? Same isolation and /mnt/out as a hook. The probe imports no plugin code.
driver_plugin_post_eval_check() {   # <post_eval hook names (empty = none)>
  local hooks="$1" od="$PLUGIN_DIR/post-eval-check"
  DRIVER_PLUGIN_POST_EVAL_READY=0
  [ -n "$hooks" ] || return 0
  if ! driver_plugin_out_dir "$od"; then
    phase "WARNING: the post_eval sandbox check cannot mount its output directory $od (a tmpfs, as for each hook): the post_eval hooks ($hooks) will be skipped"
  elif driver_plugin_run 10m pai-plugin-post-eval-check "${DRIVER_PLUGIN_SANDBOX[@]}" -v "$od:/mnt/out" \
           --entrypoint /repo/.venv/bin/python "$PLUGIN_IMG" -I -c "$DRIVER_PLUGIN_POST_EVAL_PROBE" \
           < /dev/null > "$PLUGIN_DIR/post-eval-check.log" 2>&1; then
    DRIVER_PLUGIN_POST_EVAL_READY=1
    phase "driver plugin: post_eval hooks $hooks can run in $PLUGIN_IMG (eval, omegaconf and numpy import; /mnt/out and /tmp take writes as uid 65534)"
  else
    driver_plugin_show 10 "$PLUGIN_DIR/post-eval-check.log"
    # Log why: the interpreter's path as uid 65534 sees it, in the same sandbox
    driver_plugin_run 2m pai-plugin-post-eval-path "${DRIVER_PLUGIN_SANDBOX[@]}" --entrypoint /bin/sh "$PLUGIN_IMG" \
        -c "$DRIVER_PLUGIN_PATH_CHAIN" pai /repo/.venv/bin/python < /dev/null > "$PLUGIN_DIR/post-eval-path.log" 2>&1
    phase "driver plugin: the path to /repo/.venv/bin/python in $PLUGIN_IMG as uid 65534 sees it (each directory needs o+x, the interpreter o+rx):"
    driver_plugin_show 40 "$PLUGIN_DIR/post-eval-path.log"
    phase "WARNING: the post_eval sandbox check failed in $PLUGIN_IMG (uid 65534 cannot run /repo/.venv/bin/python (permission chain above), eval, omegaconf or numpy does not import, or /mnt/out or /tmp takes no writes as uid 65534): the post_eval hooks ($hooks) will be skipped"
  fi
  driver_plugin_out_drop "$od"
  run_record param driver_plugin_post_eval_ready "$([ "$DRIVER_PLUGIN_POST_EVAL_READY" = 1 ] && echo true || echo false)"
}

# post_eval hooks, WARN-ONLY: AlpaSim's own outputs decide the run's result. One at a time, after the upload and
# driver_plugin_stop, in the sandbox with /mnt/log and /mnt/scene read-only:
#   python -I -m <pkg>.<module> --log-dir /mnt/log --scene /mnt/scene/<file> --out /mnt/out/<name>.json
# Exit 0 = scored, 3 = nothing to score, 2 = usage error. A hook named after an AlpaSim output does not run.
# Arguments: <log_dir> <S3 prefix of the run> <wizard rc> <aggregate file count> <deadline (epoch s)> [<scene USDZ>]
driver_plugin_post_eval() {
  local log="$1" s3="$2" rc="$3" count="$4" until="$5" scene="${6:-}" hooks=() line name mod od out tmo t0 dur hrc status
  local sha file up=0
  driver_plugin_enabled || return 0
  while read -r line; do [ -n "$line" ] && hooks+=("$line"); done < <(driver_plugin_hooks)
  [ "${#hooks[@]}" -gt 0 ] || return 0
  if [ "$DRIVER_PLUGIN_POST_EVAL_READY" != 1 ]; then
    phase "WARNING: post_eval hooks skipped: the sandbox check after the plugin image build failed"; return 0
  fi
  if [ "$rc" != 0 ] || [ "${count:-0}" -le 0 ]; then
    phase "WARNING: post_eval hooks skipped: the simulation did not complete (rc=$rc, aggregate files=${count:-0})"; return 0
  fi
  if [ -z "$scene" ]; then
    phase "WARNING: post_eval hooks skipped: they score the run's own scene (SCENE_USDZ= or NUREC_RUN=)"; return 0
  fi
  # The driver container can write log_dir: run nothing if aggregate/ is a link.
  if ! [[ "$log" =~ $DRIVER_PLUGIN_PATH_RE && "$scene" =~ $DRIVER_PLUGIN_PATH_RE ]] || [ ! -f "$scene" ] || [ -L "$scene" ] \
      || [ ! -d "$log/aggregate" ] || [ -L "$log/aggregate" ]; then
    phase "WARNING: post_eval hooks skipped: unexpected log directory or scene ($log, $scene)"; return 0
  fi
  file="${scene##*/}"
  for line in ${hooks[@]+"${hooks[@]}"}; do
    name="${line%% *}" mod="${line#* }"
    od="$PLUGIN_DIR/post-eval/$name" out="$PLUGIN_DIR/post-eval/$name/$name.json"
    if [ -e "$log/aggregate/$name.json" ] || [ -L "$log/aggregate/$name.json" ]; then
      phase "WARNING: post_eval $name skipped: aggregate/$name.json already exists (AlpaSim's own output is kept)"
      run_record param "post_eval.$name.status" skipped; continue
    fi
    tmo=$(( until - $(date +%s) ))
    [ "$tmo" -gt $(( DRIVER_PLUGIN_POST_EVAL_MIN * 60 )) ] && tmo=$(( DRIVER_PLUGIN_POST_EVAL_MIN * 60 ))
    if [ "$tmo" -lt 60 ]; then
      phase "WARNING: post_eval $name skipped: no time left before the billing guard"
      run_record param "post_eval.$name.status" skipped; continue
    fi
    if ! driver_plugin_out_dir "$od"; then
      phase "WARNING: post_eval $name skipped: cannot mount its output directory $od"
      run_record param "post_eval.$name.status" skipped; continue
    fi
    phase "post_eval $name: python -m $mod in $PLUGIN_IMG (no network, read-only log directory, timeout ${tmo}s)"
    t0=$(date +%s)
    driver_plugin_run "${tmo}s" "pai-post-eval-$name" "${DRIVER_PLUGIN_SANDBOX[@]}" --entrypoint /repo/.venv/bin/python \
        -v "$log:/mnt/log:ro" -v "$scene:/mnt/scene/$file:ro" -v "$od:/mnt/out" "$PLUGIN_IMG" \
        -I -m "$mod" --log-dir /mnt/log --scene "/mnt/scene/$file" --out "/mnt/out/$name.json" \
        < /dev/null > "$PLUGIN_DIR/post-eval/$name.log" 2>&1
    hrc=$?
    dur=$(( $(date +%s) - t0 ))
    # 137 before the limit: a SIGKILL from the container itself (the memory limit, say)
    case "$hrc" in
      0) status=scored ;; 3) status=nothing_to_score ;; 2) status=usage ;; 124) status=timeout ;;
      137) if [ "$dur" -ge "$tmo" ]; then status=timeout; else status=failed; fi ;;
      *) status=failed ;;
    esac
    run_record param "post_eval.$name.exit_code" "$hrc"
    run_record param "post_eval.$name.status" "$status"
    run_record param "post_eval.$name.duration_s" "$dur"
    # driver_plugin_run removed the container: /mnt/out cannot change
    if [ -f "$out" ] && [ ! -L "$out" ]; then
      sha=$(driver_plugin_sha "$out")
      if aws s3 cp "$out" "$s3/aggregate/$name.json" --only-show-errors --no-follow-symlinks; then
        up=$(( up + 1 ))
        run_record param "post_eval.$name.output" "$s3/aggregate/$name.json"
        run_record param "post_eval.$name.sha256" "$sha"
        run_record output "$s3/aggregate/$name.json" "post_eval_$name" "sha256:$sha"
        phase "post_eval $name: uploaded aggregate/$name.json (sha256 ${sha:0:12})"
      else
        phase "WARNING: post_eval $name: aggregate/$name.json could not be uploaded"
      fi
    elif [ "$hrc" = 0 ]; then
      phase "WARNING: post_eval $name exited 0 without writing its --out ($name.json)"
    fi
    if [ "$hrc" != 0 ]; then
      driver_plugin_show 20 "$PLUGIN_DIR/post-eval/$name.log"
      phase "WARNING: post_eval $name: exit $hrc ($status); the run's result does not change"
    fi
    driver_plugin_out_drop "$od"
  done
  phase "post_eval: $up of ${#hooks[@]} hook(s) uploaded an output to aggregate/"
  return 0
}

driver_plugin_check() {   # [--reuse <log_dir of a dry run>] <wizard arguments…> (the same as for the simulation)
  local cfg="$PLUGIN_DIR/dryrun/driver-config.yaml" compose="$PLUGIN_DIR/dryrun/docker-compose.yaml" from=""
  [ "${1:-}" = --reuse ] && { from="$2"; shift 2; }
  : "${PIN_DRIVER_PLUGIN_PIP:?pins.env not loaded (the runner loads it before sourcing driver_plugin.sh)}"
  # Fail before the 90-minute wizard run. A dry run takes up to 40 minutes: reuse this run's scene-cache dry run (the
  # same arguments).
  if [ -n "$from" ] && [ "$from/driver-config.yaml" -nt "$PLUGIN_DIR/check/info.json" ] \
      && [ "$from/docker-compose.yaml" -nt "$PLUGIN_DIR/check/info.json" ]; then
    cp "$from/driver-config.yaml" "$from/docker-compose.yaml" "$PLUGIN_DIR/dryrun/" \
      || { phase "FAIL: cannot copy the scene-cache dry run's configs from $from"; return 1; }
    phase "driver plugin: using the scene-cache dry run's driver-config.yaml and docker-compose.yaml (same arguments)"
  else
    phase "driver plugin: wizard dry run (no containers)"
    sudo -E env PATH="$PATH" timeout 40m "$HOME/.local/bin/uv" run alpasim_wizard "$@" wizard.dry_run=true \
        wizard.log_dir="$PLUGIN_DIR/dryrun" > "$PLUGIN_DIR/dryrun.log" 2>&1 \
      || { driver_plugin_show 30 "$PLUGIN_DIR/dryrun.log"; phase "FAIL: the wizard rejects the plugin driver config (log above)"; return 1; }
  fi
  [ -s "$cfg" ] || { driver_plugin_show 30 "$PLUGIN_DIR/dryrun.log"; phase "FAIL: the wizard dry run wrote no driver-config.yaml"; return 1; }
  # The IMDS block works only on a bridge network, and a WIZ_EXTRA such as wizard.debug_flags.use_localhost can give
  # the derived image host access.
  [ -s "$compose" ] || { driver_plugin_show 30 "$PLUGIN_DIR/dryrun.log"; phase "FAIL: the wizard dry run wrote no docker-compose.yaml"; return 1; }
  "$HOME/.local/bin/uv" run --with "${PIN_DRIVER_PLUGIN_PIP// /,}" python -I "$PLUGIN_PY" compose-check "$compose" --image "$PLUGIN_IMG" \
      > "$PLUGIN_DIR/compose-check.log" 2>&1 \
    || { driver_plugin_show 50 "$PLUGIN_DIR/compose-check.log"; phase "FAIL: the plugin image would run outside the IMDS drop (errors above)"; return 1; }
  phase "driver plugin: config merge and import of model $DRIVER_PLUGIN_MODEL in $PLUGIN_IMG (no network)"
  # Plugin code gets no other file of the dry run
  driver_plugin_run 10m pai-plugin-driver-check --network none --entrypoint /repo/.venv/bin/python \
      -v "$PLUGIN_DIR/check:/pai-check:ro" -v "$cfg:/pai-config/driver-config.yaml:ro" "$PLUGIN_IMG" \
      -I /pai-check/driver_plugin.py driver-check --config /pai-config/driver-config.yaml --info /pai-check/info.json \
      --model "$DRIVER_PLUGIN_MODEL" < /dev/null > "$PLUGIN_DIR/driver-check.log" 2>&1 \
    || { driver_plugin_show 30 "$PLUGIN_DIR/driver-check.log"; phase "FAIL: the plugin driver does not load (errors above)"; return 1; }
  phase "driver plugin: config and import check passed"
}

# Containers that plugin code can reach, stopped ones too: the derived image's and the compose ones (the driver mounts
# src/ and log_dir, which the runtime and controller run from).
driver_plugin_containers() {
  { sudo docker ps -aq --filter label=com.docker.compose.project
    [ -z "$PLUGIN_IMG" ] || sudo docker ps -aq --filter "ancestor=$PLUGIN_IMG"; } 2>/dev/null | sort -u
}

# Before the results are counted and uploaded: compose containers outlive a wizard failure, and can change tutorial/
# or swap a file between the link check and aws s3. Returns 1 if one remains.
driver_plugin_stop() {
  local c
  driver_plugin_enabled || return 0
  for c in $(driver_plugin_containers); do sudo docker rm -f "$c" >/dev/null 2>&1; done
  c=$(driver_plugin_containers | tr '\n' ' ')
  [ -z "$c" ] && return 0
  phase "FAIL: containers that plugin code can reach are still there after docker rm -f: $c"
  return 1
}

driver_plugin_cleanup() {   # for the EXIT trap
  driver_plugin_enabled || return 0
  # docker rmi -f does not stop a running container
  driver_plugin_stop
  [ -n "$PLUGIN_IMG" ] && sudo docker rmi -f "$PLUGIN_IMG" >/dev/null 2>&1
  # Keep the IMDS block: the EXIT trap's shutdown terminates the instance (Batch refuses plugins), and the remaining
  # containers get no credentials to the end.
  [ -n "$DRIVER_PLUGIN_WEIGHTS_DIR" ] && sudo rm -rf "$DRIVER_PLUGIN_WEIGHTS_DIR"
  [ -n "$DRIVER_PLUGIN_DATA_DIR" ] && sudo rm -rf "$DRIVER_PLUGIN_DATA_DIR"
  local d
  for d in "$PLUGIN_DIR"/post-eval/* "$PLUGIN_DIR/post-eval-check" "$PLUGIN_DIR/measure"; do
    [ -d "$d" ] && driver_plugin_out_drop "$d"
  done
  [ -n "$PLUGIN_DIR" ] && sudo rm -rf "$PLUGIN_DIR"
  DRIVER_PLUGIN_ACTIVE=0
  return 0
}
