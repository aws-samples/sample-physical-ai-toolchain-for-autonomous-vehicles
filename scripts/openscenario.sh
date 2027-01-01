#!/bin/bash
# =============================================================================
# openscenario.sh — AlpaSim OpenSCENARIO scenarios (OPENSCENARIO=s3://….xosc, OPENSCENARIO_TRACKS="Lead:4[,Cutter:7]":
# each entity except Ego on a NuRec track). Source this file. run_alpasim.sh uses it, bin/run-gpu.sh only the pre-launch
# checks. The rules live only in scripts/openscenario.py. esmini (MPL-2.0) is built unmodified from the pinned commit
# on this instance, not pushed, and runs without network or privileges (docs/design/openscenario.md D8).
# =============================================================================
# From pins.env. Only openscenario_image requires them: the pre-launch checks do not. (docs/pinned-dependencies.md)
ESMINI_REF="${ESMINI_REF:-${PIN_ESMINI_REF:-}}"
ESMINI_FMT_REF="${PIN_ESMINI_FMT_REF:-}"
ESMINI_BASE="${ESMINI_BASE:-${PIN_UBUNTU_2204:-}}"
ESMINI_BUILD_TIMEOUT=40m
ESMINI_RUN_TIMEOUT=10m
ESMINI_MEMORY=4g
ESMINI_PIDS=256
ESMINI_STEP_S=0.05   # s: half the AlpaSim control period of 100 ms
OSC_WORK="${OSC_WORK:-/home/ubuntu/openscenario}"
OSC_TOOL="${OSC_TOOL:-/opt/openscenario.py}"
# A Python with defusedxml: MAP_TOOLS_PYTHON on the instance, else PYTHON (the operator CLI's, in bin/run-gpu.sh)
osc_python() { "${MAP_TOOLS_PYTHON:-${PYTHON:-python3}}" "$@"; }
type phase >/dev/null 2>&1 || phase() { echo "[openscenario] $*"; }
type run_record >/dev/null 2>&1 || run_record() { :; }

# Pass explicitly the variables that openscenario.py env_errors reads: the caller's can be unexported.
openscenario_env() {   # <command>…
  env BUCKET="${BUCKET:-}" SCENE_USDZ="${SCENE_USDZ:-}" NUREC_RUN="${NUREC_RUN:-}" SCENE_IDS="${SCENE_IDS:-}" \
    SUITE="${SUITE:-}" TRAFFIC="${TRAFFIC:-replay}" EGO="${EGO:-closed}" RENDERER="${RENDERER:-nurec}" \
    WIZ_EXTRA="${WIZ_EXTRA:-}" START_OFFSET_US="${START_OFFSET_US:-}" EXCLUDE_OBJECTS="${EXCLUDE_OBJECTS:-}" \
    OPENSCENARIO="${OPENSCENARIO:-}" OPENSCENARIO_TRACKS="${OPENSCENARIO_TRACKS:-}" "$@"
}
openscenario_env_check() { openscenario_env python3 -I "$OSC_TOOL" env; }
openscenario_check() {   # <local .xosc>
  openscenario_env "${MAP_TOOLS_PYTHON:-${PYTHON:-python3}}" -I "$OSC_TOOL" check "$1" \
    --tracks "${OPENSCENARIO_TRACKS:-}" --env
}

openscenario_validate() {   # <output S3 prefix>
  local sum
  OSC_S3="$1"
  openscenario_env_check || { phase "FAIL: OPENSCENARIO settings (see the FAIL lines in the log; docs/openscenario.md)"; return 1; }
  rm -rf "$OSC_WORK"; mkdir -p "$OSC_WORK"
  aws s3 cp "$OPENSCENARIO" "$OSC_WORK/input.xosc" --quiet || { phase "FAIL: cannot read $OPENSCENARIO"; return 1; }
  sum=$(sha256sum "$OSC_WORK/input.xosc" | cut -c1-64)
  run_record input "$OPENSCENARIO" openscenario "sha256:$sum"   # also record a file that the check refuses
  openscenario_check "$OSC_WORK/input.xosc" \
    || { openscenario_upload; phase "FAIL: OpenSCENARIO file $OPENSCENARIO (see the FAIL lines in the log; docs/openscenario.md)"; return 1; }
  run_record param openscenario_tracks "$OPENSCENARIO_TRACKS"
  phase "openscenario: $OPENSCENARIO (sha256 ${sum:0:12}), tracks $OPENSCENARIO_TRACKS"
}

# Only apt and the fetch of the pinned commit use the network. The run stage holds only the binary.
# DOWNLOAD_EXTERNALS is OFF: it downloads OSG and more without checksums.
openscenario_dockerfile() {
  cat <<EOF
FROM $ESMINI_BASE AS build
RUN apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends \\
    g++ cmake make git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git init -q /src && cd /src && git remote add origin https://github.com/esmini/esmini.git \\
 && git fetch -q --depth 1 origin $ESMINI_REF && git checkout -q FETCH_HEAD \\
 && test "\$(git rev-parse HEAD)" = $ESMINI_REF \\
 && test "\$(git rev-parse HEAD:externals/fmt)" = $ESMINI_FMT_REF \\
 && git submodule update -q --init --depth 1 externals/fmt
RUN --network=none ! getent hosts github.com
RUN --network=none cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DDOWNLOAD_EXTERNALS=OFF -DUSE_OSG=OFF \\
    -DUSE_OSI=OFF -DUSE_SUMO=OFF -DUSE_IMPLOT=OFF -DUSE_PROJ=OFF -DUSE_GTEST=OFF -DBUILD_EXAMPLES=OFF \\
    -DBUILD_ODRPLOT=OFF -DBUILD_REPLAYER=OFF
RUN --network=none cmake --build /build --target esmini -j "\$(nproc)"
RUN --network=none f=\$(find /build -type f -name esmini -perm -u+x) && test "\$(echo "\$f" | wc -l)" = 1 \\
 && test -n "\$f" && cp "\$f" /esmini
FROM $ESMINI_BASE
COPY --from=build /esmini /usr/local/bin/esmini
USER 65534
ENTRYPOINT ["/usr/local/bin/esmini"]
EOF
}

openscenario_image() {
  local m="pins.env not loaded (the runner loads it before sourcing openscenario.sh)"
  : "${ESMINI_REF:?$m}" "${ESMINI_FMT_REF:?$m}" "${ESMINI_BASE:?$m}"
  [[ "$ESMINI_REF" =~ ^[0-9a-f]{40}$ ]] || { phase "FAIL: ESMINI_REF='$ESMINI_REF' must be a 40-hex commit"; return 1; }
  ESMINI_IMAGE="pai-esmini:${ESMINI_REF:0:12}"
  run_record code esmini https://github.com/esmini/esmini "$ESMINI_REF"
  if ! sudo docker image inspect "$ESMINI_IMAGE" >/dev/null 2>&1; then
    phase "openscenario: building esmini ${ESMINI_REF:0:12} (configure and build without network)"
    # No "# syntax=" line, so no frontend image is pulled. RUN --network uses the BuildKit built into Docker.
    openscenario_dockerfile | timeout "$ESMINI_BUILD_TIMEOUT" sudo env DOCKER_BUILDKIT=1 docker build --progress=plain -t "$ESMINI_IMAGE" - \
      > "$OSC_WORK/esmini-build.log" 2>&1 \
      || { tail -20 "$OSC_WORK/esmini-build.log"; phase "FAIL: esmini image build (openscenario/esmini-build.log)"; return 1; }
  fi
  run_record image "$ESMINI_IMAGE"   # the digest is resolved at finish
}

# esmini, a third-party parser of the operator's file, runs sandboxed with only resolved.xosc and map.xodr mounted.
# Its output goes to files, never to the runner log.
openscenario_run() {
  local dir="$OSC_WORK/esmini" rc f
  rm -rf "$dir"; mkdir -p "$dir"
  cp "$OSC_WORK/resolved.xosc" "$OSC_WORK/map.xodr" "$dir/" && sudo chown -R 65534:65534 "$dir" || return 1
  phase "openscenario: esmini (no network, read-only, uid 65534, no capabilities)"
  timeout "$ESMINI_RUN_TIMEOUT" sudo docker run --rm --network none --read-only --user 65534 --cap-drop ALL \
    --security-opt no-new-privileges --pids-limit "$ESMINI_PIDS" --memory "$ESMINI_MEMORY" -w /work -v "$dir:/work" \
    "$ESMINI_IMAGE" --headless --osc /work/resolved.xosc --fixed_timestep "$ESMINI_STEP_S" --csv_logger /work/esmini.csv \
    --ignore_odr_offset --disable_stdout --logfile_path /work/esmini.log > /dev/null 2>&1; rc=$?
  # Regular files only, never a symlink (openscenario.py apply checks again).
  for f in esmini.csv esmini.log; do
    rm -f "$OSC_WORK/$f"
    [ -f "$dir/$f" ] && [ ! -L "$dir/$f" ] && mv "$dir/$f" "$OSC_WORK/$f"
  done
  [ "$rc" = 0 ] || { phase "FAIL: esmini exited with $rc (openscenario/esmini.log)"; return 1; }
}

# Copy the work files (no symlinks) to <output>/openscenario/, also on failure.
openscenario_upload() {
  local f
  [ -n "${OSC_S3:-}" ] || return 0
  for f in input.xosc prepare.json resolved.xosc esmini.csv esmini.log report.json esmini-build.log; do
    [ -f "$OSC_WORK/$f" ] && [ ! -L "$OSC_WORK/$f" ] || continue
    aws s3 cp "$OSC_WORK/$f" "$OSC_S3/openscenario/$f" --quiet --no-follow-symlinks \
      || phase "WARNING: openscenario/$f not uploaded"
  done
}

openscenario_prepare() {   # <USDZ of the NuRec scene (this run's copy)>
  local n
  osc_python -I "$OSC_TOOL" prepare "$1" "$OSC_WORK/input.xosc" --tracks "$OPENSCENARIO_TRACKS" --work "$OSC_WORK" \
    --start-us "${START_OFFSET_US:-0}" --driver "${DRIVER:-}" \
    || { openscenario_upload; phase "FAIL: OpenSCENARIO on this scene (see the FAIL lines in the log and openscenario/prepare.json)"; return 1; }
  n=$(python3 -I -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["n_sim_steps"]))' "$OSC_WORK/prepare.json") \
    || { phase "FAIL: no n_sim_steps in prepare.json"; return 1; }
  OPENSCENARIO_ARGS=("runtime.simulation_config.n_sim_steps=$n")
  run_record param openscenario_n_sim_steps "$n"
  openscenario_image && openscenario_run || { openscenario_upload; return 1; }
  # Only check the esmini output here, before the clone: openscenario_apply writes the USDZ later.
  osc_python -I "$OSC_TOOL" apply "$1" --work "$OSC_WORK" --dry-run --esmini-ref "$ESMINI_REF" \
    || { openscenario_upload; phase "FAIL: esmini's output (see the FAIL lines in the log; openscenario/esmini.log)"; return 1; }
  openscenario_upload
}

# The rollout lasts the scenario only if the final wizard config (after the last override; a driver plugin brings its
# own) has the steps and control step of prepare.json.
#   openscenario_length_check <python command of the wizard's environment> -- <the wizard's overrides…>
openscenario_length_check() {
  local want got
  own_scene_wizard_cfg "$@" || return 1
  want=$(python3 -I -c 'import json, sys; r = json.load(open(sys.argv[1])); print(r["n_sim_steps"], r["control_timestep_us"])' \
    "$OSC_WORK/prepare.json") || return 1
  got=$(cut -d" " -f3,4 <<< "$OWN_WIZARD_CFG")
  [ "$got" = "$want" ] \
    || { phase "FAIL: the rollout would run '$got' (n_sim_steps, control_timestep_us of the wizard's config), the scenario needs '$want': its tracks end with the scenario (DRIVER_TIMING in openscenario.py)"; return 1; }
}

openscenario_apply() {   # <USDZ of the NuRec scene (this run's copy)>
  osc_python -I "$OSC_TOOL" apply "$1" --work "$OSC_WORK" --esmini-ref "$ESMINI_REF" \
    || { openscenario_upload; phase "FAIL: OpenSCENARIO track rewrite (see the FAIL lines in the log)"; return 1; }
  openscenario_upload
  phase "openscenario: tracks $OPENSCENARIO_TRACKS rewritten in this run's copy of the scene (${OPENSCENARIO_ARGS[*]})"
}
