#!/bin/bash
# =============================================================================
# own_scene.sh — prepare a NuRec scene of this pipeline (artifacts/last.usdz of launch nurec) for AlpaSim (source it).
#   prepare_own_scene <s3://…/last.usdz> [<dir> [<wizard overrides>…]] puts the USDZ in <dir> (default
#   /home/ubuntu/own-usdz) and sets OWN_ID, OWN_SCENE_ARGS and the other OWN_* values. START_OFFSET_US holds the start
#   in use afterwards. run_alpasim.sh, run_alpagym.sh and alpasim-drive share it.
# =============================================================================
type phase >/dev/null 2>&1 || phase() { echo "[own-scene] $*"; }

# Refuse a wizard override that sets the rollout start: only START_OFFSET_US sets it, so that the suite file, the map
# check and run.json use one value. alpasim_batch.py WIZ_EXTRA_START_KEYS has the same patterns (a test compares them).
own_scene_start_check() {   # [<wizard overrides>…]
  local x k
  for x in "$@"; do
    k="${x#"${x%%[!+~ ]*}"}"; k="${k%%[=@ ]*}"   # the Hydra key (cut as in run_alpasim.sh wizard_choices)
    case "$k" in
      runtime|runtime.simulation_config|start_time_offset_us|*.start_time_offset_us)
        phase "FAIL: '$x': set the rollout start of a scene from your drives with START_OFFSET_US=<us after the first rig pose> (the map check uses the same value)"
        return 1 ;;
    esac
  done
  [ -z "${START_OFFSET_US:-}" ] || [[ "$START_OFFSET_US" =~ ^(0|[1-9][0-9]{0,9})$ ]] \
    || { phase "FAIL: START_OFFSET_US must be us after the first rig pose, 0 or a positive integer (got '$START_OFFSET_US')"; return 1; }
}

# SCENE_START_US: the start of an NVIDIA scene in µs after its first rig pose (0 or empty = AUTO). It needs SCENE_UUID,
# as AlpaSim starts at a row of a suite CSV that names one artifact. A positive start is at least one shutter, because
# the first frame renders over the shutter before it.
scene_start_check() {
  [ -z "${SCENE_START_US:-}" ] && return 0
  [[ "$SCENE_START_US" =~ ^(0|[1-9][0-9]{0,9})$ ]] \
    || { phase "FAIL: SCENE_START_US must be us after the scene's first rig pose, 0 or a positive integer (got '$SCENE_START_US')"; return 1; }
  [ -n "${SCENE_UUID:-}" ] \
    || { phase "FAIL: SCENE_START_US needs SCENE_UUID: the start is a row of a scene-suite file that names the one artifact (its uuid in data/scenes/clip_catalog.csv)"; return 1; }
  [ "$SCENE_START_US" -eq 0 ] || [ "$SCENE_START_US" -ge "$OWN_FRAME_SHUTTER_US" ] \
    || { phase "FAIL: SCENE_START_US=$SCENE_START_US: an explicit start renders the first frame over the $OWN_FRAME_SHUTTER_US us before it, which would open before the first rig pose (use 0 for AUTO, or at least $OWN_FRAME_SHUTTER_US)"; return 1; }
}

# The sha256 identifies a scene: the ETag of a multipart or KMS object is no content hash. SCENE_SHA256 pins the bytes.
# The runner records SCENE_SHA256_GOT also without a pin. python3, because not every host has sha256sum.
scene_sha256_check() {   # <scene file>
  SCENE_SHA256_GOT=$(python3 -I -c 'import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
print(h.hexdigest())' "$1" 2>/dev/null)
  [[ "$SCENE_SHA256_GOT" =~ ^[0-9a-f]{64}$ ]] || { SCENE_SHA256_GOT=""; phase "FAIL: cannot hash the scene $1"; return 1; }
  [ -z "${SCENE_SHA256:-}" ] || [ "$SCENE_SHA256_GOT" = "$SCENE_SHA256" ] \
    || { phase "FAIL: scene sha256 $SCENE_SHA256_GOT is not $SCENE_SHA256 (the bytes that the scenario pins)"; return 1; }
}

# The S3 locations that SCENE_MAP may name: the same rule as stages.py check_locations (maps/: layout.py MAP_XODR_KEY)
own_scene_map_uri_ok() {   # <bucket> <s3 URI>
  [[ "$2" == "s3://$1/"* && "$2" != *..* ]] || return 1
  local key="${2#s3://"$1"/}"
  case "$key" in
    datasets/*|runs/*) [[ "$key" =~ ^[A-Za-z0-9._/-]+\.xodr$ ]] ;;
    maps/*) [[ "$key" =~ ^maps/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=[a-z0-9][a-z0-9-]{2,62}/run_id=[0-7][0-9a-hjkmnp-tv-z]{25}/map\.xodr$ ]] ;;
    *) return 1 ;;
  esac
}

# OWN_EGO_BOX=1 when the scene has a rig_bbox or an override sets simulation_config.vehicle. AlpaSim refuses a scene
# with neither, but only after the GPU set-up. Only a warning: a driver plugin or an AlpaGym config can pass vehicle.
own_scene_ego_box() {   # <scene.usdz> [<wizard overrides>…]
  local x
  OWN_EGO_BOX=0
  for x in "${@:2}" "${WIZ_EXTRA:-}"; do [[ "$x" == *simulation_config.vehicle* ]] && OWN_EGO_BOX=1; done
  python3 -c 'import json, sys, zipfile
t = json.loads(zipfile.ZipFile(sys.argv[1]).read("rig_trajectories.json")).get("rig_trajectories") or []
sys.exit(0 if t and all(x.get("rig_bbox") for x in t) else 1)' "$1" 2>/dev/null && OWN_EGO_BOX=1
  [ "$OWN_EGO_BOX" = 1 ] || phase "WARNING: your scene $OWN_ID has no ego box (rig_bbox is missing or null): AlpaSim refuses it (INVALID_SCENE: no vehicle config) unless the run passes ++runtime.simulation_config.vehicle={aabb_x_m:…,aabb_y_m:…,aabb_z_m:…,aabb_x_offset_m:…}; the lasting fix is the box in the NCore sequence (vehicle-bbox, rig.yaml vehicle_bbox) and a new \`launch nurec\` run"
}

# Prints "<n> <class>:<k>,…" of the tracks with 3 s or more of poses from <start offset> to the last rig pose: AlpaSim
# takes only those (min_traffic_duration_us). run_nurec.sh also reads it.
own_scene_track_counts() {   # <scene.usdz> <start offset µs>
  python3 -I - "$1" "$2" <<'PY2' 2>/dev/null
import json, re, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
rig = [int(t) for t in json.loads(z.read("rig_trajectories.json"))["rig_trajectories"][0]["T_rig_world_timestamps_us"]]
start, end, n, by = min(rig) + int(sys.argv[2]), max(rig), 0, {}
for seq in json.loads(z.read("sequence_tracks.json")).values():
    td = seq["tracks_data"]
    names = td.get("tracks_label_class") or []
    for i, ts in enumerate(td["tracks_timestamps_us"]):
        t = [int(x) for x in ts if start <= int(x) <= end]
        if t and max(t) - min(t) >= 3_000_000:
            c = names[i] if i < len(names) and isinstance(names[i], str) else ""
            c = c if re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", c) else "other"
            n, by[c] = n + 1, by.get(c, 0) + 1
print(n, ",".join(f"{c}:{k}" for c, k in sorted(by.items())))
PY2
}

# OWN_SCENE_TRACKS: the count from the rollout start (empty = unreadable). Information only.
own_scene_tracks() {   # <scene.usdz>
  local out
  out=$(own_scene_track_counts "$1" "${START_OFFSET_US:-0}") && OWN_SCENE_TRACKS=${out%% *} || OWN_SCENE_TRACKS=""
  [ "$OWN_SCENE_TRACKS" != 0 ] || phase "WARNING: your scene $OWN_ID has no track of 3 s or more after the rollout start (sequence_tracks.json): no other road user, so its collision and obstacle gates will be NO_ACTORS (put such scenes in a library of their own)"
}

# The render window of a frame without an exposure: the longest shutter_duration_us of the driver configs at ALPASIM_REF
OWN_FRAME_SHUTTER_US=30000
OWN_SUITE_ID=pai_own_scene   # the stem of the suite CSV is the suite ID (scene_suite_id_from_csv_path)
# The one-row clip catalog and AUTO suite go to <dir>.pai-own-scene/: the renderer mounts <dir>, which holds the scene
# only. The catalog row is the one that the wizard's scan_local_usdz_directory writes, so the manager links the file
# as a local artifact.
own_scene_suite_files() {   # <dir with scene.usdz>
  local d out
  d=$(realpath "$1") && [[ "$d" =~ ^[A-Za-z0-9._/-]+$ ]] \
    || { phase "FAIL: the scene folder $1 must be a path of [A-Za-z0-9._/-] (it goes into the wizard's overrides)"; return 1; }
  out="$d.pai-own-scene"; mkdir -p "$out"
  python3 - "$d/scene.usdz" "$out/clip_catalog.csv" "$out/$OWN_SUITE_ID.csv" <<'PY2' || { phase "FAIL: cannot write the scene's clip catalog and suite (metadata.yaml needs uuid and scene_id)"; return 1; }
import csv, datetime, sys, zipfile
usdz, catalog, suite = sys.argv[1:4]
meta = {}
for line in zipfile.ZipFile(usdz).read("metadata.yaml").decode().splitlines():
    if line and line[0] not in " #-" and ":" in line:
        k, v = line.split(":", 1)
        meta.setdefault(k.strip(), v.strip().strip("'\""))
uuid, clip_id = meta.get("uuid", ""), meta.get("scene_id", "")
if not uuid or not clip_id:
    sys.exit(1)
with open(catalog, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["uuid", "clip_id", "nre_version_string", "path", "last_modified", "artifact_repository", "hf_revision"])
    w.writerow([uuid, clip_id, meta.get("version_string") or "unknown", usdz,
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "local", ""])
with open(suite, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["clip_id", "uuid", "event_t0_us"])
    w.writerow([clip_id, uuid, "AUTO"])
PY2
  OWN_SUITE_CSV="$out/$OWN_SUITE_ID.csv"
  OWN_SCENE_ARGS+=("scenes.clip_catalog_csvs=['$out/clip_catalog.csv']" "scenes.suite_configs=[{csv_path:'$OWN_SUITE_CSV',t0_offset_us:0}]")
}

# OWN_WIZARD_CFG="OWN_START_CFG <force_gt_duration_us> <n_sim_steps> <control_timestep_us>", from the wizard's Hydra
# composition of the overrides (no scene, no Docker). Args: <python command of the wizard's env> -- <overrides…>
own_scene_wizard_cfg() {
  local run=() hd
  OWN_WIZARD_CFG=""
  while [ $# -gt 0 ] && [ "$1" != -- ]; do run+=("$1"); shift; done
  shift
  hd=$(mktemp -d) || return 1
  cat > "$hd/compose.py" <<'PY2'
from alpasim_wizard.setup_omegaconf import main_wrapper


def show(cfg):
    s = cfg.runtime.simulation_config
    print("OWN_START_CFG", int(s.force_gt_duration_us), int(s.n_sim_steps), int(s.control_timestep_us))


main_wrapper(show)
PY2
  OWN_WIZARD_CFG=$("${run[@]}" "$hd/compose.py" "$@" "hydra.run.dir=$hd/out" hydra.output_subdir=null hydra.job.chdir=false \
      hydra/job_logging=none hydra/hydra_logging=none 2>"$hd/err" | grep '^OWN_START_CFG ' | tail -1)
  if [ -z "$OWN_WIZARD_CFG" ]; then
    tail -15 "$hd/err"; rm -rf "$hd"
    phase "FAIL: could not read force_gt_duration_us and n_sim_steps from the wizard's config (above)"; return 1
  fi
  rm -rf "$hd"
}

# Write event_t0_us = START_OFFSET_US + force_gt_duration_us (of the driver config) into the suite before the wizard
# runs. The wizard refuses a scene shorter than its horizon, so OWN_START_ARGS lowers n_sim_steps to what fits: the
# caller appends it last. Run it in the AlpaSim tree, e.g.
#   own_scene_start_resolve "$HOME/.local/bin/uv" run python -- "${WIZ_ARGS[@]}"
own_scene_start_resolve() {
  local run=() cfg line
  OWN_START_ARGS=()
  [ "${OWN_START_PENDING:-0}" = 1 ] || return 0
  while [ $# -gt 0 ] && [ "$1" != -- ]; do run+=("$1"); shift; done
  shift
  [ ${#run[@]} -gt 0 ] && [ -s "${OWN_SUITE_CSV:-}" ] \
    || { phase "FAIL: own_scene_start_resolve needs a command and a prepared scene suite"; return 1; }
  own_scene_wizard_cfg "${run[@]}" -- "$@" || return 1
  line="$OWN_WIZARD_CFG"
  cfg=$(python3 - "$USDZ_DIR/scene.usdz" "$OWN_SUITE_CSV" "$START_OFFSET_US" $line <<'PY2'
import csv, sys, zipfile
usdz, suite, off, _, fgt, n_sim, ctl = sys.argv[1:8]
off, fgt, n_sim, ctl = int(off), int(fgt), int(n_sim), int(ctl)
m = zipfile.ZipFile(usdz).read("metadata.yaml").decode().splitlines()
i = m.index("time_range:")
tr = {l.split(":")[0].strip(): int(l.split(":")[1]) for l in m[i + 1:i + 3]}
dur = tr["end"] - tr["start"]
# the horizon of the runtime: whole control steps from T0 + off to the last pose (the wizard checks off + n * ctl <= dur)
fit = (dur - 1 - off) // ctl
if fit < 1:
    print(f"FAIL: the scene lasts {dur} us and the start is {off} us: no control step ({ctl} us) fits after it")
    sys.exit(0)
rows = list(csv.reader(open(suite)))
rows[1][2] = str(off + fgt)
with open(suite, "w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
print("OK", off + fgt, fgt, min(n_sim, fit), n_sim)
PY2
)
  case "$cfg" in
    OK*) read -r _ OWN_START_POLICY_US OWN_START_FGT_US NSTEPS NSTEPS0 <<< "$cfg" ;;
    *) [ -n "$cfg" ] || cfg="FAIL: could not set the start of the scene"; phase "$cfg"; return 1 ;;
  esac
  phase "scene of your own: start ${START_OFFSET_US} µs after the first rig pose = policy_start_us ${OWN_START_POLICY_US} (force_gt_duration_us ${OWN_START_FGT_US})"
  if [ "$NSTEPS" -lt "$NSTEPS0" ]; then
    OWN_START_ARGS+=("runtime.simulation_config.n_sim_steps=$NSTEPS")
    phase "scene of your own: the recording after the start fits $NSTEPS of $NSTEPS0 control steps: n_sim_steps lowered to $NSTEPS (an explicit start refuses a shorter scene)"
  fi
}

# The same for an NVIDIA scene (SCENE_START_US > 0) and its suite file. The scene is not on the host, so the horizon is
# not fitted. Run it in the AlpaSim tree after the overrides are final: <suite csv> <python command> -- <overrides…>
scene_start_resolve() {
  local suite="$1" run=() fgt
  shift
  while [ $# -gt 0 ] && [ "$1" != -- ]; do run+=("$1"); shift; done
  shift
  [ -n "${SCENE_START_US:-}" ] && [ "$SCENE_START_US" != 0 ] || return 0
  [ ${#run[@]} -gt 0 ] && [ -s "$suite" ] \
    || { phase "FAIL: scene_start_resolve needs a command and the scene's suite file"; return 1; }
  own_scene_wizard_cfg "${run[@]}" -- "$@" || return 1
  read -r _ fgt _ <<< "$OWN_WIZARD_CFG"
  python3 - "$suite" "$SCENE_START_US" "$fgt" <<'PY2' || { phase "FAIL: could not write the scene's start into $suite"; return 1; }
import csv, sys
suite, off, fgt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = list(csv.reader(open(suite)))
rows[1][2] = str(off + fgt)
with open(suite, "w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
PY2
  phase "NVIDIA scene: start ${SCENE_START_US} us after the first rig pose = policy_start_us $((SCENE_START_US + fgt)) (force_gt_duration_us ${fgt})"
}

prepare_own_scene() {
  OWN_SCENE_ARGS=(); OWN_MAP_SHA256=""; OWN_SCENE_HAS_MAP=""; OWN_GROUND=""; OWN_GROUND_HEIGHT=""; OWN_SCENE_TRACKS=""
  OWN_START_PENDING=0; OWN_SUITE_CSV=""; OWN_MAP_STANDIN=0; OWN_MAP_STANDIN_SHA256=""
  SCENE_SHA256_GOT=""
  own_scene_start_check "${@:3}" || return 1
  case "${GROUND:-auto}" in auto|none) ;; *) phase "FAIL: GROUND=${GROUND} (use auto or none)"; return 1 ;; esac
  USDZ_DIR="${2:-/home/ubuntu/own-usdz}"
  rm -rf "$USDZ_DIR"; mkdir -p "$USDZ_DIR"
  aws s3 cp "$1" "$USDZ_DIR/scene.usdz" --quiet || { phase "FAIL: cannot download $1"; return 1; }
  # The downloaded bytes, before this run's copy changes
  scene_sha256_check "$USDZ_DIR/scene.usdz" || return 1
  OWN_ID=$(python3 - "$USDZ_DIR/scene.usdz" <<'PY2'
import sys, zipfile
for line in zipfile.ZipFile(sys.argv[1]).read("metadata.yaml").decode().splitlines():
    if line.startswith("scene_id:"):
        print(line.split(":", 1)[1].strip().strip("'\""))
PY2
)
  [ -n "$OWN_ID" ] || { phase "FAIL: no scene_id in metadata.yaml of $1"; return 1; }
  # scene_id goes into the suite CSVs and Hydra overrides: only name characters, so that a scene author cannot change
  # the run's config with ' or ${…}. Do not log the value.
  [[ "$OWN_ID" =~ ^[A-Za-z0-9._-]{1,128}$ ]] \
    || { phase "FAIL: scene_id in metadata.yaml of $1 is not 1-128 characters of [A-Za-z0-9._-]"; return 1; }
  own_scene_ego_box "$USDZ_DIR/scene.usdz" "${@:3}"
  # AlpaSim reads track times as uint64, and a NuRec scene can have negative ones (a preroll of about 50 ms before the
  # first rig pose). Drop only those samples. Do not shift all times: the reconstruction's dynamic objects keep theirs.
  python3 - "$USDZ_DIR/scene.usdz" <<'PY2' || { phase "FAIL: could not clean negative track timestamps"; return 1; }
import json, os, sys, zipfile
src = sys.argv[1]; tmp = src + ".tmp"
with zipfile.ZipFile(src) as zin:
    tracks = json.loads(zin.read("sequence_tracks.json"))
    dropped_samples = dropped_tracks = 0
    for seq in tracks.values():
        td, cd = seq["tracks_data"], seq["cuboidtracks_data"]
        keep = []
        for i, ts in enumerate(td["tracks_timestamps_us"]):
            idx = [j for j, t in enumerate(ts) if t >= 0]
            dropped_samples += len(ts) - len(idx)
            td["tracks_timestamps_us"][i] = [ts[j] for j in idx]
            td["tracks_poses"][i] = [td["tracks_poses"][i][j] for j in idx]
            if idx:
                keep.append(i)
        dropped_tracks += len(td["tracks_id"]) - len(keep)
        for k in ("tracks_id", "tracks_label_class", "tracks_flags", "tracks_timestamps_us", "tracks_poses"):
            td[k] = [td[k][i] for i in keep]
        cd["cuboids_dims"] = [cd["cuboids_dims"][i] for i in keep]   # per-track, must stay aligned
    if dropped_samples == 0:
        print("tracks: no negative timestamps"); sys.exit(0)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            if info.filename == "sequence_tracks.json":
                zout.writestr(info.filename, json.dumps(tracks))
            else:
                with zin.open(info) as f, zout.open(zipfile.ZipInfo(info.filename, info.date_time), "w", force_zip64=True) as g:
                    while chunk := f.read(1 << 24):
                        g.write(chunk)
os.replace(tmp, src)
print(f"tracks: dropped {dropped_samples} samples before the rig start ({dropped_tracks} tracks became empty)")
PY2
  # A camera frame is [exposure start, end] in µs, and the end must be after the start. A frame with start = end (a
  # Boreas import) opens OWN_FRAME_SHUTTER_US before its time. "|early": the first frame opens before the first pose.
  OWN_FRAMES=$(python3 - "$USDZ_DIR/scene.usdz" "$OWN_FRAME_SHUTTER_US" <<'PY2'
import json, os, sys, zipfile
src = sys.argv[1]; tmp = src + ".tmp"; shutter = int(sys.argv[2])
with zipfile.ZipFile(src) as zin:
    if "rig_trajectories.json" not in zin.namelist():
        sys.exit(0)
    rig = json.loads(zin.read("rig_trajectories.json"))
    fixed, early = {}, False
    for traj in rig.get("rig_trajectories") or []:
        for cam, frames in (traj.get("cameras_frame_timestamps_us") or {}).items():
            for f in frames:
                if isinstance(f, list) and len(f) >= 2 and all(isinstance(v, int) for v in f[:2]) and f[0] == f[1]:
                    f[0] -= shutter
                    fixed[cam.split("@", 1)[0]] = fixed.get(cam.split("@", 1)[0], 0) + 1
        poses = [t for t in traj.get("T_rig_world_timestamps_us") or [] if isinstance(t, int)]
        starts = [f[0] for v in (traj.get("cameras_frame_timestamps_us") or {}).values() for f in v[:1] if isinstance(f, list) and f]
        early = early or bool(fixed and poses and starts and min(starts) < min(poses))
    if not fixed:
        sys.exit(0)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            if info.filename == "rig_trajectories.json":
                zout.writestr(info.filename, json.dumps(rig))
            else:
                with zin.open(info) as f, zout.open(zipfile.ZipInfo(info.filename, info.date_time), "w", force_zip64=True) as g:
                    while chunk := f.read(1 << 24):
                        g.write(chunk)
os.replace(tmp, src)
print(f"camera frames without an exposure (start = end) now start {shutter} us before their time: "
      + ", ".join(f"{c} {n}" for c, n in sorted(fixed.items())) + ("|early" if early else ""))
PY2
) || { phase "FAIL: could not give the camera frames an exposure"; return 1; }
  OWN_FRAME_EARLY=0
  if [ -n "$OWN_FRAMES" ]; then
    phase "scene of your own: ${OWN_FRAMES%|early}"
    [ "${OWN_FRAMES##*|}" != early ] || OWN_FRAME_EARLY=1
  fi
  phase "scene of your own: $OWN_ID from $1"
  # The one-row catalog and suite replace the checked-in ones: this run needs no other scene.
  own_scene_suite_files "$USDZ_DIR" || return 1
  # START_OFFSET_US: the rollout start in µs after the first rig pose T0 (0 = AUTO). The first policy timestamp is
  # T0 + START_OFFSET_US. A scene that starts at time 0 (public NCore clips) keeps its time base and delays the start by
  # at least one control step of the driver. The default is above the largest bundled control step (533 ms).
  SCENE_T0=$(python3 -c "import sys, zipfile; m = zipfile.ZipFile(sys.argv[1]).read('metadata.yaml').decode().splitlines(); i = m.index('time_range:'); print(next(l.split(':')[1].strip() for l in m[i+1:i+3] if l.strip().startswith('start:')))" "$USDZ_DIR/scene.usdz" 2>/dev/null)
  if [ "${SCENE_T0:-}" = 0 ]; then
    local dflt=600000   # the same as map_check.py OWN_SCENE_START_OFFSET_US
    OWN_MIN_START_US=100000
    [ "${DRIVER:-}" != vavam ] || OWN_MIN_START_US=500000   # the control step of vavam_configs.yaml
    # omnidreams: +chunking=8frame makes the control step one chunk (scene.py CONTROL_STEP_US)
    local who="${DRIVER:-this driver}"
    [ "${RENDERER:-}" != omnidreams ] || { OWN_MIN_START_US=266664; who="RENDERER=omnidreams"; }
    # sim-auto: one chunk of 12 frames (cosmos3_sim_auto.yaml) (D44)
    [ "${RENDERER:-}" != sim-auto ] || { OWN_MIN_START_US=399996; who="RENDERER=sim-auto"; }
    # catk reads 1 s of history (11 steps of 100 ms) before the start
    [ "${TRAFFIC:-replay}" != catk ] || { OWN_MIN_START_US=1000000; dflt=1000000; who="TRAFFIC=catk (its 1 s of history)"; }
    START_OFFSET_US="${START_OFFSET_US:-$dflt}"
    [ "$START_OFFSET_US" -ge "$OWN_MIN_START_US" ] \
      || { phase "FAIL: START_OFFSET_US=$START_OFFSET_US: this scene's time range starts at 0 and the start must be at least one control step of the driver (use at least $OWN_MIN_START_US for $who; the default is $dflt)"; return 1; }
  fi
  # An explicit start renders the first frame over [start - shutter, start), which must not open before the first pose
  if [ "$OWN_FRAME_EARLY" = 1 ] && [ -z "${START_OFFSET_US:-}" ]; then
    START_OFFSET_US="$OWN_FRAME_SHUTTER_US"
    phase "scene of your own: the first camera frame's shutter opens before the first rig pose: the rollout starts $OWN_FRAME_SHUTTER_US µs (one shutter) after it"
  fi
  START_OFFSET_US="${START_OFFSET_US:-0}"
  if [ "$OWN_FRAME_EARLY" = 1 ] && [ "$START_OFFSET_US" = 0 ]; then
    phase "WARNING: the first camera frame's shutter opens before the first rig pose: with START_OFFSET_US=0 (AUTO) AlpaSim renders that frame over a window before the first pose; an explicit start avoids it"
  fi
  if [ "$START_OFFSET_US" -gt 0 ] && [ "$START_OFFSET_US" -lt "$OWN_FRAME_SHUTTER_US" ]; then
    phase "FAIL: START_OFFSET_US=$START_OFFSET_US: an explicit start renders the first frame over the $OWN_FRAME_SHUTTER_US µs before it, which would open before the first rig pose (use 0 for AUTO, or at least $OWN_FRAME_SHUTTER_US)"
    return 1
  fi
  phase "scene of your own: time range starts at ${SCENE_T0:-?} µs: rollout starts ${START_OFFSET_US} µs after the first rig pose"
  OWN_START_PENDING=0; [ "$START_OFFSET_US" = 0 ] || OWN_START_PENDING=1   # 1: own_scene_start_resolve sets event_t0_us
  own_scene_tracks "$USDZ_DIR/scene.usdz"
  # After the start (the map check uses the poses from it, as AlpaSim does) and before the route generator
  if [ -n "${SCENE_MAP:-}" ]; then own_scene_map "$USDZ_DIR" || return 1
  else own_scene_standin_map "$USDZ_DIR" || return 1; fi
  own_scene_ground "$USDZ_DIR" || return 1
  local has_map=0
  python3 -c "import sys, zipfile; sys.exit(0 if 'map.xodr' in zipfile.ZipFile(sys.argv[1]).namelist() else 1)" "$USDZ_DIR/scene.usdz" \
    && has_map=1
  OWN_SCENE_HAS_MAP="$has_map"
  # catk needs a surveyed map: stop before the GPU set-up
  if [ "${TRAFFIC:-replay}" = catk ] && [ "$has_map" = 0 ]; then
    phase "FAIL: TRAFFIC=catk needs a map in the own scene (CATK predicts the other agents from its lanes, road boundaries and crosswalks): add SCENE_MAP=s3://…/map.xodr, or TRAFFIC=replay"
    return 1
  fi
  if [ "${TRAFFIC:-replay}" = catk ] && [ "$OWN_MAP_STANDIN" = 1 ]; then
    phase "FAIL: TRAFFIC=catk needs a surveyed map: the stand-in map has one lane along your path (add SCENE_MAP=s3://…/map.xodr, or TRAFFIC=replay)"
    return 1
  fi
  # The default route generator (MAP) follows the lanes of map.xodr: without a map, use RECORDED (the recorded ego path)
  if [ -z "${ROUTE_GENERATOR:-}" ] && [ "$has_map" = 0 ]; then
    ROUTE_GENERATOR=RECORDED
    phase "own scene has no map: route from the recorded ego path (off-road / wrong-lane metrics unavailable)"
    # The scene score needs the 'offroad' metric: without a map, turn it off
    if [ "${SCENE_SCORE:-0}" != 1 ] && [[ "${WIZ_EXTRA:-}" != *scene_score* ]]; then
      OWN_SCENE_ARGS+=("eval.scene_score.enabled=false")
    fi
  fi
  if [ -n "${ROUTE_GENERATOR:-}" ]; then OWN_SCENE_ARGS+=("runtime.simulation_config.route_generator_type=$ROUTE_GENERATOR"); fi
}

# AlpaSim's physics needs mesh_ground.ply, and a camera-only scene has none. GROUND=auto adds a flat plane at the rig's
# ground height when it is missing. A real ground mesh needs a prepared scene (docs/nurec-alpasim-extras.md).
# run.json records OWN_GROUND and OWN_GROUND_HEIGHT.
own_scene_ground() {   # <dir>
  local here out
  here=$(dirname "${BASH_SOURCE[0]}")
  [ -f "$here/usdz_add_flat_ground.py" ] && [ -f "$here/scene_edit_usdz.py" ] \
    || { phase "FAIL: the scene of your own needs usdz_add_flat_ground.py and scene_edit_usdz.py next to own_scene.sh (GROUND=none skips them)"; return 1; }
  out=$(python3 -I "$here/usdz_add_flat_ground.py" "$1/scene.usdz" --mode "${GROUND:-auto}") \
    || { phase "FAIL: could not check or add the ground mesh (message above)"; return 1; }
  OWN_GROUND=$(python3 -c 'import json, sys; print(json.loads(sys.argv[1])["ground"])' "$out")
  OWN_GROUND_HEIGHT=$(python3 -c 'import json, sys; h = json.loads(sys.argv[1])["height"]; print("" if h is None else h)' "$out")
  case "$OWN_GROUND" in
    added) phase "scene of your own has no mesh_ground.ply: added a flat ground at z=$OWN_GROUND_HEIGHT m from the rig poses (flat-site approximation: no slopes or kerbs; GROUND=none turns it off, --scene-usdz takes a prepared scene)" ;;
    present) phase "scene of your own has a mesh_ground.ply: kept" ;;
    *) phase "GROUND=none: the scene's mesh_ground.ply is as it is (AlpaSim physics needs one)" ;;
  esac
}

# The cameras that a driver needs in the scene's rig, checked before the GPU set-up (empty = not checked). vavam's is
# the logical_id of its extra camera in driver/vavam_configs.yaml.
OWN_FOUR_CAMERAS="camera_front_wide_120fov camera_front_tele_30fov camera_cross_left_120fov camera_cross_right_120fov"
own_scene_driver_cameras() {   # <driver>
  case "$1" in
    alpamayo1|alpamayo1_5|alpamayo1_5_cfg_guidance) echo "$OWN_FOUR_CAMERAS" ;;
    alpamayo2_edge) own_scene_render_cameras alpamayo2_edge ;;
    alpamayo2_edge_1cam) echo "${FRONT_CAMERA:-camera_front_wide_120fov}" ;;
    vavam|*_1cam) echo "camera_front_wide_120fov" ;;
  esac
}
# Stop when the scene's rig lacks a camera that <who> needs. NuRec adds "@<sequence>" to each camera key.
own_scene_check_cameras() {   # <scene.usdz> <who> <cameras needed, space-separated>
  local have miss=() c
  [ -n "$3" ] || return 0
  have=$(python3 -I -c 'import json, sys, zipfile
t = json.loads(zipfile.ZipFile(sys.argv[1]).read("rig_trajectories.json")).get("rig_trajectories") or []
print(" ".join(sorted({c.split("@", 1)[0] for s in t if isinstance(s, dict) for c in (s.get("cameras_frame_timestamps_us") or {})})))' "$1" 2>/dev/null) \
    || { phase "WARNING: could not read the cameras of the scene's rig: the driver's cameras are not checked"; return 0; }
  [ -n "$have" ] || return 0
  for c in $3; do [[ " $have " == *" $c "* ]] || miss+=("$c"); done
  [ "${#miss[@]}" = 0 ] && return 0
  phase "FAIL: $2 needs the cameras ${miss[*]}, which this scene does not have (its cameras: $have). A scene with only camera_front_wide_120fov runs in pai launch alpasim with --driver alpamayo1_5_1cam, alpamayo2_edge_1cam or vavam; --driver alpamayo2_edge_1cam --front-camera <camera> takes a front camera of another name"
  return 1
}

# launch alpagym takes scenes of NuRec 26.04 or earlier (that of ALPAGYM_ALPASIM_REF). An unknown release only warns.
own_scene_check_alpagym_nurec() {   # <scene.usdz>
  local v
  v=$(python3 -I -c 'import re, sys, zipfile
t = zipfile.ZipFile(sys.argv[1]).read("metadata.yaml").decode("utf-8", "replace")
print(*re.search(r"""^version_string:\s*["\x27]?(\d+)\.(\d+)""", t, re.M).groups())' "$1" 2>/dev/null) \
    || { phase "WARNING: could not read the NuRec release of the scene (metadata.yaml version_string): not checked for AlpaGym"; return 0; }
  [ $((10#${v% *} * 100 + 10#${v#* })) -gt 2604 ] || return 0
  phase "FAIL: NuRec ${v/ /.} reconstructed this scene; launch alpagym takes scenes of NuRec 26.04 or earlier. Train on NVIDIA scenes (launch alpagym without --nurec-run or --nurec-runs), or drive this scene with launch alpasim"
  return 1
}

# The Hydra key of each wizard override, one per line
own_scene_keys() {   # [<wizard overrides>…]
  local x k
  for x in "$@"; do k="${x#"${x%%[!+~ ]*}"}"; printf '%s\n' "${k%%[=@ ]*}"; done
}

# Ego mask off: AlpaSim's default (hyperion_8_1) pastes the hood of NVIDIA's test car over every frame, and there is no
# hood image of this vehicle (a rig.yaml ego_mask is a training mask). A wizard override wins. run.json params.ego_mask.
own_scene_ego_mask() {   # [<wizard overrides>…]
  if own_scene_keys "$@" | grep -q 'ego_mask_rig_config_id$'; then
    OWN_EGO_MASK=wiz_extra; phase "scene of your own: ego mask as the wizard overrides set it"; return 0
  fi
  OWN_EGO_MASK=off
  OWN_SCENE_ARGS+=("runtime.simulation_config.ego_mask_rig_config_id=null")
  phase "scene of your own: ego mask off (AlpaSim's default hyperion_8_1 pastes the hood of NVIDIA's test car on each frame; the renderer has no hood image of this vehicle)"
}

# The logical_id of each entry of the driver's simulation_config.cameras, in order (the index is the <i> of
# cameras.<i>), as in driver/alpamayo_configs.yaml at ALPASIM_REF and the plugins' configs/driver/
own_scene_render_cameras() {   # <driver>
  case "$1" in
    alpamayo1|alpamayo1_5|alpamayo1_5_cfg_guidance|alpamayo2) echo "$OWN_FOUR_CAMERAS" ;;
    alpamayo2_edge_1cam) echo "${FRONT_CAMERA:-camera_front_wide_120fov}" ;;
    alpamayo1_5_1cam|a2e_robotics_1cam) echo camera_front_wide_120fov ;;
    alpamayo2_edge) echo camera_cross_left_120fov camera_front_wide_120fov camera_cross_right_120fov \
      camera_rear_left_70fov camera_rear_right_70fov camera_front_tele_30fov ;;
  esac
}
# MIN_FRAME_HW (height width) of AlpaSim's alpamayo_base.py
own_scene_min_hw() {   # <driver>
  case "$1" in alpamayo1|alpamayo1_5|alpamayo1_5_cfg_guidance|alpamayo1_5_1cam) echo "320 576" ;; esac
}
# Render each camera of the driver at its size in the scene: the renderer scales another size to the driver's with its
# own aspect ratio (640x480 renders at 1900x1425). VaVAM keeps its size: its 288x512 crop refuses the 853x480 frames of
# a 640x480 scene. OWN_CAMERAS goes to run.json params.cameras.
own_scene_cameras() {   # <scene.usdz> <driver> [<wizard overrides>…]
  local order sizes low mh mw i cam w h got=()
  if own_scene_keys "${@:3}" | grep -Eq '(^|[./])cameras(\.|$)'; then
    OWN_CAMERAS=wiz_extra; phase "scene of your own: cameras as the wizard overrides set them"; return 0
  fi
  OWN_CAMERAS=driver
  [ "$2" != vavam ] || { phase "scene of your own: --driver vavam renders its own camera at its own size (extra_cameras of driver/vavam_configs.yaml), as on an NVIDIA scene"; return 0; }
  order=$(own_scene_render_cameras "$2")
  [ -n "$order" ] || { phase "scene of your own: --driver $2 keeps its camera sizes (its camera list is not known here; --wiz-extra 'runtime.simulation_config.cameras=[…]' sets them)"; return 0; }
  # "<index> <logical_id> <w> <h>" for each camera of the driver that the scene has
  # shellcheck disable=SC2086  # $order: logical IDs
  sizes=$(python3 -I - "$1" $order <<'PY'
import json, sys, zipfile
size = {}
try:
    for c in json.loads(zipfile.ZipFile(sys.argv[1]).read("rig_trajectories.json"))["camera_calibrations"].values():
        w, h = (int(v) for v in c["camera_model"]["parameters"]["resolution"])
        size.setdefault(c["logical_sensor_name"], (w, h))
except (OSError, KeyError, TypeError, ValueError, AttributeError, zipfile.BadZipFile):
    sys.exit(2)
for i, cam in enumerate(sys.argv[2:]):
    if cam in size and all(0 < v <= 16384 for v in size[cam]):
        print(i, cam, *size[cam])
PY
) && [ -n "$sizes" ] \
    || { phase "WARNING: no size of a camera of --driver $2 in the scene (camera_calibrations of rig_trajectories.json): the driver's sizes stay"; return 0; }
  low=$(own_scene_min_hw "$2"); read -r mh mw <<< "${low:-0 0}"
  while read -r i cam w h; do
    [ "$h" -ge "$mh" ] && [ "$w" -ge "$mw" ] \
      || { phase "FAIL: --driver $2 takes frames of at least ${mw}x${mh} (MIN_FRAME_HW of AlpaSim), and the scene's $cam is ${w}x${h}: use --driver vavam or alpamayo2_edge_1cam, or give the size with --wiz-extra 'runtime.simulation_config.cameras=[…]'"; return 1; }
    OWN_SCENE_ARGS+=("runtime.simulation_config.cameras.$i.height=$h" "runtime.simulation_config.cameras.$i.width=$w")
    got+=("$cam=${w}x$h")
  done <<< "$sizes"
  OWN_CAMERAS=$(IFS=,; echo "${got[*]}")
  phase "scene of your own: cameras at the scene's size: ${got[*]} (the driver's camera, frame interval and shutter stay)"
}

# FRONT_CAMERA: a rig camera of another name (camera_front of a Boreas import) that alpamayo2_edge_1cam takes as front
# wide. The eval reads it too: its default camera stops the aggregation without img_is_black. A2E_CAMERA_MAP of
# a2e_driver.sh maps it to the front wide slot.
own_scene_front_camera() {   # <scene.usdz> <driver>
  [ -n "${FRONT_CAMERA:-}" ] || return 0
  [ "$2" = alpamayo2_edge_1cam ] || { phase "FAIL: FRONT_CAMERA needs --driver alpamayo2_edge_1cam, not $2"; return 1; }
  own_scene_front_lens "$1" "$FRONT_CAMERA" || return 1
  A2E_CAMERA_MAP="$FRONT_CAMERA"
  OWN_SCENE_ARGS+=("runtime.simulation_config.cameras.0.logical_id=$FRONT_CAMERA" "driver.inference.use_cameras=[$FRONT_CAMERA]"
    "eval.scorers.image.camera_logical_id=$FRONT_CAMERA" "eval.video.camera_id_to_render=$FRONT_CAMERA")
  phase "scene of your own: --driver $2 takes $FRONT_CAMERA ($OWN_FRONT_LENS) as its front wide camera; front tele is its centre $A2E_TELE_CROP"
}

# A2E_TELE_CROP: the crop of Alpamayo 2 Edge's 30° front tele from the camera, also for omnidreams. A pinhole lens:
# 2 fx tan(15°) of its width. Another lens keeps 0.25, 30 of the 120 degrees of an f-theta lens (D33, D35).
own_scene_front_lens() {   # <scene.usdz> <camera>
  local got
  got=$(python3 -I - "$1" "$2" <<'PY'
import json, math, sys, zipfile
try:
    cams = json.loads(zipfile.ZipFile(sys.argv[1]).read("rig_trajectories.json"))["camera_calibrations"].values()
    model = next(c["camera_model"] for c in cams if c["logical_sensor_name"] == sys.argv[2])
    kind, par = str(model["type"]), model["parameters"]
    crop = 0.25
    if kind == "opencv-pinhole":
        fx, width = float(par["focal_length"][0]), float(par["resolution"][0])
        crop = min(1.0, 2 * fx * math.tan(math.radians(15)) / width)
except (OSError, KeyError, TypeError, ValueError, IndexError, StopIteration, AttributeError, zipfile.BadZipFile):
    sys.exit(2)
if not (kind.replace("-", "").isalnum() and 0 < crop <= 1):
    sys.exit(2)
print(kind, f"{crop:.4f}")
PY
) || { phase "FAIL: the front camera $2: no camera model of it in the scene (camera_calibrations of rig_trajectories.json)"; return 1; }
  read -r OWN_FRONT_LENS A2E_TELE_CROP <<< "$got"
}

# The same choices in words, for the plan of bin/run-gpu.sh
own_scene_plan() {   # <driver> [<wizard overrides>…]
  local k e="ego mask off" c="cameras at the scene's size"
  k=$(own_scene_keys "${@:2}")
  grep -q 'ego_mask_rig_config_id$' <<< "$k" && e="ego mask from --wiz-extra"
  if grep -Eq '(^|[./])cameras(\.|$)' <<< "$k"; then c="cameras from --wiz-extra"
  elif [ -z "$(own_scene_render_cameras "$1")" ]; then c="cameras at the driver's sizes"; fi
  echo "$e, $c"
}

# RENDERER=sim-auto without a map: add a one-lane stand-in map along the recorded path, so that the world model gets
# road edges and lane lines to draw. OWN_MAP_SHA256 stays empty: no map was given.
own_scene_standin_map() {   # <dir>
  local here tmp map rc
  [ "${RENDERER:-}" = sim-auto ] || return 0
  python3 -c "import sys, zipfile; sys.exit(0 if 'map.xodr' in zipfile.ZipFile(sys.argv[1]).namelist() else 1)" "$1/scene.usdz" \
    && { phase "scene of your own: the scene has a map.xodr: no stand-in map"; return 0; }
  here=$(dirname "${BASH_SOURCE[0]}")
  [ -f "$here/map_from_path.py" ] && [ -f "$here/map_check.py" ] && [ -f "$here/scene_edit_usdz.py" ] \
    || { phase "FAIL: the stand-in map needs map_from_path.py, map_check.py and scene_edit_usdz.py next to own_scene.sh (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  # Outside the <dir> that the wizard reads. A folder: map_from_path.py wants a .xodr name, BSD mktemp has no --suffix
  tmp=$(mktemp -d) || return 1
  map="$tmp/map.xodr"
  "${MAP_TOOLS_PYTHON:-python3}" -I "$here/map_from_path.py" "$1/scene.usdz" "$map" --start-us "$START_OFFSET_US"
  rc=$?
  [ "$rc" = 0 ] || { rm -rf "$tmp"; phase "FAIL: the stand-in map along the recorded path (rule and pose above; give SCENE_MAP=s3://…/map.xodr instead)"; return 1; }
  OWN_MAP_STANDIN_SHA256=$(sha256sum "$map" | cut -c1-64)
  "${MAP_TOOLS_PYTHON:-python3}" -I "$here/map_check.py" "$1/scene.usdz" "$map" --start-us "$START_OFFSET_US" --add
  rc=$?
  rm -rf "$tmp"
  [ "$rc" = 0 ] || { phase "FAIL: map check of the stand-in map (rule and pose above)"; return 1; }
  OWN_MAP_STANDIN=1
  phase "scene of your own: no map: a stand-in map (sha256 ${OWN_MAP_STANDIN_SHA256:0:12}) along the recorded path was added as map.xodr; the off-road and wrong-lane scores are measured against that one lane, not a road"
}

# Check SCENE_MAP with the rules of AlpaSim's MAP route and add it to this run's copy of the scene (--add also adds an
# identity T_world_base if there is none). OWN_MAP_SHA256 is set before the check, so that run.json also records a map
# that the check refuses.
own_scene_map() {   # <dir>
  local here map rc
  here=$(dirname "${BASH_SOURCE[0]}")
  [ -f "$here/map_check.py" ] && [ -f "$here/scene_edit_usdz.py" ] \
    || { phase "FAIL: SCENE_MAP needs map_check.py and scene_edit_usdz.py next to own_scene.sh"; return 1; }
  map=$(mktemp) || return 1   # outside the <dir> that the wizard reads
  # Only alpasim-drive passes a local file. The runner stops anything other than s3://<artifacts bucket>/
  case "$SCENE_MAP" in
    s3://*) aws s3 cp "$SCENE_MAP" "$map" --quiet ;;
    *) cp -- "$SCENE_MAP" "$map" ;;
  esac || { rm -f "$map"; phase "FAIL: cannot read $SCENE_MAP"; return 1; }
  OWN_MAP_SHA256=$(sha256sum "$map" | cut -c1-64)
  # MAP_TOOLS_PYTHON: a Python with defusedxml (the caller sets it, from fetch_verified.sh install_map_tools)
  "${MAP_TOOLS_PYTHON:-python3}" -I "$here/map_check.py" "$1/scene.usdz" "$map" --start-us "$START_OFFSET_US" --add
  rc=$?
  rm -f "$map"
  [ "$rc" = 0 ] || { phase "FAIL: map check of $SCENE_MAP (rule and pose above; docs/nurec-alpasim-extras.md §8)"; return 1; }
  phase "scene of your own: map $SCENE_MAP (sha256 ${OWN_MAP_SHA256:0:12}) added as map.xodr: MAP routes"
}
