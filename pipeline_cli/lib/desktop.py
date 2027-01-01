"""The GPU desktop: its web apps, the ssh argv of `desktop ssh`, and the one core of `desktop open` for the CLI and the
UI. The checks stay in the launchers (R8): they refuse a bad input before any AWS call, and their DRY_RUN=1 is the plan.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import shlex
import zipfile
from collections.abc import Callable, Sequence

from pipeline_cli.core import hints, prefixes, repo
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound
from pipeline_cli.lib.runs import name_time
from pipeline_cli.lib.store import Ranged

# App → its port on the desktop and the local proxy's default (bin/desktop_app.py APPS, kept equal by
# tests/test_desktop_app.py). cds: the desktop's Cosmos Dataset Search
APPS = {"fiftyone": 5151, "fiftyone-review": 5151, "ncore": 8888, "cds": 8890}
# scripts/desktop/bin/pai-gui APPS (tests/test_cli_desktop.py keeps them equal)
GUI_APPS = ("alpasim-drive", "nurec-view", "sim-auto-drive", "lichtblick", "rerun", "fiftyone", "browser")
# scripts/desktop/bin/sim-auto-drive's scenes and camera presets
SIM_AUTO_SCENES = ("residential", "rain", "snow")
SIM_AUTO_VIEWS = ("1", "4", "7")
SCENE_APPS = ("alpasim-drive", "nurec-view")
# The plan of open (DRY_RUN=1) is pai-gui check. Their env is open_env / logs_env, nothing else
OPEN_ARGV = ("bin/desktop.sh", "open")
LOGS_ARGV = ("bin/desktop.sh", "logs")
# A NuRec run's scenes: NuRec's own output (stages.NUREC_USDZ), and the experiments/ of bin/usdz-graft-map.py
_OUT = r"output/(?:(?P<out>.+)/)?(?:artifacts|usd-out)/last\.usdz"
_EXP = r"experiments/(?P<exp>[A-Za-z0-9._-]+)/(?P<file>[A-Za-z0-9._@+-]+\.usdz)"
# `launch alpasim` run.json files read for what they ran this scene with: the direct launches first (their run ID
# has no time), then the newest
ALPASIM_LOOK = 200
RIG_JSON_MAX = 64 << 20  # a larger rig_trajectories.json is not read (the ego box is then checked on the desktop)
_VEHICLE = re.compile(r"\+{0,2}runtime\.simulation_config\.vehicle=\{([^{}]*)\}")
_VEHICLE_KEYS = ("aabb_x_m", "aabb_y_m", "aabb_z_m", "aabb_x_offset_m")
_WORD_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_ISO_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")  # run.json's started / finished (run_manifest.py)
# As scripts/own_scene.sh own_scene_map_uri_ok
_MAP_KEY = re.compile(r"(?:(?:datasets|runs)/[A-Za-z0-9._/-]+\.xodr|" + repo.layout().MAP_XODR_KEY + ")")
# maps/ is no read prefix (it holds the source's native files too), so only this key opens
_IMPORT_MAP = re.compile(repo.layout().MAP_XODR_KEY)
_SHA = re.compile(r"(?:sha256:)?([0-9a-f]{8,64})")
# The data sync-ncore copy of an NCORE_OUT sequence (ncore_from_mp4.py sync_plan)
_NCORE_OUT = re.compile(r"s3://([a-z0-9.-]{3,63})/datasets/ncore/([A-Za-z0-9_-]{1,128})/([A-Za-z0-9_-]{1,80})/?")
MAP_HASH_MAX = 32  # maps hashed to find one by its sha256
MAP_BYTES_MAX = 64 << 20  # larger objects are not hashed


def ssh_argv(remote: Sequence[str] = ()) -> list[str]:
    """bin/desktop.sh ssh [-- WORDS...] (R6). `--` stops ssh reading an option from the words, and a first word that
    starts with - is refused too."""
    if remote and remote[0].startswith("-"):
        raise BadKey(f"the remote command starts with {remote[0]!r}: ssh options are not passed through")
    return ["bin/desktop.sh", "ssh", *(("--", *remote) if remote else ())]


def _nurec_base(reader, run_id: str) -> str:
    if not prefixes.RUN_ID.fullmatch(run_id or ""):
        raise BadKey(f"--nurec-run: a run ID (got {run_id!r})")
    return reader.run_base("gpu", "nurec", run_id)


def scenes(reader, run_id: str) -> dict[str, str]:
    """A `launch nurec` run's scenes, experiment name → key. An experiment folder's scene is its last.usdz, else its
    one .usdz."""
    base = _nurec_base(reader, run_id)
    out_pat, exp_pat = re.compile(re.escape(base) + _OUT), re.compile(re.escape(base) + _EXP)
    out, exps = {}, {}
    for o in reader.list_prefix("gpu", base, delimiter=False)["objects"]:
        if m := out_pat.fullmatch(o["key"]):
            name = m["out"] or "output"
            out[name if name not in out else o["key"][len(base) : -len("/last.usdz")]] = o["key"]
        elif (m := exp_pat.fullmatch(o["key"])) and ".." not in o["key"]:
            exps.setdefault(m["exp"], []).append(o["key"])
    for name, keys in exps.items():
        last = [k for k in keys if k.endswith("/last.usdz")]
        if last or len(keys) == 1:
            out[name if name not in out else f"experiments/{name}"] = (last or keys)[0]
    return out


def pick_scene(reader, run_id: str, experiment: str | None) -> tuple[str, str]:
    """(experiment, key): the scene that --experiment names, else NuRec's own output, else the run's only scene."""
    found, base = scenes(reader, run_id), _nurec_base(reader, run_id)
    if not found:
        raise NotFound(
            f"no last.usdz under {base} (the run failed or has not finished: "
            f"{hints.cmd('runs show', f'nurec/{run_id}')})"
        )
    listed = "; ".join(f"{n} ({k})" for n, k in found.items())
    if experiment:
        if experiment not in found:
            raise BadKey(f"{base} has no experiment {experiment!r}: {listed}")
        return experiment, found[experiment]
    own = [(n, k) for n, k in found.items() if re.fullmatch(re.escape(base) + _OUT, k)]
    if len(own) == 1 or len(found) == 1:
        return own[0] if len(own) == 1 else next(iter(found.items()))
    raise BadKey(f"{base} has {len(found)} scenes, so --experiment names one: {listed}")


def _sha256(reader, key: str) -> str:
    prefixes.check_key("gpu", key)
    body = reader.aws.client("s3", "gpu").get_object(Bucket=reader.bucket_or_404("gpu"), Key=key)["Body"]
    h = hashlib.sha256()
    while chunk := body.read(1 << 20):
        h.update(chunk)
    return h.hexdigest()


def find_map(reader, ref: str) -> str:
    """--map → an .xodr key: an s3:// URI, else a map under datasets/ by folder, file name, path or sha256 prefix."""
    b = reader.bucket_or_404("gpu")
    if ref.startswith("s3://"):
        key = ref[len(f"s3://{b}/") :] if ref.startswith(f"s3://{b}/") else ""
        if not _MAP_KEY.fullmatch(key) or ".." in key:
            raise BadKey(
                f"--map: an .xodr under s3://{b}/datasets/ or runs/, or the map.xodr of a dataset import "
                f"under maps/ (got {ref!r})"
            )
        if not _IMPORT_MAP.fullmatch(key):
            prefixes.check_key("gpu", key)  # the hidden prefixes, refused as every read refuses them
        if not reader.head("gpu", key):
            raise NotFound(f"no {ref}")
        return key
    maps = [
        o
        for o in reader.list_prefix("gpu", "datasets/", delimiter=False)["objects"]
        if o["key"].startswith("datasets/") and _MAP_KEY.fullmatch(o["key"]) and ".." not in o["key"]
    ]

    def names(key: str) -> set[str]:
        rel = key[len("datasets/") :]
        return {rel, rel.rsplit("/", 1)[-1][: -len(".xodr")], *rel.split("/")[-2:-1]}

    hit = [o["key"] for o in maps if ref in names(o["key"])]
    if not hit and (m := _SHA.fullmatch(ref)):
        small = [o["key"] for o in maps if o["size"] <= MAP_BYTES_MAX]
        if len(small) > MAP_HASH_MAX:
            raise BadKey(f"--map: {len(small)} maps under datasets/ are too many to search by sha256: give its name")
        hit = [k for k, h in zip(small, reader.pool.map(lambda k: _sha256(reader, k), small)) if h.startswith(m[1])]
    if len(hit) == 1:
        return hit[0]
    if hit:
        raise BadKey(
            f"--map {ref!r} names {len(hit)} maps, so give its path under datasets/: "
            + ", ".join(k[len("datasets/") :] for k in hit)
        )
    listed = ", ".join(o["key"][len("datasets/") :] for o in maps[:20]) or "none"
    raise NotFound(f"no map {ref!r} under s3://{b}/datasets/ (its maps: {listed})")


def ncore_out(reader, run_id: str) -> dict | None:
    """The NCORE_OUT sequence that a nurec run reconstructed, with what its checks.json records, or None."""
    doc = reader.get_json("gpu", _nurec_base(reader, run_id) + "run.json")
    inputs = doc.get("inputs") if isinstance(doc, dict) else None
    for e in inputs if isinstance(inputs, list) else []:
        m = _NCORE_OUT.fullmatch(e["uri"]) if isinstance(e, dict) and isinstance(e.get("uri"), str) else None
        if not m or m[1] != reader.bucket("gpu") or "-" not in m[2]:
            continue
        seq, run = m[2], m[3]
        for d in ("transfer", "cosmos3"):  # the sequence's checks.json: <run folder>/ncore/<preset>/<stem>/
            ls = reader.list_prefix(
                "gpu", f"{reader.run_base('gpu', d, run)}ncore/{seq.rsplit('-', 1)[1]}/", delimiter=False
            )
            for o in ls["objects"]:
                c = reader.get_json("gpu", o["key"]) if o["key"].endswith("/checks.json") else None
                w = c.get("window") if isinstance(c, dict) and c.get("sequence_id") == seq else None
                if isinstance(w, dict) and all(type(w.get(k)) is int for k in ("first_rig_pose_us", "shift_us")):
                    return {
                        "sequence": seq,
                        "transfer_run": run,
                        "first_rig_pose_us": w["first_rig_pose_us"],
                        "shift_us": w["shift_us"],
                        "stage": d,
                        "preset": c.get("preset"),
                        "stem": c.get("stem"),
                    }
    return None


def vehicle_override(box: str) -> str:
    """--ego-box LENGTH,WIDTH,HEIGHT,X_OFFSET (metres) → AlpaSim's vehicle override (scripts/own_scene.sh's form)."""
    try:
        v = [float(x) for x in box.split(",")]
    except ValueError:
        v = []
    if len(v) != 4 or not all(math.isfinite(x) for x in v) or min(v[:3]) <= 0:
        raise BadKey("--ego-box: LENGTH,WIDTH,HEIGHT,X_OFFSET, four numbers in metres (the first three above 0)")
    keys = ("aabb_x_m", "aabb_y_m", "aabb_z_m", "aabb_x_offset_m")
    return "++runtime.simulation_config.vehicle={" + ",".join(f"{k}:{x:g}" for k, x in zip(keys, v)) + "}"


def rig_bbox(reader, key: str) -> bool | None:
    """Whether every rig trajectory of the USDZ has the rig_bbox that AlpaSim needs (as scripts/own_scene.sh tests).
    None when it cannot be read here: pai-gui check then reads the scene on the desktop."""
    prefixes.check_key("gpu", key)
    head = reader.head("gpu", key)
    if not head:
        raise NotFound(f"no s3://{reader.bucket_or_404('gpu')}/{key}")
    raw = Ranged(reader.aws.client("s3", "gpu"), reader.bucket_or_404("gpu"), key, head["size"])
    try:
        with zipfile.ZipFile(io.BufferedReader(raw, 1 << 20)) as z:
            if z.getinfo("rig_trajectories.json").file_size > RIG_JSON_MAX:
                return None
            doc = json.loads(z.read("rig_trajectories.json"))
    except (zipfile.BadZipFile, KeyError, ValueError, OSError):
        return None
    t = doc.get("rig_trajectories") if isinstance(doc, dict) else None
    return bool(t) and isinstance(t, list) and all(isinstance(x, dict) and x.get("rig_bbox") for x in t)


def _known_vehicle(wiz_extra) -> str | None:
    """The vehicle override of a run's WIZ_EXTRA, rebuilt by vehicle_override (never the text)."""
    m = _VEHICLE.search(wiz_extra) if isinstance(wiz_extra, str) else None
    if not m:
        return None
    pairs = dict(re.findall(r"\s*([a-z_]+)\s*:\s*([-+0-9.eE]+)\s*(?:,|$)", m[1]))
    if set(pairs) != set(_VEHICLE_KEYS):
        return None
    try:
        return vehicle_override(",".join(pairs[k] for k in _VEHICLE_KEYS))
    except BadKey:
        return None


def alpasim_knowns(reader, scene_uri: str) -> dict | None:
    """What the newest `launch alpasim` run on this scene ran with, or None. Run containers write run.json, so only
    checked values come back: a map that find_map takes, an integer offset, a rebuilt vehicle."""
    folders = sorted(
        reader.run_folders_listed("gpu", "alpasim")["folders"], key=lambda f: name_time(f[0]) or "~", reverse=True
    )[:ALPASIM_LOOK]
    docs = list(reader.pool.map(lambda f: reader.get_json("gpu", f[1] + "run.json"), folders))
    best = None
    for (run_id, _), doc in zip(folders, docs):
        ins = doc.get("inputs") if isinstance(doc, dict) and isinstance(doc.get("inputs"), list) else []
        uris = {e.get("name"): e.get("uri") for e in ins if isinstance(e, dict) and isinstance(e.get("uri"), str)}
        if uris.get("scene_usdz") != scene_uri:
            continue
        when = (
            next(
                (t for t in (doc.get("started"), doc.get("finished")) if isinstance(t, str) and _ISO_TIME.fullmatch(t)),
                None,
            )
            or name_time(run_id)
            or ""
        )
        if best is None or when > best[0]:
            best = (when, run_id, doc, uris)
    if best is None:
        return None
    _, run_id, doc, uris = best
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    found = {"run_id": run_id, "map": None, "start_us": None, "vehicle": _known_vehicle(params.get("wiz_extra"))}
    if uris.get("scene_map"):
        try:
            found["map"] = find_map(reader, uris["scene_map"])
        except (BadKey, Forbidden, NotFound):  # a map that the CLI does not open is not a known value
            pass
    off = str(params.get("start_offset_us") or "")
    if re.fullmatch(r"0|[1-9][0-9]{0,9}", off):
        found["start_us"] = int(off)
    return found


def sim_auto_words(extra: Sequence[str]) -> tuple[list[str], list[str]]:
    """sim-auto-drive's words: [SCENE] [VIEWS] [no-ui] in any order (residential and 1 view by default)."""
    scene, views, no_ui = "residential", "1", False
    for w in extra:
        if w in SIM_AUTO_SCENES:
            scene = w
        elif w in SIM_AUTO_VIEWS:
            views = w
        elif w == "no-ui":
            no_ui = True
        else:
            raise BadKey(
                f"sim-auto-drive takes a scene ({', '.join(SIM_AUTO_SCENES)}), a view count "
                f"({', '.join(SIM_AUTO_VIEWS)}) and no-ui (got {w!r})"
            )
    notes = [
        f"scene: {scene} (NVIDIA's prepared scene), {views} camera view(s)",
        "needs a GPU of 80 GB or more: a g7e desktop (desktop launch --types g7e.4xlarge); the first start "
        "installs about 60 GB (pai-install sim-auto)",
    ]
    return ["--scene", scene, "--views", views, *(["--no-ui"] if no_ui else [])], notes


def gui_words(
    reader: Callable,
    app: str,
    *,
    extra: Sequence[str] = (),
    overrides: Sequence[str] = (),
    nurec_run: str | None = None,
    experiment: str | None = None,
    scene: str | None = None,
    map_ref: str | None = None,
    start_us: int | None = None,
    ego_box: str | None = None,
):
    """pai-gui's words after the app, and the plan's notes. reader() runs only when a value needs a read, so refusals
    come first. alpasim-drive: the map, start and ego box come from the options (the box else from rig_bbox), else
    from the newest AlpaSim run on the scene. A scene without an ego box is refused, as AlpaSim refuses it."""
    drive, view = app == "alpasim-drive", app == "nurec-view"
    if app not in GUI_APPS:
        raise BadKey(f"app: one of {', '.join(GUI_APPS)} (got {app!r})")
    if any(_WORD_CTRL.search(w) for w in (*extra, *overrides)):
        raise BadKey("a word holds a control character")
    if not drive and (scene or map_ref or start_us is not None or ego_box or overrides):
        raise BadKey("--scene, --map, --start-offset-us, --ego-box and -- OVERRIDES are for alpasim-drive")
    if app == "sim-auto-drive":
        if nurec_run or experiment:
            raise BadKey("--nurec-run and --experiment are for alpasim-drive and nurec-view")
        return sim_auto_words(extra)
    if not (drive or view):
        if nurec_run or experiment:
            raise BadKey("--nurec-run and --experiment are for alpasim-drive and nurec-view")
        return list(extra), []
    if extra:
        raise BadKey(f"{app} takes its scene from --nurec-run{' or --scene' if drive else ''}, not {extra[0]!r}")
    if view and not nurec_run:
        raise BadKey("nurec-view: --nurec-run RUN_ID")
    if drive and bool(nurec_run) == bool(scene):
        raise BadKey("alpasim-drive: --nurec-run RUN_ID (a scene of your own) or --scene clipgt-… (an NVIDIA scene)")
    if scene and (map_ref or start_us is not None):  # as pai-gui refuses them, before the map is looked for
        raise BadKey("--map and --start-offset-us are for a scene of your own (--nurec-run), not --scene")
    if experiment and not nurec_run:
        raise BadKey("--experiment picks a scene of --nurec-run")
    box = vehicle_override(ego_box) if ego_box else None  # a bad box is refused before any read
    if scene:
        return ["--scene", scene, *([box] if box else []), *overrides], ([f"ego box: {box}"] if box else [])
    r = reader()
    bucket = r.bucket_or_404("gpu")
    name, key = pick_scene(r, nurec_run, experiment)
    notes = [f"scene: s3://{bucket}/{key} (experiment {name})"]
    others = [n for n in scenes(r, nurec_run) if n != name]  # pick_scene's listing (kept 15 s)
    if others:
        notes.append(f"other scenes of this run: {', '.join(others)} (open one with --experiment <name>)")
    if view:  # Isaac Sim opens a file: the S3 Files mount of runs/ on the desktop
        return [f"/mnt/runs/{key[len('runs/') :]}"], notes
    uri = f"s3://{bucket}/{key}"
    map_key = find_map(r, map_ref) if map_ref else None  # a refused --map before the scene is read
    has_box = None if box else rig_bbox(r, key)
    known = alpasim_knowns(r, uri) if map_ref is None or start_us is None or has_box is False else None
    by = f" (as AlpaSim run {known['run_id']} ran this scene)" if known else ""
    gui = []
    if map_key:
        gui += ["--map", f"s3://{bucket}/{map_key}"]
        notes.append(f"map: {gui[-1]}")
    elif known and known["map"]:
        gui += ["--map", f"s3://{bucket}/{known['map']}"]
        notes.append(f"map: {gui[-1]}{by}")
    else:
        notes.append("map: none (the route follows the recorded path; --map names one)")
    if start_us is None and known and known["start_us"] is not None:
        start_us = known["start_us"]
        notes.append(f"start: START_OFFSET_US={start_us} µs after the scene's first rig pose{by}")
    elif start_us is not None:
        notes.append(f"start: START_OFFSET_US={start_us} µs after the scene's first rig pose")
    if start_us is not None:
        gui += ["--start-offset-us", str(start_us)]
    gui += ["--usdz", uri]
    if w := ncore_out(r, nurec_run):
        notes.append(
            f"the scene is the NCORE_OUT sequence {w['sequence']} of transfer run {w['transfer_run']}: "
            f"START_OFFSET_US counts from its first rig pose (t={w['first_rig_pose_us']} µs), "
            f"SHIFT_US={w['shift_us']} µs after its source's, so an offset picked on the source scene "
            f"becomes that offset minus {w['shift_us']}"
        )
    if not box and has_box is False:
        box = known and known["vehicle"]
        if not box:
            raise BadKey(
                f"the scene {uri} has no ego box (rig_bbox) and no AlpaSim run of it gave one: AlpaSim "
                "refuses it (INVALID_SCENE: no vehicle config). Give the vehicle's box in metres: --ego-box "
                "LENGTH,WIDTH,HEIGHT,X_OFFSET (X_OFFSET = the box's centroid x minus half its length)"
            )
        notes.append(
            f"ego box: {box} (the scene has no rig_bbox; AlpaSim run {known['run_id']} ran it with this override)"
        )
    elif box:
        notes.append(f"ego box: {box}")
    else:
        notes.append(
            "ego box: the scene's rig_bbox"
            if has_box
            else "ego box: not read here (pai-gui check reads the scene on the desktop)"
        )
    return gui + ([box] if box else []) + list(overrides), notes


def gui_line(app: str, gui: Sequence[str]) -> str:
    """The same start in a terminal on the desktop."""
    return shlex.join(["pai-gui", app, *gui])


def open_env(app: str, gui: Sequence[str], *, follow: bool) -> dict[str, str]:
    """bin/desktop.sh open's env, the words NUL-separated in base64: the launcher puts only that text in the script
    that it sends."""
    if app not in GUI_APPS or any(_WORD_CTRL.search(w) for w in gui):
        raise BadKey("open_env: a pai-gui app and words without control characters")
    words = base64.b64encode(b"".join(w.encode() + b"\0" for w in gui)).decode()
    return {"GUI_APP": app, "GUI_ARGS": words, "GUI_FOLLOW": "1" if follow else "0"}


def logs_env(app: str | None, *, follow: bool) -> dict[str, str]:
    """bin/desktop.sh logs's env. No app: the newest launch of any."""
    if app is not None and app not in GUI_APPS:
        raise BadKey(f"--app: one of {', '.join(GUI_APPS)}")
    return {"GUI_APP": app or "", "GUI_ARGS": "", "GUI_FOLLOW": "1" if follow else "0"}
