"""`pai data readiness <drive>`: one catalogue drive's readiness for each study step, before any GPU spend, from the
records that its jobs wrote. It prints states, counts and IDs, never a result value, so it holds for PhysicalAI-AV
data too."""

from __future__ import annotations

import re
from pathlib import Path

from pipeline_cli.core import hints, mask, repo
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib import ingest, recording, sources
from pipeline_cli.lib.jobs import EXTRACTIONS_READ
from pipeline_cli.lib.reader import Reader
from pipeline_cli.lib.recording import POSE_JITTER

STEPS = (
    "ncore",
    "poses",
    "nurec lidar",
    "nurec scene",
    "closed loop",
    "actors",
    "map",
    "log-to-sim",
    "open loop",
    "transfer",
    "training",
    "held out",
    "odd",
)
# Copies of scripts/own_scene.sh OWN_FOUR_CAMERAS, the camera of a *_1cam driver and own_scene_min_hw (width x
# height): tests/test_readiness.py compares them
FRONT = "camera_front_wide_120fov"
FOUR = ("camera_front_wide_120fov", "camera_front_tele_30fov", "camera_cross_left_120fov", "camera_cross_right_120fov")
MIN_FRAME_WH = (576, 320)
STEP_S = 0.1  # s, the 10 Hz step of an open-loop sample
STATUS_READ = 500  # status records of one stage, one GET each
CLIPS_LIST_MAX = 20000  # keys (a 4 s window holds a few files per camera)
SKIPPED = re.compile(r"[a-z_]+_skipped:([a-z][a-z0-9_]*)")  # a verdict warning: NCore leaves this sensor out
CLIP_DIR = re.compile(r"clip=([0-9]{6})/")
SENSOR_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
KINDS = ("cameras", "lidars")  # the sensor lists of a checks.json in NVIDIA's form
SEQUENCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")  # its meta is <sequence>.json
# Drive kinds that the recording job never reads: no rig.json or recording verdict ever comes for them
UNRECORDED = ("video", "import")


def _w(v, n: int = 80) -> str:
    """A word read from S3, on one line."""
    return mask.one_line(str(v), n)


def _json(reader: Reader, where: str, key: str) -> dict | None:
    reader.check_key(where, key)
    doc = reader.get_json(where, key)
    return doc if isinstance(doc, dict) and not doc.get("_unreadable") else None


# --- the reads ---------------------------------------------------------------------------------------------------
def _extraction(reader: Reader, src: str, drive: str) -> dict | None:
    """The newest PASS extraction (the one NCore takes), else the newest with a verdict."""
    runs = [r for r in reader.extractions(src, drive) if r["verdict"] is not None]
    run = next((r for r in runs if r["verdict"].get("verdict") == "PASS"), runs[0] if runs else None)
    if run is None:
        return None
    L = repo.layout()
    rig = _json(reader, "restricted", L.extracted_record_key(src, drive, run["run_id"], "rig.json"))
    cal = _json(reader, "restricted", L.extracted_record_key(src, drive, run["run_id"], "calibration.json"))
    sensors = (cal or {}).get("sensors")
    return {
        "run": run["run_id"],
        "verdict": run["verdict"],
        "rig": rig,
        "cal": sensors if isinstance(sensors, dict) else None,
    }


def _run_ids(reader: Reader, where: str, base: str) -> set[str]:
    """The run IDs of the run_id=<run>/ folders under base."""
    ids = (
        p[len(base) + len("run_id=") : -1]
        for p in reader.list_prefix(where, base)["prefixes"]
        if p.startswith(base + "run_id=")
    )
    return {r for r in ids if repo.layout().RUN_ID_RE.fullmatch(r)}


def _import_map(reader: Reader, src: str, drive: str) -> dict | None:
    """The map of the drive's newest dataset import. The import writes map_check.json last, so a map.xodr without it
    stopped or still runs. maps/ also holds the source's native files, so only these two keys are read."""
    L = repo.layout()
    runs = sorted(_run_ids(reader, "gpu", L.drive_prefix("maps", src, drive)), reverse=True)
    if not runs:
        return None
    xodr = L.map_xodr_key(src, drive, runs[0])
    doc = reader.get_json("gpu", L.map_check_key(src, drive, runs[0]))
    if doc is None and not reader.head("gpu", xodr):
        return None
    return {
        "run": runs[0],
        "uri": f"s3://{reader.bucket_or_404('gpu')}/{xodr}",
        "check": doc if isinstance(doc, dict) and not doc.get("_unreadable") else None,
        "written": doc is not None,
    }


def _ncore(reader: Reader, src: str, drive: str) -> tuple[dict | None, dict | None]:
    """(the newest PASS NCore run, else the newest copy that did not pass). copied: the artifacts bucket holds the
    checks.json that data ncore-export writes last (None: it does not read). A run only in the artifacts bucket is a
    dataset import's copy, whose verdict counts as an NCore run's."""
    L = repo.layout()
    base = L.drive_prefix("ncore", src, drive)
    own = _run_ids(reader, "restricted", base)
    try:
        copies = _run_ids(reader, "gpu", base) - own
    except NotFound:
        copies = set()
    failed = None
    for rid in sorted(own | copies, reverse=True)[:EXTRACTIONS_READ]:
        key = L.ncore_checks_key(src, drive, rid)
        doc = _json(reader, "gpu" if rid in copies else "restricted", key)
        if not (doc and doc.get("verdict") == "PASS"):
            if doc and rid in copies and failed is None:
                failed = {"run": rid, "checks": doc}
            continue
        if rid in copies:
            return {"run": rid, "checks": doc, "copied": True}, None
        try:
            copied = reader.head("gpu", key) is not None
        except NotFound:
            copied = None
        return {"run": rid, "checks": doc, "copied": copied}, None
    return None, failed


def _drive_runs(reader: Reader, stage: str, drive: str) -> list[str]:
    """The succeeded runs of stage whose status record lists the drive, newest first. A record that breaks
    scripts/run_catalog.py's rules is left out."""
    RC, top = repo.run_catalog(), f"catalog/status/stage={stage}/"
    reader.check_key("lake", top)
    keys: list[str] = []
    for part in sorted(reader.list_prefix("lake", top)["prefixes"], reverse=True):
        if len(keys) >= STATUS_READ:
            break
        keys += sorted(
            (o["key"] for o in reader.list_prefix("lake", part)["objects"] if o["key"].endswith(".json")), reverse=True
        )

    def one(key: str) -> str | None:
        rec = reader.get_json("lake", key)
        if not isinstance(rec, dict) or rec.get("_unreadable") or RC.status_errors(rec, key):
            return None
        ok = rec["status"] == "succeeded" and drive in (rec.get("drive_ids") or ())
        return rec["run_id"] if ok else None

    return [r for r in reader.pool.map(one, keys[:STATUS_READ]) if r]


def _run_doc(reader: Reader, stage: str, drive: str, name: str) -> dict | None:
    """{run, doc}: the newest succeeded run of stage on the drive with that file in its run folder."""
    for rid in _drive_runs(reader, stage, drive):
        doc = _json(reader, "gpu", reader.run_base("gpu", stage, rid) + name)
        if doc is not None:
            return {"run": rid, "doc": doc}
    return None


def _clips(reader: Reader, rec: dict, drive: str) -> dict:
    """The drive's clip windows and those with a caption that counts: a withheld record of the text check is no
    caption. cut: more than CAPTION_READS caption files were listed."""
    prefix = ingest.clips_prefix(rec, drive)
    reader.check_key("lake", prefix)
    ls = reader.list_prefix("lake", prefix, delimiter=False, limit=CLIPS_LIST_MAX)
    windows, caps = set(), {}
    for o in ls["objects"]:
        m = CLIP_DIR.match(o["key"][len(prefix) :])
        if m:
            windows.add(m[1])
            if o["key"].endswith(".captions.json"):
                caps[o["key"]] = m[1]
    counted, cut = sources.counted_captions(reader, list(caps), {o["key"]: sources.version(o) for o in ls["objects"]})
    return {
        "windows": len(windows),
        "captioned": len({caps[k] for k in counted}),
        "truncated": ls["truncated"],
        "cut": cut,
    }


def facts(reader: Reader, drive: str) -> dict:
    """Every record that the steps read (None: not there)."""
    ingest.check_drive(drive)
    rec = reader.drive_record(drive)
    if rec is None:
        raise NotFound(
            f"no catalogue record catalog/drives/{drive}.json: readiness reads the drives that data upload "
            f"recorded ({hints.cmd('data status')} lists them)"
        )
    src = rec["source"]
    nc, failed = _ncore(reader, src, drive)
    out = {
        "drive": drive,
        "source": src,
        "kind": rec.get("kind"),
        "region": reader.aws.region,
        "extraction": _extraction(reader, src, drive),
        "ncore": nc,
        "ncore_failed": failed,
        "clips": _clips(reader, rec, drive),
        "gpu_bucket": None,
        "nurec": None,
        "autolabel": None,
        "maps": None,
        "import_map": None,
    }
    try:
        out["gpu_bucket"] = reader.bucket_or_404("gpu")
    except NotFound:
        return out
    maps = f"datasets/maps/{drive}/"
    reader.check_key("gpu", maps)
    out["maps"] = sorted(
        o["key"]
        for o in reader.list_prefix("gpu", maps, delimiter=False, limit=100)["objects"]
        if o["key"].endswith(".xodr")
    )
    out["import_map"] = _import_map(reader, src, drive)
    out["nurec"] = _run_doc(reader, "nurec", drive, "run.json")
    out["autolabel"] = _run_doc(reader, "autolabel", drive, "manifest.json")
    return out


# --- the steps ---------------------------------------------------------------------------------------------------
def _row(step: str, state: str, reason: str, hint: str | None = None) -> dict:
    return {"step": step, "state": state, "reason": reason, "next": hint}


def _sensors(F: dict, kind: str) -> dict:
    rig = (F["extraction"] or {}).get("rig") or {}
    sensors = rig.get("sensors") if isinstance(rig.get("sensors"), dict) else {}
    return {sid: s for sid, s in sensors.items() if isinstance(s, dict) and s.get("type") == kind}


def _listed(F: dict, kind: str) -> list[str] | None:
    """The IDs of kind that the NCore run's checks.json lists (an import has no rig.json). None for a run of data
    ncore, whose checks.json names its recording run. The drive's kind cannot tell the two apart: an import of an
    unredacted source is a drive of kind video."""
    nc = F["ncore"]
    s = nc["checks"].get("sensors") if nc else None
    if not isinstance(s, dict):
        return None
    ids = s.get(kind)
    if not isinstance(ids, list):
        if nc["checks"].get("recording_run"):
            return None
        frames = {i: v.get("written") if isinstance(v, dict) else v for i, v in s.items()}
        ids = [i for i, n in frames.items() if n and ("lidar" in i) == (kind == "lidars") and "radar" not in i]
    return [i for i in ids if isinstance(i, str) and SENSOR_ID.fullmatch(i)]


def cameras(F: dict) -> list[str]:
    """The drive's cameras that NCore takes."""
    listed = _listed(F, "cameras")
    if listed is not None:
        return listed
    cams = list(_sensors(F, "camera"))
    nc = F["ncore"]
    if nc:
        written = nc["checks"].get("sensors") if isinstance(nc["checks"].get("sensors"), dict) else {}
        return [c for c in cams if isinstance(written.get(c), dict) and written[c].get("written")]
    warnings = ((F["extraction"] or {}).get("verdict") or {}).get("warnings") or []
    skipped = {m[1] for w in warnings if isinstance(w, str) and (m := SKIPPED.fullmatch(w))}
    return [c for c in cams if c not in skipped]


def lidars(F: dict) -> list[tuple[str, list[str]]]:
    """Each lidar of the rig with what keeps it from a reconstruction with lidar."""
    cal = (F["extraction"] or {}).get("cal") or {}
    out = []
    for sid, s in _sensors(F, "lidar").items():
        why = (
            (["is deskewed"] if s.get("deskewed") else [])
            + (["has no T_sensor_rig"] if not (cal.get(sid) or {}).get("T_sensor_rig") else [])
            + (["has no per-point time"] if s.get("point_time") is None else [])
        )
        out.append((sid, why))
    return out


def _lidar(F: dict) -> str | None:
    """The lidar that NCore converts (not deskewed, with T_sensor_rig), else None."""
    return next((sid for sid, why in lidars(F) if not set(why) & {"is deskewed", "has no T_sensor_rig"}), None)


def _copy(F: dict) -> str | None:
    """DATASET_S3 of the newest PASS NCore run's copy in the artifacts bucket."""
    nc = F["ncore"]
    if not (nc and nc["copied"] and F["gpu_bucket"]):
        return None
    return f"s3://{F['gpu_bucket']}/{repo.layout().drive_prefix('ncore', F['source'], F['drive'], nc['run'])}sequence/"


def import_sequence(reader: Reader, src: str, drive: str) -> dict | None:
    """The NCore sequence of a dataset import of the drive. None without one, and for a converted sequence whose meta
    file lists no component stores: no stage takes it."""
    nc, _ = _ncore(reader, src, drive)
    F = {"ncore": nc, "extraction": None}
    cams, lids = (_listed(F, k) for k in KINDS)
    if not (nc and nc["copied"] and cams):
        return None
    base, checks = repo.layout().drive_prefix("ncore", src, drive, nc["run"]), nc["checks"]
    if not isinstance(checks["sensors"].get("cameras"), list):  # converted, not NVIDIA's form
        meta, seq = checks.get("sequence_meta"), checks.get("sequence_id")
        if not meta and isinstance(seq, str) and SEQUENCE_ID.fullmatch(seq):
            meta = _json(reader, "gpu", f"{base}sequence/{seq}.json")
        if not (isinstance(meta, dict) and isinstance(meta.get("component_stores"), list)):
            return None
    return {"run": nc["run"], "dataset": f"{base}sequence/", "cameras": cams, "lidars": lids or []}


def _span(nc: dict) -> str:
    """(N s from S s): the NCore run's window; "" when not recorded (NVIDIA's form)."""
    win = nc["checks"].get("window") if isinstance(nc["checks"].get("window"), dict) else {}
    return f" ({_w(win['duration_s'])} s from {_w(win.get('start_s', 0))} s)" if "duration_s" in win else ""


def _unrecorded(F: dict) -> str | None:
    """Why an UNRECORDED drive gets no rig.json and no recording verdict; None for any other."""
    if F["kind"] not in UNRECORDED:
        return None
    return f"the recording job reads recording uploads only; this drive is kind {F['kind']}"


def _no_rig(F: dict) -> str:
    """The unknown reason of a step that needs rig.json."""
    why = _unrecorded(F)
    return f"rig.json ({why})" if why else "rig.json (no extraction yet)"


def step_ncore(F: dict) -> dict:
    ex, nc, d = F["extraction"], F["ncore"], F["drive"]
    if ex is None:
        if nc is not None:  # a dataset import's copy: its checks.json verdict counts
            return _row(
                "ncore",
                "yes",
                f"NCore run {nc['run']} PASS{_span(nc)}: a copy in the artifacts bucket of "
                f"{F['region']}, with no recording verdict (a dataset import writes none)",
            )
        why, bad = _unrecorded(F), F["ncore_failed"]
        if bad is not None:
            reasons = ", ".join(_w(r) for r in bad["checks"].get("reasons") or []) or "no reasons"
            return _row(
                "ncore",
                "no",
                f"the NCore copy of run {bad['run']} in the artifacts bucket of {F['region']} "
                f"is {_w(bad['checks'].get('verdict'))}: {reasons}",
            )
        if why is None:
            return _row(
                "ncore",
                "no",
                "no recording verdict yet (the recording job writes it after the upload)",
                hints.cmd("data status", drive=d),
            )
        if F["gpu_bucket"] is None:
            return _row(
                "ncore",
                "unknown",
                f"the artifacts bucket of {F['region']} cannot be read; no recording verdict ({why})",
            )
        return _row(
            "ncore", "no", f"no NCore copy in the artifacts bucket of {F['region']} and no recording verdict ({why})"
        )
    v = ex["verdict"]
    if v.get("verdict") != "PASS":
        reasons = ", ".join(_w(r) for r in v.get("reasons") or []) or "no reasons"
        return _row("ncore", "no", f"recording {_w(v.get('verdict'))} (extraction run {ex['run']}): {reasons}")
    if v.get("ncore_ready") is not True:
        blockers = ", ".join(_w(b) for b in v.get("ncore_blockers") or []) or "not recorded"
        return _row("ncore", "no", f"not NCore-ready: {blockers}")
    low = next((w for w in v.get("warnings") or [] if str(w).startswith("low_turning:")), None)
    state, note = ("limited", f"; {_w(low)}: the camera clocks are not checked") if low else ("yes", "")
    if nc is None:
        return _row(
            "ncore",
            state,
            f"verdict PASS, ncore_ready; no NCore run yet{note}",
            hints.cmd("data ncore", drive=d) + " [--start-s S] [--duration-s S]",
        )
    return _row("ncore", state, f"verdict PASS, ncore_ready; NCore run {nc['run']} PASS{_span(nc)}{note}")


def step_poses(F: dict) -> dict:
    ex, nc = F["extraction"], F["ncore"]
    if ex is None:
        why = _unrecorded(F)
        return _row("poses", "unknown", f"the recording verdict ({why})" if why else "no recording verdict yet")
    blockers = [_w(b) for b in ex["verdict"].get("ncore_blockers") or [] if str(b).startswith("poses:")]
    if blockers:
        return _row("poses", "no", ", ".join(blockers))
    if nc is None:
        return _row(
            "poses", "unknown", "the pose jitter: no NCore window yet (the odometry passes the rate and gap checks)"
        )
    jitter = next(
        (m for w in nc["checks"].get("warnings") or [] if isinstance(w, str) and (m := POSE_JITTER.fullmatch(w))), None
    )
    path = [w for w in nc["checks"].get("warnings") or [] if isinstance(w, str) and recording.pose_path_meaning(w)]
    clean = recording.clean_start(nc["checks"])
    span = f"; clean span {clean['start_s']:g}-{clean['end_s']:g} s" if path and clean else ""
    if jitter or path:
        parts = [f"the poses jitter (p95 {jitter[1]}°, max {jitter[2]}°)"] if jitter else []
        parts += [_w(w) for w in path]
        return _row("poses", "limited", f"NCore run {nc['run']}: {', '.join(parts)}{span}: check the odometry")
    return _row("poses", "yes", f"the odometry passes the rate and gap checks; no jitter in NCore run {nc['run']}")


def step_nurec_lidar(F: dict) -> dict:
    if not (F["extraction"] or {}).get("rig"):
        return _row("nurec lidar", "unknown", _no_rig(F))
    found = lidars(F)
    if not found:
        return _row("nurec lidar", "limited", "no lidar in the rig: a camera-only reconstruction")
    good = next((sid for sid, why in found if not why), None)
    if good:
        return _row("nurec lidar", "yes", f"{good}: not deskewed, with T_sensor_rig and per-point time")
    lid = _lidar(F)
    if lid:
        return _row(
            "nurec lidar", "limited", f"{lid} has no per-point time: NCore and NuRec correct its motion approximately"
        )
    why = "; ".join(f"{sid} {' and '.join(w)}" for sid, w in found)
    return _row("nurec lidar", "limited", f"{why}: a camera-only reconstruction")


def step_nurec_scene(F: dict) -> dict:
    nr, nc, d = F["nurec"], F["ncore"], F["drive"]
    if nr is None:
        if nc is None:
            return _row("nurec scene", "no", "no NuRec run (no NCore run yet)")
        if nc["copied"] is None:
            return _row("nurec scene", "unknown", f"the artifacts bucket of {F['region']} cannot be read")
        if not nc["copied"]:
            return _row(
                "nurec scene",
                "no",
                f"no NuRec run; NCore run {nc['run']} is not in the artifacts bucket of {F['region']}",
                hints.cmd("data ncore-export", drive=d, run=nc["run"], allow_unredacted=True),
            )
        # Without a rig (an import's copy) the plan names no lidar: run_nurec.sh takes the sequence's
        lid = _lidar(F) or ("none" if (F["extraction"] or {}).get("rig") else None)
        return _row(
            "nurec scene",
            "no",
            f"no NuRec run on the copy of NCore run {nc['run']}",
            hints.cmd("launch nurec", dataset_s3=_copy(F), cameras=",".join(cameras(F)) or "CAMERAS", lidar=lid),
        )
    p = _nurec_params(F)
    word = lambda k, none: _w(p[k], 300) if isinstance(p.get(k), str) and p[k] else none  # noqa: E731
    quality, steps = word("recon_quality", "not recorded"), word("train_steps_state", "not recorded")
    state = "limited" if steps == "unknown" or quality in ("failed", "absent") else "yes"
    return _row(
        "nurec scene",
        state,
        f"nurec/{nr['run']}: cameras {word('cameras', '?')}, lidar "
        f"{word('lidar', '?')}, quality {quality}, training steps {steps}",
    )


def _nurec_params(F: dict) -> dict:
    """The run.json params of the drive's newest succeeded NuRec run, or {}."""
    nr = F["nurec"]
    return nr["doc"]["params"] if nr and isinstance(nr["doc"].get("params"), dict) else {}


def _size(ex: dict, cam: str) -> tuple[int, int] | None:
    """(width, height) of the camera in calibration.json, None when not recorded."""
    res = (((ex.get("cal") or {}).get(cam) or {}).get("intrinsics") or {}).get("resolution")
    ok = isinstance(res, list) and len(res) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in res)
    return (res[0], res[1]) if ok else None


def step_closed_loop(F: dict) -> dict:
    ex = F["extraction"] or {}
    if not ex.get("rig"):
        return _row("closed loop", "unknown", _no_rig(F))
    no, limited, cams = [], [], cameras(F)
    if not ex["rig"].get("vehicle_bbox"):
        no.append("no vehicle_bbox in the rig (AlpaSim refuses a scene from your drives without the ego box)")
    if FRONT not in cams:
        no.append(f"no camera named {FRONT} (the bundled drivers render it)")
    else:
        missing = [c for c in FOUR if c not in cams]
        if missing:
            limited.append(f"the 1-camera drivers only (no {', '.join(missing)})")
        # The AlpaSim launch stops on a smaller camera of an Alpamayo (1) or (1.5) driver
        small = {
            c: wh
            for c in FOUR
            if c in cams and (wh := _size(ex, c)) and (wh[0] < MIN_FRAME_WH[0] or wh[1] < MIN_FRAME_WH[1])
        }
        if small:
            sizes = ", ".join(f"{c} is {w}x{h}" for c, (w, h) in small.items())
            front_ok = "" if FRONT in small else f" (alpamayo1_5_1cam renders {FRONT} only)"
            limited.append(
                f"{sizes}: the Alpamayo (1) and Alpamayo (1.5) drivers take {MIN_FRAME_WH[0]}x{MIN_FRAME_WH[1]} or "
                f"more{front_ok}"
            )
    if _lidar(F) is None:
        limited.append("flat ground (no lidar for a ground mesh)")
    elif _nurec_params(F).get("lidar") == "none":
        # A camera-only reconstruction has no ground mesh, so the AlpaSim launch adds a flat one
        limited.append(f"flat ground (the scene of nurec/{F['nurec']['run']} is camera-only)")
    if no or limited:
        return _row("closed loop", "no" if no else "limited", "; ".join(no + limited))
    return _row("closed loop", "yes", "vehicle_bbox, the four cameras of the bundled drivers, ground from lidar")


def _labels(al: dict | None) -> tuple[int | None, str]:
    """(track count, words) of the auto-label run's manifest.json."""
    counts = (al or {}).get("doc", {}).get("counts")
    n = counts.get("tracks") if isinstance(counts, dict) else None
    if not isinstance(n, int) or isinstance(n, bool):
        return None, ""
    by = counts.get("observations_by_class")
    names = ",".join(sorted(_w(k, 32) for k in by)) if isinstance(by, dict) and by else ""
    return n, f"{n} tracks in autolabel/{al['run']}" + (f" ({names})" if names else "")


def _labelled(F: dict) -> str | None:
    """The auto-label run's input sequence in the artifacts bucket, else the NCore copy: the plan of launch nurec
    --autolabel-run refuses any other."""
    inp = (F["autolabel"] or {}).get("doc", {}).get("input")
    uri = inp.get("uri") if isinstance(inp, dict) else None
    seq = rf"s3://{re.escape(F['gpu_bucket'])}/(datasets|ncore)/[A-Za-z0-9._=/-]{{1,500}}"
    return uri.rstrip("/") + "/" if isinstance(uri, str) and re.fullmatch(seq, uri) else _copy(F)


def _imported(F: dict) -> bool:
    """A dataset import's drive, or an NCore copy in NVIDIA's form: its sequence can bring its dataset's cuboids, and
    the runner refuses --autolabel-run on such a sequence (scripts/nurec_tracks.py merge)."""
    s = F["ncore"]["checks"].get("sensors") if F["ncore"] else None
    return F["kind"] == "import" or (isinstance(s, dict) and any(isinstance(s.get(k), list) for k in KINDS))


def step_actors(F: dict) -> dict:
    nr, gates = F["nurec"], "collision and obstacle checks will be NO_ACTORS"
    if F["gpu_bucket"] is None:
        return _row("actors", "unknown", f"the artifacts bucket of {F['region']} cannot be read")
    n_labels, labels = _labels(F["autolabel"])
    imported = _imported(F)
    # launch nurec --autolabel-run, never on a dataset import's sequence
    seq = _labelled(F) if n_labels and not imported else None
    into = (
        hints.cmd("launch nurec", dataset_s3=seq, autolabel_run=f"autolabel/{F['autolabel']['run']}") if seq else None
    )
    if nr:
        p = _nurec_params(F)
        n = p.get("scene_tracks")
        if not (isinstance(n, str) and n.isdigit()):
            return _row("actors", "unknown", f"scene_tracks (nurec/{nr['run']} records no track count)")
        if int(n) == 0:
            extra = f" ({labels}, not in that scene)" if n_labels else ""
            return _row("actors", "no", f"0 tracks in the scene of nurec/{nr['run']}{extra}: {gates}", into)
        by = p.get("scene_tracks_by_class")
        return _row(
            "actors",
            "yes",
            f"{n} tracks in the scene of nurec/{nr['run']}" + (f" ({_w(by)})" if isinstance(by, str) and by else ""),
        )
    if imported:  # a NuRec run on the copy takes its dataset's cuboids, if any
        also = f"; {labels}" if labels else ""
        return _row(
            "actors",
            "unknown",
            "the cuboids of the dataset import's sequence, which a NuRec run on it counts "
            "(scene_tracks; --autolabel-run is for a sequence without cuboids of its "
            f"own){also}",
        )
    if n_labels:
        return _row("actors", "limited", f"{labels}, in no NuRec scene of the drive yet", into)
    if n_labels == 0:
        return _row("actors", "no", f"{labels}: {gates}")
    if (F["extraction"] or {}).get("rig") and not lidars(F):  # the auto-labeller reads lidar only
        return _row("actors", "no", f"no tracks (a camera-only drive: no lidar to auto-label): {gates}")
    copy, lid = _copy(F), _lidar(F)
    hint = hints.cmd("launch autolabel", dataset_s3=copy, lidar_id=lid) if copy and lid else None
    return _row("actors", "no", f"no tracks (no auto-label run and no NuRec scene of the drive): {gates}", hint)


def step_map(F: dict) -> dict:
    if F["maps"] is None:
        return _row("map", "unknown", f"the artifacts bucket of {F['region']} cannot be read")
    if F["maps"]:
        return _row(
            "map",
            "yes",
            f"{_w(F['maps'][0], 200)} (the AlpaSim launch checks it against the scene; offline: "
            f"{hints.prog()} map check)",
        )
    nc, gates, im = F["ncore"], "the map checks will be NO_MAP", F["import_map"]
    if im is not None:
        imp = f"the map.xodr of dataset-import/{im['run']}"
        if im["check"] is None:
            why = (
                "its map_check.json does not read"
                if im["written"]
                else "no map_check.json: the import writes it last, so that import stopped or still runs"
            )
            return _row("map", "unknown", f"the map check of {imp} ({why})")
        if im["check"].get("verdict") == "PASS":
            return _row(
                "map",
                "yes",
                f"{imp}, map check PASS: --scene-map {im['uri']} (the AlpaSim launch checks it again against the "
                "scene)",
            )
        fails = im["check"].get("fails") if isinstance(im["check"].get("fails"), list) else []
        rules = dict.fromkeys(_w(f["rule"], 40) for f in fails if isinstance(f, dict) and f.get("rule"))
        if list(rules) == ["CHECK_ERROR"]:  # the checker stopped: no rule judged the map
            return _row(
                "map",
                "unknown",
                f"the map check of {imp} (it stopped: CHECK_ERROR; the AlpaSim launch checks --scene-map "
                f"{im['uri']} again from the rollout start)",
            )
        # The import checks the whole recording; the AlpaSim launch checks from the rollout start only
        # (scripts/own_scene.sh own_scene_map)
        return _row(
            "map",
            "no",
            f"{imp}, map check {_w(im['check'].get('verdict') or 'not recorded', 40)} "
            f"({', '.join(rules) or 'no rule recorded'}) over the whole recording: the AlpaSim launch checks it again "
            f"from the rollout start and stops on a FAIL; {gates}",
        )
    if nc is None:
        return _row("map", "no", f"no map, and no NCore window to georeference: {gates}")
    geo = nc["checks"].get("georeference") if isinstance(nc["checks"].get("georeference"), dict) else {}
    status = _w(geo.get("status") or "not recorded", 40)
    if status == "ok":
        return _row(
            "map",
            "limited",
            f"georeference ok (NCore run {nc['run']}), no map",
            hints.cmd("map georef", scene_usdz="LAST.usdz", supplier_map="SUPPLIER.xodr", scene_map="MAP.xodr"),
        )
    return _row("map", "no", f"no map, georeference {status}: {gates}")


def step_log_to_sim(F: dict) -> dict:
    nc = F["ncore"]
    if nc is None:
        return _row("log-to-sim", "no", "no NCore run yet")
    if nc["copied"] is None:
        return _row("log-to-sim", "unknown", f"the artifacts bucket of {F['region']} cannot be read")
    if not nc["copied"]:
        return _row("log-to-sim", "no", f"NCore run {nc['run']} is not in the artifacts bucket of {F['region']}")
    cams = cameras(F)
    if FRONT not in cams:
        return _row("log-to-sim", "no", f"no {FRONT}: the Alpamayo (1) and Alpamayo (1.5) drivers need it")
    if F["nurec"] is None:
        return _row(
            "log-to-sim",
            "no",
            f"no NuRec scene on the copy of NCore run {nc['run']} (the check compares "
            "that scene with the recorded frames)",
        )
    missing = [c for c in FOUR if c not in cams]
    if missing:
        return _row(
            "log-to-sim",
            "limited",
            f"the copy of NCore run {nc['run']}; alpamayo1_5_1cam only (no {', '.join(missing)})",
        )
    return _row(
        "log-to-sim",
        "yes",
        f"the copy of NCore run {nc['run']}; the four cameras of the Alpamayo (1) and Alpamayo (1.5) drivers",
    )


def step_open_loop(F: dict) -> dict:
    S = repo.load("scripts/alpamayo2edge/samples.py")
    history, future = S.HISTORY_STEPS * STEP_S, S.WAYPOINTS * STEP_S
    nc = F["ncore"]
    if nc is None:
        return _row("open loop", "unknown", "no NCore window yet")
    cams, front = cameras(F), S.FRONT_WIDE.lower()
    if front not in cams:
        return _row("open loop", "no", f"no {front}: a bench sample needs its frames")
    win = nc["checks"].get("window") if isinstance(nc["checks"].get("window"), dict) else {}
    span = win.get("poses_s")
    if not isinstance(span, (int, float)) or isinstance(span, bool):
        return _row("open loop", "unknown", f"the pose span of NCore run {nc['run']} (window.poses_s)")
    if span < history + future:
        return _row(
            "open loop",
            "no",
            f"NCore run {nc['run']} has {span:g} s of poses: a sample needs "
            f"{history + future:g} s ({history:g} s history, {future:g} s future)",
        )
    # A camera that the drive lacks is a uniform fill (samples.py uniform_cameras)
    missing = [n.lower() for n in S.NAMES if n.lower() not in cams]
    hint = hints.cmd("data samples", drive=F["drive"], run=nc["run"], t0="T0", name="NAME", allow_unredacted=True)
    if missing:
        return _row(
            "open loop",
            "limited",
            f"NCore run {nc['run']}: {span:g} s of poses; uniform fill for {', '.join(missing)}",
            hint,
        )
    return _row("open loop", "yes", f"NCore run {nc['run']}: {span:g} s of poses, the six cameras", hint)


def step_transfer(F: dict) -> dict:
    if not (F["extraction"] or {}).get("rig"):
        return _row("transfer", "unknown", _no_rig(F))
    fps = repo.load("scripts/transfer_ncore/ncore_plan.py").SV_FPS
    rig_cams = _sensors(F, "camera")
    rates = [(c, rig_cams[c].get("rate_hz")) for c in cameras(F)]
    rates = [(c, r) for c, r in rates if isinstance(r, (int, float)) and not isinstance(r, bool)]
    if not rates:
        return _row("transfer", "no", "no camera that NCore takes")
    best = max(rates, key=lambda x: x[1])
    if best[1] < fps:
        return _row(
            "transfer",
            "limited",
            f"no camera at {fps} fps or more ({best[0]} at {best[1]:g} fps): Cosmos (Transfer 2.5) makes {fps} fps "
            "video",
        )
    return _row("transfer", "yes", f"{best[0]} at {best[1]:g} fps")


def step_training(F: dict) -> dict:
    driver, cams = repo.stages().ALPAGYM_DRIVER, cameras(F)
    missing = [c for c in FOUR if c not in cams]
    cams = f"no {', '.join(missing)}" if missing else "this drive has them"
    return _row(
        "training",
        "no",
        f"AlpaGym trains on NVIDIA scenes only at the pins; a trained Policy drives as "
        f"{driver}, with the four cameras ({cams})",
    )


def step_held_out(drive: str, split: dict) -> dict:
    AL = repo.load("scripts/alpasim_library.py")
    sets = {split["sets"][k] for k, d in split["drives"].items() if d == drive}
    if not sets:
        return _row("held out", "no", f"the drive is not in {split['file']}")
    st = sets.pop()  # load_split refuses a drive in two sets
    if st in AL.HELD_OUT:
        return _row("held out", "yes", f"the {st} set of {split['file']} (seal {split['seals'][st][:12]})")
    return _row("held out", "no", f"the {st} set of {split['file']}: not held out")


def step_odd(F: dict) -> dict:
    c, d = F["clips"], F["drive"]
    if not c["windows"]:
        return _row("odd", "no", "no clip windows yet (the split job cuts them after QC)")
    cut = f" (of the first {CLIPS_LIST_MAX} keys)" if c["truncated"] else ""
    cut += f" (by the first {sources.CAPTION_READS} caption files)" if c["cut"] else ""
    counted = f"{c['captioned']} of {c['windows']} windows captioned{cut}"
    if c["captioned"] == 0:
        return _row("odd", "no", counted, hints.cmd("launch caption", drive=d))
    if c["captioned"] < c["windows"]:
        return _row(
            "odd",
            "limited",
            f"{counted}: the ODD tags cover only those (a caption run captions the first [stages.captions] windows; "
            "--max-clips 0 captions every window)",
        )
    return _row("odd", "yes", counted)


def load_split(path: str | None) -> dict | None:
    """The drive,set,scene CSV of --split; BadKey for one that load_split refuses."""
    if path is None:
        return None
    try:
        return repo.load("scripts/alpasim_library.py").load_split(Path(path))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise BadKey(f"--split: {e}") from None


def rows(F: dict, split: dict | None = None) -> list[dict]:
    """One row per step ("held out" only with a split)."""
    out = [
        step_ncore(F),
        step_poses(F),
        step_nurec_lidar(F),
        step_nurec_scene(F),
        step_closed_loop(F),
        step_actors(F),
        step_map(F),
        step_log_to_sim(F),
        step_open_loop(F),
        step_transfer(F),
        step_training(F),
    ]
    if split is not None:
        out.append(step_held_out(F["drive"], split))
    return [*out, step_odd(F)]


def report(reader: Reader, drive: str, split_path: str | None = None) -> dict:
    """The steps of one drive, and the first plan of a step that has one. The split is read before any AWS call."""
    split = load_split(split_path)
    F = facts(reader, drive)
    got = rows(F, split)
    return {
        "drive": drive,
        "source": F["source"],
        "extraction": (F["extraction"] or {}).get("run"),
        "rows": got,
        "next": next((r["next"] for r in got if r["next"]), None),
    }


def lines(got: dict) -> list[str]:
    width = max(len(s) for s in STEPS)
    out = [f"readiness of drive {got['drive']} (source {got['source']})"]
    out += [f"  {r['step'].ljust(width)}  {r['state']}: {r['reason']}" for r in got["rows"]]
    return out + ([f"next: {got['next']}"] if got["next"] else [])
