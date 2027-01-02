"""The Results of data runs: captions, the NCore conversion, clip search, auto-labels and annotations."""

from __future__ import annotations

import json
import re

from pipeline_cli.core import hints, prefixes
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import recording
from pipeline_cli.lib import search as lib_search
from pipeline_cli.lib.runs import search_hit
from pipeline_cli.ui.common import (
    NC,
    QS,
    SG,
    _REGION_PAT,
    as_profile,
    aws_profile,
    repo,
)
from pipeline_cli.ui.results_words import (
    nvidia_model,
    CHIP_NAME,
    CHIP_SAY,
    CUE_MAX_S,
    HIT_FIRST,
    HIT_RELATIONS,
    HIT_SKIP,
    HIT_TAGS,
    NIGHT_SAY,
    RESULT_MAX,
    TAG_FIELD_SAY,
    TAG_GROUP_SAY,
    TAG_UNSTATED,
    _BUCKET_NAME,
    _HIT_WORD,
    _clean,
    _count,
    _finite,
    _fw_dict,
    _fw_list,
    _g4,
    _n,
    _plural,
    _run_id,
    _secs,
    _short,
    _tag_word,
    _unreadable_note,
    _words,
    lamp_of,
    sensor_word,
)


def _caption_counts(doc: dict) -> tuple[int, int, int, int, int, int]:
    """(clips read, captions, tags, captions withheld, tags withheld, clips without a caption) from run.json."""
    count = lambda side, name: sum(  # noqa: E731
        1
        for e in (doc.get(side) if isinstance(doc.get(side), list) else [])
        if isinstance(e, dict) and e.get("name") == name
    )
    n, k, t = count("inputs", "clip"), count("outputs", "captions"), count("outputs", "tags")
    w, tw = count("outputs", "captions-withheld"), count("outputs", "tags-withheld")
    return n, k, t, w, tw, n - k - w


# A captions or tags file's clip and camera: the key that pairs a withheld caption with its withheld tags
_CAPTION_SIDE = re.compile(r"\.(?:captions|tags)\.json$")


def _withheld_tags_apart(doc: dict) -> int:
    """Withheld tags whose caption was stored: caption.py withholds a withheld caption's tags too."""
    outs = [e for e in (doc.get("outputs") if isinstance(doc.get("outputs"), list) else []) if isinstance(e, dict)]
    side = lambda e: _CAPTION_SIDE.sub("", str(e.get("uri") or ""))  # noqa: E731
    held = {side(e) for e in outs if e.get("name") == "captions-withheld"}
    return sum(1 for e in outs if e.get("name") == "tags-withheld" and side(e) not in held)


def read_caption(docs: dict, ctx: dict) -> dict:
    """`launch caption`: the clips captioned and the model. caption.py exits 0 when it stored one caption, or when the
    text check withheld all and no clip failed (a caution: the check at work). None stored with a failed clip is
    failed: a failure never hides behind a caution."""
    doc = docs.get("run.json")
    if not isinstance(doc, dict) or doc.get("_unreadable"):
        word = "Not yet" if ctx.get("live") else "No run record" if doc is None else "Not readable"
        return {"status": {"kind": "idle" if ctx.get("live") else "unknown", "word": word}}
    n, k, t, w, tw, failed = _caption_counts(doc)
    models = [
        m.get("name") for m in (doc.get("models") if isinstance(doc.get("models"), list) else []) if isinstance(m, dict)
    ]
    model = next((_clean(m, 80) for m in models if isinstance(m, str) and m), None)
    # The runner's own warning (caption.py ALL_WITHHELD)
    p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    said = _clean(p["warning"], 200) if isinstance(p.get("warning"), str) and p["warning"].strip() else None
    # The check at work: the run page gives no What went wrong (no_fault)
    held_all = bool(n and not k and w and failed <= 0)
    status = (
        {"kind": "idle" if ctx.get("live") else "unknown", "word": "Not yet" if ctx.get("live") else "No clip read"}
        if not n
        else {"kind": "caution", "word": "All withheld by the text check: none stored"}
        if held_all
        else {"kind": "failed", "word": f"None stored: {failed} failed, {w} withheld by the text check"}
        if not k and w
        else {"kind": "failed", "word": "None captioned"}
        if not k
        else {"kind": "caution", "word": f"{k} of {n} clips captioned{f' · {w} withheld' if w else ''}"}
        if k < n
        else {"kind": "ok", "word": f"{k} clip{'s' if k != 1 else ''} captioned"}
    )
    facts = [
        ["Clips read", str(n) if n else None],
        ["Captions", str(k)],
        ["Withheld by the text check", str(w) if w else None],
        # the count jumps to Output's table of tags
        ["Tags", str(t) if t else None, *([] if ctx.get("live") else [{"jump": "run-output"}])],
        # only those whose caption was stored
        ["Tags withheld", str(a) if (a := _withheld_tags_apart(doc)) else None],
        # caption.py tags_filled: their no-basis values are not the model's answer
        ["Tags with left-out fields", str(f) if (f := _count(p.get("tags_filled"))) else None],
        # NVIDIA's name, else the recorded ID
        ["Model", nvidia_model(model) or model],
        # caption.py caption_clip gives the model one camera's video and the prompt. Tags come from the caption's text
        ["Model input", "Each clip's camera video and the caption prompt, no other data" if model else None],
        ["Tags from", "Each caption's text, not the video" if t else None],
    ]
    return {
        "status": status,
        "no_fault": held_all,
        # All withheld: the headline is the Outcome's word, so the head does not repeat it (js/run.js runContext)
        **({"headline": status["word"]} if held_all else {}),
        "facts": [f for f in facts if f[1] is not None],
        "columns": [],
        "items": [],
        "warnings": [
            *([said] if said else []),
            *(
                [f"{failed} of {n} clips got no caption: the job's log names each clip's error"]
                if failed > 0 and (k or w)
                else []
            ),
        ],
        # A withheld record is the job working: a note. The index keeps the clip's video, not its caption and tags
        "notes": [
            "Search finds this clip by its video only: word search and tag filters skip it"
            if w == 1
            else "Search finds these clips by their video only: word search and tag filters skip them"
        ]
        if w
        else [],
    }


def line_caption(doc) -> dict | None:
    """A caption run's list line with read_caption's lamp: a withheld caption never reads a plain Succeeded."""
    if not isinstance(doc, dict) or doc.get("_unreadable"):
        return None
    n, k, _, w, _, _ = _caption_counts(doc)
    if not n:
        return None
    st = read_caption({"run.json": doc}, {})["status"]
    word = f"{k} of {n} captioned" if k + w < n else f"{k} captioned"
    return {"kind": st["kind"], "word": f"{word} · {w} withheld" if w else word}


# --- NCore conversion (ncore_convert.py): checks/checks.json of the restricted bucket
# Its projection images are payload: the page reads them from the `data ncore-export` copy. No position (origin_llh)
# and no matrices. App.run tells whether the copy is there: the operator can copy at any time. FAIL: the checks said
# no (⊘), not a failure
NCORE_VERDICT = {"PASS": ("ok", "Checks passed"), "FAIL": ("negative", "Checks did not pass")}
# A copied sequence in the artifacts bucket: data ncore-export's, or an older data sync-ncore folder
_NCORE_COPY = r"ncore/source=[a-z0-9-]{1,32}/drive_id=[a-z0-9-]{1,63}/run_id=[0-9a-hjkmnp-tv-z]{26}/"
_NCORE_DATASET = re.compile(rf"{_NCORE_COPY}sequence/|datasets/ncore/[A-Za-z0-9_-]{{1,128}}/[A-Za-z0-9-]{{1,128}}/")
GEOREF_LAMP = {
    "ok": ("ok", "Georeferenced"),
    "no_gnss": ("idle", "No GNSS on the rig"),
    "insufficient": ("caution", "Not georeferenced"),
}
PROJECTION_KINDS = (("standstill", "At standstill"), ("motion", "In motion"))
# Points off at standstill show the calibration, only in motion the timestamps
PROJECTION_CHECKS = {"standstill": ("calibration", "stops"), "motion": ("timing", "moves")}
# Reason and caution names → their meaning. {name} in a word is the pattern's named group. An unknown name keeps the
# name, with NCORE_NO_WORD (multi-sensor-ingest D9, D10)
NCORE_NO_WORD = "no description: see the run's log"
NCORE_WORDS = (
    (r"verdict:.*|not_ncore_ready", "the drive's verdict does not allow a conversion: see the drive page"),
    (r"window_outside_poses", "fewer than two poses in the window: pick START_S and DURATION_S inside the drive"),
    (r"window_too_large", "the window's estimated output is larger than the job's disk: use a shorter DURATION_S"),
    (r"no_sensors", "no camera or lidar of the rig could be converted: see the warnings"),
    (r"bad_sensor_id", "a sensor id of the rig is not an NCore sensor id (lower-case letters, digits and _)"),
    (r"missing:.+", "a file of the extraction that the job reads is missing"),
    (r"poses:missing", "the rig's poses (odometry) or their T_sensor_rig are missing"),
    (
        r"anonymised_(missing|stale|frames):.+",
        "with [stages.anonymise] enabled = true the blurred video must exist, name this "
        "extraction's video as its original and have the same frames",
    ),
    (r"no_frames:.+", "no frame of this sensor falls inside the window"),
    (r"read_back:.+", "NCore's loader did not read back what was written; the output is kept to inspect"),
    (r"error:.+", "an unexpected error in the job: read ncore.log"),
    (r"time_base:first_pose", "the extraction has no time base, so START_S counts from the first pose"),
    (r"time_base:bad", "the extraction's time base names another drive or is not a whole number"),
    (r"lidar_deskewed_skipped:.+", "left out: NCore and NuRec would correct a deskewed lidar's motion a second time"),
    (r"no_(T_sensor_rig|intrinsics|frames)_skipped:.+", "left out: the extraction has no calibration or frames for it"),
    (r"not_anonymised_skipped:.+", "left out: its blurred video did not pass its check, so nothing would blur it"),
    (
        r"camera_frame_not_optical_skipped:.+",
        "left out: its frame is not an optical frame (z forward, x right, y down): fix the rig's frame or transform",
    ),
    (r"lidar_model_none:.+", "no lidar model: the lidar has fewer than two frames or no rays in the window"),
    (
        r"lidar_model_shared:.+",
        f"the lidar model's grid ({NC.LIDAR_GRID_DEG:g}°) is coarser than this lidar: more than "
        f"{NC.LIDAR_GRID_SHARED:.0%} of a frame's rays share one cell",
    ),
    (r"mask_not_png:.+", "the camera's ego mask is not a PNG file"),
    (r"mask_size:.+", "the camera's ego mask is not the size of its images"),
    # The dataset routes (adapter_*_ncore.py)
    (r"lidar_frames:(?P<got>\d+)_of_(?P<want>\d+)", "{got} of the scene's {want} lidar frames were written"),
    (r"cuboids:none_of_the_annotations", "none of the dataset's annotations became boxes of the sequence"),
    (
        r"cuboids:(?P<tracks>\d+)_tracks_not_the_(?P<want>\d+)_annotated_instances",
        "{tracks} box tracks, not the dataset's {want} annotated instances",
    ),
    (
        r"cuboids:(?P<obs>\d+)_observations_(?P<tracks>\d+)_tracks_not_the_laser_labels",
        "{obs} boxes in {tracks} tracks, not the dataset's laser labels",
    ),
    (r"cuboids:.+", "the sequence's boxes are not all of the dataset's annotations"),
    (r"frame:rig_world\b.*", "the sequence's rig poses are not in the frame of the drive's map.xodr"),
    # Recording checks that stop only the conversion (ncore_blockers)
    (r"poses:(?P<s>[^:]+):no_messages", "the poses sensor {s} has no messages"),
    (
        r"poses:(?P<s>[^:]+):rate:(?P<rate>[0-9.]+)<(?P<min>[0-9.]+)",
        "the poses of {s} come at {rate} Hz, below the {min} Hz that the conversion needs",
    ),
    (r"poses:(?P<s>[^:]+):gap:(?P<gap>[0-9.]+)s", "the poses of {s} stop for {gap} s, longer than the limit"),
    (r"poses:(?P<s>[^:]+):no_T_sensor_rig", "the poses sensor {s} has no T_sensor_rig to the rig"),
    (
        r"latency:(?P<s>[^:]+):median:(?P<ms>-?\d+)",
        "the median delay of {s} from its stamp to the log is {ms} ms, outside the limits",
    ),
    (
        r"latency:(?P<s>[^:]+):spread:(?P<ms>\d+)",
        "the delay of {s} from its stamp to the log varies by {ms} ms (p1 to p99), more than the limit",
    ),
    (
        r"sensor_offsets:(?P<s>[^:]+):(?P<ms>-?\d+)",
        "the clock of {s} is {ms} ms off the other sensors, more than the limit",
    ),
    (
        r"clock:(?P<a>[^/:]+)/(?P<b>[^:]+):(?P<ms>-?\d+)ms",
        "{a} and {b} are {ms} ms apart against the gyro, more than the limit",
    ),
    (r"georef:.+", "the rig has GNSS, but the georeference is not ok: see Georeference below"),
    (recording.POSE_JITTER.pattern, recording.POSE_JITTER_WORD),
    (recording.POSE_JUMP.pattern, recording.POSE_JUMP_WORD),
    (recording.POSE_FOLDBACK.pattern, recording.POSE_FOLDBACK_WORD),
    (r"projection:no_lidar", "no lidar, so no projection images"),
    # Per camera, by its frame times: not about the whole drive
    (
        r"projection:.+:no_standstill",
        "no frame of {camera} at a standstill (below 0.2 m/s): calibration errors are harder to see on it",
    ),
    (
        r"projection:.+:no_motion",
        "no frame of {camera} while the rig moved at 2 m/s or more: timing errors cannot be seen on it",
    ),
    (r"projection:.+:no_points", "no lidar point fell on the image"),
    (r"projection:[^:]+:[a-z]+:.+", "the image could not be drawn; images never fail a conversion"),
    # The check videos: a warning when every sweep is empty (ncore_convert.bev_video)
    (r"bev_video:no_points", "the lidar sweeps of the check videos hold no point"),
    (r"bev_video:.+", "the check videos could not be written; they never fail a conversion"),
    (r"fixes:\d+<\d+", "too few usable GNSS fixes in the window"),
    (r"baseline:.+", "the drive moved too little in the window to fix the heading"),
    (r"(z_)?rms:.+", "the GNSS fixes and the odometry disagree more than the limit"),
    (r"several_gnss_sensors", "the rig has several GNSS sensors"),
    (r"no_T_sensor_rig:.+", "the GNSS sensor has no T_sensor_rig (lever arm)"),
)
_NCORE_WORDS = [(re.compile(p), w) for p, w in NCORE_WORDS]


def ncore_word(code) -> str:
    c = str(code)
    m, w = next(((m, w) for p, w in _NCORE_WORDS if (m := p.fullmatch(c))), (None, ""))
    # projection:<camera>:… names that camera
    cam = c.split(":")[1] if c.count(":") >= 2 else "this camera"
    return w.format_map({"camera": cam, **m.groupdict()}) if m else ""


def ncore_said(code: str) -> str:
    """A caution's text: the meaning, then the name (the searchable original) in brackets."""
    w = ncore_word(code)
    return f"{w[0].upper()}{w[1:]} ({code})" if w else f"{code} ({NCORE_NO_WORD})"


def ncore_words(code: str) -> str:
    """A caution's meaning without its code"""
    w = ncore_word(code) or NCORE_NO_WORD
    return f"{w[0].upper()}{w[1:]}"


def _block_words(code: str, cam: str) -> str:
    """A camera's caution in its own block: this camera. An unknown name keeps its name: the block shows no other trace
    of it"""
    return ncore_words(code).replace(cam, "this camera", 1) if ncore_word(code) else ncore_said(code)


def _m(v) -> str:
    return f"{v:g} m"


def _georef_block(g) -> dict | None:
    """georeference.json: state, fit counts and limits. Positions and matrices are not read."""
    if g is None:
        return None
    if not isinstance(g, dict) or g.get("_unreadable"):
        return {
            "title": "Georeference (GNSS)",
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [_unreadable_note("georeference.json")],
        }
    st = g.get("status")
    status = lamp_of(st, GEOREF_LAMP, ("unknown", "No status"))
    lim = g.get("limits") if isinstance(g.get("limits"), dict) else {}
    num = lambda k: _finite(g.get(k))  # noqa: E731
    bound = lambda k, word: f" ({word} {_m(_finite(lim[k]))})" if _finite(lim.get(k)) is not None else ""  # noqa: E731
    facts = [
        ["GNSS sensor", g.get("gnss_sensor") if isinstance(g.get("gnss_sensor"), str) else None],
        [
            "Fixes used",
            f"{_count(g.get('fixes_used'))}"
            + (f" (at least {_count(lim.get('georef_min_fixes'))})" if _count(lim.get("georef_min_fixes")) else "")
            if _count(g.get("fixes_used")) is not None and st != "no_gnss"
            else None,
        ],
        [
            "Horizontal fit",
            f"RMS {_m(num('rms_m'))}{bound('georef_max_rms_m', 'at most')}" if num("rms_m") is not None else None,
        ],
        [
            "Height fit",
            f"RMS {_m(num('z_rms_m'))}{bound('georef_max_z_rms_m', 'at most')}" if num("z_rms_m") is not None else None,
        ],
        ["Median σ of the fixes", _m(num("sigma_m")) if num("sigma_m") is not None else None],
        [
            "Baseline",
            f"{_m(num('baseline_m'))}{bound('georef_min_baseline_m', 'at least')}"
            if num("baseline_m") is not None
            else None,
        ],
        [
            "world → world_global",
            "In the sequence's pose graph" if st == "ok" else "Not added" if st in GEOREF_LAMP else None,
        ],
    ]
    reasons = [r for r in g.get("reasons") or [] if isinstance(r, str)] if isinstance(g.get("reasons"), list) else []
    about = (
        [
            "The file shows where the drive was, like the GNSS data: keep it with the data. This page shows the fit "
            "only, not the position, and the file is not in run.json or the lineage"
        ]
        if st != "no_gnss"
        else []
    )
    notes = (
        []
        if st != "no_gnss"
        else [
            f"Without GNSS the sequence is not tied to the globe: {hints.cmd('map georef')} then takes T_world_base from "
            "the NuRec scene's rig_trajectories.json"
        ]
    )
    return {
        "title": "Georeference (GNSS)",
        "status": status,
        "facts": [f for f in facts if f[1] is not None],
        "warnings": [ncore_said(r) for r in reasons],
        "notes": notes,
        "about": about,
        **({"georeferenced": True} if st == "ok" else {}),
    }


def _map_georef() -> list[str]:
    """map georef for a PASS with a georeference: it runs on this computer, no AWS call."""
    return [hints.cmd("map georef", scene_usdz="<local .usdz>", supplier_map="<local .xodr>", scene_map="<out .xodr>")]


def _projection_block(cid: str, p, names: set[str], warnings: list[str], cams=()) -> dict:
    """One camera's projection images. cams: the cameras that its title tells it apart from."""
    p = p if isinstance(p, dict) else {}
    figures, missing = [], []
    for kind, word in PROJECTION_KINDS:
        x = p.get(kind) if isinstance(p.get(kind), dict) else None
        rel = f"checks/projection_{cid}_{kind}.png"
        if x is None or rel not in names:
            missing.append(word.lower())
            continue
        bits = [
            f"frame {_count(x.get('frame'))}" if _count(x.get("frame")) is not None else "",
            f"{_finite(x.get('speed_mps')):g} m/s" if _finite(x.get("speed_mps")) is not None else "",
            f"{_count(x.get('points'))} points" if _count(x.get("points")) is not None else "",
        ]
        figures.append({"name": rel, "label": f"{word}: lidar points on " + ", ".join(b for b in bits if b)})
    status = (
        {"kind": "ok", "word": "Both frames"}
        if not missing
        else {"kind": "caution", "word": "No image" if not figures else f"No frame {missing[0]}"}
    )
    # A frame missing beside one that is there leaves its check out (both missing: waiting for the export's copy)
    kinds = [k for k, w in PROJECTION_KINDS if w.lower() in missing] if figures else []
    # only no_<kind> gets the remedy. An image that failed to draw keeps its own caution
    lead = [
        f"{_block_words(f'projection:{cid}:no_{k}', cid)}. To check the {PROJECTION_CHECKS[k][0]}, convert a window in which "
        f"the rig {PROJECTION_CHECKS[k][1]} ({hints.cmd('data ncore')} --start-s, --duration-s)"
        for k in kinds
        if f"projection:{cid}:no_{k}" in warnings
    ]
    return {
        "title": sensor_word(cid, cams),
        "title_key": cid,
        "status": status,
        "figures": figures,
        "unchecked": [PROJECTION_CHECKS[k][0] for k in kinds],
        **({"lead": lead} if lead else {}),
    }


BEV_TITLE = "Camera and lidar from above"


def _bev_block(v, names: set[str], warnings: list[str]) -> dict | None:
    """The check videos: frame N of each is at the same time, so the page plays them in step. None until the export's
    copy holds both."""
    v = v if isinstance(v, dict) else {}
    cam, lid = v.get("camera"), v.get("lidar")
    if not (isinstance(cam, str) and isinstance(lid, str) and NC.rig.SENSOR_ID.fullmatch(cam)):
        return None
    if not NC.rig.SENSOR_ID.fullmatch(lid):
        return None
    files = [f"checks/camera_{cam}.mp4", f"checks/lidar_bev_{lid}.mp4"]
    if [v.get("camera_video"), v.get("lidar_video")] != files or not set(files) <= names:
        return None
    frames, fps, step = _count(v.get("frames")), _finite(v.get("fps")), _count(v.get("frame_step"))
    empty, rng = _count(v.get("frames_without_points")), _finite(v.get("range_m"))
    none = "bev_video:no_points" in warnings
    return {
        "title": BEV_TITLE,
        "status": {"kind": "caution", "word": "No lidar points"} if none else {"kind": "ok", "word": "Both videos"},
        **({"lead": [ncore_said("bev_video:no_points")]} if none else {}),
        "facts": [
            f
            for f in (
                # as the tiles say them
                ["Camera", sensor_word(cam), {"title": cam}],
                ["Lidar", sensor_word(lid), {"title": lid}],
                [
                    "Frames",
                    f"{frames} at {fps:g} fps" + (f", 1 of every {step} camera frames" if step and step > 1 else "")
                    if frames is not None and fps
                    else None,
                ],
                ["Frames without points", str(empty) if empty and not none else None],
                ["From above", f"±{rng:g} m around the rig, forward up" if rng else None],
            )
            if f[1] is not None
        ],
        # the page names the tiles from these labels
        "videos": [{"name": files[0], "label": cam}, {"name": files[1], "label": f"lidar_bev_{lid}"}],
    }


def read_ncore(docs: dict, ctx: dict) -> dict:
    """`data ncore`: checks.json, and on PASS the `data ncore-export` copy plan (sync). ctx run_id: the NCore tier's
    prefix is no run folder. exported: the names are of the artifacts bucket's copy."""
    c, names = docs.get("checks/checks.json"), ctx.get("names") or set()
    g = c.get("georeference") if isinstance(c, dict) and isinstance(c.get("georeference"), dict) else None
    georef = _georef_block(g if g is not None else docs.get("georeference.json"))
    blocks = [georef] if georef else []
    if c is None:
        status = (
            {"kind": "running", "word": "Converting"}
            if ctx.get("live")
            else {"kind": "unknown", "word": "No checks.json"}
        )
        return {
            "status": status,
            "blocks": blocks,
            "notes": ["The job writes checks/checks.json last, after the sequence and its images"],
        }
    if not isinstance(c, dict) or c.get("_unreadable"):
        return {
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [_unreadable_note("checks/checks.json")],
            "blocks": blocks,
        }
    status = lamp_of(c.get("verdict"), NCORE_VERDICT, ("unknown", "No verdict"))
    lst = lambda k: c.get(k) if isinstance(c.get(k), list) else []  # noqa: E731
    obj = lambda k: c.get(k) if isinstance(c.get(k), dict) else {}  # noqa: E731
    reasons = [r for r in lst("reasons") if isinstance(r, str)]
    warnings = [w for w in lst("warnings") if isinstance(w, str)]
    drive = c.get("drive") if isinstance(c.get("drive"), str) and NC.rig.DRIVE_ID.fullmatch(c["drive"]) else None
    win = obj("window")
    s, n = _count(win.get("start_s")), _count(win.get("duration_s"))
    a, b = _count(win.get("start_us")), _count(win.get("end_us"))
    poses = (
        _finite(win.get("poses_s"))
        if win.get("poses_s") is not None
        else (b - a) / 1e6
        if a is not None and b and b >= a
        else None
    )
    # A run without a time base counts from the first pose
    origin = (
        "the drive's time base" if c.get("time_base") and "time_base:first_pose" not in warnings else "the first pose"
    )
    window = (
        f"{s}–{s + n} s after {origin}" + (f" ({poses:.1f} s of poses)" if poses is not None else "")
        if s is not None and n
        else None
    )
    meta = c.get("sequence_meta") if isinstance(c.get("sequence_meta"), dict) else None
    # A PhysicalAI-AV clip has no window: its sequence is the whole clip
    iv = meta.get("sequence_timestamp_interval_us") if meta and not window else None
    t0, t1 = (iv.get("start"), iv.get("stop")) if isinstance(iv, dict) else (None, None)
    if all(isinstance(x, int) and not isinstance(x, bool) for x in (t0, t1)) and t1 > t0:
        window = f"The whole sequence, {(t1 - t0) / 1e6:.1f} s"
    try:
        kinds = (
            {sid: k for k, comp in (("camera", "cameras"), ("lidar", "lidars")) for sid in NC.sensor_ids(meta, comp)}
            if meta
            else {}
        )
    except (AttributeError, KeyError, TypeError):
        kinds = {}
    sensors = obj("sensors")
    # A PhysicalAI-AV clip lists the sensor IDs by kind, without sequence_meta
    if not kinds:
        listed = lambda comp: sensors.get(comp) if isinstance(sensors.get(comp), list) else []  # noqa: E731
        kinds = {sid: k for k, comp in (("camera", "cameras"), ("lidar", "lidars")) for sid in listed(comp)}
    counted = lambda k: sum(1 for v in kinds.values() if v == k)  # noqa: E731
    # dataset routes write a frame count per sensor and the annotation boxes
    frames = {sid: n for sid, n in sensors.items() if _count(n) is not None}
    cuboids = obj("cuboids")
    boxes = " · ".join(
        _plural(n, w)
        for k, w in (("observations", "box"), ("tracks", "track"))
        if (n := _count(cuboids.get(k))) is not None
    )
    source = {
        "extracted": "Extracted from the recording",
        "anonymised": "Blurred (anonymised/, [stages.anonymise] enabled = true)",
        "origin": "The dataset's own frames",  # a dataset import (dataset_adapters.py checks_doc)
    }
    facts = [
        ["Drive", drive, {"drive": drive}] if drive else ["Drive", c.get("drive")],
        ["Recording run", c.get("recording_run")],
        ["Sequence", c.get("sequence_id")],
        ["Window", window],
        # the span without odometry jumps or turn-backs, as a closed-loop rollout start: only when pose_path warns
        [
            "Clean path",
            f"{clean['start_s']:g}–{clean['end_s']:g} s after the first pose "
            f"(AlpaSim --start-offset-us {clean['start_offset_us']})"
            if (clean := recording.clean_start(c)) and any(recording.pose_path_meaning(w) for w in warnings)
            else None,
        ],
        ["Camera videos", source.get(str(c.get("camera_source")), c.get("camera_source"))],
        [
            "Sensors",
            ", ".join(
                x
                for x in (
                    f"{counted('camera')} camera{'s' if counted('camera') != 1 else ''}" if counted("camera") else "",
                    f"{counted('lidar')} lidar{'s' if counted('lidar') != 1 else ''}" if counted("lidar") else "",
                )
                if x
            )
            or None,
        ],
        ["Annotations", boxes or None],
    ]
    sensor_table = (
        {
            "columns": ["Sensor", *(["Type"] if kinds else []), "Frames"],
            "items": [
                {
                    "name": sensor_word(sid, frames),
                    "name_title": sid,
                    "cells": [*([kinds.get(sid, "")] if kinds else []), str(n)],
                }
                for sid, n in frames.items()
            ],
        }
        if frames and len(frames) == len(sensors)
        else {
            "columns": ["Sensor", "Type", "Frames written", "Outside the window"],
            "items": [
                {
                    "name": sensor_word(sid, sensors),
                    "name_title": sid,
                    "cells": [
                        kinds.get(sid, ""),
                        str(_count(v.get("written")) or 0),
                        str(_count(v.get("outside")) or 0),
                    ],
                }
                for sid, v in sensors.items()
                if isinstance(v, dict)
            ],
        }
    )
    proj = obj("projection")
    cams = [cid for cid in proj if isinstance(cid, str) and NC.rig.SENSOR_ID.fullmatch(cid)]
    bev = _bev_block(c.get("bev_video"), names, warnings)
    room = RESULT_MAX["blocks"] - len(blocks) - (1 if reasons else 0) - (1 if bev else 0)
    pblocks = [_projection_block(cid, proj[cid], names, warnings, cams) for cid in cams[:room]]
    # for the head's short form of a PASS
    gaps = {k for pb in pblocks for k in pb.pop("unchecked")}
    unchecked = [w for w, _ in PROJECTION_CHECKS.values() if w in gaps]
    # A camera's caution goes under its block, never in the head and Results again
    shown = {pb["title_key"]: pb for pb in pblocks}
    top = []
    for w in warnings:
        cam = w.split(":")[1] if w.startswith("projection:") and w.count(":") >= 2 else None
        if bev and w == "bev_video:no_points":  # under the videos' title
            continue
        if cam in shown:
            lead = shown[cam].setdefault("lead", [])
            said = _block_words(w, cam)
            if not any(t.startswith(said) for t in lead):
                lead.append(said)
        else:
            top.append(w)
    notes, about = [], []
    if pblocks:
        about.append(
            "Each image projects the first lidar onto a camera frame, coloured by depth (near red, far blue). "
            "Points off at standstill point to the calibration (T_sensor_rig, intrinsics); points off only in "
            "motion point to the timestamps"
        )
    if len(cams) > room:
        notes.append(f"{len(cams) - room} more cameras' projection images are under checks/ in Files")
    videos = isinstance(c.get("bev_video"), dict)
    if (cams or videos) and c.get("source") and not ctx.get("exported"):
        notes.append(
            f"The {'images and check videos' if videos else 'projection images'} are payload of the restricted "
            f"bucket: {hints.cmd('data ncore-export')} copies them, with the sequence, into the artifacts bucket, "
            "and this page then shows them"
        )
    if bev:
        about.append(
            "The check videos play the front camera beside the first lidar seen from above (the rig frame: forward "
            "up, the rig a white triangle, the points coloured by height), frame for frame at the same times, so a "
            "car or a lane edge in one is where the other shows it"
        )
    if status["kind"] == "ok":
        about.append(
            "The sequence is NVIDIA NCore (sequence/<sequence>.json and its stores), which NVIDIA's NCore tools "
            "read as well"
        )
    out = {
        "status": status,
        "facts": [f for f in facts if f[1] is not None and f[1] != ""],
        "warnings": [ncore_said(w) for w in top],
        "notes": notes,
        "about": about,
    }
    if reasons:  # failure reasons first
        out.update(columns=["Reason", "What it means"], items=[{"name": r, "cells": [ncore_words(r)]} for r in reasons])
        blocks = ([{"title": "Sensors", **sensor_table}] if sensor_table["items"] else []) + pblocks + blocks
    else:
        out.update(sensor_table)
        blocks = pblocks + blocks
    if bev:  # after the projection images, before the georeference
        blocks.insert(len(blocks) - (1 if georef else 0), bev)
    out["blocks"] = blocks
    # The `data ncore-export` plan, built with the export's own functions. A drive without a source (not from pai data
    # upload) has its copy in datasets/ncore/<drive>/<run>/
    run_id = ctx.get("run_id") or _run_id(ctx)
    try:
        files, errors = NC.sync_files(c, run_id)
        cams_ids, lids = (NC.sensor_ids(c["sequence_meta"], k) for k in ("cameras", "lidars")) if files else ([], [])
    except (AttributeError, KeyError, TypeError):
        files, errors, cams_ids, lids = [], ["shape"], [], []
    dataset = (
        f"ncore/source={c.get('source')}/drive_id={c.get('drive')}/run_id={run_id}/sequence/"
        if c.get("source")
        else f"datasets/ncore/{c.get('drive')}/{run_id}/"
    )
    if files and not errors and all(NC.rig.SENSOR_ID.fullmatch(x) for x in cams_ids + lids):
        out["sync"] = {"drive": c["drive"], "files": files, "cameras": cams_ids, "lidars": lids, "dataset": dataset}
        if georef and georef.get("georeferenced") and (ctx.get("exported") or not c.get("source")):
            georef["commands"] = _map_georef()
            georef["notes"].append(
                "To move a map supplier's OpenDRIVE map into the scene of this sequence: run "
                f"{hints.cmd('map georef')} with the NuRec scene of this sequence (its last.usdz) and the "
                "supplier's map. It calls no AWS (docs/nurec-alpasim-extras.md §8)"
            )
    elif ctx.get("imported"):  # an import's sequence is in the artifacts bucket already: no export to refuse
        pass
    elif status["kind"] == "ok" and errors == ["sequence_sha256"]:  # bin/data_ncore.py ncore_run's own refusal
        out["warnings"].append(
            "This checks.json has no sequence_sha256 (the sha256 of the sequence's file list), so "
            f"{hints.cmd('data ncore-export')} cannot check the copy and refuses it: convert the "
            f"window again with {hints.cmd('data ncore', drive=drive or '<drive>')}"
        )
    elif status["kind"] == "ok":
        out["warnings"].append(
            f"{hints.cmd('data ncore-export')} would refuse this checks.json (its sequence meta or "
            "names are not as the job writes them), so the page offers no copy"
        )
    # A PASS that leaves a check out says so in the Outcome. With a warning, the warning leads
    if status["kind"] == "ok" and unchecked and not out["warnings"]:
        out["headline"] = f"{status['word']} · {' and '.join(unchecked)} not checked"
    return out


# --- Stage 4 search (RECORDLESS: no run.json): `search query`'s result.json and `search embed`'s search_result.json
# result.json comes from an instance that runs the model's remote code: Play only for hits that pass SG.hit_drive.
# The billed `pipeline run` is a command to copy, only when SG.plan passes: this page never launches it
SEARCH_MODE_WORDS = {
    "hybrid": "Both: meaning and words",
    "vector": "Meaning (Cosmos Embed, approximate nearest neighbours)",
    "keyword": "Words (BM25 over captions)",
    "filter": "Filter only: no ranking, in clip key order",
}
# The Search controls' Match words
SEARCH_MATCH = {"hybrid": "Both", "vector": "Meaning", "keyword": "Words"}
SEARCH_K = 5  # `pipeline run` search K to Transfer (bin/pipeline-run.sh QUERY_K_DEFAULT, tests compare)
CAPTION_MAX = 200  # characters, as `search embed`'s sample hits keep


def _lake_name(ctx: dict) -> str | None:
    lake = next((n for n, w in (ctx.get("buckets") or {}).items() if w == "lake"), None)
    return lake if lake and _BUCKET_NAME.fullmatch(lake) else None


def _caption(h: dict) -> str:
    c = h.get("caption") or h.get("tag_description_one_line")
    c = _clean(c, 2000) if isinstance(c, str) else ""
    return c if len(c) <= CAPTION_MAX else c[: CAPTION_MAX - 1].rstrip() + "…"


def _raw_scores(h: dict, mode: str | None) -> str | None:
    """A hit badge's title: the cosine and BM25 scores (– where that side did not find it)."""
    v, k = _finite(h.get("vector_score")), _finite(h.get("keyword_score"))
    if mode == "vector":
        v = _finite(h.get("score")) if v is None else v
    elif mode == "keyword":
        k = _finite(h.get("score")) if k is None else k
    elif mode != "hybrid":
        return None
    say = lambda x, f: "–" if x is None else format(x, f)  # noqa: E731
    return " · ".join(
        [
            *([f"cosine {say(v, '.3f')}"] if mode != "keyword" else []),
            *([f"BM25 {say(k, '.2f')}"] if mode != "vector" else []),
        ]
    )


def _vector_camera(h) -> str | None:
    c = h.get("camera") if isinstance(h, dict) else None
    return c if isinstance(c, str) and QS.clip_index.CAMERA_RE.fullmatch(c) else None


def _hit_camera(h: dict, hit: tuple | None) -> str | None:
    """Its vector's camera, else its clip key's (an embed run's sample hits)"""
    if c := _vector_camera(h):
        return c
    try:
        return QS.clip_index.key_setup(hit[0])["camera"] if hit else None
    except ValueError:
        return None


def _hits(hits: list, lake: str | None, mode: str | None = None) -> tuple[list[dict], int]:
    """The hits table and the count of hits without Play. With a mode, each hit says its match and raw scores."""
    items, bad = [], 0
    match, mode = SEARCH_MATCH.get(str(mode)), str(mode) if mode else None
    for rank, h in enumerate(hits[: RESULT_MAX["items"]], 1):
        h = h if isinstance(h, dict) else {}
        hit, cap = search_hit(h, lake), _caption(h)
        score = _finite(h.get("score"))
        raw = _raw_scores(h, mode) if match else None
        bad += hit is None
        note = cap if hit else "Not a data lake clip, so no Play" + (f": {cap}" if cap else "")
        cam = _hit_camera(h, hit)
        rig = h.get("rig") if isinstance(h.get("rig"), str) and QS.clip_index.RIG_RE.fullmatch(h["rig"]) else None
        items.append(
            {
                "name": hit[0] if hit else str(h.get("id") or h.get("clip_s3") or h.get("clip") or "?"),
                "cells": [str(rank), "" if score is None else f"{score:.4f}", hit[1] if hit else ""],
                **({"note": note} if note else {}),
                **({"camera": cam} if cam else {}),
                **({"rig": rig} if rig else {}),
                **({"match": match} if match else {}),
                **({"raw": raw} if raw else {}),
                # Find similar (--query-clip)
                **({"example": hit[0]} if hit else {}),
                **({"caption": cap} if cap else {}),
                **_hit_tags(h),
                "files": [{"b": "lake", "key": hit[0], "button": "Play"}] if hit else [],
            }
        )
    return items, bad


def _value_say(field: str, v: str, night: bool) -> str:
    """A field value in the words that a card's chip and the clip page share."""
    return (
        (NIGHT_SAY.get(v) if night and field == "tag_lighting" else None)
        or CHIP_SAY.get(field, {}).get(v)
        or _tag_word(v)
    )


def _v2_ego(tags: dict) -> bool:
    """The v2 lateral or longitudinal states the ego's motion: the v1 manoeuvre would say it again."""
    return any(tags.get(k) not in (None, "unknown") for k in ("tag_ego_lateral", "tag_ego_longitudinal"))


def _same_chip(a: str, b: str) -> bool:
    """The same words, or one the other's plural."""
    return a == b or a == f"{b}s" or b == f"{a}s"


def _hit_tags(h: dict) -> dict:
    """A hit's tags for its card (tag_schema_v2.json). more: the chips left to the clip page. words: what a card's
    filter matches. problem: the edge case is a sensor artefact, not a scene. No chip says what another says."""
    chips: list[str] = []
    keys = [k for k in h if isinstance(k, str) and k.startswith(("tag_", "x_")) and k not in HIT_SKIP]
    # A fixed order, so a hit's card and its caption run's table pick the same chips
    at = {f: i for i, f in enumerate(f for fs in (QS.clip_index.SCHEMA.get("groups") or {}).values() for f in fs)}
    keys.sort(
        key=lambda k: (0, HIT_FIRST.index(k), "") if k in HIT_FIRST else (1 + k.startswith("x_"), at.get(k, len(at)), k)
    )
    night = h.get("tag_time_of_day") == "night"
    v2_ego = _v2_ego(h)
    ranges = QS.clip_index.SCHEMA.get("integers") or {}
    for k in keys:
        if k == "tag_ego_maneuver" and v2_ego:
            continue
        name = CHIP_NAME.get(k) or _words(k.split("_", 1)[1])
        for x in h[k] if isinstance(h[k], list) else [h[k]]:
            if x is True:
                chip = name.removeprefix("has ")
            elif isinstance(x, str) and _HIT_WORD.fullmatch(x) and x not in ("none", "unknown", "other", "false"):
                chip = _value_say(k, x, night)
            elif isinstance(x, int) and not isinstance(x, bool):
                top = ranges.get(k, [None, None])[1]
                chip = f"{name} {x}/{top}" if isinstance(top, int) else f"{name} {x}"
            else:
                continue
            chip = _clean(chip, 40)
            if not any(_same_chip(chip, c) for c in chips):
                chips.append(chip)
    out: dict = {"tags": chips[:HIT_TAGS], "more": max(0, len(chips) - HIT_TAGS)}
    kind = h.get("tag_edge_case_kind")
    if h.get("tag_edge_case") is True:
        reason = h.get("tag_edge_case_reason") if isinstance(h.get("tag_edge_case_reason"), str) else ""
        what = _tag_word(kind) if isinstance(kind, str) and kind not in ("unknown", "other") else ""
        out["edge"] = _clean(" – ".join(x for x in (what, reason.strip()) if x) or "edge case", 200)
        out["problem"] = kind == "sensor_artefact"
    try:
        timeline = json.loads(h["tag_timeline"]) if isinstance(h.get("tag_timeline"), str) else {}
    except ValueError:
        timeline = {}
    timeline = timeline if isinstance(timeline, dict) else {}
    kinds = {
        r: [e["kind"] for e in timeline.get(r) or () if isinstance(e, dict) and isinstance(e.get("kind"), str)]
        for r in ("tag_interactions", "tag_events")
    }
    out["interactions"], out["events"] = (min(len(kinds[r]), HIT_RELATIONS) for r in kinds)
    out["words"] = _clean(" · ".join([*chips, *(_tag_word(x) for r in kinds.values() for x in r)]), 600)
    out["v1"] = h.get("tag_schema_version") == "v1"
    return {k: v for k, v in out.items() if v}


def _tag_value(schema: dict, field: str, kind: str | None, v, night: bool = False) -> str | None:
    """A field's value on the clip page, as its chip says it. None for a value that says nothing."""
    if kind == "bool":
        return "yes" if v is True else "no"
    if kind == "integer" and isinstance(v, int) and not isinstance(v, bool):
        top = (schema.get("integers") or {}).get(field, [None, None])[1]
        return f"{v} of {top}" if isinstance(top, int) else str(v)
    if kind == "multi" and isinstance(v, list):
        said = [_value_say(field, x, night) for x in v if isinstance(x, str) and _HIT_WORD.fullmatch(x)]
        return ", ".join(said) or None
    if kind == "enum" and isinstance(v, str) and _HIT_WORD.fullmatch(v):
        return None if v in TAG_UNSTATED else _value_say(field, v, night)
    if kind == "text" and isinstance(v, str):
        return _clean(v.strip(), 200) or None
    return None


# Where caption.py takes a yes-or-no tag that the reply left out (TAGS_FROM_REPLY)
DERIVED_FROM = {
    "tag_has_pedestrians": "the road users the model named",
    "tag_has_cyclists": "the road users the model named",
    "tag_has_vulnerable_road_users": "the road users the model named",
    "tag_edge_case": "the edge-case kind the model gave",
}


def tag_view(ts, schema: dict, tags: dict, filled=(), derived=()) -> dict:
    """A clip's tags entry for its page: field groups, a timeline and the count of stated values. filled: fields with
    a no-basis value, named apart, never a value or a count. derived: fields set from the reply's other answers."""
    groups, timeline, values = [], [], 0
    night, v2_ego = tags.get("tag_time_of_day") == "night", _v2_ego(tags)
    left = {f for f in filled if isinstance(f, str)} if isinstance(filled, (list, tuple, set)) else set()
    told = {f for f in derived if isinstance(f, str)} if isinstance(derived, (list, tuple, set)) else set()
    for g, rows in ts.groups_of(schema, tags):
        fields, unstated, not_given = [], [], []
        for f, kind, v in rows:
            if f == "tag_ego_maneuver" and v2_ego:
                continue
            label = TAG_FIELD_SAY.get(f) or _words(f.split("_", 1)[1]).capitalize()
            if f in left:
                not_given.append(label)
                continue
            if kind == "relation":
                for e in (v if isinstance(v, list) else [])[:HIT_RELATIONS]:
                    if not isinstance(e, dict) or not isinstance(e.get("kind"), str):
                        continue
                    start, end = (
                        t if (t := _finite(e.get(x))) is not None and 0 <= t <= CUE_MAX_S else None
                        for x in ("t_start_s", "t_end_s")
                    )
                    actor = e.get("actor") if isinstance(e.get("actor"), str) and e["actor"] != "unknown" else None
                    timeline.append(
                        {
                            "relation": "interaction" if f == "tag_interactions" else "event",
                            "kind": _clean(_tag_word(e["kind"]), 60),
                            "actor": _clean(_tag_word(actor), 40) if actor else None,
                            "start": start,
                            "end": end if start is not None and end is not None and end >= start else None,
                        }
                    )
                    values += 1
                continue
            said = _tag_value(schema, f, kind, v, night)
            if said is None:
                unstated.append(label)
                continue
            fields.append(
                {
                    "field": f,
                    "label": label,
                    "kind": kind,
                    "value": said,
                    **({"from": DERIVED_FROM.get(f, "the model's other answers")} if f in told else {}),
                }
            )
            # a list counts the values that it shows
            values += (
                sum(1 for x in v if isinstance(x, str) and _HIT_WORD.fullmatch(x))
                if kind == "multi" and isinstance(v, list)
                else 1
            )
        if fields or unstated or not_given:
            groups.append(
                {
                    "group": g,
                    "label": TAG_GROUP_SAY.get(g) or _words(g).capitalize(),
                    "fields": fields,
                    "unstated": unstated,
                    "not_given": not_given,
                }
            )
    timeline.sort(key=lambda e: (e["start"] is None, e["start"] or 0.0))
    return {"groups": groups, "timeline": timeline, "values": values}


def _sync_text(s) -> str | None:
    """query.py's index sync counts in words."""
    if not isinstance(s, dict):
        return None
    n = {k: _count(s.get(k)) for k in ("updated", "unchanged", "not_embedded", "failed")}
    kept = [(k, v) for k, v in n.items() if v is not None and (v or k in ("updated", "unchanged"))]
    said = [f"{_n(v, 'clip') if not i else v} {k.replace('_', ' ')}" for i, (k, v) in enumerate(kept)]
    return ", ".join(said) or None


# No hits is no failure: the search ran
SEARCH_NO_HITS = "No hits (the search ran)"


def _search_next(r: dict, lake: str | None, ctx: dict) -> dict | None:
    """`pipeline run --search-run` to copy, only when SG.plan passes, else a warning. Built from the run ID, the saved
    k and the UI's regions only."""
    rid = _run_id(ctx)
    k = _count(r.get("k"))
    region, src = str(ctx.get("region") or ""), str(ctx.get("lake_region") or "")
    if not (
        lake
        and k
        and prefixes.RUN_ID.fullmatch(rid)
        and re.fullmatch(_REGION_PAT, region)
        and re.fullmatch(_REGION_PAT, src)
    ):
        return None
    hits = r.get("hits") if isinstance(r.get("hits"), list) else []
    k = min(SEARCH_K, k, len(hits) or 1)
    try:
        SG.plan(r, k, lake, "gpu-bucket", False)
    except (SG.PlanError, KeyError, TypeError) as e:
        return {
            "warning": f"No Transfer variants from this result: {hints.cmd('pipeline run', search_run=rid)} "
            f"refuses it ({e})"
        }
    cmd = hints.cmd("pipeline run", search_run=rid, k=k, region=region, src_region=src if src != region else None)
    return {
        "title": "Transfer variants of the top hits",
        "place": "next",
        "notes": [f"For Cosmos variants of the top {k} hits, run this in a terminal: it starts nothing"],
        "about": [
            "It prints the plan (jobs, samples, the time limit), which ends with the line that starts the billed GPU "
            "jobs; the UI starts neither (docs/search-tools.md)",
            f"Each hit runs as the scene of {repo.stages().TRANSFER_SECONDS} s around it, inside its drive; "
            "--clips-seconds 4-20 changes it",
        ],
        "commands": [as_profile(cmd, aws_profile())],
    }


def _search_sent(mode: str, query: str | None, example: str | None) -> str | None:
    """Only a text search of meaning sends the query text to a model (Cosmos Embed)."""
    if mode == "filter":
        return "Nothing: a filter runs no model"
    if example:
        return "Nothing: the example clip's stored vector"
    if mode in ("vector", "hybrid") and query:
        return "The query text only, to Cosmos Embed (Embed1)"
    return "Nothing: the words are matched in the captions" if mode == "keyword" else None


def read_search_query(docs: dict, ctx: dict) -> dict:
    """`search query`, with the follow-on `pipeline run`. nohits: what widens a search without hits. confidential: a
    PhysicalAI-AV hit."""
    r = docs.get("result.json")
    if not isinstance(r, dict) or r.get("_unreadable"):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("result.json")]}
    hits = r["hits"] if isinstance(r.get("hits"), list) else []
    lake = _lake_name(ctx)
    text = lambda k: r[k] if isinstance(r.get(k), str) and r[k] else None  # noqa: E731
    query, example, excluded = text("query"), text("example"), text("excluded_drive")
    elapsed, sync = _finite(r.get("elapsed_s")), r.get("sync")
    # Whether clips of the example's drive were left out
    own = None
    if example and r.get("same_drive") is True:
        own = ["Drive left out", "None: only the example itself (--same-drive)"]
    elif example and excluded:
        own = ["Drive left out", excluded, {"drive": excluded}]
    # A saved set (`search save`) ran no query: no filter or index sync
    saved = r.get("set") if isinstance(r.get("set"), dict) else None
    set_name = saved.get("name") if saved and isinstance(saved.get("name"), str) and saved["name"] else None
    srch = _search_of(r, query, example)
    # Every filter part in words: the setup facts and Tags say it, so the raw filter goes
    named = (
        srch["whole"]
        and bool(srch["conditions"])
        and (isinstance(r.get("setup"), dict) or all("label" in c for c in srch["conditions"]))
    )
    facts = [
        ["Saved set", set_name],
        ["Query", f"“{query}”" if query else None],
        ["Example", example],
        *([own] if own else []),
        ["Mode", SEARCH_MODE_WORDS.get(str(r.get("mode")), text("mode"))],
        # only when it says more than the setup facts and Tags
        [
            "Filter",
            None if saved or named or _filter_is_setup(text("filter"), r.get("setup")) else text("filter") or "None",
        ],
        *_setup_facts(r.get("setup")),
        # as the Search chips name them
        ["Tags", None if saved else " · ".join(_tag_words(c) for c in srch["conditions"] if "label" in c) or None],
        ["Results", f"up to {_count(r.get('k'))}" if _count(r.get("k")) else None],
        ["Index", text("index")],
        ["Sent to a model", None if saved else _search_sent(str(r.get("mode")), query, example)],
        ["Index sync", None if saved else _sync_text(sync) if isinstance(sync, dict) else "Skipped (--no-sync)"],
        ["Search took", f"{elapsed:g} s" if elapsed is not None else None],
        # bin/search.sh adds it to the runtime's answer
        ["Ran on", "Search runtime (AgentCore)" if r.get("backend") == "runtime" else None],
        ["Attribution", text("attribution")],
    ]
    items, bad = _hits(hits, lake, None if saved else text("mode"))
    n = len(hits)
    # A filter alone: the first k of the matched clips, no ranking
    matched = _count(r.get("matched")) if r.get("mode") == "filter" else None
    if matched is not None:
        facts.insert([f[0] for f in facts].index("Results") + 1, ["Matching clips", str(matched)])
    word = f"{n} of {matched} matching" if matched is not None and n else _n(n, "hit")
    out = {
        "status": {"kind": "ok", "word": word} if n else {"kind": "idle", "word": SEARCH_NO_HITS},
        "facts": [f for f in facts if f[1] is not None],
        # a filter alone ranks nothing: clip key order
        "columns": ["Clip", "Match" if r.get("mode") == "filter" else "Rank", "Score", "Drive"],
        "items": items,
        "grid": "hits",
        "notes": [],
        "warnings": [],
        "blocks": [],
        # PhysicalAI-AV hits carry the confidential tag
        "confidential": any(lib_search.confidential(h) for h in hits),
        **(
            {
                "about": [
                    "Score is the relevance from 0 to 1: higher is closer to the query. A hit card names what matched"
                ]
            }
            if r.get("mode") != "filter"
            else {}
        ),
    }
    if not saved:
        out["search"] = srch
    # No hits (js/ops.js noHitsSay): Words matches captioned clips only, so a Words search offers Meaning. Both ran
    # Meaning with the same filter already
    if not n and not saved:
        out["nohits"] = {"meaning": r.get("mode") == "keyword" and not example}
    if example and SG.HIT_KEY.fullmatch(example) and ".." not in example:
        out["files"] = [{"b": "lake", "key": example, "button": "Play example"}]
    if isinstance(sync, dict):
        if _count(sync.get("failed")):
            out["warnings"].append(
                f"{_n(sync['failed'], 'index update')} failed: query.log has the errors ([sync] error)"
            )
        if _count(sync.get("not_embedded")):
            out["notes"].append(
                f"{_n(sync['not_embedded'], 'listed clip')} "
                f"{'has' if sync['not_embedded'] == 1 else 'have'} no vector in the index yet: "
                f"{hints.cmd('search embed')} adds them"
            )
    if not lake:
        out["notes"].append("The data lake bucket could not be read, so the hits get no Play")
    elif bad:
        # pipeline run refuses the whole result for one bad hit (SG.plan)
        out["warnings"].append(
            f"{bad} of {_n(n, 'hit')} {'is' if bad == 1 else 'are'} not a data lake clip "
            "(clips/source=…/drive_id=<drive>/window=4s/clip=<NNNNNN>/<camera>.mp4 with clip_s3 in "
            f"the data lake): no Play, and {hints.cmd('pipeline run')} refuses the whole result"
        )
    nxt = _search_next(r, lake, ctx) if n else None
    if nxt and "warning" in nxt and not bad:
        out["warnings"].append(nxt["warning"])
    elif nxt and "warning" not in nxt:
        out["blocks"].append(nxt)
    return out


# A filter part's field (no tag_) and value, as the Search station takes them
_COND_FIELD = re.compile(r"[a-z][a-z0-9_]{0,63}")
_COND_VALUE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,69}")
COND_MAX = 20  # filter parts that a search's conditions name
# The Search controls' quick filters (label, field, value). A chip shows only when the tag schema has its field and
# every value
SEARCH_QUICK = (
    ("Pedestrians", "has_pedestrians", "true"),
    ("Cyclists", "has_cyclists", "true"),
    ("Night", "time_of_day", "night"),
    ("Rain or snow", "weather", "rain|snow"),
    ("Edge case", "edge_case", "true"),
    ("Cut-in", "interactions", "cut_in"),
)
_QUICK_YES = {f: label for label, f, v in SEARCH_QUICK if v == "true"}


def tag_label(field: str) -> str:
    """A yes field's quick chip label, else the field in words, as the hit cards name it"""
    return _QUICK_YES.get(field) or field.removeprefix("x_").removeprefix("has_").replace("_", " ").capitalize()


def quick_label(field: str, values: list[str]) -> str | None:
    """The quick chip of exactly these values, else None"""
    return next((label for label, f, v in SEARCH_QUICK if f == field and set(v.split("|")) == set(values)), None)


def _tag_words(c: dict) -> str:
    """A tag condition in words, as js/ops.js condWords"""
    vs = c.get("values") or []
    if c.get("name") or vs == ["true"]:
        return c.get("name") or c["label"]
    said = [f"{v[:-1]} or more" if re.fullmatch(r"\d+-", v) else v.replace("_", " ") for v in vs]
    return f"{c['label']}: {' or '.join(said)}"


def _search_of(r: dict, query: str | None, example: str | None) -> dict:
    """A search as the Search station takes it again (js/ops.js stationOf). whole: the station takes every filter
    part, else the page offers no search again."""
    conds, whole = [], True
    for p in (r.get("filter") if isinstance(r.get("filter"), str) else "").split(","):
        if not p.strip():
            continue
        k, _, v = p.partition("=")
        field, values = k.strip().removeprefix("tag_"), [x.strip() for x in v.split("|")]
        if (
            not _COND_FIELD.fullmatch(field)
            or not all(_COND_VALUE.fullmatch(x) for x in values)
            or len(conds) >= COND_MAX
        ):
            whole = False
            continue
        setup = field in lib_search.SETUP_LABELS
        name = None if setup else quick_label(field, values)
        conds.append(
            {
                "field": field,
                "values": values,
                **({} if setup else {"label": tag_label(field)}),
                **({"name": name} if name else {}),
            }
        )
    k = _count(r.get("k"))
    return {
        "query": query,
        "example": example,
        "mode": r.get("mode") if r.get("mode") in SEARCH_MATCH else None,
        "k": k or None,
        "same_drive": r.get("same_drive") is True,
        "conditions": conds,
        "whole": whole,
    }


def _cam_word(c: str) -> str:
    """An NCore camera ID in words, as the Search chips name it"""
    if not c.startswith("camera_"):
        return c
    return re.sub(r"_\d+fov$", "", c.removeprefix("camera_")).replace("_", " ").capitalize()


def _filter_is_setup(text: str | None, setup) -> bool:
    """A filter of setup fields only (the Camera fact says them)"""
    keys = re.findall(r"(\w+)=", text or "")
    return bool(keys) and isinstance(setup, dict) and all(k in lib_search.SETUP_LABELS for k in keys)


def _setup_facts(setup) -> list[list]:
    """result.json setup as one fact per field: OR inside a part, AND between parts"""
    out = []
    for f, label in lib_search.SETUP_LABELS.items():
        got = setup.get(f) if isinstance(setup, dict) and isinstance(setup.get(f), list) else []
        parts = [
            [_cam_word(_clean(v, 70)) for v in p[:20] if isinstance(v, str) and v]
            for p in got[:10]
            if isinstance(p, list)
        ]
        parts = [" or ".join(p) for p in parts if p]
        if parts:
            out.append([label, " and ".join(f"({p})" if " or " in p and len(parts) > 1 else p for p in parts)])
    return out


def line_search_query(r) -> dict | None:
    """The Search listing's Result: the hit count and the search text or example clip."""
    if not isinstance(r, dict) or r.get("_unreadable") or not isinstance(r.get("hits"), list):
        return None
    n, q, ex = len(r["hits"]), r.get("query"), r.get("example")
    m = SG.HIT_KEY.fullmatch(ex) if isinstance(ex, str) else None  # a clip key: like <drive>/clip=<NNNNNN>/<camera>.mp4
    what = (
        f"“{q}”"
        if isinstance(q, str) and q
        else f"like {m.group(1)}/{'/'.join(ex.rsplit('/', 2)[1:])}"
        if m
        else f"like {ex.removeprefix('clips/')}"
        if isinstance(ex, str) and ex
        else ""
    )
    # a saved set ran no query
    match = None if isinstance(r.get("set"), dict) else SEARCH_MATCH.get(str(r.get("mode")))
    # the Runs table's Input names the conditions after the text
    s = _search_of(r, None, None)
    return {
        "kind": "ok" if n else "idle",
        "word": _n(n, "hit") if n else SEARCH_NO_HITS,
        "text": what,
        # Find similar's page tells its own clip's search apart
        **({"example": ex} if m else {}),
        **({"match": match} if match else {}),
        **({"conditions": s["conditions"], "whole": s["whole"]} if s["conditions"] or not s["whole"] else {}),
    }


def _embed_counts(s) -> tuple[int | None, int | None]:
    t = s.get("timing") if isinstance(s, dict) and isinstance(s.get("timing"), dict) else {}
    return _count(t.get("clips")), _count(t.get("embedded"))


def read_search_embed(docs: dict, ctx: dict) -> dict:
    """`search embed` (run_embed.sh's search_result.json). A run embeds only new and changed clips."""
    s = docs.get("search_result.json")
    if not isinstance(s, dict) or s.get("_unreadable"):
        return {
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [_unreadable_note("search_result.json")],
        }
    clips, done = _embed_counts(s)
    t = s["timing"] if isinstance(s.get("timing"), dict) else {}
    secs = lambda k: _secs(str(round(v))) if (v := _finite(t.get(k))) is not None and v >= 0 else None  # noqa: E731
    skipped = clips - done if clips is not None and done is not None and done < clips else 0
    status = (
        {"kind": "caution", "word": f"{skipped} of {_n(clips, 'clip')} skipped"}
        if skipped
        else {"kind": "ok", "word": f"{_n(done, 'clip')} in the index" if done is not None else "Indexed"}
    )
    hits = s["hits"] if isinstance(s.get("hits"), list) else []
    items, bad = _hits(hits, _lake_name(ctx))
    q = s.get("query") if isinstance(s.get("query"), str) and s["query"] else None
    # The sample query checks that the index answers: no hit is no evidence
    if q and not hits and status["kind"] == "ok":
        status = {"kind": "caution", "word": "The sample query found no clip"}
    facts = [
        # timing.embedded counts every clip with a vector, also of earlier runs
        ["Clips", f"{done} of {clips} in the index" if clips is not None and done is not None else None],
        # timing.new: new and changed clips (their vector was dropped)
        ["This run", _n(new, "clip") + " embedded" if (new := _count(t.get("new"))) is not None else None],
        ["Model load", secs("model_load_s")],
        ["Embedding", secs("embed_s")],
        ["Sample query", (f"“{q}”: no hits" if not hits else f"“{q}”: {_n(len(hits), 'hit')}") if q else None],
        ["Attribution", s["attribution"] if isinstance(s.get("attribution"), str) else None],
    ]
    out = {
        "status": status,
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Clip", "Rank", "Score", "Drive"],
        "items": items,
        "grid": "hits",
        "about": [
            "The sample query checks that a text query finds the clips of the index; "
            f"{hints.cmd('search query')} queries the same index"
        ],
        "warnings": [],
    }
    if skipped:
        # A read that the role's tag condition refuses is not embedded either (run_embed.sh counts those)
        out["warnings"].append(
            f"{_n(skipped, 'clip')} {'is' if skipped == 1 else 'are'} not in the index: embed.log names each one that "
            "failed to embed ([embed] skip) and counts the refused reads (clips whose class is not readable here, "
            "for example one that waits for anonymisation)"
        )
        # The lamp's word is the short form, so the head adds no line: the warning shows once, over the hits or in Results
        out["headline"] = status["word"]
    if bad and _lake_name(ctx):
        out["warnings"].append(
            f"{bad} of {_n(len(hits), 'sample hit')} {'is' if bad == 1 else 'are'} not a data lake clip, so no Play"
        )
    return out


def line_search_embed(s) -> dict | None:
    if not isinstance(s, dict) or s.get("_unreadable"):
        return None
    clips, done = _embed_counts(s)
    if s.get("query") and not s.get("hits") and (clips is None or done is None or done >= clips):
        return {"kind": "caution", "word": "No sample hits", "text": _n(done, "clip") if done is not None else ""}
    if clips is None or done is None:
        return {"kind": "ok", "word": "Indexed", "text": ""}
    return (
        {"kind": "caution", "word": "Some skipped", "text": f"{done} of {clips} in the index"}
        if done < clips
        else {"kind": "ok", "word": "Indexed", "text": _n(done, "clip")}
    )


# --- Retrieval evaluation (`search eval`, RECORDLESS: result.json is the record)
# Metrics adapted from Cosmos Dataset Search (NDCG@K over every relevant hit). lib/bench.py metric_words names each
SEARCH_EVAL_METRICS = ("recall_at_1", "precision_at_1", "recall_at_k", "precision_at_k", "f1_at_k", "mrr", "ndcg")


def read_search_eval(docs: dict, ctx: dict) -> dict:
    """`search eval`: the metrics, per query too, and the eval set's bench (Next)."""
    r = docs.get("result.json")
    if not isinstance(r, dict) or r.get("_unreadable"):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("result.json")]}
    text = lambda d, k: d[k] if isinstance(d.get(k), str) and d[k] else None  # noqa: E731
    es, m = _fw_dict(r, "eval_set"), _fw_dict(r, "metrics")
    k, unjudged = _count(r.get("k")), _count(r.get("unjudged_at_k"))
    name, version, sha = text(es, "name"), text(es, "version"), text(es, "manifest_sha256")
    ref = f"{name}@{version}" if name and version else None
    kk = str(k) if k else "K"
    facts = [
        ["Eval set", ref or name],
        ["Manifest sha256", _short(sha), {"copy": sha}],
        ["Index", text(r, "index")],
        ["Top K", kk if k else None],
        ["Relevance", text(r, "relevance")],
        ["Hits that nobody judged", f"{unjudged} in the top {kk}" if unjudged is not None else None],
        ["Harness", text(r, "harness")],
        ["Attribution", text(r, "attribution")],
    ]
    words = {key: lib_bench.metric_words("retrieval", key, k) for key in SEARCH_EVAL_METRICS}
    items = [
        {"name": words[key]["label"], "cells": [_g4(_finite(m.get(key))), words[key]["hint"]]}
        for key in SEARCH_EVAL_METRICS
        if _finite(m.get(key)) is not None
    ]
    per = []
    for q in _fw_list(r, "per_query"):
        rank, rel, un = _count(q.get("found_rank")), _count(q.get("relevant")), _count(q.get("unjudged"))
        per.append(
            {
                "name": str(q.get("query") or q.get("key") or ""),
                "status": {"kind": "ok", "word": f"Rank {rank}"} if rank else {"kind": "caution", "word": "Not found"},
                "cells": [
                    "" if rel is None else str(rel),
                    _g4(_finite(q.get("recall_at_k"))),
                    _g4(_finite(q.get("mrr"))),
                    _g4(_finite(q.get("ndcg"))),
                    "" if un is None else str(un),
                ],
            }
        )
    n = _count(m.get("total_queries"))
    n = len(per) if n is None else n
    blocks = (
        [
            {
                "title": "Each query",
                "columns": ["Query", "Relevant", f"Recall@{kk}", "MRR", f"NDCG@{kk}", "Unjudged"],
                "items": per,
                "about": [
                    "The rank is that of the first relevant hit in the top K; Unjudged counts the "
                    "hits that nobody judged, which count as not relevant"
                ],
            }
        ]
        if per
        else []
    )
    if ref:
        blocks.append(
            {
                "title": "Compare",
                "place": "next",
                "commands": [hints.cmd(["flywheel", "bench", "show"], ref)],
                "notes": ["The runs of this eval set version, each index as a subject (a read)"],
            }
        )
    return {
        "status": {"kind": "ok", "word": f"{n} quer{'y' if n == 1 else 'ies'}"}
        if items
        else {"kind": "unknown", "word": "No metrics"},
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Metric", "Over the queries", "What it means"],
        "items": items,
        "blocks": blocks,
    }


def _autolabel_counts(docs: dict) -> dict | None:
    """An auto-label run's counts from manifest.json, else tracks.json. Counts and class names only (R-CONF)."""
    m = docs.get("manifest.json")
    c = m.get("counts") if isinstance(m, dict) and isinstance(m.get("counts"), dict) else None
    if c is not None:
        by = c.get("observations_by_class") if isinstance(c.get("observations_by_class"), dict) else {}
        return {
            "frames": _count(c.get("frames")),
            "detections": _count(c.get("detections")),
            "boxes": _count(c.get("observations")),
            "tracks": _count(c.get("tracks")),
            "classes": {_clean(k, 40): n for k, v in list(by.items())[:20] if (n := _count(v)) is not None},
        }
    t = docs.get("tracks.json")
    ts = t.get("tracks") if isinstance(t, dict) and isinstance(t.get("tracks"), list) else None
    if ts is None:
        return None
    classes: dict = {}
    for x in ts:
        if isinstance(x, dict) and isinstance(x.get("class_id"), str):
            classes[_clean(x["class_id"], 40)] = classes.get(_clean(x["class_id"], 40), 0) + 1
    return {"frames": None, "detections": None, "boxes": None, "tracks": len(ts), "classes": classes}


def _autolabel_word(c: dict) -> str:
    """12 boxes · 4 tracks · 3 classes (the counts that it has)."""
    parts = [_plural(c[k], w) for k, w in (("boxes", "box"), ("tracks", "track")) if c.get(k) is not None]
    return " · ".join([*parts, *([_plural(len(c["classes"]), "class")] if c["classes"] else [])])


# scripts/autolabel/topdown_views.py
AUTOLABEL_FIGURES = (("topdown.png", "Tracks in world, top-down"), ("topdown.gif", "Frames with their boxes, top-down"))


def read_autolabel(docs: dict, ctx: dict) -> dict:
    """`launch autolabel`: its counts. cuboids.json and detections.jsonl stay in Files."""
    c = _autolabel_counts(docs)
    if c is None:
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("manifest.json")]}
    by = ", ".join(f"{str(k).replace('_', ' ')} {v}" for k, v in sorted(c["classes"].items(), key=lambda kv: -kv[1]))
    # Detections become boxes only in a long enough track: the filters show, so a large drop does not read as a bug
    m = docs.get("manifest.json") if isinstance(docs.get("manifest.json"), dict) else {}
    mp = m.get("params") if isinstance(m.get("params"), dict) else {}
    thr = _finite(mp.get("effective_score_thresh"))
    least = _count(mp.get("min_track_len"))
    rule = ", ".join(
        x
        for x in (
            f"score ≥ {_g4(thr)}" if thr is not None else "",
            # a track of 1 frame keeps every box: no rule to name
            f"tracks of {least} frames or more" if least and least > 1 else "",
        )
        if x
    )
    funnel = (
        f"{c['detections']} detections → {c['boxes']} boxes in tracks" + (f" ({rule})" if rule else "")
        if c["detections"] is not None and c["boxes"] is not None
        else None
    )
    facts = [
        ["Frames", c["frames"]],
        ["Detections to boxes", funnel],
        ["Detections", None if funnel else c["detections"]],
        ["Boxes", None if funnel else c["boxes"]],
        ["Tracks", c["tracks"]],
        ["By class", by or None],
    ]
    empty = not c.get("boxes") and not c.get("tracks")
    # what the model got (autolabel_infer.py describe)
    inp = m.get("input") if isinstance(m.get("input"), dict) else {}
    mod = m.get("model") if isinstance(m.get("model"), dict) else {}
    lidar = _clean(inp["lidar_id"], 80) if isinstance(inp.get("lidar_id"), str) and inp["lidar_id"] else None
    files_n = _count(inp.get("files_total")) if inp.get("type") == "points" else None
    arch = _clean(mod["architecture"], 80) if isinstance(mod.get("architecture"), str) else None
    got = [
        x
        for x in (
            ["Lidar", lidar] if lidar else ["Points", f"{files_n} point files"] if files_n else None,
            ["Model", arch] if arch else None,
            ["Model input", "Lidar points only, no camera images"] if lidar or files_n else None,
        )
        if x
    ]
    names = ctx.get("names") or set()
    return {
        "status": {"kind": "caution" if empty else "ok", "word": "No boxes" if empty else _autolabel_word(c)},
        "facts": [*([k, str(v)] for k, v in facts if v is not None), *got],
        "columns": [],
        "items": [],
        # NCore input only
        "figures": [{"name": n, "label": w} for n, w in AUTOLABEL_FIGURES if n in names],
    }


def line_autolabel(m) -> dict | None:
    c = _autolabel_counts({"manifest.json": m})
    if c is None:
        return None
    empty = not c.get("boxes") and not c.get("tracks")
    return {"kind": "caution" if empty else "ok", "word": "No boxes" if empty else _autolabel_word(c)}


def _render_counts(doc) -> tuple[int, int, list[str]] | None:
    """(review videos, boxes drawn, box sources) of render.json, or None."""
    if not isinstance(doc, dict) or doc.get("_unreadable") or not isinstance(doc.get("videos"), list):
        return None
    vids = [v for v in doc["videos"] if isinstance(v, dict)]
    boxes = sum(n for v in vids if (n := _count(v.get("boxes"))) is not None)
    srcs = (
        [_clean(s, 40) for s in doc.get("sources") or [] if isinstance(s, str)]
        if isinstance(doc.get("sources"), list)
        else []
    )
    return len(vids), boxes, srcs


def _overlay_colours() -> tuple[dict, tuple | None, tuple | None]:
    """overlay.py's box colours, read from its source as literals: the module imports OpenCV, which the UI has not"""
    import ast  # noqa: PLC0415  only here

    tree = ast.parse((repo.ROOT / "scripts/annotation/overlay.py").read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        target = (
            node.target
            if isinstance(node, ast.AnnAssign)
            else node.targets[0]
            if isinstance(node, ast.Assign)
            else None
        )
        if (
            isinstance(target, ast.Name)
            and target.id in ("LABEL_COLORS", "GROUND_TRUTH_COLOR", "DEFAULT_COLOR")
            and node.value is not None
        ):
            found[target.id] = ast.literal_eval(node.value)
    return found.get("LABEL_COLORS") or {}, found.get("GROUND_TRUTH_COLOR"), found.get("DEFAULT_COLOR")


# RGB → the legend's colour words
_RGB_WORDS = {
    (255, 0, 0): "red",
    (0, 0, 255): "blue",
    (0, 128, 255): "light blue",
    (0, 255, 0): "green",
    (255, 255, 0): "yellow",
    (255, 128, 0): "orange",
    (200, 200, 200): "grey",
    (255, 0, 255): "magenta",
    (255, 255, 255): "white",
}


def _box_legend(sources: list[str]) -> str | None:
    """Which box colour is which class in the review videos. Ground truth shows only when a source drew it"""
    try:
        labels, gt, other = _overlay_colours()
    except (OSError, SyntaxError, ValueError):
        return None
    words = [f"{n} {_RGB_WORDS[tuple(c)]}" for n, c in labels.items() if tuple(c) in _RGB_WORDS]
    if other and tuple(other) in _RGB_WORDS:
        words.append(f"Other classes {_RGB_WORDS[tuple(other)]}")
    if gt and tuple(gt) in _RGB_WORDS and "ground_truth" in sources:
        words.append(f"Ground truth {_RGB_WORDS[tuple(gt)]}")
    return " · ".join(words) or None


def read_annotation(docs: dict, ctx: dict) -> dict:
    """`launch annotation`: its label review videos (render.json)."""
    got = _render_counts(docs.get("render.json"))
    if got is None:
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("render.json")]}
    n, boxes, srcs = got
    doc = docs["render.json"]
    frames = _count(doc.get("frames"))
    # the legend is an explanation: it goes in the Results ⓘ
    legend = _box_legend(srcs) if boxes else None
    # bev.mp4's frame N is each camera video's frame N: Output plays it as a tile beside them
    bev = doc.get("bev") if isinstance(doc.get("bev"), dict) and doc["bev"].get("video") == "bev.mp4" else None
    lid = bev.get("lidar_id") if bev and isinstance(bev.get("lidar_id"), str) else None
    empty, rng = (_count(bev.get("frames_without_points")), _finite(bev.get("range_m"))) if bev else (None, None)
    drawn = _count(bev.get("boxes")) if bev else None
    warns = (
        [w for w in doc.get("warnings") or [] if isinstance(w, str)] if isinstance(doc.get("warnings"), list) else []
    )
    about = [f"Box colours on the review videos: {legend}"] if legend else []
    if bev:
        about.append(
            "Lidar from above (bev.mp4) draws the same boxes on the lidar's points of the same frames, seen from above "
            "(forward up): frame for frame with each camera's video, so a box on a camera is matched with its place "
            "around the rig"
        )
    return {
        "status": {"kind": "ok" if n else "caution", "word": line_annotation(doc)["word"]},
        **({"about": about} if about else {}),
        "facts": [
            f
            for f in (
                ["Review videos", str(n)],
                ["Boxes drawn", str(boxes)],
                ["Sources", ", ".join(srcs) or None],
                ["Frames", str(frames) if frames is not None else None],
                [
                    "Lidar from above",
                    " · ".join(
                        x
                        for x in (
                            # as the tiles say it
                            _clean(sensor_word(lid), 64) if lid else "",
                            _plural(drawn, "box") if drawn is not None else "",
                            f"±{rng:g} m" if rng else "",
                        )
                        if x
                    )
                    or "bev.mp4"
                    if bev
                    else None,
                    *([{"title": _clean(lid, 64)}] if bev and lid else []),
                ],
                ["Frames without lidar points", str(empty) if empty else None],
            )
            if f[1] is not None
        ],
        # bev:<Error>: no bev.mp4, the camera videos are there
        "warnings": [
            f"The lidar from above (bev.mp4) was not drawn: {_clean(w[4:], 120)}"
            if w.startswith("bev:")
            else _clean(w, 160)
            for w in warns
        ],
        "columns": [],
        "items": [],
    }


def line_annotation(doc) -> dict | None:
    got = _render_counts(doc)
    if got is None:
        return None
    n, boxes, _ = got
    return {"kind": "ok" if n else "caution", "word": f"{_plural(n, 'review video')} · {_plural(boxes, 'box')}"}
