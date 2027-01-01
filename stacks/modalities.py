#!/usr/bin/env python3
"""modalities.py: the vocabulary of AV data modalities and the dataset profile: what a source holds (declared) and what
the import found in each drive (measured). Every value is a fact or UNKNOWN, never a guess (docs/design/datasets.md
D10). Standard library only (Python 3.9 syntax): the CDK app, the import job and the CLI load it by path.
"""

from __future__ import annotations

import copy
import math
import re

SCHEMA = "physical-ai/dataset-profile"
SCHEMA_VERSION = 1
UNKNOWN = "unknown"

# --- the vocabulary --------------------------------------------------------------------------------------------------
# Our own words or public standards (OpenDRIVE, Lanelet2, OpenStreetMap, UTM, ECEF, WGS 84)
LENSES = ("pinhole", "f-theta", "fisheye")
# The rig file's shutter values (recording_rig.py SHUTTERS)
SHUTTERS = (
    "global",
    "rolling_top_to_bottom",
    "rolling_bottom_to_top",
    "rolling_left_to_right",
    "rolling_right_to_left",
)
# multi_view: several views that do not close the circle. surround: views all around the vehicle.
CAMERA_COVERAGE = ("front", "multi_view", "surround")
POSE_SOURCES = ("gnss_ins", "odometry", "slam")
POSE_FRAMES = ("local", "utm", "ecef")
TIME_SYNC = ("ptp", "gnss_pps", "ntp", "hardware_trigger", "host_clock")
# From CAN or another vehicle bus
SIGNALS = ("speed", "longitudinal_acceleration", "yaw_rate", "steering", "brake", "indicators")
LABELS = ("boxes_2d", "cuboids_3d", "tracks", "semantic_segmentation", "panoptic_segmentation")
MAP_FORMATS = ("opendrive", "lanelet2", "openstreetmap", "dataset_vector", "dataset_raster")
MAP_ELEMENTS = (
    "lanes",
    "road_lines",
    "road_edges",
    "crosswalks",
    "stop_lines",
    "stop_signs",
    "signals",
    "speed_bumps",
    "driveways",
)
GEOREF_FRAMES = ("local", "utm", "ecef", "wgs84")
# What the provider did to faces and licence plates (the source record's pii class is the repository's own class)
ANONYMISATION = ("blurred_by_provider", "not_blurred")
# NCore's class IDs: the keys of NCORE_TO_NUSCENES in scripts/autolabel/ncore_gt_converter.py (a test compares them)
ACTOR_CLASSES = (
    "automobile",
    "car",
    "heavy_truck",
    "truck",
    "bus",
    "trailer",
    "other_vehicle",
    "person",
    "pedestrian",
    "rider",
    "motorcycle",
    "bicycle",
    "animal",
    "protruding_object",
)
# Alpamayo's input cameras as AlpaSim camera IDs (pai_alpamayo2_edge/frames.py CAMERAS; a test compares them)
ALPAMAYO_CAMERAS = (
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_front_tele_30fov",
)
# What the repository makes of a source. nurec_ready: an NCore sequence whose checks passed.
DERIVES = ("camera_clips", "ncore_v4", "nurec_ready")
# The checks of a drive. A check's output stays the source of truth: its sha256 shows a profile that is older.
CHECKS = ("ncore", "map")
VERDICTS = ("PASS", "WARN", "FAIL")
# The open-loop minADE needs an ego trajectory at this rate or more
TRAJECTORY_MIN_HZ = 10
# The columns of pai data sources' matrix, one modality each (presence())
MATRIX = (
    "cameras",
    "lidar",
    "radar",
    "imu",
    "gnss",
    "ego_pose",
    "ego_box",
    "signals",
    "boxes_2d",
    "cuboids_3d",
    "tracks",
    "segmentation",
    "map",
)
# The counts that total() sums over drives
COUNTS = ("windows", "duration_s", "distance_m")

_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_S3_URI = re.compile(r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/[^\x00-\x1f\x7f]{1,1024}")
_COUNT_MAX = 10**9


# --- the rules of each field ------------------------------------------------------------------------------------------
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _pos(v) -> bool:
    return _num(v) and v > 0


def _nonneg(v) -> bool:
    return _num(v) and v >= 0


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= _COUNT_MAX


def _flag(v) -> bool:
    return isinstance(v, bool)


def _one(values):
    return lambda v: isinstance(v, str) and v in values


def _some(values):
    return lambda v: isinstance(v, list) and len(set(map(str, v))) == len(v) and all(x in values for x in v)


def _rate_or_absent(v) -> bool:
    """A signal: its rate in Hz, or False when the source does not have it."""
    return v is False or _pos(v)


def _readout(v) -> bool:
    """A rolling shutter's readout time in microseconds; None for a global shutter."""
    return v is None or _pos(v)


def _beams(v) -> bool:
    return isinstance(v, list) and 0 < len(v) <= 64 and all(_count(x) and x > 0 for x in v)


def _class_counts(v) -> bool:
    return isinstance(v, dict) and all(k in ACTOR_CLASSES and _count(n) for k, n in v.items())


CAMERA = {
    "id": lambda v: isinstance(v, str) and bool(_ID.fullmatch(v)),
    "lens": _one(LENSES),
    "width": lambda v: _count(v) and v > 0,
    "height": lambda v: _count(v) and v > 0,
    "fps": _pos,
    "shutter": _one(SHUTTERS),
    "readout_us": _readout,
    "extrinsic": _flag,
}
# A declared profile: section -> {field: rule}, or a field -> rule. cameras is a list of CAMERA mappings.
DECLARED = {
    "cameras": None,
    "camera_coverage": _one(CAMERA_COVERAGE),
    "lidar": {"count": _count, "beams": _beams, "rate_hz": _pos, "point_times": _flag, "deskewed": _flag},
    "radar": {"count": _count},
    "imu": {"present": _flag, "rate_hz": _pos},
    "gnss": {"present": _flag},
    "ego_pose": {"source": _one(POSE_SOURCES), "rate_hz": _pos, "frame": _one(POSE_FRAMES)},
    "time_sync": _one(TIME_SYNC),
    "ego_box": _flag,
    "signals": {s: _rate_or_absent for s in SIGNALS},
    "labels": {lab: _flag for lab in LABELS},
    "actors": {"classes": _some(ACTOR_CLASSES), "track_ids_persist": _flag},
    "map": {
        "native": _flag,
        "format": _one(MAP_FORMATS),
        "elements": _some(MAP_ELEMENTS),
        "georef": _one(GEOREF_FRAMES),
    },
    "anonymisation": _one(ANONYMISATION),
}
CHECK = {
    "verdict": _one(VERDICTS),
    "uri": lambda v: isinstance(v, str) and bool(_S3_URI.fullmatch(v)),
    "sha256": lambda v: isinstance(v, str) and bool(_SHA256.fullmatch(v)),
}
MEASURED_CAMERA = {"frames": _count, "fps": _pos, "duration_s": _nonneg, "windows": _count}
# A measured drive. ego_pose start_s and end_s: against the drive's first frame (negative: before it). trajectory:
# the ego trajectory's rate and usable future horizon (open loop). lidar: count is the lidars with returns in the
# first frame, frames the frames in which each has returns, scans those of the NCore sequence. actors counts: the
# tracks of each NCore class. map native_files: the source's own map files that the import kept.
MEASURED = {
    "windows": _count,
    "duration_s": _nonneg,
    "distance_m": _nonneg,
    "cameras": None,
    "ego_pose": {"rate_hz": _pos, "start_s": _num, "end_s": _num, "largest_gap_s": _nonneg},
    "trajectory": {"rate_hz": _pos, "horizon_s": _nonneg},
    "lidar": {"count": _count, "frames": _count, "scans": _count, "rate_hz": _pos},
    "actors": {"cuboids": _flag, "counts": _class_counts, "tracks": _count, "median_track_s": _nonneg},
    "map": {"native_files": _count, "xodr": _flag},
    "checks": None,
}


def _known(rule):
    return lambda v: v == UNKNOWN or rule(v)


def _fields(doc, rules: dict, where: str) -> list:
    """The errors of one mapping against its rules (a field that is left out is UNKNOWN)."""
    if not isinstance(doc, dict):
        return [f"{where or 'the profile'}: not a mapping"]
    errors = [f"{where}{str(k)[:40]}: not a field" for k in doc if k not in rules]
    for k, rule in rules.items():
        if k not in doc or rule is None:
            continue
        if isinstance(rule, dict):
            errors += _fields(doc[k], rule, f"{where}{k}.") if doc[k] != UNKNOWN else []
        elif not _known(rule)(doc[k]):
            errors.append(f"{where}{k}: not a value of the vocabulary")
    return errors


def _cameras(v, where: str = "cameras") -> list:
    if v == UNKNOWN:
        return []
    if not isinstance(v, list) or len(v) > 64:
        return [f"{where}: a list of cameras"]
    errors = []
    for n, cam in enumerate(v):
        errors += _fields(cam, CAMERA, f"{where}[{n}].")
        if isinstance(cam, dict) and "id" not in cam:
            errors.append(f"{where}[{n}].id: a camera needs its ID")
    ids = [c.get("id") for c in v if isinstance(c, dict)]
    return errors + ([f"{where}: two cameras with one ID"] if len(set(map(str, ids))) < len(ids) else [])


def declared_errors(doc) -> list:
    if not isinstance(doc, dict):
        return ["the profile: not a mapping"]
    return _fields(doc, DECLARED, "") + _cameras(doc.get("cameras", UNKNOWN))


def _fill(rules: dict, doc: dict) -> dict:
    out = {}
    for k, rule in rules.items():
        v = doc.get(k, UNKNOWN)
        out[k] = _fill(rule, v) if isinstance(rule, dict) and isinstance(v, dict) else copy.deepcopy(v)
    return out


def declared(doc: dict) -> dict:
    """The whole declared profile: each field left out is UNKNOWN. ValueError if it breaks the vocabulary."""
    errors = declared_errors(doc)
    if errors:
        raise ValueError("; ".join(errors[:5]))
    out = _fill(DECLARED, doc)
    if isinstance(out["cameras"], list):
        out["cameras"] = [{**dict.fromkeys(CAMERA, UNKNOWN), **c} for c in out["cameras"]]
    return out


def measured_errors(doc) -> list:
    if not isinstance(doc, dict):
        return ["the measured facts: not a mapping"]
    errors = _fields(doc, MEASURED, "")
    cams = doc.get("cameras", {})
    if not isinstance(cams, dict) or not all(isinstance(k, str) and _ID.fullmatch(k) for k in cams):
        errors.append("cameras: a mapping by camera ID")
    else:
        for k, c in cams.items():
            errors += _fields(c, MEASURED_CAMERA, f"cameras.{k}.")
    checks = doc.get("checks", {})
    if not isinstance(checks, dict):
        errors.append("checks: a mapping by check name")
    else:
        for k, c in checks.items():
            errors += [f"checks.{str(k)[:20]}: not a check"] if k not in CHECKS else _fields(c, CHECK, f"checks.{k}.")
            if k in CHECKS and isinstance(c, dict) and set(CHECK) - set(c):
                errors.append(f"checks.{k}: a verdict, its uri and its sha256")
    return errors


def measured(doc: dict) -> dict:
    """One drive's measured facts: each count left out is UNKNOWN. ValueError if they break the vocabulary."""
    errors = measured_errors(doc)
    if errors:
        raise ValueError("; ".join(errors[:5]))
    return {**{k: UNKNOWN for k in COUNTS}, "cameras": {}, "checks": {}, **copy.deepcopy(doc)}


def check(verdict: str, uri: str, sha256: str) -> dict:
    """The pointer of one check: its verdict, and the S3 URI and sha256 of its output."""
    out = {"verdict": verdict, "uri": uri, "sha256": sha256}
    errors = _fields(out, CHECK, "check.")
    if errors:
        raise ValueError("; ".join(errors))
    return out


def _sum(values) -> object:
    """The sum of the counts among values; UNKNOWN when none is a count."""
    known = [v for v in values if _count(v)]
    return sum(known) if known else UNKNOWN


def _same(values) -> object:
    """The one rate among values when all that are rates are the same; else UNKNOWN."""
    rates = {v for v in values if _pos(v)}
    return rates.pop() if len(rates) == 1 else UNKNOWN


def total(drives) -> dict:
    """The sum of many drives' measured facts (one shard, one source). missing counts, for each count, the drives
    that do not give it. A lidar rate is given only when all drives that give one agree. A value that no drive gives
    is UNKNOWN."""
    drives = list(drives)
    out = {"drives": len(drives), "missing": {}, "checks": {}}
    for k in COUNTS:
        known = [d[k] for d in drives if _num(d.get(k))]
        s = sum(known)
        out[k] = (round(s, 3) if isinstance(s, float) else s) if known else UNKNOWN
        if len(known) < len(drives):
            out["missing"][k] = len(drives) - len(known)
    for d in drives:
        for name, c in (d.get("checks") or {}).items():
            if isinstance(c, dict) and c.get("verdict") in VERDICTS:
                verdicts = out["checks"].setdefault(name, {})
                verdicts[c["verdict"]] = verdicts.get(c["verdict"], 0) + 1
    out["nurec_ready"] = out["checks"].get("ncore", {}).get("PASS", 0)
    lidar = [d["lidar"] for d in drives if isinstance(d.get("lidar"), dict)]
    out["lidar"] = {
        "drives": len(lidar),
        "frames": _sum(x.get("frames") for x in lidar),
        "scans": _sum(x.get("scans") for x in lidar),
        "rate_hz": _same(x.get("rate_hz") for x in lidar),
    }
    actors = [d["actors"] for d in drives if isinstance(d.get("actors"), dict)]
    flags = [x["cuboids"] for x in actors if _flag(x.get("cuboids"))]
    by_class: dict = {}
    for counts in (x["counts"] for x in actors if _class_counts(x.get("counts"))):
        for k, n in counts.items():
            by_class[k] = by_class.get(k, 0) + n
    out["actors"] = {
        "drives": len(actors),
        "cuboids": sum(flags) if flags else UNKNOWN,
        "tracks": _sum(x.get("tracks") for x in actors),
        "counts": dict(sorted(by_class.items())) if any(_class_counts(x.get("counts")) for x in actors) else UNKNOWN,
    }
    return out


# --- the operator's drives: the profile of a rig ----------------------------------------------------------------------
_LENS_OF_MODEL = {"opencv-pinhole": "pinhole", "ideal-pinhole": "pinhole", "opencv-fisheye": "fisheye"}


def _rate(s: dict):
    return s["rate_hz"] if _pos(s.get("rate_hz")) else UNKNOWN


def _keep(value, rule):
    """A value of the catalogue that fits the vocabulary, else UNKNOWN."""
    return value if _known(rule)(value) else UNKNOWN


def from_rig(rig: dict) -> dict:
    """The declared profile of the operator's rig.yaml mapping (scripts/drive_catalog.py render_rig).
    A sensor type that the rig does not list, a camera extrinsic that the rig does not place and a value outside the
    vocabulary are UNKNOWN: the recording can hold more topics than the rig reads, and its /tf_static can place a
    camera."""
    sensors = rig.get("sensors") if isinstance(rig.get("sensors"), dict) else {}
    children = {t.get("child") for t in rig.get("transforms") or () if isinstance(t, dict)}
    by_type: dict = {}
    for sid, s in sensors.items():
        if isinstance(s, dict):
            by_type.setdefault(s.get("type"), []).append((sid, s))
    cameras = []
    for sid, s in by_type.get("camera", ()):
        intr = s.get("intrinsics") if isinstance(s.get("intrinsics"), dict) else {}
        shutter = s.get("shutter", "global")
        frame = s.get("frame") or sid
        cam = {
            "id": sid,
            "lens": _LENS_OF_MODEL.get(intr.get("model"), UNKNOWN),
            "width": intr.get("width", UNKNOWN),
            "height": intr.get("height", UNKNOWN),
            "fps": _rate(s),
            "shutter": shutter,
            "readout_us": None if shutter == "global" else s.get("readout_us", UNKNOWN),
            "extrinsic": True if frame in children or frame == rig.get("rig_frame") else UNKNOWN,
        }
        cameras.append({k: _keep(v, CAMERA[k]) for k, v in cam.items()})
    doc: dict = {"cameras": [c for c in cameras if c["id"] != UNKNOWN] or UNKNOWN}
    lidars = by_type.get("lidar", [])
    if lidars:
        rates = {_rate(s) for _, s in lidars}
        doc["lidar"] = {
            "count": len(lidars),
            "rate_hz": rates.pop() if len(rates) == 1 else UNKNOWN,
            "point_times": all(isinstance(s.get("point_time"), dict) for _, s in lidars),
            "deskewed": all(s.get("deskewed") is True for _, s in lidars),
        }
    if by_type.get("imu"):
        doc["imu"] = {"present": True, "rate_hz": _rate(by_type["imu"][0][1])}
    if by_type.get("gnss"):
        doc["gnss"] = {"present": True}
    poses = rig.get("poses")
    if isinstance(poses, str) and isinstance(sensors.get(poses), dict):
        doc["ego_pose"] = {"source": "odometry", "rate_hz": _rate(sensors[poses])}
    doc["ego_box"] = isinstance(rig.get("vehicle_bbox"), dict)
    return declared(doc)


# --- the reads --------------------------------------------------------------------------------------------------------
def alpamayo_cameras(profile: dict) -> list:
    """The profile's cameras that are Alpamayo's input cameras, in Alpamayo's order (UNKNOWN: cameras not known)."""
    cams = profile.get("cameras")
    if not isinstance(cams, list):
        return UNKNOWN
    ids = {c.get("id") for c in cams if isinstance(c, dict)}
    return [c for c in ALPAMAYO_CAMERAS if c in ids]


def _any(values) -> object:
    """True if one value is True, False if all are False, else UNKNOWN."""
    values = list(values)
    if any(v is True for v in values):
        return True
    return False if values and all(v is False for v in values) else UNKNOWN


def _count_present(v) -> object:
    return UNKNOWN if not _count(v) else v > 0


def presence(profile: dict) -> dict:
    """{column of MATRIX: True, False or UNKNOWN} of a declared profile (declared(): every field there)."""
    p = profile
    labels = p["labels"] if isinstance(p.get("labels"), dict) else {}
    lab = lambda k: labels.get(k, UNKNOWN) if isinstance(labels.get(k), bool) else UNKNOWN  # noqa: E731
    sec = lambda s, k: p[s].get(k, UNKNOWN) if isinstance(p.get(s), dict) else UNKNOWN  # noqa: E731
    signals = list(p["signals"].values()) if isinstance(p.get("signals"), dict) else []
    pose = p.get("ego_pose")
    return {
        "cameras": (len(p["cameras"]) > 0) if isinstance(p.get("cameras"), list) else UNKNOWN,
        "lidar": _count_present(sec("lidar", "count")),
        "radar": _count_present(sec("radar", "count")),
        "imu": sec("imu", "present") if isinstance(sec("imu", "present"), bool) else UNKNOWN,
        "gnss": sec("gnss", "present") if isinstance(sec("gnss", "present"), bool) else UNKNOWN,
        # Any known source, rate or frame (Argoverse 2 names only its frame), so the matrix never says Unknown beside
        # the details that the source page shows
        "ego_pose": (
            True
            if isinstance(pose, dict)
            and (pose.get("source") in POSE_SOURCES or _pos(pose.get("rate_hz")) or pose.get("frame") in POSE_FRAMES)
            else UNKNOWN
        ),
        "ego_box": p["ego_box"] if isinstance(p.get("ego_box"), bool) else UNKNOWN,
        "signals": _any(True if _pos(v) else v for v in signals),
        "boxes_2d": lab("boxes_2d"),
        "cuboids_3d": lab("cuboids_3d"),
        "tracks": lab("tracks"),
        "segmentation": _any((lab("semantic_segmentation"), lab("panoptic_segmentation"))),
        "map": sec("map", "native") if isinstance(sec("map", "native"), bool) else UNKNOWN,
    }


def merge_presence(rows) -> dict:
    """The matrix row of a source's profiles (an operator source with several rig revisions): True when one has the
    modality, False when none has it, else UNKNOWN."""
    rows = list(rows)
    return {k: _any(r.get(k, UNKNOWN) for r in rows) for k in MATRIX}
