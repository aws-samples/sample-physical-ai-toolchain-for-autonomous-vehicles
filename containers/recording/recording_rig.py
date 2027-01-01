#!/usr/bin/env python3
"""The rig file contract, the name rules and files.json of the operator's recordings (ROS bag, MCAP).

The interface rules of docs/design/multi-sensor-ingest.md live here only. rosbags and PyYAML load inside the functions
that need them: data sync-ncore's name checks use the standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import posixpath
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find the modules next to this one under python3 -I

# No '.' in a drive ID: it becomes part of the NCore sequence ID. No path element starts with '.', so no '..'
DRIVE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
PATH_SEGMENT = r"[A-Za-z0-9_-][A-Za-z0-9._-]*"
REL_PATH = re.compile(rf"{PATH_SEGMENT}(?:/{PATH_SEGMENT})*")
RECORDING_SUFFIXES = (".mcap", ".bag", ".db3")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,127}")  # run ID = AWS_BATCH_JOB_ID (becomes part of keys)
BAG_METADATA = "metadata.yaml"  # the marker of a ROS 2 bag directory
RESERVED = ("rig.yaml", "files.json")  # the names that data upload writes at the top of the drive
MASKS_DIR = "masks"  # ego masks masks/<camera_id>.png (not recording files)
# macOS and Windows folder files (._<name> on an exFAT copy), never uploaded
OS_FILES = re.compile(r"\.DS_Store|\._.*|Thumbs\.db|desktop\.ini", re.I)

# ROS 2 names: rosbags gives the ROS 1 type names in this form too
SENSOR_TYPES = {
    "camera": ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"),
    "lidar": ("sensor_msgs/msg/PointCloud2",),
    "imu": ("sensor_msgs/msg/Imu",),
    "gnss": ("sensor_msgs/msg/NavSatFix",),
    # A pose message gives the pose of the sensor's frame (default: rig_frame) and no twist (no clock pair)
    "odometry": (
        "nav_msgs/msg/Odometry",
        "geometry_msgs/msg/PoseStamped",
        "geometry_msgs/msg/PoseWithCovarianceStamped",
    ),
}
CAMERA_INFO = "sensor_msgs/msg/CameraInfo"
TF_MESSAGE = "tf2_msgs/msg/TFMessage"
SUPPORTED_TYPES = frozenset({t for ts in SENSOR_TYPES.values() for t in ts} | {CAMERA_INFO, TF_MESSAGE})


def _reserved(path: str) -> bool:
    return path in RESERVED or path.startswith(f"{MASKS_DIR}/")


def recording_units(paths: list[str]) -> tuple[list[dict], list[str], list[str]]:
    """The files under the drive (relative paths) -> (units, files that are not recordings, errors).

    A ROS 2 bag directory (metadata.yaml; path "." at the top) owns all files directly in it. Each other recording
    file is a unit of its own. A nested bag directory is an error."""
    paths = sorted(set(paths))
    bag_dirs = sorted(
        {posixpath.dirname(p) or "." for p in paths if posixpath.basename(p) == BAG_METADATA and not _reserved(p)}
    )
    errors = [
        f"nested_bag_dir:{b}" for b in bag_dirs for a in bag_dirs if a != b and (a == "." or b.startswith(a + "/"))
    ]
    owned: dict[str, list[str]] = {d: [] for d in bag_dirs}
    units, skipped = [], []
    for p in paths:
        d = posixpath.dirname(p) or "."
        if _reserved(p):
            skipped.append(p)
        elif d in owned:
            owned[d].append(p)
        elif p.endswith(RECORDING_SUFFIXES):
            units.append({"path": p, "kind": "file", "files": [p]})
        else:
            skipped.append(p)
    units += [{"path": d, "kind": "bag_dir", "files": files} for d, files in owned.items()]
    units.sort(key=lambda u: u["path"])
    errors += [f"bad_path:{f}" for u in units for f in u["files"] if not REL_PATH.fullmatch(f)]
    return units, skipped, errors


def key_name(name: str, recording: bool = False) -> str:
    """A local name -> its key name (PATH_SEGMENT). A recording suffix becomes lowercase, as the probe matches
    raw/*.mcap, *.bag and *.db3."""
    out = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    out = "_" + out[1:] if out.startswith(".") else out
    if recording:
        stem, ext = out.rsplit(".", 1)
        out = f"{stem}.{ext.lower()}"
    return out


def is_recording(name: str) -> bool:
    return name.lower().endswith(RECORDING_SUFFIXES)


def upload_plan(path: Path) -> dict:
    """A local recording folder or file -> what data upload sends: {"root", "files" [(local, key, bytes)], "units",
    "local" {key: local}, "notes", "errors"}.

    OS_FILES and the bag files that metadata.yaml does not name stay here. The named ones keep their names, so those
    must already follow the key rule. Two files with one key are an error."""
    if path.is_symlink():  # one recording file given as a link: named, not followed (as in a folder)
        root, files, links = path.parent, [], [path.name]
    elif path.is_file():
        root, files, links = path.parent, [(path.name, path.stat().st_size)], []
    else:
        root, (files, links) = path, local_files(path)
    notes = [f"warning: symbolic link not followed: {p} (copy the file or use a hard link)" for p in links]
    notes += [f"OS file, not uploaded: {p}" for p, _ in files if OS_FILES.fullmatch(posixpath.basename(p))]
    files = [(p, size) for p, size in files if not OS_FILES.fullmatch(posixpath.basename(p))]
    bags = {posixpath.dirname(p): bag_names(root / p) for p, _ in files if posixpath.basename(p) == BAG_METADATA}
    for p, _ in files:
        d, name = posixpath.split(p)
        if bags.get(d) is not None and name not in bags[d]:
            notes.append(f"not named in {d or '.'}/{BAG_METADATA}, not uploaded: {p}")
    files = [
        (p, size)
        for p, size in files
        if bags.get(posixpath.dirname(p)) is None or posixpath.basename(p) in bags[posixpath.dirname(p)]
    ]
    keys: dict[str, list[tuple[str, int]]] = {}
    for p, size in files:
        *dirs, name = p.split("/")
        own = name if "/".join(dirs) in bags else key_name(name, is_recording(name))
        keys.setdefault("/".join([*map(key_name, dirs), own]), []).append((p, size))
    units, skipped, errors = recording_units(list(keys))
    listed = sorted(f for u in units for f in u["files"])
    errors += [f"name_collision:{k}" for k in listed if len(keys[k]) > 1]
    notes += [f"not a recording file, not uploaded: {p}" for k in skipped for p, _ in keys[k]]
    notes += [f"name in the key: {p} -> {k}" for k in listed for p, _ in keys[k] if p != k]
    return {
        "root": root,
        "files": [(keys[k][0][0], k, keys[k][0][1]) for k in listed],
        "units": units,
        "local": {k: keys[k][0][0] for k in listed},
        "notes": notes,
        "errors": errors,
    }


def bag_names(metadata: Path) -> set[str] | None:
    """The files that a local bag folder owns. None if unreadable: then it owns every file, and the probe says why."""
    import yaml

    try:
        names = yaml.safe_load(metadata.read_text())["rosbag2_bagfile_information"]["relative_file_paths"]
        return {BAG_METADATA, *(posixpath.basename(str(n)) for n in names)}
    except (OSError, UnicodeDecodeError, yaml.YAMLError, KeyError, TypeError):
        return None


def unit_path(plan: dict, unit: dict) -> Path:
    """Where a unit of upload_plan is on this computer."""
    if unit["kind"] == "file":
        return plan["root"] / plan["local"][unit["path"]]
    meta = BAG_METADATA if unit["path"] == "." else f"{unit['path']}/{BAG_METADATA}"
    return plan["root"] / posixpath.dirname(plan["local"][meta])


def local_files(root: Path) -> tuple[list[tuple[str, int]], list[str]]:
    """The regular files under DIR [(relative path, bytes)], and the symbolic links that are not followed."""
    files, skipped = [], []
    for dirpath, dirnames, names in os.walk(root):
        for d in list(dirnames):
            if os.path.islink(os.path.join(dirpath, d)):
                dirnames.remove(d)
                skipped.append(os.path.relpath(os.path.join(dirpath, d), root).replace(os.sep, "/"))
        for n in names:
            full = os.path.join(dirpath, n)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if os.path.islink(full) or not os.path.isfile(full):
                skipped.append(rel)
            else:
                files.append((rel, os.path.getsize(full)))
    return sorted(files), sorted(skipped)


def local_mask(root: Path, camera_id: str) -> bool:
    """Does DIR have masks/<camera_id>.png as a regular file? data upload does not upload links."""
    d = root / MASKS_DIR
    return not d.is_symlink() and not (d / f"{camera_id}.png").is_symlink() and (d / f"{camera_id}.png").is_file()


def warn_links(plan: dict) -> None:
    """Print the unfollowed links to stderr: a silent skip looks like no_recording_files or topic_missing."""
    for note in plan["notes"]:
        if note.startswith("warning: symbolic link"):
            print(note, file=sys.stderr)


# --- The rig file (raw/<drive>/rig.yaml) ----------------------------------------------------------------------
FILES_SCHEMA = "physical-ai/recording-files"
RIG_MAX_BYTES = 1 << 20  # rig.yaml and files.json: the recording job does not read a larger one
ROS_DISTROS = {1: ("noetic",), 2: ("foxy", "galactic", "humble", "iron", "jazzy", "kilted")}
DEFAULT_DISTRO = {1: "noetic", 2: "humble"}
SENSOR_ID = re.compile(r"[a-z][a-z0-9_]*")  # becomes the NCore sensor ID and part of file names
RESERVED_IDS = ("rig", "world", "world_global")  # NCore frame names
FRAME_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*")
TIME_SOURCES = ("header", "log")
SHUTTERS = (
    "global",
    "rolling_top_to_bottom",
    "rolling_bottom_to_top",
    "rolling_left_to_right",
    "rolling_right_to_left",
)
STAMPS = ("start", "middle", "end")
INTRINSIC_MODELS = ("opencv-pinhole", "opencv-fisheye", "ideal-pinhole")
# Closed key sets: an unknown key is an error, so a typo never gets a silent default
TOP_KEYS = {
    "schema_version",
    "ros_distro",
    "rig_frame",
    "time",
    "transforms",
    "poses",
    "sensors",
    "vehicle_bbox",
}
# The ego box (rig coordinates, m): NCore's vehicle-bbox, NuRec's rig_bbox and AlpaSim's ego collision box. Without
# it AlpaSim gives INVALID_SCENE for the operator's drives. No rotation: AlpaSim refuses a rotated box.
VEHICLE_BBOX_KEYS = {"centroid", "dim"}
SENSOR_KEYS = {"type", "topic", "rate_hz", "required", "frame", "time"}
TYPE_KEYS = {
    "camera": {"intrinsics", "rectified", "shutter", "readout_us", "stamp", "ego_mask"},
    "lidar": {"point_time", "deskewed", "intensity"},
}
TRANSFORM_KEYS = {"parent", "child", "xyz", "quat_xyzw"}
INTRINSIC_KEYS = {"model", "width", "height", "fx", "fy", "cx", "cy", "k", "p"}
POINT_TIME_KEYS = {"field", "unit", "relative_to"}
INTENSITY_KEYS = {"field", "scale"}


def _safe(value) -> str:
    """A user value for an error text (safe characters only, limited length)."""
    return re.sub(r"[^A-Za-z0-9_./-]", "?", str(value))[:64]


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _numbers(v, n: int | None = None) -> bool:
    return isinstance(v, list) and all(_num(x) for x in v) and (n is None or len(v) == n)


def parse(text: str) -> dict:
    """rig.yaml -> mapping: the one reader of the recording job and the offline check."""
    import yaml

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError("not_yaml") from e
    if not isinstance(raw, dict):
        raise ValueError("not_a_mapping")
    return raw


class _Checker:
    """The checks of normalize: collect the errors, fill the defaults."""

    def __init__(self):
        self.errors: list[str] = []

    def unknown(self, d: dict, keys: set[str], where: str) -> None:
        self.errors += [f"unknown_key:{where}{_safe(k)}" for k in sorted(map(str, d)) if k not in keys]

    def require(self, d: dict, keys: tuple[str, ...], where: str) -> None:
        self.errors += [f"missing_key:{where}{k}" for k in keys if k not in d]

    def pick(self, d: dict, key: str, where: str, default, ok) -> object:
        """d[key], else default. A bad value is an error and gives default, so the caller can trust the type."""
        if key not in d:
            return default
        if not ok(d[key]):
            self.errors.append(f"bad_value:{where}{key}")
            return default
        return d[key]

    def flag(self, d: dict, key: str, where: str, default: bool) -> bool:
        return self.pick(d, key, where, default, lambda v: isinstance(v, bool))

    def choice(self, d: dict, key: str, where: str, default, choices) -> object:
        return self.pick(d, key, where, default, lambda v: v in choices)


def _topic(v) -> bool:
    return isinstance(v, str) and v.startswith("/") and len(v) < 256


def _frame(v) -> bool:
    return isinstance(v, str) and bool(FRAME_ID.fullmatch(v))


def _intrinsics(c: _Checker, d: dict, where: str) -> dict:
    c.unknown(d, INTRINSIC_KEYS, where)
    c.require(d, ("model", "width", "height", "fx", "fy", "cx", "cy"), where)
    out = {"model": c.choice(d, "model", where, None, INTRINSIC_MODELS)}
    for k in ("width", "height"):
        out[k] = c.pick(d, k, where, None, lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0)
    for k in ("fx", "fy", "cx", "cy"):
        out[k] = c.pick(d, k, where, None, lambda v: _num(v) and (v > 0 or k in ("cx", "cy")))
    out["k"] = c.pick(d, "k", where, [], _numbers)
    out["p"] = c.pick(d, "p", where, [], _numbers)
    nk, np_ = len(out["k"]), len(out["p"])
    if (
        (out["model"] == "opencv-pinhole" and (nk > 6 or np_ not in (0, 2)))
        or (out["model"] == "opencv-fisheye" and (nk not in (0, 4) or np_))
        or (out["model"] == "ideal-pinhole" and (nk or np_))
    ):
        c.errors.append(f"bad_value:{where}k_p")
    return out


def _sensor(c: _Checker, sid: str, s: dict, top_time: str, poses: str | None) -> dict | None:
    where = f"sensors.{sid}."
    typ = s.get("type")
    if typ not in SENSOR_TYPES:
        c.errors.append(f"bad_value:{where}type")
        return None
    c.unknown(s, SENSOR_KEYS | TYPE_KEYS.get(typ, set()), where)
    c.require(s, ("topic", "rate_hz"), where)
    out = {
        "type": typ,
        "topic": c.pick(s, "topic", where, None, _topic),
        "rate_hz": c.pick(s, "rate_hz", where, None, lambda v: _num(v) and v > 0),
        # The verdict fails only on cameras (their clips) and the poses sensor; the others warn
        "required": c.flag(s, "required", where, typ == "camera" or sid == poses),
        "frame": c.pick(s, "frame", where, None, _frame),
        "time": c.choice(s, "time", where, top_time, TIME_SOURCES),
    }
    if typ == "camera":
        intr = s.get("intrinsics")
        if isinstance(intr, dict):
            intr = _intrinsics(c, intr, f"{where}intrinsics.")
        elif intr is not None and not _topic(intr):
            c.errors.append(f"bad_value:{where}intrinsics")
        out.update(
            intrinsics=intr,
            rectified=c.flag(s, "rectified", where, False),
            shutter=c.choice(s, "shutter", where, "global", SHUTTERS),
            readout_us=c.pick(s, "readout_us", where, None, lambda v: _num(v) and v > 0),
            stamp=c.choice(s, "stamp", where, None, STAMPS),
            ego_mask=c.flag(s, "ego_mask", where, False),
        )
        # Do not guess the readout time or where header.stamp is: the mid-exposure time would be unknown
        if out["shutter"] != "global" and (out["readout_us"] is None or out["stamp"] is None):
            c.errors.append(f"rolling_shutter_needs_readout_us_and_stamp:{sid}")
    elif typ == "lidar":
        pt = s.get("point_time")
        if pt in (None, "none"):
            pt = None
        elif isinstance(pt, dict):
            pw = f"{where}point_time."
            c.unknown(pt, POINT_TIME_KEYS, pw)
            c.require(pt, ("field", "unit", "relative_to"), pw)
            pt = {
                "field": c.pick(pt, "field", pw, None, lambda v: isinstance(v, str) and v != ""),
                "unit": c.choice(pt, "unit", pw, None, ("ns", "us", "s")),
                "relative_to": c.choice(pt, "relative_to", pw, None, ("header", "absolute")),
            }
        else:
            c.errors.append(f"bad_value:{where}point_time")
        it = s.get("intensity", {})
        if isinstance(it, dict):
            iw = f"{where}intensity."
            c.unknown(it, INTENSITY_KEYS, iw)
            it = {
                "field": c.pick(it, "field", iw, "intensity", lambda v: isinstance(v, str) and v != ""),
                "scale": c.pick(it, "scale", iw, 1.0, lambda v: _num(v) and v > 0),
            }
        else:
            c.errors.append(f"bad_value:{where}intensity")
        out.update(point_time=pt, deskewed=c.flag(s, "deskewed", where, False), intensity=it)
    return out


def normalize(raw: dict, ros_version: int) -> tuple[dict, list[str]]:
    """The parsed rig -> (the rig with defaults, errors). The recording's ros_version sets the default ros_distro."""
    c = _Checker()
    c.unknown(raw, TOP_KEYS, "")
    if "schema_version" not in raw:
        c.errors.append("missing_key:schema_version")
    elif raw["schema_version"] != 1 or isinstance(raw["schema_version"], bool):
        c.errors.append("bad_value:schema_version")
    top_time = c.choice(raw, "time", "", "header", TIME_SOURCES)
    c.require(raw, ("sensors",), "")
    rig = {
        "schema_version": 1,
        "ros_distro": c.choice(raw, "ros_distro", "", DEFAULT_DISTRO[ros_version], ROS_DISTROS[1] + ROS_DISTROS[2]),
        "rig_frame": c.pick(raw, "rig_frame", "", "base_link", _frame),
        "time": top_time,
        "transforms": [],
        "poses": c.pick(raw, "poses", "", None, lambda v: isinstance(v, str)),
        "sensors": {},
    }
    transforms = c.pick(raw, "transforms", "", [], lambda v: isinstance(v, list))
    for i, t in enumerate(transforms):
        where = f"transforms.{i}."
        if not isinstance(t, dict):
            c.errors.append(f"bad_value:transforms.{i}")
            continue
        c.unknown(t, TRANSFORM_KEYS, where)
        c.require(t, ("parent", "child", "xyz", "quat_xyzw"), where)
        rig["transforms"].append(
            {
                "parent": c.pick(t, "parent", where, None, _frame),
                "child": c.pick(t, "child", where, None, _frame),
                "xyz": c.pick(t, "xyz", where, None, lambda v: _numbers(v, 3)),
                "quat_xyzw": c.pick(
                    t,
                    "quat_xyzw",
                    where,
                    None,
                    lambda v: _numbers(v, 4) and abs(math.sqrt(sum(x * x for x in v)) - 1) < 1e-3,
                ),
            }
        )
    sensors = c.pick(raw, "sensors", "", {}, lambda v: isinstance(v, dict) and len(v) > 0)
    topics: dict[str, str] = {}
    for sid, s in sensors.items():
        if not isinstance(sid, str) or not SENSOR_ID.fullmatch(sid):
            c.errors.append(f"bad_id:{_safe(sid)}")
        elif sid in RESERVED_IDS:
            c.errors.append(f"reserved_id:{sid}")
        elif not isinstance(s, dict):
            c.errors.append(f"bad_value:sensors.{sid}")
        elif (out := _sensor(c, sid, s, top_time, rig["poses"])) is not None:
            if out["topic"] is not None and out["topic"] in topics:
                c.errors.append(f"duplicate_topic:{_safe(out['topic'])}")
            topics[out["topic"]] = sid
            rig["sensors"][sid] = out
    vb = c.pick(raw, "vehicle_bbox", "", None, lambda v: isinstance(v, dict))
    if vb is not None:
        c.unknown(vb, VEHICLE_BBOX_KEYS, "vehicle_bbox.")
        c.require(vb, ("centroid", "dim"), "vehicle_bbox.")
        cen = c.pick(vb, "centroid", "vehicle_bbox.", None, lambda v: _numbers(v, 3))
        dim = c.pick(vb, "dim", "vehicle_bbox.", None, lambda v: _numbers(v, 3) and all(x > 0 for x in v))
        if cen is not None and dim is not None:
            rig["vehicle_bbox"] = {
                "centroid": [float(x) for x in cen],
                "dim": [float(x) for x in dim],
                "rot": [0.0, 0.0, 0.0],
            }
    poses = rig["poses"]
    if poses is not None and rig["sensors"].get(poses, {}).get("type") != "odometry":
        c.errors.append(f"poses_not_odometry:{_safe(poses)}")
    return rig, c.errors


def against_recording(rig: dict, channels: list[dict], ros_version: int) -> list[str]:
    """Check the normalised rig against the recording's channels (the probe manifest's topic and type)."""
    errors = []
    if rig["ros_distro"] not in ROS_DISTROS[ros_version]:
        errors.append(f"ros_distro_not_ros{ros_version}:{rig['ros_distro']}")
    types: dict[str, set[str]] = {}
    for ch in channels:
        types.setdefault(ch["topic"], set()).add(ch["type"])
    for s in rig["sensors"].values():
        if s["topic"] is None:  # normalize made it an error
            continue
        have = types.get(s["topic"])
        if not have:
            errors.append(f"topic_missing:{_safe(s['topic'])}")
            continue
        # Custom and vendor types are not read: that would run Python generated from the recording (D1)
        errors += [
            f"type_not_supported:{_safe(s['topic'])}:{_safe(t)}" for t in sorted(have - set(SENSOR_TYPES[s["type"]]))
        ]
        intr = s.get("intrinsics")
        if isinstance(intr, str):
            if intr not in types:
                errors.append(f"intrinsics_missing:{_safe(intr)}")
            elif types[intr] != {CAMERA_INFO}:
                errors.append(f"intrinsics_not_camera_info:{_safe(intr)}")
    return errors


def ros_version_of(manifests: list[dict]) -> int | None:
    """Probe manifests -> 1 (ROS 1), 2 (ROS 2) or None (mixed; not read in one drive)."""
    versions = {1 if m["format"] == "rosbag1" else 2 for m in manifests}
    return None if len(versions) > 1 else versions.pop() if versions else 2


def check_rig(text: str, manifests: list[dict], mask_exists) -> tuple[dict | None, list[str]]:
    """Check the rig.yaml text against the recording and the ego masks -> (the normalised rig, errors)."""
    version = ros_version_of(manifests)
    errors = [] if version else ["mixed_ros_versions"]
    try:
        rig, rig_errors = normalize(parse(text), version or 2)
    except ValueError as e:
        return None, errors + [str(e)]
    errors += rig_errors + against_recording(rig, [c for m in manifests for c in m["channels"]], version or 2)
    errors += [
        f"ego_mask_missing:{MASKS_DIR}/{sid}.png"
        for sid, s in rig["sensors"].items()
        if s.get("ego_mask") and not mask_exists(sid)
    ]
    return rig, errors


# --- files.json (data upload writes it after the recordings and before the rig; the job reads only listed files) ---
def files_doc(plan: dict) -> tuple[dict, list[str]]:
    """An upload_plan -> (files.json with the key paths, errors). masks/ is not listed."""
    errors = list(plan["errors"]) + ([] if plan["units"] else ["no_recording_files"])
    doc = {
        "schema": FILES_SCHEMA,
        "schema_version": 1,
        "files": [{"path": key, "bytes": size} for _, key, size in plan["files"]],
    }
    return doc, errors


def parse_files(doc) -> tuple[list[tuple[str, int]], list[str]]:
    """A loaded files.json -> ([(path, bytes)], errors): paths by the rule, no reserved names, no duplicates."""
    if not (
        isinstance(doc, dict)
        and doc.get("schema") == FILES_SCHEMA
        and doc.get("schema_version") == 1
        and isinstance(doc.get("files"), list)
    ):
        return [], ["bad_file_list"]
    files, errors = [], []
    for f in doc["files"]:
        path, size = (f.get("path"), f.get("bytes")) if isinstance(f, dict) else (None, None)
        if not (isinstance(path, str) and REL_PATH.fullmatch(path)) or _reserved(path):
            errors.append(f"bad_path:{_safe(path)}")
        elif not (isinstance(size, int) and not isinstance(size, bool) and size >= 0):
            errors.append(f"bad_size:{path}")
        else:
            files.append((path, size))
    if len({p for p, _ in files}) != len(files):
        errors.append("duplicate_path")
    return files, errors


def _check(rig_path: str, path: Path) -> int:
    import recording  # recording imports recording_rig, so import it here (no cycle)

    plan = upload_plan(path)
    warn_links(plan)
    units, errors = plan["units"], list(plan["errors"])
    manifests = [recording.probe(unit_path(plan, u), u["kind"], {"path": u["path"]}) for u in units]
    errors += [f"format:{r}:{u['path']}" for u, m in zip(units, manifests) for r in m["reasons"]]
    if not units:
        errors.append("no_recording_files")
    rig, rig_errors = check_rig(Path(rig_path).read_text(), manifests, lambda sid: local_mask(plan["root"], sid))
    errors += [f"rig:{e}" for e in rig_errors]
    if rig is not None:
        print(json.dumps(rig, indent=1, default=str))
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rig file check and files.json of a local recording")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check RIG against the recording in DIR; prints the normalized rig")
    c.add_argument("rig")
    c.add_argument("dir", help="the recording folder, or one .mcap, .bag or .db3 file")
    f = sub.add_parser("files", help="print files.json for the recording in DIR")
    f.add_argument("dir", help="the recording folder, or one .mcap, .bag or .db3 file")
    f.add_argument("--copies", help="write the local path and the key path of each file here (NUL-separated)")
    args = ap.parse_args(argv)
    path = Path(args.dir)
    if not (path.is_dir() or (path.is_file() and is_recording(path.name))):
        ap.error(f"not a folder or one .mcap, .bag or .db3 file: {args.dir}")
    if args.cmd == "check":
        return _check(args.rig, path)
    plan = upload_plan(path)
    doc, errors = files_doc(plan)
    for note in plan["notes"]:
        print(note, file=sys.stderr)
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if errors:
        return 1
    if args.copies:
        Path(args.copies).write_text("".join(f"{plan['root'] / local}\0{key}\0" for local, key, _ in plan["files"]))
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
