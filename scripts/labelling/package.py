#!/usr/bin/env python3
"""package.py — the vendor-neutral formats of external labelling, and this docstring is their schema. Standard library
only: the samples job (as labelling_package.py), pai labels and scripts/partner/ load it by path
(docs/design/external-labelling.md).

pai-auto/labelling-package/v1, the folder package/ that a tool gets. It holds no drive ID, sequence ID, absolute
time, place or account ID: times count from the first frame, positions from the first frame's rig position.
  package/package.json                     {"schema", "package", "conventions", "classes", "cameras", "samples",
                                           "files"} (files: {path: sha256} of every other file)
  package/lidar/<sample>/<NNNNNN>.pcd      binary PCD v0.7, x y z intensity (float32), one lidar frame in the rig
                                           frame at its end time, motion-compensated
  package/camera/<sample>/<slot>/<NNNNNN>.jpg   the stored JPEG of each camera nearest that time (slots c0, c1, …)
  <sample>: {"sample", "frames": [{"index", "t_ns", "lidar": {"file", "points"}, "ego_pose": {"translation",
            "rotation_xyzw"}, "cameras": [{"slot", "file", "t_ns"}]}]}
  cameras:  {<slot>: {"model": "opencv_pinhole", "width", "height", "fx", "fy", "cx", "cy", "distortion": [k1, k2,
            p1, p2, k3(, k4, k5, k6)], "T_rig_cam": {"translation", "rotation_xyzw"}}} (OpenCV: x right, y down,
            z forward; the principal point from the first pixel's centre; T_rig_cam maps camera points into the rig)

pai-auto/labelling-batch/v1: batch.json beside package/, never sent. It ties the package to its sequence:
  {"schema", "package", "package_sha256", "sequence": {"uri", "sequence_id", "drive", "ncore_run"}, "lidar_id",
   "reference_frame_id": "rig", "origin_world", "cameras": {<slot>: <camera ID>},
   "samples": [{"sample", "frames": [{"index", "timestamp_us", "T_world_rig"}]}]}

pai-auto/label-exchange/v1: what a tool adapter writes back:
  {"schema", "package", "tool": {"name", "release"}, "samples": [{"sample", "status", "frames": [{"index", "boxes":
   [{"track", "class", "center", "size", "yaw", "keyframe"}]}]}]}
  A box is in the package's world frame (z up; ego_pose maps the rig into it): center [x, y, z] m, size [length,
  width, height] m, yaw about z in rad. status: one of STATUSES, per sample.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import sys
from pathlib import Path

PACKAGE_SCHEMA = "pai-auto/labelling-package/v1"
BATCH_SCHEMA = "pai-auto/labelling-batch/v1"
EXCHANGE_SCHEMA = "pai-auto/label-exchange/v1"
PACKAGE_DIR, PACKAGE_JSON, BATCH_JSON = "package", "package.json", "batch.json"
# NCore class IDs: each is a key of NCORE_TO_NUSCENES (scripts/autolabel/ncore_gt_converter.py) and in a layer of
# scripts/nurec_classes.json (NuRec models it moving). Training leaves out a class with no model class (animal), with a
# count
CLASSES = ("automobile", "heavy_truck", "bus", "trailer", "other_vehicle", "person", "rider", "bicycle", "animal")
STATUSES = ("unlabelled", "in_progress", "labelled", "reviewed", "rejected", "skipped")
ACCEPT = {"reviewed": ("reviewed",), "labelled": ("reviewed", "labelled")}
FRAMES_DEFAULT, FRAMES_MAX = 20, 200
SLOTS_MAX = 16
ID = re.compile(r"[0-9a-f]{32}")  # a package or sample ID: 128 random bits, nothing derived from the data
TRACK = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
FILE = re.compile(r"(lidar/[0-9a-f]{32}/[0-9]{6}\.pcd|camera/[0-9a-f]{32}/c[0-9]{1,2}/[0-9]{6}\.jpg)")
JSON_MAX = 64 << 20
# Longer than any road vehicle. The point count of a box reads about (edge / PointGrid.CELL)^2 cells, so an outside
# size cannot stall the import
BOX_EDGE_MAX_M = 50.0
TOOL_TEXT_MAX = 64
PCD_FIELDS = "x y z intensity"
CONVENTIONS = {
    "units": "metre, radian",
    "world": "the sequence's world frame, z up, the origin moved to the first frame's rig position",
    "rig": "x forward, y left, z up",
    "points": "the rig frame at each lidar frame's end time, motion-compensated",
    "ego_pose": "rig -> world",
    "camera": "OpenCV (x right, y down, z forward); the principal point from the first pixel's centre",
    "time": "ns after the first frame",
    "boxes": "the world frame of ego_pose: center, size (length, width, height), yaw about z",
}


class Refused(Exception):
    """A package, batch or exchange that breaks its format: the reasons are the args."""


# --- geometry --------------------------------------------------------------------------------------------------------
def rot_quat(R) -> list[float]:
    """A rotation matrix [3][3] -> its unit quaternion [x, y, z, w] (w >= 0)."""
    m = [[float(R[i][j]) for j in range(3)] for i in range(3)]
    t = m[0][0] + m[1][1] + m[2][2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = [0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = [(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s]
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s]
    n = math.sqrt(sum(x * x for x in q))
    q = [x / n for x in q]
    return [-x for x in q] if q[3] < 0 else q


def quat_rot(q) -> list[list[float]]:
    """A quaternion [x, y, z, w] -> its rotation matrix [3][3]."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def world_to_rig(box: dict, T_world_rig, origin) -> tuple[list[float], float]:
    """An exchange box (world less origin) -> (centre, yaw) in T_world_rig's rig frame. Yaw only: boxes are level."""
    R = [[float(T_world_rig[i][j]) for j in range(3)] for i in range(3)]
    d = [float(box["center"][i]) + float(origin[i]) - float(T_world_rig[i][3]) for i in range(3)]
    c = [sum(R[j][i] * d[j] for j in range(3)) for i in range(3)]  # R^T d
    return c, wrap(float(box["yaw"]) - math.atan2(R[1][0], R[0][0]))


# --- point clouds ----------------------------------------------------------------------------------------------------
def pcd_bytes(n: int, data: bytes) -> bytes:
    """A binary PCD v0.7 file of n points from data, the little-endian float32 x y z intensity rows."""
    if len(data) != 16 * n:
        raise ValueError(f"{len(data)} bytes for {n} points of 16 bytes")
    head = (
        f"# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS {PCD_FIELDS}\nSIZE 4 4 4 4\nTYPE F F F F\n"
        f"COUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    return head.encode("ascii") + data


def read_pcd(path: Path) -> array.array:
    """The float32 values x y z intensity … of a PCD file of pcd_bytes (Refused for another form)."""
    raw = Path(path).read_bytes()
    end = raw.find(b"DATA binary\n")
    head = raw[:end].decode("ascii", "replace").splitlines() if end > 0 else []
    fields = dict(line.split(" ", 1) for line in head if " " in line and not line.startswith("#"))
    n = int(fields.get("POINTS", "-1")) if fields.get("POINTS", "").isdigit() else -1
    body = raw[end + len(b"DATA binary\n") :] if end > 0 else b""
    if fields.get("FIELDS") != PCD_FIELDS or fields.get("TYPE") != "F F F F" or n < 0 or len(body) != 16 * n:
        raise Refused(f"{Path(path).name}: not a binary PCD of float32 {PCD_FIELDS}")
    values = array.array("f")
    values.frombytes(body)
    if sys.byteorder != "little":
        values.byteswap()
    return values


class PointGrid:
    """The points of one frame in cells of CELL m in x and y: the count of points in a box reads only its cells."""

    CELL = 2.0

    def __init__(self, values: array.array):
        self.cells: dict = {}
        for i in range(0, len(values), 4):
            x, y = values[i], values[i + 1]
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(values[i + 2]):
                self.cells.setdefault((math.floor(x / self.CELL), math.floor(y / self.CELL)), []).append(
                    (x, y, values[i + 2])
                )

    def count(self, center, size, yaw: float) -> int:
        """The count of points inside the box (size [length, width, height], yaw about z)."""
        cx, cy, cz = (float(v) for v in center)
        hl, hw, hh = (float(v) / 2 for v in size)
        r = math.hypot(hl, hw)
        c, s = math.cos(yaw), math.sin(yaw)
        n = 0
        for gx in range(math.floor((cx - r) / self.CELL), math.floor((cx + r) / self.CELL) + 1):
            for gy in range(math.floor((cy - r) / self.CELL), math.floor((cy + r) / self.CELL) + 1):
                for x, y, z in self.cells.get((gx, gy), ()):
                    dx, dy = x - cx, y - cy
                    if abs(dx * c + dy * s) <= hl and abs(-dx * s + dy * c) <= hw and abs(z - cz) <= hh:
                        n += 1
        return n


# --- the files -------------------------------------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dumps(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()


def read_json(path: Path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > JSON_MAX:
        raise Refused(f"{path.name}: missing or larger than {JSON_MAX >> 20} MiB")
    try:
        return json.loads(path.read_bytes())
    except ValueError:
        raise Refused(f"{path.name}: not JSON") from None


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _vec(v, n: int) -> bool:
    return isinstance(v, list) and len(v) == n and all(_num(x) for x in v)


def package_errors(doc) -> list[str]:
    """The reasons that package.json breaks its format (empty: it is good)."""
    if not isinstance(doc, dict) or doc.get("schema") != PACKAGE_SCHEMA:
        return [f"not a {PACKAGE_SCHEMA} package.json"]
    err = [] if ID.fullmatch(str(doc.get("package"))) else ["package: 32 hex characters"]
    cams = doc.get("cameras")
    if not isinstance(cams, dict) or len(cams) > SLOTS_MAX:
        err.append(f"cameras: an object of at most {SLOTS_MAX} slots")
        cams = {}
    for slot, c in cams.items():
        ok = (
            re.fullmatch(r"c[0-9]{1,2}", str(slot))
            and isinstance(c, dict)
            and c.get("model") == "opencv_pinhole"
            and all(_num(c.get(k)) for k in ("fx", "fy", "cx", "cy"))
            and isinstance(c.get("distortion"), list)
            and len(c["distortion"]) in (4, 5, 8)
            and all(_num(x) for x in c["distortion"])
            and isinstance(c.get("T_rig_cam"), dict)
            and _vec(c["T_rig_cam"].get("translation"), 3)
            and _vec(c["T_rig_cam"].get("rotation_xyzw"), 4)
        )
        if not ok:
            err.append(f"cameras.{str(slot)[:8]}: an opencv_pinhole calibration")
    files = doc.get("files") if isinstance(doc.get("files"), dict) else {}
    samples = doc.get("samples")
    if not isinstance(samples, list) or not samples:
        return err + ["samples: at least one"]
    for s in samples:
        sid = s.get("sample") if isinstance(s, dict) else None
        frames = s.get("frames") if isinstance(s, dict) else None
        if not ID.fullmatch(str(sid)) or not isinstance(frames, list) or not 1 <= len(frames) <= FRAMES_MAX:
            err.append(f"sample {str(sid)[:40]!r}: an ID and 1 to {FRAMES_MAX} frames")
            continue
        for i, f in enumerate(frames):
            lidar, pose = (f.get("lidar"), f.get("ego_pose")) if isinstance(f, dict) else (None, None)
            ok = (
                isinstance(f, dict)
                and f.get("index") == i
                and isinstance(f.get("t_ns"), int)
                and isinstance(lidar, dict)
                and lidar.get("file") in files
                and isinstance(pose, dict)
                and _vec(pose.get("translation"), 3)
                and _vec(pose.get("rotation_xyzw"), 4)
                and isinstance(f.get("cameras"), list)
                and all(isinstance(c, dict) and c.get("slot") in cams and c.get("file") in files for c in f["cameras"])
            )
            if not ok:
                err.append(f"sample {sid} frame {i}: index, t_ns, lidar, ego_pose and cameras of the files")
                break
    if not all(FILE.fullmatch(str(k)) and re.fullmatch(r"[0-9a-f]{64}", str(v)) for k, v in files.items()):
        err.append("files: {path: sha256} of the lidar/ and camera/ files")
    return err


def batch_errors(doc, package: dict, package_sha: str) -> list[str]:
    """The reasons that batch.json breaks its format or is not the batch of package (package.json's sha256)."""
    if not isinstance(doc, dict) or doc.get("schema") != BATCH_SCHEMA:
        return [f"not a {BATCH_SCHEMA} batch.json"]
    if doc.get("package") != package.get("package") or doc.get("package_sha256") != package_sha:
        return ["batch.json is not the batch of this package.json (its package ID or sha256)"]
    seq = doc.get("sequence") if isinstance(doc.get("sequence"), dict) else {}
    err = [] if str(seq.get("uri", "")).startswith("s3://") and seq.get("sequence_id") else ["sequence: uri, id"]
    if not _vec(doc.get("origin_world"), 3) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", str(doc.get("lidar_id"))):
        err.append("origin_world and lidar_id")
    want = {s["sample"]: len(s["frames"]) for s in package["samples"]}
    got = doc.get("samples") if isinstance(doc.get("samples"), list) else []
    if {s.get("sample") for s in got if isinstance(s, dict)} != set(want):
        return err + ["samples: the package's samples"]
    for s in got:
        frames = s.get("frames") if isinstance(s.get("frames"), list) else []
        ok = len(frames) == want[s["sample"]] and all(
            isinstance(f, dict)
            and f.get("index") == i
            and isinstance(f.get("timestamp_us"), int)
            and isinstance(f.get("T_world_rig"), list)
            and len(f["T_world_rig"]) == 4
            and all(_vec(r, 4) for r in f["T_world_rig"])
            for i, f in enumerate(frames)
        )
        if not ok:
            err.append(f"sample {s['sample']}: one frame per package frame, with timestamp_us and T_world_rig")
    return err


def exchange_errors(doc, package: dict) -> list[str]:
    """The reasons that an exchange file breaks its format or does not fit package (its ID, samples and frames)."""
    if not isinstance(doc, dict) or doc.get("schema") != EXCHANGE_SCHEMA:
        return [f"not a {EXCHANGE_SCHEMA} file"]
    if doc.get("package") != package.get("package"):
        return [f"the labels are of package {str(doc.get('package'))[:40]!r}, not {package.get('package')}"]
    tool = doc.get("tool")
    if not (
        isinstance(tool, dict)
        and all(isinstance(tool.get(k), str) and len(tool[k]) <= TOOL_TEXT_MAX for k in ("name", "release"))
    ):
        return [f"tool: a name and a release, each text of at most {TOOL_TEXT_MAX} characters"]
    frames = {s["sample"]: len(s["frames"]) for s in package["samples"]}
    err, seen = [], set()
    for s in doc.get("samples") if isinstance(doc.get("samples"), list) else [None]:
        sid = s.get("sample") if isinstance(s, dict) else None
        if sid not in frames or sid in seen:
            err.append(f"sample {str(sid)[:40]!r}: not a sample of the package, or twice")
            continue
        seen.add(sid)
        if s.get("status") not in STATUSES:
            err.append(f"sample {sid}: status one of {', '.join(STATUSES)}")
        fr = s.get("frames") if isinstance(s.get("frames"), list) else None
        idx = [f.get("index") if isinstance(f, dict) else None for f in fr or []]
        if (
            fr is None
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in idx)
            or len(set(idx)) != len(idx)
            or not set(idx) <= set(range(frames[sid]))
        ):
            err.append(f"sample {sid}: frames with distinct indexes of the package's {frames[sid]} frames")
            continue
        for f in fr:
            for b in f.get("boxes") if isinstance(f.get("boxes"), list) else [None]:
                ok = (
                    isinstance(b, dict)
                    and TRACK.fullmatch(str(b.get("track")))
                    and isinstance(b.get("class"), str)
                    and _vec(b.get("center"), 3)
                    and _vec(b.get("size"), 3)
                    and all(0 < x <= BOX_EDGE_MAX_M for x in b["size"])
                    and _num(b.get("yaw"))
                    and isinstance(b.get("keyframe", True), bool)
                )
                if not ok:
                    err.append(
                        f"sample {sid} frame {f['index']}: a box needs track, class, center, a size of 0 to "
                        f"{BOX_EDGE_MAX_M:g} m, yaw"
                    )
                    break
        if len(err) >= 20:
            break
    return err


def load_package(root: Path) -> tuple[dict, dict, str]:
    """(package.json, batch.json, package.json's sha256) of a downloaded folder, each file checked against its sha256.
    Refused with the reasons."""
    root = Path(root)
    pkg_path = root / PACKAGE_DIR / PACKAGE_JSON
    package = read_json(pkg_path)
    errors = package_errors(package)
    if errors:
        raise Refused(*errors)
    sha = file_sha256(pkg_path)
    batch = read_json(root / BATCH_JSON)
    errors = batch_errors(batch, package, sha)
    for rel, want in sorted(package["files"].items()):
        path = root / PACKAGE_DIR / rel
        if path.is_symlink() or not path.is_file() or file_sha256(path) != want:
            errors.append(f"{rel}: missing or not its sha256")
            if len(errors) >= 20:
                break
    if errors:
        raise Refused(*errors)
    return package, batch, sha
