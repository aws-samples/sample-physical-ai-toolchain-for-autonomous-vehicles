#!/usr/bin/env python3
"""The import adapter of the Argoverse 2 Sensor Dataset: source argoverse2, form frames, origin fetched.

A scene is one log. The provider blurs faces and plates, so the source is pii redacted. Frame times give no date: the
time base is unknown. The index pins each log's manifest sha256: the bucket keeps no versions, so an upstream change
refuses the log. Standard library at import: bin/ loads it with python3 -I (docs/design/datasets.md D2, D3, D11).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dataset_adapters as A

BUCKET, REGION = "argoverse", "us-east-1"
PREFIX = "datasets/av2/sensor/"
UPSTREAM = f"s3://{BUCKET}/{PREFIX}"
SPLITS = ("train", "val", "test")
# The provider's camera folders: NCore's converter keeps them as camera IDs. The front camera first
CAMERAS = (
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
    "stereo_front_left",
    "stereo_front_right",
)
LIDARS = ("up_lidar", "down_lidar")  # the two lidars of each sweep (egovehicle_SE3_sensor.feather)
SWEEPS = "lidar"  # the sensor ID of the sweeps in the log checks
CAMERA_HZ, LIDAR_HZ = 20.0, 10.0
MANIFEST_SCHEMA = 1
READERS = 16
KEYS_MAX = 20_000  # keys of one log (about 3,000)
FEATHER_MAX = 64 << 20  # bytes of one Feather file (a sweep is about 1 MB)
SIZE_MAX = 8192  # pixels of a side in intrinsics.feather
_LOG = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_JPEG = b"\xff\xd8\xff"
# The user guide's layout: the manifest takes only these paths, so a key can name no other path
LAYOUT = re.compile(
    r"(?:annotations|city_SE3_egovehicle)\.feather"
    r"|calibration/(?:egovehicle_SE3_sensor|intrinsics)\.feather"
    r"|map/(?P<map>[0-9A-Za-z][0-9A-Za-z_.=-]{0,159}\.(?:json|npy))"
    r"|sensors/lidar/(?P<sweep>[0-9]{1,20})\.feather"
    rf"|sensors/cameras/(?P<camera>{'|'.join(CAMERAS)})/(?P<frame>[0-9]{{1,20}})\.jpg"
)
# The columns that the import reads (the user guide's examples)
POSES = ("timestamp_ns", "qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m")
EXTRINSICS = ("sensor_name", "qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m")
INTRINSICS = ("sensor_name", "fx_px", "fy_px", "cx_px", "cy_px", "height_px", "width_px")
TRACKS = ("timestamp_ns", "track_uuid")
SWEEP = ("x", "y", "z")
NCORE_MODIFICATION = (
    "converted to NCore V4 by NVIDIA NCore's Argoverse 2 converter: the nine cameras' JPEG frames, the sweeps split "
    "into up_lidar and down_lidar with a lidar model of each, the ego poses and the cuboids; an ego box from the "
    "vehicle's public specifications (vehicle-bbox)"
)
# pins/datasets/<INDEX>: log ID -> {split, manifest_sha256}
INDEX = "argoverse2.json"
INDEX_PIN = "ARGOVERSE2_INDEX_SHA256"
INDEX_COMMENT = (
    "The release index of pai data import argoverse2: every log of the Argoverse 2 Sensor Dataset "
    "(s3://argoverse/datasets/av2/sensor/<split>/) with its split and the sha256 of its manifest "
    "(containers/dataset_import/adapter_argoverse2.py manifest_of). Written by `python3 "
    "containers/dataset_import/adapter_argoverse2.py index` (a read of the public bucket): never edit it by hand. Its "
    "sha256 is the pin ARGOVERSE2_INDEX_SHA256 (stacks/pins.py)"
)
ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent.parent


def log_prefix(log: str, split: str) -> str:
    """The key prefix of one log. ValueError for another log ID or split."""
    if not (isinstance(log, str) and _LOG.fullmatch(log)) or split not in SPLITS:
        raise ValueError("not an Argoverse 2 log ID (a UUID in lower case) of a split train, val or test")
    return f"{PREFIX}{split}/{log}/"


# --- the manifest of a log -----------------------------------------------------------------------------------------
def manifest_of(log: str, split: str, listed) -> dict:
    """The manifest of a log from its listing: the {key, size, etag} of its LAYOUT keys, sorted by key."""
    prefix = log_prefix(log, split)
    files = sorted(
        (
            {"key": e["key"], "size": int(e["size"]), "etag": str(e["etag"]).strip('"')}
            for e in listed
            if str(e["key"]).startswith(prefix) and LAYOUT.fullmatch(str(e["key"])[len(prefix) :])
        ),
        key=lambda e: e["key"],
    )
    return {"schema_version": MANIFEST_SCHEMA, "upstream": UPSTREAM, "scene": log, "split": split, "files": files}


def listing(s3, log: str, split: str) -> list:
    """[{key, size, etag}] under one log's prefix, every page. ValueError over KEYS_MAX keys."""
    kw, out = {"Bucket": BUCKET, "Prefix": log_prefix(log, split)}, []
    while True:
        r = s3.list_objects_v2(**kw)
        out += [{"key": o["Key"], "size": o["Size"], "etag": o["ETag"]} for o in r.get("Contents") or ()]
        if len(out) > KEYS_MAX:
            raise ValueError(f"{log}: more than {KEYS_MAX} keys")
        if not r.get("IsTruncated"):
            return out
        kw["ContinuationToken"] = r["NextContinuationToken"]


def manifest(s3, log: str, split: str) -> dict:
    return manifest_of(log, split, listing(s3, log, split))


def canonical(doc: dict) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


def manifest_sha256(doc: dict) -> str:
    return hashlib.sha256(canonical(doc)).hexdigest()


def _needed(rel: str, cameras: list, ncore: bool) -> bool:
    """Whether the import reads the file: every file with --ncore, else no sweep and only the plan's cameras."""
    m = LAYOUT.fullmatch(rel)
    return bool(m) and (ncore or (not m["sweep"] and (not m["camera"] or m["camera"] in cameras)))


def _stamps(doc: dict, prefix: str) -> dict:
    """{camera or SWEEPS: [the frame times in ns, in order]} of a manifest."""
    out: dict = {}
    for e in doc["files"]:
        m = LAYOUT.fullmatch(e["key"][len(prefix) :])
        if m and (m["camera"] or m["sweep"]):
            out.setdefault(m["camera"] or SWEEPS, []).append(int(m["frame"] or m["sweep"]))
    return {k: sorted(v) for k, v in out.items()}


# --- the reads of the files (pyarrow, PIL and numpy inside the functions) ---------------------------------------------
def table(path, columns: tuple) -> dict:
    """{column: numpy array} of the named columns of a Feather file. ValueError over FEATHER_MAX, or for a file that
    is not Feather with these columns."""
    import pyarrow as pa
    import pyarrow.feather as feather

    p = Path(path)
    if not p.is_file() or p.stat().st_size > FEATHER_MAX:
        raise ValueError(f"{p.name}: not a file of at most {FEATHER_MAX} bytes")
    try:
        t = feather.read_table(str(p), columns=list(columns), memory_map=False)
        return {c: t.column(c).to_numpy(zero_copy_only=False) for c in columns}
    except (pa.ArrowException, OSError, KeyError, ValueError, TypeError, IndexError):
        raise ValueError(f"{p.name}: not a Feather file with the columns {', '.join(columns)}") from None


def _numbers(cols: dict, names: tuple, what: str):
    """The columns names as one float64 array (N, len(names)). ValueError for a value that is not finite."""
    import numpy as np

    try:
        a = np.stack([np.asarray(cols[n], np.float64) for n in names], axis=1)
    except (TypeError, ValueError):
        a = None
    if a is None or not np.isfinite(a).all():
        raise ValueError(f"{what}: {', '.join(names)} are not finite numbers")
    return a


def _times(cols: dict, what: str):
    """timestamp_ns as int64. ValueError unless whole numbers: a null makes pyarrow give floats, which cast to a
    wrong time."""
    import numpy as np

    t = np.asarray(cols["timestamp_ns"])
    if t.dtype.kind not in "iu":
        raise ValueError(f"{what}: timestamp_ns is not whole nanoseconds")
    return t.astype(np.int64)


def rotation(q) -> list:
    """The 3 x 3 rotation of a unit quaternion (w, x, y, z), normalised."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not n:
        raise ValueError("a quaternion of length 0")
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _pose_rows(path) -> tuple:
    """(t_us (N,), the POSES[1:] rows (N, 7)) of city_SE3_egovehicle.feather as NCore's converter keeps them: sorted,
    the first pose of each microsecond (poses can be nanoseconds apart)."""
    import numpy as np

    cols = table(path, POSES)
    a = _numbers(cols, POSES[1:], "city_SE3_egovehicle.feather")
    t = _times(cols, "city_SE3_egovehicle.feather")
    order = np.argsort(t, kind="stable")
    t, a = t[order] // 1000, a[order]
    keep = np.r_[True, np.diff(t) > 0] if len(t) else np.zeros(0, bool)
    return t[keep], a[keep]


def poses(path) -> tuple:
    """(t_us (N,), xyz (N, 3)) of the ego poses (_pose_rows), in the city frame."""
    t, a = _pose_rows(path)
    return t, a[:, 4:7]


def extrinsics(path) -> dict:
    """{sensor: its 4 x 4 pose in the egovehicle frame (sensor -> egovehicle)} of egovehicle_SE3_sensor.feather."""
    import numpy as np

    cols = table(path, EXTRINSICS)
    a = _numbers(cols, EXTRINSICS[1:], "egovehicle_SE3_sensor.feather")
    out = {}
    for name, row in zip(cols["sensor_name"], a):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rotation(row[:4]), row[4:7]
        out[str(name)] = T
    return out


def intrinsics(path) -> dict:
    """{camera: {fx, fy, cx, cy, width, height}}. ValueError unless the size is whole pixels up to SIZE_MAX."""
    cols = table(path, INTRINSICS)
    a = _numbers(cols, INTRINSICS[1:], "intrinsics.feather")
    out = {}
    for name, (fx, fy, cx, cy, h, w) in zip(cols["sensor_name"], a):
        if not (w == int(w) and h == int(h) and 0 < w <= SIZE_MAX and 0 < h <= SIZE_MAX and fx > 0 and fy > 0):
            raise ValueError(f"intrinsics.feather: {str(name)[:40]} has no camera of whole pixels")
        out[str(name)] = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": int(w), "height": int(h)}
    return out


def jpeg_check(path, size: tuple) -> None:
    """ValueError unless the file is an 8-bit RGB JPEG of size (width, height) (its magic, then PIL)."""
    from PIL import Image

    with open(path, "rb") as f:
        if f.read(3) != _JPEG:
            raise ValueError("not a JPEG")
    try:
        with Image.open(path, formats=["JPEG"]) as im:
            got = (im.format, im.mode, im.size)
    except Exception:  # noqa: BLE001  PIL raises OSError and others for a file that is no JPEG
        raise ValueError("not a JPEG that PIL reads") from None
    if got != ("JPEG", "RGB", tuple(size)):
        raise ValueError(f"{got[1]} {got[2][0]} x {got[2][1]}, not RGB {size[0]} x {size[1]}")


# --- the map.xodr of a log (docs/design/datasets.md D11, D15) ---------------------------------------------------------
MAP_ARCHIVE = re.compile(r"log_map_archive_[0-9A-Za-z_.=-]{1,160}\.json")  # the vector map of map/
MAP_MAX = 16 << 20  # bytes of a log's vector map (about 200 KB)
LANE_STEP_M = 1.0  # the boundary sample spacing for a lane's centre and width
LANE_POINTS_MAX = 5000  # samples of one lane (a lane segment is tens of metres)
WIDTH_M = (1.0, 6.0)  # a lane width is clamped to this range
LANE_TYPES = {"VEHICLE": "driving", "BIKE": "biking", "BUS": "bus"}  # lane_type -> the OpenDRIVE lane type
MAP_USER_DATA = "physical-ai:argoverse2_map"
MAP_MODIFICATION = (
    "the lane segments of the log's vector map converted to OpenDRIVE (map.xodr): each lane's centre and width from its "
    "two boundaries, in the frame of the log's first ego pose, the lanes at the height of the egovehicle origin"
)


def _xyz(points, what: str) -> list:
    """[(x, y, z)] of a vector-map polyline. ValueError under two points or for a point that is not finite."""
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError(f"{what}: not a polyline of two or more points")
    out = []
    for p in points:
        try:
            v = tuple(float(p[k]) for k in "xyz")
        except (TypeError, KeyError, ValueError):
            v = None
        if v is None or not all(map(math.isfinite, v)):
            raise ValueError(f"{what}: a point without the finite numbers x, y and z")
        out.append(v)
    return out


def vector_map(data: bytes) -> dict:
    """The parts of log_map_archive_*.json (city frame) that the conversion reads: {"lanes": {lane ID: {"left",
    "right", "succ", "pred", "type", "intersection"}}, "pedestrian_crossings": n, "drivable_areas": n}."""
    if len(data) > MAP_MAX:
        raise ValueError(f"the vector map is more than {MAP_MAX} bytes")

    def constant(name):
        raise ValueError(f"the vector map holds {name[:10]}")

    try:
        doc = json.loads(data.decode("utf-8"), parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("the vector map is not JSON") from None
    segments = doc.get("lane_segments") if isinstance(doc, dict) else None
    if not isinstance(segments, dict):
        raise ValueError("the vector map has no lane_segments")
    lanes = {}
    for key, s in segments.items():
        try:
            lid = int(s["id"])
            links = [[int(v) for v in s[k]] for k in ("successors", "predecessors")]
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"lane segment {str(key)[:20]}: no id, successors and predecessors of lane IDs") from None
        kind = s.get("lane_type")
        lanes[lid] = {
            "left": _xyz(s.get("left_lane_boundary"), f"lane segment {lid}: left_lane_boundary"),
            "right": _xyz(s.get("right_lane_boundary"), f"lane segment {lid}: right_lane_boundary"),
            "succ": links[0],
            "pred": links[1],
            "type": kind if isinstance(kind, str) and kind in LANE_TYPES else "other",
            "intersection": s.get("is_intersection") is True,
        }
    return {"lanes": lanes, **{k: len(doc.get(k) or ()) for k in ("pedestrian_crossings", "drivable_areas")}}


def scene_poses(path) -> tuple:
    """(T_world_city 4 x 4, the rig poses as rig_trajectories.json) in the world frame of NCore's converter: the log's
    first ego pose, as the converter stores each pose relative to the first."""
    import numpy as np

    t, a = _pose_rows(path)
    if not len(t):
        raise ValueError("city_SE3_egovehicle.feather: no pose")
    T = np.zeros((len(t), 4, 4))
    T[:, 3, 3] = 1.0
    for i, row in enumerate(a):
        T[i, :3, :3], T[i, :3, 3] = rotation(row[:4]), row[4:7]
    inv = np.eye(4)
    inv[:3, :3] = T[0, :3, :3].T
    inv[:3, 3] = -T[0, :3, :3].T @ T[0, :3, 3]
    return inv, {"T_rig_world_timestamps_us": [int(v) for v in t], "T_rig_worlds": (inv @ T).tolist()}


def _length(line: list) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(line, line[1:]))


def _resample(line: list, n: int) -> list:
    """n points along a polyline at equal steps of its plan-view length, both ends included (z interpolated)."""
    d = [0.0]
    for a, b in zip(line, line[1:]):
        d.append(d[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    out, j = [], 0
    for i in range(n):
        s = d[-1] * i / (n - 1)
        while j < len(line) - 2 and d[j + 1] < s:
            j += 1
        span = d[j + 1] - d[j]
        f = 0.0 if span <= 0 else min(1.0, (s - d[j]) / span)
        out.append(tuple(line[j][k] + (line[j + 1][k] - line[j][k]) * f for k in range(3)))
    return out


def lane_centre(left: list, right: list) -> list:
    """[(x, y, z, width)] of a lane: the mean and plan-view distance of its two boundaries, sampled at the same
    fractions of their lengths."""
    n = min(max(2, math.ceil(max(_length(left), _length(right)) / LANE_STEP_M) + 1), LANE_POINTS_MAX)
    out = []
    for a, b in zip(_resample(left, n), _resample(right, n)):
        w = min(max(math.hypot(a[0] - b[0], a[1] - b[1]), WIDTH_M[0]), WIDTH_M[1])
        out.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2, w))
    return out


def opendrive(vmap: dict, T_world_city, rig: dict, native: str, native_sha256: str) -> tuple:
    """(map.xodr text, summary) in the scene frame, or ("", summary) without a lane. Each lane segment is one road.
    The heights move by the median height of the rig above the lanes: the egovehicle origin is above the road, and the
    map contract puts the lanes at the rig height. Only the native file keeps the markings, the neighbours,
    is_intersection, the crossings and the drivable areas (docs/nurec-alpasim-extras.md)."""
    import dataset_maps as MP  # next to this module (the job's /tmp)

    M = [[float(v) for v in r] for r in T_world_city]

    def move(p) -> tuple:
        return tuple(M[k][0] * p[0] + M[k][1] * p[1] + M[k][2] * p[2] + M[k][3] for k in range(3))

    lanes, dense, kept, dropped = {}, {}, {}, 0
    for lid, s in sorted(vmap["lanes"].items()):
        pts = lane_centre([move(p) for p in s["left"]], [move(p) for p in s["right"]])
        line = MP.lane_line(pts)
        if len(line) < 2:
            dropped += 1
            continue
        lanes[lid], dense[lid], kept[lid] = line, pts, s
    types: dict = {}
    for s in kept.values():
        types[s["type"]] = types.get(s["type"], 0) + 1
    summary = {
        "lanes": len(lanes),
        "lanes_dropped": dropped,
        "lane_types": dict(sorted(types.items())),
        "only_in_native": {
            "drivable_areas": vmap["drivable_areas"],
            "intersection_lanes": sum(s["intersection"] for s in kept.values()),
            "pedestrian_crossings": vmap["pedestrian_crossings"],
        },
    }
    if not lanes:
        return "", summary
    positions = [(m[0][3], m[1][3], m[2][3]) for m in rig["T_rig_worlds"]]
    dz = MP.height_shift(dense.values(), positions)
    summary.update(frame="first_ego_pose", height_shift_m=None if dz is None else round(dz, 3))
    edges = {(u, v) for u, s in kept.items() for v in s["succ"]}
    edges |= {(u, v) for v, s in kept.items() for u in s["pred"]}
    roads = [MP.LaneRoad(lid, line, LANE_TYPES.get(kept[lid]["type"], "driving")) for lid, line in lanes.items()]
    user = {
        "tool": "containers/dataset_import/adapter_argoverse2.py",
        "native": native,
        "native_sha256": native_sha256,
        "modification": MAP_MODIFICATION,
        **summary,
    }
    return MP.lane_xodr(roads, edges, MAP_USER_DATA, user, dz or 0.0), summary


# The facts of the user guide only: the rest stays unknown
PROFILE = {
    "cameras": [
        {
            "id": c,
            "lens": "pinhole",
            "width": 1550 if c == "ring_front_center" else 2048,
            "height": 2048 if c == "ring_front_center" else 1550,
            "fps": 20,
            "shutter": "global",
            "readout_us": None,
            "extrinsic": True,
        }
        for c in CAMERAS
    ],
    "camera_coverage": "surround",
    "lidar": {"count": 2, "beams": [32, 32], "rate_hz": 10, "point_times": True, "deskewed": True},
    "radar": {"count": 0},
    "imu": {"present": False},
    "gnss": {"present": False},
    "ego_pose": {"frame": "local"},
    "labels": {
        "boxes_2d": False,
        "cuboids_3d": True,
        "tracks": True,
        "semantic_segmentation": False,
        "panoptic_segmentation": False,
    },
    "actors": {"track_ids_persist": True},
    "map": {"native": True, "format": "dataset_vector", "elements": ["lanes", "road_lines", "crosswalks"]},
    "anonymisation": "blurred_by_provider",
}


class Argoverse2(A.Adapter):
    source, form, origin, upstream = "argoverse2", "frames", "fetched", UPSTREAM
    origin_pins = {"index": INDEX_PIN}
    index = INDEX
    cameras = CAMERAS
    shard_scenes = 1  # --ncore reads about 1.1 to 1.5 GB of a log
    ncore, ncore_pip = True, "ncore-av2"
    modification = "re-encoded from the JPEG frames to MP4 (H.264)"
    profile = PROFILE

    def upstream_client(self):
        """An S3 client of the public bucket that signs nothing (no credentials leave the job)."""
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        return boto3.client(
            "s3",
            region_name=REGION,
            config=Config(signature_version=UNSIGNED, retries={"max_attempts": 5, "mode": "standard"}),
        )

    def scenes(self, pinned) -> tuple:
        return [A.Scene(log) for log in sorted(pinned.index())], []

    def revision(self, origin, scene_ids) -> dict:
        idx = origin.index()
        return {"index": origin.pins["index"], **{s: idx[s]["manifest_sha256"] for s in scene_ids if s in idx}}

    def plan_lines(self, origin, scene_ids: list) -> list:
        idx = origin.index()
        return [
            f"index: pins/datasets/{INDEX}: {len(idx)} logs of train, val and test, each pinned by the sha256 of its "
            f"manifest (the job checks the index beside its pins.env against {INDEX_PIN})",
            "reads: the calibration, poses, annotations and map files of each log and the frames of the cameras "
            "(about 100 MB a camera); with --ncore every file of the log (about 1.1 to 1.5 GB)",
        ]

    def fetch(self, origin, scenes: list, work: Path) -> list:
        import dataset_origin as O

        want = getattr(origin, "want", None) or {}
        cams = [c for c in (want.get("cameras") or CAMERAS) if c in CAMERAS]
        ncore = bool(want.get("ncore"))
        s3, out = self.upstream_client(), []
        index = origin.index()
        for sc in scenes:
            entry = index.get(sc.id)
            if entry is None or entry.get("split") not in SPLITS:
                continue  # not in the index: recorded as not held by the origin
            split = entry["split"]
            d = work / str(len(out))
            log_dir = d / split / sc.id  # the provider's layout <root>/<split>/<log>/, which NCore's converter reads
            log_dir.mkdir(parents=True)
            problem, stamps, maps = "", {}, []
            try:
                prefix = log_prefix(sc.id, split)
                doc = manifest(s3, sc.id, split)
                got = manifest_sha256(doc)
                if got != entry["manifest_sha256"]:
                    raise O.Refused(
                        f"the upstream files are not the ones of the release index (manifest sha256 {got[:12]}, "
                        f"indexed {str(entry['manifest_sha256'])[:12]}): read the change, then write the index again "
                        "(python3 containers/dataset_import/adapter_argoverse2.py index)"
                    )
                take = [e for e in doc["files"] if _needed(e["key"][len(prefix) :], cams, ncore)]

                def get(e) -> None:
                    dest = log_dir / e["key"][len(prefix) :]  # a path of LAYOUT under the log's folder
                    origin.download_etag(f"s3://{BUCKET}/{e['key']}", _body(s3, e), e["etag"], e["size"], dest)

                with ThreadPoolExecutor(READERS) as pool:
                    list(pool.map(get, take))
                stamps = _stamps(doc, prefix)
                rels = [LAYOUT.fullmatch(e["key"][len(prefix) :]) for e in doc["files"]]
                maps = [m["map"] for m in rels if m and m["map"]]
            except (O.Refused, ValueError) as e:
                problem = str(e)[:300]
            frames = [t for c in CAMERAS for t in stamps.get(c, [])[:1]]
            scene = {"problem": problem, "split": split, "base_ns": min(frames) if frames else None}
            (d / "scene.json").write_text(json.dumps({**scene, "stamps": stamps, "maps": maps}))
            out.append(
                A.Fetched(
                    sc,
                    str(d),
                    None,
                    {
                        "dataset": "Argoverse 2 Sensor Dataset",
                        "split": split,
                        "log": sc.id,
                        "anonymisation": "faces and licence plates blurred by the provider (the user guide, Privacy)",
                    },
                )
            )
        return out

    def streams(self, fetched, cameras: list) -> dict:
        scene, log_dir = _scene(fetched)
        if scene["problem"]:
            raise ValueError(scene["problem"])
        sizes = intrinsics(log_dir / "calibration" / "intrinsics.feather")
        out = {}
        for cam in [c for c in cameras if c in CAMERAS and scene["stamps"].get(c)]:
            if cam not in sizes:
                raise ValueError(f"{cam}: not in calibration/intrinsics.feather")
            size, frames = (sizes[cam]["width"], sizes[cam]["height"]), []
            for n, t in enumerate(scene["stamps"][cam]):
                path = log_dir / "sensors" / "cameras" / cam / f"{t}.jpg"
                try:
                    jpeg_check(path, size)
                except (OSError, ValueError) as e:
                    raise ValueError(f"frame {n} of {cam}: {str(e)[:80]}") from None
                frames.append(A.Frame(t - scene["base_ns"], str(path)))
            out[cam] = A.Camera(frames=tuple(frames))
        return out

    def measure(self, fetched) -> dict:
        import numpy as np

        scene, log_dir = _scene(fetched)
        if scene["problem"] or scene["base_ns"] is None:
            return {}
        out: dict = {}
        t, xyz = poses(log_dir / "city_SE3_egovehicle.feather")
        if len(t) > 1:
            base, gaps = scene["base_ns"] / 1e9, np.diff(t) / 1e6
            rate = round(float(1 / np.median(gaps)), 2)
            start, end = round(float(t[0] / 1e6 - base), 3), round(float(t[-1] / 1e6 - base), 3)
            out["ego_pose"] = {
                "rate_hz": rate,
                "start_s": start,
                "end_s": end,
                "largest_gap_s": round(float(gaps.max()), 3),
            }
            out["trajectory"] = {"rate_hz": rate, "horizon_s": round(end - start, 3)}
            out["distance_m"] = round(float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()), 1)
        labels = log_dir / "annotations.feather"
        spans: dict = {}
        # fetch() reads annotations.feather whenever the log's manifest has it: a log without it (the test split) has
        # no cuboids and no tracks, which its drive records, not the source's declared labels
        if labels.is_file():
            cols = table(labels, TRACKS)
            for t_ns, track in zip(_times(cols, "annotations.feather"), cols["track_uuid"]):
                lo, hi = spans.get(track, (t_ns, t_ns))
                spans[track] = (min(lo, t_ns), max(hi, t_ns))
        out["actors"] = {"cuboids": bool(spans), "tracks": len(spans)}
        if spans:
            out["actors"]["median_track_s"] = round(statistics.median((b - a) / 1e9 for a, b in spans.values()), 3)
        return out

    def maps(self, fetched, out_dir: Path):
        """The files of map/ byte for byte, and map.xodr with the rig poses in the first ego pose's frame. A vector map
        that does not convert keeps the native files only."""
        scene, log_dir = _scene(fetched)
        if scene["problem"]:
            raise ValueError(scene["problem"])
        native = tuple((name, str(log_dir / "map" / name)) for name in scene["maps"])
        if not native:
            return None
        archives = [n for n in scene["maps"] if MAP_ARCHIVE.fullmatch(n)]
        xodr, rig, did = "", {}, A.drive_id(self.source, fetched.scene.id)
        try:
            if len(archives) != 1:
                raise ValueError(f"{len(archives)} vector maps log_map_archive_*.json in map/, not one")
            path = log_dir / "map" / archives[0]
            if path.stat().st_size > MAP_MAX:
                raise ValueError(f"the vector map is more than {MAP_MAX} bytes")
            data = path.read_bytes()
            T, rig = scene_poses(log_dir / "city_SE3_egovehicle.feather")
            xodr, _ = opendrive(vector_map(data), T, rig, archives[0], hashlib.sha256(data).hexdigest())
        except ValueError as e:
            print(f"warning: {did}: no map.xodr: the vector map does not convert ({str(e)[:160]})", file=sys.stderr)
        if not xodr:
            return A.SceneMap(native=native)
        (out_dir / "map.xodr").write_text(xodr, encoding="utf-8")
        return A.SceneMap(native=native, xodr=str(out_dir / "map.xodr"), rig=rig)

    def to_ncore(self, fetched, out_dir: Path, meta: dict) -> dict:
        import adapter_argoverse2_ncore as NA  # the job's /tmp

        scene, log_dir = _scene(fetched)
        doc = NA.checks_doc(
            A.drive_id(self.source, fetched.scene.id),
            fetched.scene.id,
            meta.get("run"),
            {**meta.get("licence", {}), "modification": NCORE_MODIFICATION},
        )
        if scene["problem"]:
            return NA.finish(out_dir, doc, [scene["problem"]])
        try:
            # The sequence takes all nine cameras, not only the plan's: each passes the type check
            self.streams(fetched, list(CAMERAS))
            pre = log_checks(log_dir, scene["stamps"])
            doc["recording"], doc["warnings"] = pre["values"], list(pre["warnings"])
            if pre["reasons"]:
                return NA.finish(out_dir, doc, pre["reasons"])
            stamps, left = inside_poses(log_dir, scene["stamps"])
            empty = [s for s, ts in sorted(scene["stamps"].items()) if ts and not stamps[s]]
            if empty:  # no frame of a sensor inside the poses: the converter would write a sequence without it
                return NA.finish(out_dir, doc, [f"frames_outside_poses:{s}:all" for s in empty])
            _set_aside(log_dir, scene["stamps"], stamps)
            left["cuboids"] = _cuboids_inside(log_dir)
        except ValueError as e:
            return NA.finish(out_dir, doc, [str(e)[:200]])
        except OSError as e:  # a failed set-aside: no conversion of a part of the log
            return NA.finish(out_dir, doc, [f"set_aside:{type(e).__name__}"])
        doc["warnings"] += [f"frames_outside_poses:{s}:{n}" for s, n in sorted(left.items()) if n]
        sweeps = stamps.get(SWEEPS, [])
        sensors = {
            "cameras": {c: len(stamps.get(c, [])) for c in CAMERAS},
            "lidars": {lid: len(sweeps) for lid in LIDARS},  # the converter splits each sweep into the two lidars
            "cuboids": (log_dir / "annotations.feather").is_file(),
        }
        got = NA.convert_and_check(Path(fetched.dir), scene["split"], fetched.scene.id, sensors, out_dir, doc)
        if got["verdict"] == "PASS" and len(sweeps) > 1:
            step = statistics.median(b - a for a, b in zip(sweeps, sweeps[1:])) / 1e9
            got["measured"] = {"lidar": {"count": len(LIDARS), "scans": len(sweeps), "rate_hz": round(1 / step, 3)}}
        return got


def _scene(fetched) -> tuple:
    """(scene.json of fetch(), the log's local folder)."""
    scene = json.loads((Path(fetched.dir) / "scene.json").read_text())
    return scene, Path(fetched.dir) / scene["split"] / fetched.scene.id


def _body(s3, entry: dict):
    """GetObject of one manifest entry, IfMatch on its ETag. Refused when the key is gone or holds other bytes."""
    import dataset_origin as O

    try:
        return s3.get_object(Bucket=BUCKET, Key=entry["key"], IfMatch=f'"{entry["etag"]}"')["Body"]
    except Exception as e:  # noqa: BLE001  botocore's error
        code = O.error_code(e)
        if code in ("PreconditionFailed", "412", "NoSuchKey", "404"):
            raise O.Refused(f"s3://{BUCKET}/{entry['key'][:160]}: the pinned file is not there ({code})") from None
        raise


# --- the frames inside the ego poses, before the conversion -----------------------------------------------------------
def _pose_interval(log_dir: Path) -> tuple:
    """(first, last) time of the ego poses in µs, as the converter takes them."""
    t, _ = poses(log_dir / "city_SE3_egovehicle.feather")
    return int(t[0]), int(t[-1])


def _cuboids_inside(log_dir: Path) -> int:
    """Keep only the cuboids inside the ego poses' interval (the converter puts each on the rig pose at its time). The
    provider's file goes to set_aside/. Returns the count left out."""
    import pyarrow as pa
    import pyarrow.feather as feather

    path = log_dir / "annotations.feather"
    if not path.is_file():
        return 0
    lo, hi = _pose_interval(log_dir)
    t_us = _times(table(path, ("timestamp_ns",)), path.name) // 1000
    keep = (t_us >= lo) & (t_us <= hi)
    if keep.all():
        return 0
    whole = feather.read_table(str(path), memory_map=False)
    aside = log_dir.parent.parent / "set_aside"
    aside.mkdir(parents=True, exist_ok=True)
    path.rename(aside / path.name)
    feather.write_feather(whole.filter(pa.array(keep)), str(path))
    return int((~keep).sum())


def inside_poses(log_dir: Path, stamps: dict) -> tuple:
    """(the stamps that NCore's converter can place, {sensor: frames left out}). It places each frame and lidar point
    (sweep time + offset_ns) on the ego pose at its time, so a frame or sweep outside the poses' interval stays out."""
    import numpy as np

    lo, hi = _pose_interval(log_dir)
    kept, left = {}, {}
    for sensor, ts in stamps.items():
        if sensor == SWEEPS:
            keep = []
            for s in ts:
                path = log_dir / "sensors" / "lidar" / f"{s}.feather"
                off = np.asarray(table(path, ("offset_ns",))["offset_ns"])
                if off.dtype.kind not in "iu":
                    raise ValueError(f"{path.name}: offset_ns is not whole nanoseconds")
                # The sweep's own time is its reference pose (the converter's frame start and decompensation)
                ends = (min(s, s + int(off.min())), max(s, s + int(off.max()))) if len(off) else (s, s)  # Python ints
                first, last = ends[0] // 1000, ends[1] // 1000
                if lo <= first and last <= hi:
                    keep.append(s)
        else:
            keep = [s for s in ts if lo <= s // 1000 <= hi]
        kept[sensor] = keep
        if len(keep) < len(ts):
            left[sensor] = len(ts) - len(keep)
    return kept, left


def _set_aside(log_dir: Path, stamps: dict, kept: dict) -> None:
    """Move the frames that inside_poses leaves out to set_aside/: the converter lists the log's folder."""
    aside = log_dir.parent.parent / "set_aside"
    for sensor, ts in stamps.items():
        rel = Path("sensors") / ("lidar" if sensor == SWEEPS else f"cameras/{sensor}")
        ext = "feather" if sensor == SWEEPS else "jpg"
        for s in sorted(set(ts) - set(kept[sensor])):
            src = log_dir / rel / f"{s}.{ext}"
            (aside / rel).mkdir(parents=True, exist_ok=True)
            src.rename(aside / rel / src.name)


# --- the checks of the recording's NCore job on a log, before the conversion ------------------------------------------
def log_checks(log_dir: Path, stamps: dict) -> dict:
    """{"reasons", "warnings", "values"} of the recording's checks (recording_checks.py) on one log. Every camera and
    the sweeps are required. A camera frame that is not optical, or an origin above the ground, is a warning."""
    import numpy as np
    import dataset_ncore  # noqa: F401  puts containers/recording/ (the job's /tmp) on sys.path
    import recording_checks as RC

    series = {s: np.asarray(stamps.get(s, []), np.int64) // 1000 for s in (*CAMERAS, SWEEPS)}
    have = [v for v in series.values() if len(v)]
    span = int(max(v[-1] for v in have) - min(v[0] for v in have)) if have else 0
    findings, values = [], {"sensors": {}, "cameras": {}}
    for sid, ts in series.items():
        rate = LIDAR_HZ if sid == SWEEPS else CAMERA_HZ
        values["sensors"][sid], found = RC.sensor_checks(sid, ts, ts, rate, "log", span, RC.LIMITS["max_gap_s"])
        findings += found
    t, _ = poses(log_dir / "city_SE3_egovehicle.feather")
    gaps = np.diff(t) / 1e6
    values["poses"] = {
        "count": int(len(t)),
        **(
            {"rate_hz": round(float(1 / np.median(gaps)), 3), "max_gap_s": round(float(gaps.max()), 3)}
            if len(t) > 1
            else {}
        ),
    }
    findings += RC.poses_checks("city_SE3_egovehicle", values["poses"], {"T_sensor_rig": np.eye(4).tolist()})
    ext = extrinsics(log_dir / "calibration" / "egovehicle_SE3_sensor.feather")
    intr = intrinsics(log_dir / "calibration" / "intrinsics.feather")
    for cam in CAMERAS:
        values["cameras"][cam], found = RC.camera_frame(
            cam, {"intrinsics": intr.get(cam), "T_sensor_rig": ext.get(cam)}
        )
        findings += found
    # A missing extrinsic is the converter's KeyError: a reason here
    findings += [RC.Finding(f"no_T_sensor_rig:{s}", (s,)) for s in (*CAMERAS, *LIDARS) if s not in ext]
    sweeps = stamps.get(SWEEPS) or []
    first = log_dir / "sensors" / "lidar" / f"{sweeps[0]}.feather" if sweeps else None
    if first is not None and first.is_file():
        values["rig_origin"], found = RC.rig_origin(_numbers(table(first, SWEEP), SWEEP, first.name))
        findings += found
    rig = {"sensors": {s: {"required": True} for s in (*CAMERAS, SWEEPS, *LIDARS)}}
    verdict, reasons, warnings = RC.verdict(findings, rig)
    _, blockers = RC.ncore_readiness(verdict, findings)
    return {"reasons": reasons + [b for b in blockers if b not in reasons], "warnings": warnings, "values": values}


ADAPTER = Argoverse2()


# --- the index helper -----------------------------------------------------------------------------------------------
def release_logs(s3) -> dict:
    """{log ID: split} of every split. ValueError for a folder that is not a log ID, or a log in two splits."""
    out: dict = {}
    for split in SPLITS:
        kw = {"Bucket": BUCKET, "Prefix": f"{PREFIX}{split}/", "Delimiter": "/"}
        while True:
            r = s3.list_objects_v2(**kw)
            for c in r.get("CommonPrefixes") or ():
                log = str(c["Prefix"])[len(kw["Prefix"]) :].rstrip("/")
                if not _LOG.fullmatch(log):
                    raise ValueError(f"{PREFIX}{split}/{log[:60]}: not a log ID")
                if log in out:
                    raise ValueError(f"{log}: in the splits {out[log]} and {split}")
                out[log] = split
            if not r.get("IsTruncated"):
                break
            kw["ContinuationToken"] = r["NextContinuationToken"]
    return out


def index_text(entries: dict) -> str:
    """The index file: one log a line, sorted, so that its diff names each changed log."""
    rows = [f"    {json.dumps(log)}: {json.dumps(entries[log], sort_keys=True)}" for log in sorted(entries)]
    return "{\n" + f'  "_comment": {json.dumps(INDEX_COMMENT)},\n  "scenes": {{\n' + ",\n".join(rows) + "\n  }\n}\n"


def main(argv=None, s3=None, out=None) -> int:
    ap = argparse.ArgumentParser(
        description=f"the release index of the Argoverse 2 Sensor Dataset (a read of s3://argoverse), written to "
        f"pins/datasets/{INDEX}: no other file goes into pins/datasets/ (stacks/pins.py takes each *.json there as a "
        "release index)"
    )
    ap.add_argument("command", choices=["index"])
    ap.add_argument(
        "--out",
        help=f"a copy to write outside pins/datasets/ (default: pins/datasets/{INDEX}, the index itself)",
    )
    args = ap.parse_args(argv)
    path = Path(args.out or out or ROOT / "pins" / "datasets" / INDEX)
    s3 = s3 or ADAPTER.upstream_client()
    logs = release_logs(s3)
    if not logs:
        print(f"ERROR: no log under {UPSTREAM}", file=sys.stderr)
        return 1

    def one(log: str) -> tuple:
        return log, {"manifest_sha256": manifest_sha256(manifest(s3, log, logs[log])), "split": logs[log]}

    with ThreadPoolExecutor(READERS) as pool:
        entries = dict(pool.map(one, sorted(logs)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(index_text(entries), encoding="utf-8")
    for split in SPLITS:
        print(f"# {split}: {sum(1 for v in logs.values() if v == split)} logs", file=sys.stderr)
    print(f"wrote {path} ({len(entries)} logs)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
