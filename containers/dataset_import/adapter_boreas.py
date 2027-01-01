#!/usr/bin/env python3
"""The import adapter of the Boreas dataset: source boreas, form frames, origin fetched.

A scene is a WINDOW_S window of a sequence's PNG frames: video.mp4 is a time-lapse with no frame times. The provider's
blur misses some plates, so the source is pii unredacted (the raw/ route). The release is the bucket's versions at
BOREAS_AS_OF: a version never changes. Standard library at import, for python3 -I (docs/design/datasets.md D2, D3).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import importlib.util
import json
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":  # the helpers under python3 -I: the modules next to this one are not on sys.path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset_adapters as A  # noqa: E402

BUCKET, REGION = "boreas", "us-west-2"
UPSTREAM = f"s3://{BUCKET}/"
CAMERA = "camera_front"
SIZE = (2448, 2048)
WINDOW_S = 20  # a scene: 20 s of frames (about 0.7 GB of PNGs)
DUP_US = 10_000  # a frame this close after the one before it is a near-duplicate
LIDAR_MARGIN_US = 100_000  # a scan's time is its middle: the scans that overlap the window
FRAME_US = 100_000  # one camera frame interval (about 10 Hz): a sequence ends this long after its last frame
# The QC rule that the video must pass (containers/quality_check/qc.py: a test compares them)
QC_FRAMES, QC_GAP_FACTOR = 60, 3.0
CALIB = ("P_camera.txt", "T_applanix_lidar.txt", "T_camera_lidar.txt")
POSES = ("camera_exposure.csv", "gps_post_process.csv")
READERS = 16
INDEX_READERS = 8  # the sequences that the index helper lists at once (each about 10k camera and 10k lidar keys)
MANIFEST_SCHEMA = 1
# NCore (--ncore)
LIDAR = "lidar_top"
HOOD_ROW = 1600  # the ego hood fills the rows from about 1620 (at the centre) to the bottom of every frame
MIN_RANGE_M = 2.5  # lidar returns this close come from the car itself
SCAN_HALF_S = 0.06  # t of a scan's points: within half a turn (0.05 s at 10 Hz) of its time
RIG_HEIGHT_M = (1.0, 3.0)  # a measured Applanix height over the ground outside this range is not used
HEIGHT_SCANS = 5  # the lidar scans, spread over the window, that measure that height
MODEL_SCANS = 20  # the lidar scans, spread over the window, that measure the lidar model
MODEL_FIT_DEG = 0.3  # a laser's points lie within this of its row's elevation (a laser fires at one elevation)
MODEL_MIN_FIT = 0.8  # the share of the points that must: else not one spinning lidar in its own frame
MODEL_SAME_ROW_DEG = 0.02  # lasers whose elevations differ by less are one row (the Alpha Prime's are 0.1 apart)
MODEL_ROWS = (8, 128)  # the lasers that a scan of the Alpha Prime (128) can show
LIDAR_COLUMNS = 1800  # 0.2 deg, the documented horizontal resolution of the Alpha Prime at 10 Hz
CALIB_MAX = 4096
R_RIG_APPLANIX = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))  # Applanix (x right, y forward) -> rig (FLU)
POSES_HEADER = (
    "GPSTime",
    "easting",
    "northing",
    "altitude",
    "vel_east",
    "vel_north",
    "vel_up",
    "roll",
    "pitch",
    "heading",
    "angvel_z",
    "angvel_y",
    "angvel_x",
    "accelz",
    "accely",
    "accelx",
    "latitude",
    "longitude",
)
NCORE_MODIFICATION = (
    f"converted to NCore V4: the front camera's frames above the ego hood (row {HOOD_ROW}) as JPEG, "
    "the lidar scans as rays without the returns of the car, the rig origin moved from the Applanix "
    "origin to the ground below it"
)
SCENE_ID = re.compile(r"(20[0-9]{2}-[0-9]{2}-[0-9]{2}-[0-9]{2}-[0-9]{2})-t([0-9]{4})")
_SEQUENCE = re.compile(r"boreas-(20[0-9]{2}-[0-9]{2}-[0-9]{2}-[0-9]{2}-[0-9]{2})/")  # a sequence's prefix
_STAMP = re.compile(r"([0-9]{16})\.(png|bin)")
_PNG = b"\x89PNG\r\n\x1a\n"
AS_OF_PIN = "BOREAS_AS_OF"
# pins/datasets/<INDEX>: <YYYY-MM-DD-HH-MM> -> {manifest_sha256, first_camera_us, last_camera_us}
INDEX = "boreas.json"
INDEX_PIN = "BOREAS_INDEX_SHA256"
INDEX_COMMENT = (
    "The release index of pai data import boreas: every sequence boreas-<YYYY-MM-DD-HH-MM> of s3://boreas with camera "
    "frames as of BOREAS_AS_OF, with the sha256 of its manifest (containers/dataset_import/adapter_boreas.py "
    "sequence_manifest) and the UTC microseconds of its first and last camera frame. Written from the output of "
    "`python3 -I containers/dataset_import/adapter_boreas.py index` (a read of the public bucket): never edit it by "
    "hand. Its sha256 is the pin BOREAS_INDEX_SHA256 (stacks/pins.py)"
)
# Example windows: --limit and the docs take them. Not an allowlist: --scenes takes any window of the form. The
# conditions come from one frame of each sequence. Check them before you show them
EXAMPLES = (
    "2021-09-02-11-42-t0460",  # summer sun, suburban, 11-13 m/s
    "2021-01-26-11-22-t0460",  # falling snow, a snow-covered road
    "2021-04-29-15-55-t0230",  # rain on the lens
    "2021-09-14-20-00-t0170",  # night
    "2025-08-06-06-33-t0845",  # Road Trip: downtown at dawn, a cyclist
    "2024-12-04-14-28-t0085",  # Road Trip: a tunnel, 19-26 m/s
)


def sequence_of(scene: str) -> tuple:
    """(the sequence's prefix name, the window's start in s) of a scene ID. ValueError for another ID."""
    m = SCENE_ID.fullmatch(scene) if isinstance(scene, str) else None
    if not m:
        raise ValueError("not a Boreas scene ID (<YYYY-MM-DD-HH-MM>-t<start s, 4 digits>)")
    return f"boreas-{m[1]}", int(m[2])


# --- the manifests of a sequence and of a scene ----------------------------------------------------------------------
def _time(v) -> datetime.datetime:
    if isinstance(v, datetime.datetime):
        return v if v.tzinfo else v.replace(tzinfo=datetime.timezone.utc)
    return datetime.datetime.fromisoformat(str(v).replace("Z", "+00:00"))


def _pages(s3, kw: dict):
    """Each page of a ListObjectVersions call (the next one from the key and version ID markers)."""
    kw = dict(kw)
    while True:
        r = s3.list_object_versions(**kw)
        yield r
        if not r.get("IsTruncated"):
            return
        kw["KeyMarker"] = r["NextKeyMarker"]
        kw.pop("VersionIdMarker", None)
        if r.get("NextVersionIdMarker"):
            kw["VersionIdMarker"] = r["NextVersionIdMarker"]


def versions(s3, prefix: str, as_of, folder: bool = False) -> dict:
    """{key: {key, size, etag, version_id}} under prefix (folder: directly under it), each its newest version at or
    before as_of. A key whose newest such entry is a delete marker is left out."""
    cut, best = _time(as_of), {}
    for r in _pages(s3, {"Bucket": BUCKET, "Prefix": prefix, **({"Delimiter": "/"} if folder else {})}):
        entries = [(v, False) for v in r.get("Versions") or ()] + [(d, True) for d in r.get("DeleteMarkers") or ()]
        for e, gone in entries:
            key, at = e["Key"], _time(e["LastModified"])
            if at <= cut and (key not in best or at > best[key][0]):
                best[key] = (
                    at,
                    None
                    if gone
                    else {
                        "key": key,
                        "size": int(e["Size"]),
                        "etag": str(e["ETag"]).strip('"'),
                        "version_id": e["VersionId"],
                    },
                )
    return {k: v for k, (_, v) in best.items() if v is not None}


def _stamp(name: str, ext: str):
    """The UTC microseconds of a file name <16 digits>.<ext>, or None for another name."""
    m = _STAMP.fullmatch(name)
    return int(m[1]) if m and m[2] == ext else None


# The files of a sequence's manifest: folder -> whether a file name directly under it is one
_TAKE = {
    "camera": lambda name: _stamp(name, "png") is not None,
    "lidar": lambda name: _stamp(name, "bin") is not None,
    "calib": CALIB.__contains__,
    "applanix": POSES.__contains__,
}


def sequence_manifest(s3, seq: str, as_of) -> dict:
    """The manifest of sequence boreas-<YYYY-MM-DD-HH-MM>: its _TAKE files at their versions as of as_of."""
    files = []
    for folder, take in _TAKE.items():
        base = f"{seq}/{folder}/"
        files += [e for k, e in versions(s3, base, as_of, folder=True).items() if take(k[len(base) :])]
    files.sort(key=lambda e: e["key"])
    return {"schema_version": MANIFEST_SCHEMA, "upstream": UPSTREAM, "sequence": seq, "files": files}


def frame_span(doc: dict) -> tuple:
    """(first, last) UTC microseconds of the camera frames of a sequence's manifest. ValueError without a frame."""
    stamps = [t for t in (camera_time_us(e["key"]) for e in doc["files"]) if t is not None]
    if not stamps:
        raise ValueError(f"{doc['sequence']}: no camera frame in the release")
    return min(stamps), max(stamps)


def whole(start_s: int, first_us: int, last_us: int) -> bool:
    """Whether the window from start_s seconds after a sequence's first camera frame ends at most FRAME_US after its
    last one."""
    return (start_s + WINDOW_S) * 1_000_000 <= last_us - first_us + FRAME_US


def window_manifest(seq_doc: dict, scene: str) -> dict:
    """A scene's slice of its sequence's manifest: the window's frames and the scans that overlap it. ValueError for a
    window that the sequence does not hold whole or with no frame."""
    seq, start = sequence_of(scene)
    first, last = frame_span(seq_doc)
    if not whole(start, first, last):
        raise ValueError(f"{scene}: the window ends after the sequence's last camera frame")
    lo, hi = first + start * 1_000_000, first + (start + WINDOW_S) * 1_000_000
    a, b = lo - LIDAR_MARGIN_US, hi + LIDAR_MARGIN_US

    def inside(e) -> bool:
        folder, _, name = e["key"][len(seq) + 1 :].partition("/")
        if folder == "camera":
            return lo <= _stamp(name, "png") < hi
        if folder == "lidar":
            return a <= _stamp(name, "bin") < b
        return True  # the named calib/ and applanix/ files

    files = [e for e in seq_doc["files"] if inside(e)]
    if not any(camera_time_us(e["key"]) is not None for e in files):
        raise ValueError(f"{scene}: no camera frame in the window (a gap in the sequence)")
    return {"schema_version": MANIFEST_SCHEMA, "upstream": UPSTREAM, "scene": scene, "files": files}


def checked_manifest(s3, index: dict, seq: str, as_of) -> dict:
    """The sequence's manifest as of as_of. Refused when the index does not hold the sequence, or the manifest is not
    its entry's (for example a version that the bucket owner deleted)."""
    import dataset_origin as O

    entry = index.get(seq.removeprefix("boreas-"))
    if not isinstance(entry, dict):
        raise O.Refused(f"{seq}: not in the release index {INDEX} (no camera frame as of {AS_OF_PIN})")
    doc = sequence_manifest(s3, seq, as_of)
    got = manifest_sha256(doc)
    if got != entry.get("manifest_sha256"):
        raise O.Refused(
            f"{seq}: the upstream files as of {str(as_of)[:32]} are not the ones of the release index (manifest "
            f"sha256 {got[:12]}, indexed {str(entry.get('manifest_sha256'))[:12]}): read the change, then write the "
            "index again (python3 -I containers/dataset_import/adapter_boreas.py index)"
        )
    return doc


def index_problem(index: dict, scene: str) -> str:
    """Why the release index does not hold a scene's window whole, or "" when it does."""
    try:
        seq, start = sequence_of(scene)
    except ValueError as e:
        return str(e)
    entry = index.get(seq.removeprefix("boreas-"))
    if not isinstance(entry, dict):
        return f"{seq}: not in the release index pins/datasets/{INDEX} (no camera frame as of {AS_OF_PIN})"
    first, last = int(entry["first_camera_us"]), int(entry["last_camera_us"])
    if not whole(start, first, last):
        held = (last - first + FRAME_US) // 1_000_000
        return f"{scene}: the window ends after the sequence's last camera frame (the sequence holds {held} s)"
    return ""


def canonical(doc: dict) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


def manifest_sha256(doc: dict) -> str:
    return hashlib.sha256(canonical(doc)).hexdigest()


def camera_time_us(key: str):
    """The UTC microseconds of a camera/ key of the manifest, or None for another key."""
    seq, _, rest = key.partition("/camera/")
    m = _STAMP.fullmatch(rest) if seq.startswith("boreas-") else None
    return int(m[1]) if m and m[2] == "png" else None


# --- the frames ----------------------------------------------------------------------------------------------------
def png_check(path) -> None:
    """ValueError unless the file is an 8-bit RGB PNG without interlace of SIZE (its IHDR, then PIL)."""
    with open(path, "rb") as f:
        head = f.read(33)
    if len(head) < 33 or head[:8] != _PNG or head[12:16] != b"IHDR":
        raise ValueError("not a PNG")
    width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", head[16:29])
    if (depth, colour, interlace) != (8, 2, 0):
        raise ValueError(f"not an 8-bit RGB PNG without interlace (depth {depth}, colour type {colour})")
    if (width, height) != SIZE:
        raise ValueError(f"{width} x {height}, not {SIZE[0]} x {SIZE[1]}")
    from PIL import Image

    try:
        with Image.open(path, formats=["PNG"]) as im:
            ok = (im.format, im.mode, im.size) == ("PNG", "RGB", SIZE)
    except Exception:  # noqa: BLE001  PIL raises OSError and others for a file that is no PNG
        ok = False
    if not ok:
        raise ValueError("not a PNG that PIL reads as RGB")


def frames_of(stamps: list, t0_us: int) -> list:
    """[(index, t_ns after t0_us)] of the frames to keep: a frame within DUP_US of the one before is dropped.
    ValueError for a gap that QC would refuse."""
    kept: list = []
    for i, t in enumerate(stamps):
        if not kept or t - stamps[kept[-1]] >= DUP_US:
            kept.append(i)
    ts = [stamps[i] for i in kept]
    if len(ts) > 1:
        mean = (ts[-1] - ts[0]) / (len(ts) - 1)
        for n, (a, b) in enumerate(zip(ts[:QC_FRAMES], ts[1:QC_FRAMES])):
            if b - a > QC_GAP_FACTOR * mean:
                raise ValueError(
                    f"frame {kept[n + 1]}: {(b - a) / 1e6:.2f} s after the frame before it, in the first "
                    f"{QC_FRAMES} frames (QC refuses an interval above {QC_GAP_FACTOR:g} times the mean)"
                )
    return [(i, (stamps[i] - t0_us) * 1000) for i in kept]


# --- NCore (V4) (--ncore): numpy inside the functions ----------------------------------------------------------------
def matrix(path, what: str):
    """A 4 x 4 text matrix of calib/. ValueError for another file."""
    import numpy as np

    data = Path(path).read_bytes()
    try:
        values = [float(v) for v in data[: CALIB_MAX + 1].decode("ascii").split()]
    except (UnicodeDecodeError, ValueError):
        values = []
    M = np.asarray(values, np.float64)
    if len(data) > CALIB_MAX or M.shape != (16,) or not np.isfinite(M).all():
        raise ValueError(f"calib: {what} is not a 4 x 4 matrix")
    return M.reshape(4, 4)


def rigid(path, what: str):
    """A 4 x 4 rigid transform of calib/ (a rotation and the last row [0, 0, 0, 1]). ValueError for another."""
    import numpy as np

    T = matrix(path, what)
    R = T[:3, :3]
    if not (np.allclose(T[3], (0, 0, 0, 1)) and np.allclose(R.T @ R, np.eye(3), atol=1e-4) and np.linalg.det(R) > 0):
        raise ValueError(f"calib: {what} is not a rigid transform")
    return T


def pinhole(path) -> dict:
    """calib/P_camera.txt, a rectified projection -> the NCore intrinsics of the frames above HOOD_ROW. The principal
    point moves half a pixel for NCore's pixel-corner origin."""
    import numpy as np

    P = matrix(path, "P_camera")
    fx, fy, cx, cy = P[0, 0], P[1, 1], P[0, 2], P[1, 2]
    form = np.array([[fx, 0, cx, 0], [0, fy, cy, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    if not (np.array_equal(P, form) and fx > 0 and fy > 0 and 0 < cx < SIZE[0] and 0 < cy < HOOD_ROW):
        raise ValueError("calib: P_camera is not a rectified pinhole of the frames")
    return {
        "model": "ideal-pinhole",
        "resolution": [SIZE[0], HOOD_ROW],
        "focal_length": [float(fx), float(fy)],
        "principal_point": [float(cx) + 0.5, float(cy) + 0.5],
        "shutter_type": "GLOBAL",
    }


def _rotations(axis: int, a):
    """The principal rotations C1, C2, C3 (axis 0, 1, 2), one for each angle of a."""
    import numpy as np

    c, s = np.cos(a), np.sin(a)
    one, zero = np.ones_like(a), np.zeros_like(a)
    rows = {
        0: ((one, zero, zero), (zero, c, s), (zero, -s, c)),
        1: ((c, zero, -s), (zero, one, zero), (s, zero, c)),
        2: ((c, s, zero), (-s, c, zero), (zero, zero, one)),
    }[axis]
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)


def applanix_poses(path, lo_us: int, hi_us: int) -> tuple:
    """The gps_post_process.csv rows in [lo_us, hi_us) -> (t_us, T_enu_applanix). T = [C1(roll) C2(pitch) C3(heading)
    | easting, northing, altitude]: the convention of the dataset's documentation and devkit."""
    import numpy as np

    rows, last = [], None
    with open(path, newline="", encoding="ascii", errors="replace") as f:
        reader = csv.reader(f)
        if tuple(c.strip() for c in next(reader, ())) != POSES_HEADER:
            raise ValueError("poses: gps_post_process.csv has not its documented columns")
        for n, row in enumerate(reader):
            try:
                if len(row) != len(POSES_HEADER):
                    raise ValueError
                t = round(float(row[0]) * 1e6)
                values = [float(row[k]) for k in (1, 2, 3, 7, 8, 9)]
            except (ValueError, OverflowError):
                raise ValueError(f"poses: row {n + 1} of gps_post_process.csv is not numbers") from None
            if last is not None and t <= last:
                raise ValueError("poses: the times of gps_post_process.csv do not increase")
            last = t
            if t >= hi_us:
                break
            if t >= lo_us:
                rows.append((t, *values))
    if not rows:
        return np.zeros(0, np.int64), np.zeros((0, 4, 4))
    a = np.asarray(rows, np.float64)
    if not np.isfinite(a).all():
        raise ValueError("poses: gps_post_process.csv holds a value that is not finite")
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, :3] = _rotations(0, a[:, 4]) @ _rotations(1, a[:, 5]) @ _rotations(2, a[:, 6])
    T[:, :3, 3] = a[:, 1:4]
    return a[:, 0].astype(np.int64), T


def scan(path, t_us: int, what: str, lasers: bool = False):
    """One lidar/<t>.bin scan (float32 rows x, y, z, intensity, laser, t from the scan's middle) -> (xyz, intensity in
    [0, 1], t_us, start_us, end_us[, lasers]), or None without a point beyond MIN_RANGE_M. No motion correction, as
    NCore wants it."""
    import numpy as np

    size = os.path.getsize(path)
    a = np.fromfile(path, dtype="<f4").reshape(-1, 6) if size and size % 24 == 0 else None
    if (
        a is None
        or not np.isfinite(a).all()
        or not (
            (a[:, 3] >= 0) & (a[:, 3] <= 255) & (a[:, 4] >= 0) & (a[:, 4] <= 127) & (np.abs(a[:, 5]) <= SCAN_HALF_S)
        ).all()
    ):
        raise ValueError(f"lidar: {what} is not rows of x, y, z, intensity 0-255, laser 0-127 and t")
    keep = np.linalg.norm(a[:, :3].astype(np.float64), axis=1) >= MIN_RANGE_M
    if not keep.any():
        return None
    t = t_us + np.rint(a[keep, 5].astype(np.float64) * 1e6).astype(np.int64)
    got = (a[keep, :3].copy(), a[keep, 3] / np.float32(255), t.astype(np.uint64), int(t.min()), int(t.max()))
    return (*got, a[keep, 4].astype(np.uint8)) if lasers else got


def lidar_model(scans: list) -> dict:
    """The lidar_top model measured on MODEL_SCANS scans spread over the window. Its rows come from the laser column,
    each laser at its median elevation: the Alpha Prime's rows near the horizon are too close to find as peaks of the
    elevations alone. ValueError when it does not fit."""
    import math

    import numpy as np

    import dataset_ncore as N

    if len(scans) < 2:
        raise ValueError(f"{LIDAR}: fewer than 2 scans for the lidar model")
    pick = sorted({round(i) for i in np.linspace(0, len(scans) - 1, min(MODEL_SCANS, len(scans)))})
    el, ids, spins = [], [], []
    for i in pick:
        got = scan(scans[i][1], scans[i][0], f"scan {i}", lasers=True)
        if got is None:
            continue
        el.append(N.elevations_deg(got[0]))
        ids.append(got[5])
        spins.append(N.spin_of(got[0], got[2]))
    if not spins:
        raise ValueError(f"{LIDAR}: no points for the lidar model")
    el, ids = np.concatenate(el), np.concatenate(ids)
    seen = np.unique(ids)
    if not MODEL_ROWS[0] <= len(seen) <= MODEL_ROWS[1]:
        raise ValueError(f"{LIDAR}: {len(seen)} lasers, not {MODEL_ROWS[0]} to {MODEL_ROWS[1]}")
    med = np.array([float(np.median(el[ids == k])) for k in seen])
    fit = float(np.mean(np.abs(el - med[np.searchsorted(seen, ids)]) <= MODEL_FIT_DEG))
    if fit < MODEL_MIN_FIT:
        raise ValueError(
            f"{LIDAR}: only {fit:.0%} of the points lie within {MODEL_FIT_DEG} deg of their laser's elevation: not one "
            "spinning lidar in its own frame"
        )
    order = np.argsort(-med, kind="stable")
    rows, laser_rows = [], [-1] * 128  # NCore wants strictly descending rows: lasers this close share one
    for k, e in zip(seen[order], med[order]):
        if not rows or rows[-1][0] - e > MODEL_SAME_ROW_DEG:
            rows.append([e, []])
        rows[-1][1].append(e)
        laser_rows[int(k)] = len(rows) - 1
    if len(rows) < MODEL_ROWS[0]:
        raise ValueError(f"{LIDAR}: {len(rows)} rows of elevation, not {MODEL_ROWS[0]} to {MODEL_ROWS[1]}")
    direction = "cw" if sum(d == "cw" for d, _ in spins) * 2 >= len(spins) else "ccw"
    start = math.atan2(sum(math.sin(s) for _, s in spins), sum(math.cos(s) for _, s in spins))
    rate = 1e6 / float(np.median(np.diff(np.sort(np.asarray([t for t, _ in scans], np.float64)))))
    step = (-1.0 if direction == "cw" else 1.0) * 2 * math.pi / LIDAR_COLUMNS
    return {
        "spinning_frequency_hz": round(rate, 3),
        "spinning_direction": direction,
        "row_elevations_rad": [math.radians(float(np.mean(r[1]))) for r in rows],
        "column_azimuths_rad": [
            math.atan2(math.sin(start + k * step), math.cos(start + k * step)) for k in range(LIDAR_COLUMNS)
        ],
        "row_azimuth_offsets_rad": [0.0] * len(rows),
        "laser_rows": laser_rows,
        "fit": round(fit, 3),
    }


def model_elements(xyz, lasers, model: dict):
    """(row, column) of each point: its laser's row (else the nearest row elevation), the column of its azimuth."""
    import numpy as np

    import dataset_ncore as N

    out = N.model_elements(xyz, model)
    row = np.asarray(model["laser_rows"], np.int64)[np.asarray(lasers, np.int64)]
    out[row >= 0, 0] = row[row >= 0]
    return out


def _lidar_frames(scans: list, model: dict):
    """The scans for write_sequence, loaded one at a time, each ray with its (row, column) of the model."""
    for n, (t_us, path) in enumerate(scans):
        got = scan(path, t_us, f"scan {n}", lasers=True)
        if got is not None:
            yield (*got[:5], model_elements(got[0], got[5], model))


# The facts of the documented format, checked on the bucket. No labels (boreas-objects-v1 is not imported) and no map
# data in the bucket. The rest stays unknown
PROFILE = {
    "cameras": [
        {
            "id": CAMERA,
            "lens": "pinhole",
            "width": SIZE[0],
            "height": SIZE[1],
            "shutter": "global",
            "readout_us": None,
            "extrinsic": True,
        }
    ],
    "camera_coverage": "front",
    "lidar": {"count": 1, "beams": [128], "point_times": True, "deskewed": False},
    "radar": {"count": 1},
    "imu": {"present": True},
    "gnss": {"present": True},
    "ego_pose": {"source": "gnss_ins", "rate_hz": 200, "frame": "local"},
    "labels": {
        "boxes_2d": False,
        "cuboids_3d": False,
        "tracks": False,
        "semantic_segmentation": False,
        "panoptic_segmentation": False,
    },
    "map": {"native": False},
    "anonymisation": "blurred_by_provider",
}


class Boreas(A.Adapter):
    source, form, origin, upstream = "boreas", "frames", "fetched", UPSTREAM
    origin_pins = {"as_of": AS_OF_PIN, "index": INDEX_PIN}
    index = INDEX
    scene_pattern = SCENE_ID.pattern
    cameras = (CAMERA,)
    shard_scenes = 2
    ncore = True
    ncore_blurred = True  # dataset_ncore.camera_frames takes the blurred video of camera_front
    modification = "re-encoded from the PNG frames to MP4 (H.264)"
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
        pinned.index()  # the plan checks the checkout's index against its pin
        return [A.Scene(s) for s in EXAMPLES], []

    def scene_problem(self, origin, scene_id: str) -> str:
        """The plan's check of a scene ID (index_problem)."""
        return index_problem(origin.index(), scene_id)

    def revision(self, origin, scene_ids) -> dict:
        idx = origin.index()
        seqs = [m[1] for m in (SCENE_ID.fullmatch(str(s)) for s in scene_ids) if m and isinstance(idx.get(m[1]), dict)]
        return {
            "as_of": origin.pins["as_of"],
            "index": origin.pins["index"],
            **{q: idx[q]["manifest_sha256"] for q in seqs},
        }

    def plan_lines(self, origin, scene_ids: list) -> list:
        return [
            f"release: the versions of {UPSTREAM} as of {AS_OF_PIN}; index: pins/datasets/{INDEX}: "
            f"{len(origin.index())} sequences, each pinned by the sha256 of its manifest (the job checks the index "
            f"beside its pins.env against {INDEX_PIN}); --scenes and --manifest take any whole window "
            f"<YYYY-MM-DD-HH-MM>-t<NNNN> of an indexed sequence ({WINDOW_S} s from that second of the sequence), "
            "--limit and no choice the example windows (EXAMPLES)"
        ]

    def fetch(self, origin, scenes: list, work: Path) -> list:
        import dataset_origin as O

        s3, out, index, docs = self.upstream_client(), [], origin.index(), {}
        for sc in scenes:
            try:
                seq, start = sequence_of(sc.id)
            except ValueError:
                continue  # not a scene ID: recorded as not held by the origin
            d = work / sc.id
            d.mkdir(parents=True)
            problem, frames, t0, rest, sha = "", [], None, [], None
            try:
                if seq not in docs:  # the two windows of a shard can share their sequence
                    docs[seq] = checked_manifest(s3, index, seq, origin.pins["as_of"])
                doc = window_manifest(docs[seq], sc.id)
                sha = manifest_sha256(doc)  # run.json params.manifests: the files that the release gave
                cams = [e for e in doc["files"] if camera_time_us(e["key"]) is not None]
                rest = [e for e in doc["files"] if camera_time_us(e["key"]) is None]  # what to_ncore reads
                frames = [(camera_time_us(e["key"]), str(d / f"{n:06d}.png")) for n, e in enumerate(cams)]

                def get(item) -> None:
                    e, (_, dest) = item
                    origin.download_etag(UPSTREAM + e["key"], _body(s3, e), e["etag"], e["size"], dest, e["version_id"])

                with ThreadPoolExecutor(READERS) as pool:
                    list(pool.map(get, zip(cams, frames)))
                t0 = frames[0][0] * 1000
            except (O.Refused, ValueError) as e:
                problem = str(e)[:300]
            (d / "scene.json").write_text(json.dumps({"problem": problem, "frames": frames, "ncore": rest}))
            out.append(
                A.Fetched(
                    sc,
                    str(d),
                    t0,
                    {
                        "dataset": "Boreas",
                        "sequence": seq,
                        "start_s": start,
                        "window_s": WINDOW_S,
                        "camera": "camera",
                        "anonymisation": "faces and licence plates blurred by the provider (the dataset paper); some plates "
                        "are missed",
                        **({"manifest_sha256": sha} if sha and not problem else {}),
                    },
                )
            )
        return out

    def streams(self, fetched, cameras: list) -> dict:
        if CAMERA not in cameras:
            return {}
        scene = json.loads((Path(fetched.dir) / "scene.json").read_text())
        if scene["problem"]:
            raise ValueError(scene["problem"])
        stamps = [t for t, _ in scene["frames"]]
        out = []
        for i, t_ns in frames_of(stamps, stamps[0]):
            try:
                png_check(scene["frames"][i][1])
            except (OSError, ValueError) as e:
                raise ValueError(f"frame {i} of camera/: {str(e)[:80]}") from None
            out.append(A.Frame(t_ns, scene["frames"][i][1]))
        return {CAMERA: A.Camera(frames=tuple(out))}

    def to_ncore(self, fetched, out_dir: Path, meta: dict) -> dict:
        import dataset_ncore as N
        import dataset_origin as O

        did = A.drive_id(self.source, fetched.scene.id)
        source = meta.get("camera_source", "origin")
        changes = NCORE_MODIFICATION + (
            "; faces and licence plates blurred (EgoBlur)" if source == "anonymised" else ""
        )
        doc = N.checks_doc(
            did, self.source, meta.get("run"), source, {**meta.get("licence", {}), "modification": changes}, WINDOW_S
        )
        base_us = fetched.time_base_ns // 1000
        try:
            args, scans = self._ncore_inputs(fetched, doc, meta)
        except (ValueError, O.Refused) as e:  # a refused input: checks.json says why, and no sequence is written
            return N.refuse(out_dir, doc, [str(e)[:200]], base_us)
        facts = N.measured(
            args["t_us"],
            args["T_rig_world"],
            base_us,
            [t for t, _ in scans if args["t_us"][0] <= t <= args["t_us"][-1]],
        )
        return {**N.write(out_dir, doc, base_us=base_us, **args), "measured": facts}

    def _ncore_inputs(self, fetched, doc: dict, meta: dict) -> tuple:
        """(dataset_ncore.write's values, the lidar scans [(t_us, path)]) of one scene, each file a manifest entry. The
        rig is FLU, its origin on the ground: T_rig_applanix = Tz(h) R_RIG_APPLANIX, h measured on the lidar returns.
        The extrinsics come from calib/, not camera_poses.csv (docs/design/multi-sensor-ingest.md D8, D9)."""
        import numpy as np
        import dataset_ncore as N
        from recording_checks import LIMITS

        scene = json.loads((Path(fetched.dir) / "scene.json").read_text())
        if scene["problem"]:
            raise ValueError(scene["problem"])
        entries = {e["key"].split("/", 1)[1]: e for e in scene["ncore"]}
        work = Path(fetched.dir) / "ncore"
        work.mkdir(exist_ok=True)
        s3, origin = self.upstream_client(), meta["origin"]

        def get(rel: str) -> Path:
            e = entries.get(rel)
            if e is None:
                raise ValueError(f"{rel}: not in the scene's manifest")
            dest = work / rel.replace("/", "_")
            origin.download_etag(UPSTREAM + e["key"], _body(s3, e), e["etag"], e["size"], dest, e["version_id"])
            return dest

        intrinsics = pinhole(get("calib/P_camera.txt"))
        T_applanix_lidar = rigid(get("calib/T_applanix_lidar.txt"), "T_applanix_lidar")
        T_camera_lidar = rigid(get("calib/T_camera_lidar.txt"), "T_camera_lidar")
        base_us = fetched.time_base_ns // 1000
        t_us, T_enu_applanix = applanix_poses(
            get("applanix/gps_post_process.csv"), base_us, base_us + WINDOW_S * 1_000_000
        )
        if len(t_us) < 2:
            raise ValueError("window_outside_poses")
        gap, rate = np.diff(t_us).max() / 1e6, 1e6 / np.median(np.diff(t_us))
        if gap > LIMITS["max_gap_s_poses"] or rate < LIMITS["poses_min_rate_hz"]:
            raise ValueError(
                f"poses: {rate:.0f} Hz with a gap of {gap:.2f} s (at least {LIMITS['poses_min_rate_hz']:g} "
                f"Hz, gaps up to {LIMITS['max_gap_s_poses']:g} s)"
            )
        stamped = sorted(
            (int(m[1]), rel)
            for rel in entries
            if rel.startswith("lidar/") and (m := _STAMP.fullmatch(rel[len("lidar/") :]))
        )
        with ThreadPoolExecutor(READERS) as pool:
            paths = list(pool.map(get, [rel for _, rel in stamped]))
        scans = [(t, str(p)) for (t, _), p in zip(stamped, paths)]
        R = np.eye(4)
        R[:3, :3] = R_RIG_APPLANIX
        h, height = None, None
        if scans:
            picks = sorted({round(x) for x in np.linspace(0, len(scans) - 1, min(HEIGHT_SCANS, len(scans)))})
            got = [scan(scans[i][1], scans[i][0], f"scan {i}") for i in picks]
            T = R @ T_applanix_lidar  # the lidar in the rig frame at the Applanix origin's height (h = 0)
            pts = np.vstack([g[0] for g in got if g is not None] or [np.zeros((0, 3))]).astype(np.float64)
            ground = N.ground_z(pts @ T[:3, :3].T + T[:3, 3])
            height = None if ground is None else -ground
            if height is not None and RIG_HEIGHT_M[0] <= height <= RIG_HEIGHT_M[1]:
                h = height
        if h is None:
            doc["warnings"].append("rig_height:unmeasured" if height is None else f"rig_height:{height:.2f}m")
        T_rig_applanix = N.Tz(h or 0.0) @ R
        T_rig_world = T_enu_applanix @ np.linalg.inv(T_rig_applanix)
        T_rig_world = np.linalg.inv(T_rig_world[0]) @ T_rig_world
        T_lidar_rig = T_rig_applanix @ T_applanix_lidar
        static = {CAMERA: T_lidar_rig @ np.linalg.inv(T_camera_lidar), LIDAR: T_lidar_rig}
        frames = self.streams(fetched, [CAMERA])[CAMERA].frames
        video = (meta.get("videos") or {}).get(CAMERA)
        if video is None and meta.get("camera_source") == "anonymised":  # never the PNGs in place of the blurred video
            raise ValueError(f"anonymised_missing:{CAMERA}")
        cameras = {
            CAMERA: (
                intrinsics,
                N.camera_frames(frames, fetched.time_base_ns, CAMERA, video, (0, 0, SIZE[0], HOOD_ROW)),
            )
        }
        for n, (t, path) in enumerate(scans):
            scan(path, t, f"scan {n}")  # every scan is of its form before the writer starts
        doc["conversion"] = {
            "rig_height_m": None if h is None else round(h, 3),
            "hood_row": HOOD_ROW,
            "min_range_m": MIN_RANGE_M,
        }
        lidars, models = {}, {}
        if scans:
            try:
                model = lidar_model(scans)
            except ValueError as e:  # a lidar without its model is left out (NuRec's NCore source needs the model)
                doc["warnings"].append(f"lidar_model:{str(e)[:160]}")
                static.pop(LIDAR)
            else:
                lidars[LIDAR] = _lidar_frames(scans, model)
                models[LIDAR] = {k: v for k, v in model.items() if k not in ("fit", "laser_rows")}
                doc["conversion"]["lidar_model"] = {
                    "rows": len(model["row_elevations_rad"]),
                    "columns": LIDAR_COLUMNS,
                    "rate_hz": model["spinning_frequency_hz"],
                    "spin": model["spinning_direction"],
                    "row_fit": model["fit"],
                }
        seq_meta = {
            "source": self.source,
            "drive": doc["drive"],
            "scene": fetched.scene.id,
            "run": doc["run"],
            "window": {"start_s": 0, "duration_s": WINDOW_S},
            "camera_source": doc["camera_source"],
            "licence": doc["licence"],
            "conversion": doc["conversion"],
        }
        return {
            "t_us": t_us,
            "T_rig_world": T_rig_world,
            "static": static,
            "cameras": cameras,
            "lidars": lidars,
            "lidar_models": models,
            "meta": seq_meta,
        }, scans


def _body(s3, entry: dict):
    """GetObject of one manifest entry by VersionId, IfMatch on its ETag. Refused when the version is gone or has
    another ETag."""
    import dataset_origin as O

    try:
        return s3.get_object(
            Bucket=BUCKET, Key=entry["key"], VersionId=entry["version_id"], IfMatch=f'"{entry["etag"]}"'
        )["Body"]
    except Exception as e:  # noqa: BLE001  botocore's error
        code = O.error_code(e)
        if code in ("PreconditionFailed", "412", "NoSuchVersion", "NoSuchKey", "404", "InvalidArgument"):
            raise O.Refused(f"{UPSTREAM}{entry['key'][:160]}: the pinned version is not there ({code})") from None
        raise


ADAPTER = Boreas()


# --- the helpers ----------------------------------------------------------------------------------------------------
def _pin_value(name: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "stacks", "pins.py")
    spec = importlib.util.spec_from_file_location("_pai_pins_boreas", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        return mod.value(name)
    except KeyError:
        return None


def sequences(s3) -> list:
    """The boreas-<YYYY-MM-DD-HH-MM> prefixes of the bucket. The others (labels, calibration recordings) are not
    sequences."""
    out: set = set()
    for r in _pages(s3, {"Bucket": BUCKET, "Delimiter": "/"}):
        for c in r.get("CommonPrefixes") or ():
            m = _SEQUENCE.fullmatch(str(c.get("Prefix", "")))
            if m:
                out.add(f"boreas-{m[1]}")
    return sorted(out)


def index_entry(doc: dict) -> dict:
    """A manifest's sha256 and its first and last frame times (16 digits, as in the file names)."""
    first, last = frame_span(doc)
    return {
        "manifest_sha256": manifest_sha256(doc),
        "first_camera_us": f"{first:016d}",
        "last_camera_us": f"{last:016d}",
    }


def index_text(entries: dict) -> str:
    """The index file: one sequence a line, sorted, so that its diff names each upstream change."""
    rows = [f"    {json.dumps(k)}: {json.dumps(entries[k], sort_keys=True)}" for k in sorted(entries)]
    return "{\n" + f'  "_comment": {json.dumps(INDEX_COMMENT)},\n  "scenes": {{\n' + ",\n".join(rows) + "\n  }\n}\n"


def _print_index(s3, as_of) -> int:
    seqs = sequences(s3)

    def one(seq: str) -> tuple:
        try:
            return seq, index_entry(sequence_manifest(s3, seq, as_of))
        except ValueError:  # no camera frame as of as_of: not a sequence of the release
            return seq, None

    with ThreadPoolExecutor(INDEX_READERS) as pool:
        entries = {seq.removeprefix("boreas-"): e for seq, e in pool.map(one, seqs) if e}
    if not entries:
        print(f"ERROR: no sequence of {UPSTREAM} has camera frames as of {as_of}", file=sys.stderr)
        return 1
    sys.stdout.write(index_text(entries))
    print(
        f"# {len(entries)} of {len(seqs)} sequences have camera frames as of {as_of}: write this output to "
        f"pins/datasets/{INDEX}",
        file=sys.stderr,
    )
    return 0


def main(argv=None, s3=None) -> int:
    ap = argparse.ArgumentParser(description="the release index of Boreas and a check of its windows (s3://boreas)")
    ap.add_argument(
        "command",
        choices=["index", "pins"],
        help=f"index: print the release index (pins/datasets/{INDEX}); pins: the {AS_OF_PIN} line and a check of "
        "windows",
    )
    ap.add_argument("--as-of", help=f"an ISO 8601 UTC time (default: {AS_OF_PIN} of pins/)")
    ap.add_argument("scenes", nargs="*", help="pins: scene IDs (default: EXAMPLES)")
    args = ap.parse_args(argv)
    as_of = args.as_of or _pin_value(AS_OF_PIN)
    if not as_of:
        print(f"ERROR: no {AS_OF_PIN} in pins/: give --as-of", file=sys.stderr)
        return 2
    _time(as_of)
    s3 = s3 or ADAPTER.upstream_client()
    if args.command == "index":
        return _print_index(s3, as_of)
    print(f'{AS_OF_PIN} = "{as_of}"')
    code, docs = 0, {}
    for scene in args.scenes or list(EXAMPLES):
        try:
            seq, _ = sequence_of(scene)
            if seq not in docs:
                docs[seq] = sequence_manifest(s3, seq, as_of)
            doc = window_manifest(docs[seq], scene)
        except ValueError as e:
            print(f"# {scene}: refused: {e}", file=sys.stderr)
            code = 1
            continue
        cams = [e for e in doc["files"] if camera_time_us(e["key"]) is not None]
        print(
            f"# {scene}: {len(doc['files'])} files ({len(cams)} frames, {sum(e['size'] for e in cams)} bytes of PNG), "
            f"manifest sha256 {manifest_sha256(doc)}; its sequence's {manifest_sha256(docs[seq])}",
            file=sys.stderr,
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
