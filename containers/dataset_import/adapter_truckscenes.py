#!/usr/bin/env python3
"""adapter_truckscenes.py: the import adapter of the MAN TruckScenes mini split (docs/design/datasets.md D2, D3).

Each GetObject has IfMatch on the pinned ETag, so the job refuses a changed zip before it uses its bytes. The provider
blurs faces and licence plates and anonymises the time stamps, so the source is pii redacted. With --ncore, the poses
are re-based to the first, so the sequence holds no position (docs/design/multi-sensor-ingest.md D8, D9).
Standard library at import: bin/data_stage.py and bin/data_import.py load it with python3 -I.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import struct
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import dataset_adapters as A

BUCKET, REGION = "man-truckscenes", "eu-central-1"
PREFIX = "release/mini/"
META_KEY = PREFIX + "man-truckscenes_metadata_v1.2-mini.zip"
DATA_KEY = PREFIX + "man-truckscenes_sensordata_v1.2-mini.zip"
UPSTREAM = f"s3://{BUCKET}/{PREFIX}"
ROOT = "man-truckscenes"  # the top folder of both zips
VERSION = "v1.2-mini"  # the table folder
# role -> the pin's name in pins/pins.toml
PINS = {
    "meta_size": "TRUCKSCENES_MINI_META_SIZE",
    "meta_etag": "TRUCKSCENES_MINI_META_ETAG",
    "data_size": "TRUCKSCENES_MINI_DATA_SIZE",
    "data_etag": "TRUCKSCENES_MINI_DATA_ETAG",
}
# NCore sensor ID -> table channel. The first is the plan's front camera.
CAMERAS = {
    "camera_left_front": "CAMERA_LEFT_FRONT",
    "camera_right_front": "CAMERA_RIGHT_FRONT",
    "camera_left_back": "CAMERA_LEFT_BACK",
    "camera_right_back": "CAMERA_RIGHT_BACK",
}
# NCore sensor ID -> channel: the corner modules' Hesai Pandar64, the roof's and the rear's Ouster OS0
LIDARS = {
    "lidar_left": "LIDAR_LEFT",
    "lidar_right": "LIDAR_RIGHT",
    "lidar_top_front": "LIDAR_TOP_FRONT",
    "lidar_top_left": "LIDAR_TOP_LEFT",
    "lidar_top_right": "LIDAR_TOP_RIGHT",
    "lidar_rear": "LIDAR_REAR",
}
SIZE = (1980, 943)  # each camera frame (the dataset paper)
# All scenes of the mini split. The zips' pins cover each of them.
SCENES = (
    "scene-0044384af3d8494e913fb8b14915239e-3",
    "scene-13f4b71b1bd04a9e88747ad8f58a3f67-4",
    "scene-23160c4bff134cdd86b96ee822b4aca9-14",
    "scene-3195e3bfd1de4f9ba82f874790c7856c-15",
    "scene-3f542f89ec5241b6a4e30ca743adcf34-29",
    "scene-6be74229febb4aad9e7ae1a37217b231-4",
    "scene-a6a87db5125846bda72ccfc9931ee153-11",
    "scene-b13542304b244af585a646082c57a079-1",
    "scene-b201f6e737e34c2d87830fc1e2911516-6",
    "scene-fb64d203d417452f830ca73efed80c41-11",
)
# dataset_nutables TABLES and LABEL_TABLES
TABLES = (
    "scene",
    "sample",
    "sample_data",
    "ego_pose",
    "calibrated_sensor",
    "sensor",
    "sample_annotation",
    "instance",
    "category",
)
TABLE_MAX = 256 << 20  # bytes of one table member (sample_data.json of the mini split is about 30 MB)
JPEG_MAX = 16 << 20  # bytes of one camera frame
PCD_MAX = 64 << 20  # bytes of one lidar scan
POSE_MARGIN_US = 200_000  # poses kept before the first frame and after the last
POSE_STEP_MAX_M = 5.0  # poses are about 10 ms apart: a longer step is a pose of another drive
MIN_RANGE_M = 2.0  # lidar returns this close come from the truck itself
SCAN_SPAN_US = 200_000  # a point time's limit from its frame time (a turn takes 100 ms at 10 Hz)
POINTS_MAX = 4_000_000  # points of one scan
# The lidar model fit (dataset_ncore.spinning_model). MODEL_GAP_DEG: the least row spacing (a Pandar64's finest is
# 0.167 deg). LIDAR_COLUMNS: 0.2 deg columns.
MODEL_SCANS = 20
MODEL_POINTS = 20_000
MODEL_GAP_DEG = 0.12
MODEL_FIT_DEG = 0.3
MODEL_MIN_FIT = 0.8
LIDAR_COLUMNS = 1800
# The tractor's ego box in the vehicle frame (origin: the rear axle centre on the ground), without the trailer. The
# provider gives no box: this estimate spans the calibrated sensors (x -0.86 to 5.26 m, z up to 3.3 m). NuRec writes
# it as the scene's rig_bbox, AlpaSim's ego collision box, so a launch needs no --wiz-extra vehicle box.
VEHICLE_BBOX = {"centroid": [2.2, 0.0, 1.65], "dim": [6.2, 2.5, 3.3], "rot": [0.0, 0.0, 0.0]}
NCORE_MODIFICATION = (
    "converted to NCore V4: the four cameras' JPEG frames, cropped by their last row to an even height, with the "
    "provider's rectified pinholes, the six lidars' scans with a lidar model measured on them, and the ego poses as "
    "the rig trajectory, re-based to the first pose; the radars and the cuboids are not converted"
)
_JPEG = b"\xff\xd8\xff"
_TAG = re.compile(r"[a-z][a-z0-9]*\.[a-z][a-z0-9_]*")
_PCD_TYPES = {("F", 4): "<f4", ("F", 8): "<f8", **{(k, n): f"<{k.lower()}{n}" for k in "IU" for n in (1, 2, 4, 8)}}
_PCD_HEADER_MAX = 4096

# The facts of the dataset paper and the devkit's schema_truckscenes.md. The rest stays unknown.
PROFILE = {
    "cameras": [
        {
            "id": cam,
            "lens": "pinhole",
            "width": SIZE[0],
            "height": SIZE[1],
            "fps": 10,
            "shutter": "rolling_top_to_bottom",
            "extrinsic": True,
        }
        for cam in CAMERAS
    ],
    "camera_coverage": "multi_view",
    "lidar": {"count": 6, "beams": [64] * 6, "rate_hz": 10, "point_times": True, "deskewed": False},
    "radar": {"count": 6},
    "imu": {"present": True, "rate_hz": 100},
    "gnss": {"present": True},
    "ego_pose": {"source": "gnss_ins", "rate_hz": 100, "frame": "utm"},
    "time_sync": "hardware_trigger",
    "labels": {
        "boxes_2d": False,
        "cuboids_3d": True,
        "tracks": True,
        "semantic_segmentation": False,
        "panoptic_segmentation": False,
    },
    "actors": {"track_ids_persist": True},
    "map": {"native": False},
    "anonymisation": "blurred_by_provider",
}


def channels_of(want: dict) -> set:
    """The channels whose files the job reads: those of the plan's cameras, and with --ncore every camera and lidar."""
    cams = (want or {}).get("cameras") or list(CAMERAS)
    out = {CAMERAS[c] for c in cams if c in CAMERAS}
    if (want or {}).get("ncore"):
        out |= set(CAMERAS.values()) | set(LIDARS.values())
    return out


def jpeg_check(path) -> None:
    """ValueError unless the file is a JPEG of SIZE that PIL reads as RGB (its SOI marker, then PIL)."""
    with open(path, "rb") as f:
        head = f.read(3)
    if head != _JPEG:
        raise ValueError("not a JPEG")
    from PIL import Image

    try:
        with Image.open(path, formats=["JPEG"]) as im:
            got = (im.format, im.mode, im.size)
    except Exception:  # noqa: BLE001  PIL raises OSError and others for a file that is no JPEG
        got = None
    if got != ("JPEG", "RGB", SIZE):
        raise ValueError(f"not an RGB JPEG of {SIZE[0]} x {SIZE[1]}")


# --- the lidar scans: the PCD format (binary, or binary_compressed with LZF) ------------------------------------------
def lzf_decompress(data: bytes, size: int) -> bytes:
    """The size bytes that LZF data (liblzf's format) expands to. ValueError for data of another form or size."""
    out, i, n = bytearray(), 0, len(data)
    while i < n:
        ctrl = data[i]
        i += 1
        if ctrl < 32:
            k = ctrl + 1
            if i + k > n:
                raise ValueError("lzf: a literal run past the end")
            out += data[i : i + k]
            i += k
        else:
            length = ctrl >> 5
            if length == 7:
                if i >= n:
                    raise ValueError("lzf: a back reference past the end")
                length += data[i]
                i += 1
            if i >= n:
                raise ValueError("lzf: a back reference past the end")
            ref = len(out) - ((ctrl & 0x1F) << 8) - data[i] - 1
            i += 1
            length += 2
            if ref < 0:
                raise ValueError("lzf: a back reference before the start")
            period = len(out) - ref
            if period >= length:
                out += out[ref : ref + length]
            else:  # an overlapping copy repeats its period
                out += (out[ref:] * (length // period + 1))[:length]
        if len(out) > size:
            raise ValueError("lzf: more bytes than the header states")
    if len(out) != size:
        raise ValueError(f"lzf: {len(out)} bytes, not the {size} of the header")
    return bytes(out)


def _pcd_header(data: bytes) -> tuple:
    """(header, data offset) of a PCD file. ValueError for another form."""
    end = data.find(b"\nDATA ", 0, _PCD_HEADER_MAX)
    nl = data.find(b"\n", end + 1) if end >= 0 else -1
    if end < 0 or nl < 0:
        raise ValueError("no PCD header")
    try:
        lines = data[:nl].decode("ascii").splitlines()
    except UnicodeDecodeError:
        raise ValueError("no PCD header") from None
    head = {}
    for line in lines:
        parts = line.split()
        if parts and not parts[0].startswith("#"):
            head[parts[0]] = parts[1:]
    try:
        fields, sizes, types = head["FIELDS"], [int(x) for x in head["SIZE"]], head["TYPE"]
        counts = [int(x) for x in head.get("COUNT", ["1"] * len(fields))]
        points, kind = int(head["POINTS"][0]), head["DATA"][0]
    except (KeyError, IndexError, ValueError):
        raise ValueError("a PCD header without FIELDS, SIZE, TYPE, POINTS or DATA") from None
    if not (len(fields) == len(sizes) == len(types) == len(counts)) or not all(0 < c <= 16 for c in counts):
        raise ValueError("a PCD header whose FIELDS, SIZE, TYPE and COUNT differ in length")
    if any((t, s) not in _PCD_TYPES for t, s in zip(types, sizes)) or not 0 <= points <= POINTS_MAX:
        raise ValueError("a PCD header of another field type or point count")
    if kind not in ("binary", "binary_compressed"):
        raise ValueError(f"PCD data {kind[:20]!r}, not binary or binary_compressed")
    if not {"x", "y", "z"} <= set(fields):
        raise ValueError("a PCD without the fields x, y and z")
    return {"FIELDS": fields, "SIZE": sizes, "TYPE": types, "COUNT": counts, "POINTS": points, "DATA": kind}, nl + 1


def pcd_points(data: bytes) -> dict:
    """{"xyz" (N, 3), "intensity" (N,) or None, "t" (N,) or None} of a PCD file; t is its timestamp field. ValueError
    for another form."""
    import numpy as np

    h, off = _pcd_header(data)
    n = h["POINTS"]
    dtypes = [np.dtype(_PCD_TYPES[(t, s)]) for t, s in zip(h["TYPE"], h["SIZE"])]
    if h["DATA"] == "binary":
        rec = np.dtype([(f"f{i}", d, (c,)) for i, (d, c) in enumerate(zip(dtypes, h["COUNT"]))])
        if len(data) - off < n * rec.itemsize:
            raise ValueError("PCD data shorter than its points")
        arr = np.frombuffer(data, rec, count=n, offset=off)
        cols = {name: arr[f"f{i}"][:, 0] for i, name in enumerate(h["FIELDS"])}
    else:
        if len(data) < off + 8:
            raise ValueError("PCD data without its sizes")
        packed, size = struct.unpack_from("<II", data, off)
        want = n * sum(d.itemsize * c for d, c in zip(dtypes, h["COUNT"]))
        if size != want or off + 8 + packed > len(data):
            raise ValueError("PCD compressed sizes that do not match its points")
        raw, at, cols = lzf_decompress(data[off + 8 : off + 8 + packed], size), 0, {}
        for name, d, c in zip(h["FIELDS"], dtypes, h["COUNT"]):
            cols[name] = np.frombuffer(raw, d, count=n * c, offset=at).reshape(n, c)[:, 0]
            at += n * c * d.itemsize
    xyz = np.stack([np.asarray(cols[c], np.float64) for c in ("x", "y", "z")], axis=1)
    inten = np.asarray(cols["intensity"], np.float64) if "intensity" in cols else None
    t = np.asarray(cols["timestamp"]) if "timestamp" in cols else None
    return {"xyz": xyz, "intensity": inten, "t": t}


class ScanError(ValueError):
    """A lidar scan file of another form: it refuses the scene (not a lidar model that does not fit)."""


def intensity_scale(top: float) -> float:
    """The divisor that takes a lidar's intensities, the largest of them top, to [0, 1] (counts of 8 or 16 bits)."""
    return 1.0 if top <= 1.0 else (255.0 if top <= 255.0 else 65535.0)


def scan_rays(path, t_us: int, scale=None):
    """One scan -> (xyz (N, 3), intensity in [0, 1], t_us, start_us, end_us) for ncore_write, or None when no return
    is left beyond MIN_RANGE_M. scale: the lidar's intensity divisor, shared by all its scans (None: from this scan).
    No motion correction: NCore wants each ray at its own time."""
    import numpy as np

    got = _scan(path, t_us)
    if got is None:
        return None
    xyz, inten, t = got
    if scale is None:
        scale = intensity_scale(float(inten.max()) if inten.size else 0.0)
    return (
        xyz.astype(np.float32),
        np.clip(inten / scale, 0, 1).astype(np.float32),
        t.astype(np.uint64),
        int(t.min()),
        int(t.max()),
    )


def _scan(path, t_us: int):
    """(xyz, raw intensity, t_us int64) of one scan's returns beyond MIN_RANGE_M, or None (scan_rays)."""
    import numpy as np

    raw = Path(path).read_bytes()
    try:
        got = pcd_points(raw)
    except ValueError as e:
        raise ValueError(f"lidar: {Path(path).name}: {str(e)[:100]}") from None
    if got["t"] is None:
        raise ValueError(f"lidar: {Path(path).name}: no timestamp field")
    xyz, t = got["xyz"], np.asarray(got["t"], np.float64)
    inten = got["intensity"] if got["intensity"] is not None else np.zeros(len(xyz))
    ok = np.isfinite(xyz).all(axis=1) & np.isfinite(t) & np.isfinite(inten)
    ok &= np.linalg.norm(np.where(np.isfinite(xyz), xyz, 0), axis=1) >= MIN_RANGE_M
    if not ok.any():
        return None
    t = np.rint(t[ok]).astype(np.int64)
    if abs(float(np.median(t)) - t_us) > SCAN_SPAN_US or t.min() < 0:
        raise ValueError(
            f"lidar: {Path(path).name}: point times not within {SCAN_SPAN_US / 1e6:g} s of the frame (UTC µs)"
        )
    return xyz[ok], inten[ok], t


def lidar_model(scans: list, what: str) -> dict:
    """The model and intensity_scale of one lidar, measured on MODEL_SCANS of its scans [(t_us, path)]. ValueError
    when no model fits, ScanError for a bad scan file."""
    import numpy as np

    import dataset_ncore as N

    if len(scans) < 2:
        raise ValueError(f"{what}: fewer than 2 scans for the lidar model")
    pick = sorted({round(i) for i in np.linspace(0, len(scans) - 1, min(MODEL_SCANS, len(scans)))})
    pts, spins, top = [], [], 0.0
    for i in pick:
        try:
            got = _scan(scans[i][1], scans[i][0])
        except ValueError as e:
            raise ScanError(str(e)) from None
        if got is None:
            continue
        step = max(1, len(got[0]) // MODEL_POINTS)
        pts.append(got[0][::step])
        spins.append(N.spin_of(got[0], got[2]))
        top = max(top, float(got[1].max()) if got[1].size else 0.0)
    if not spins:
        raise ValueError(f"{what}: no points for the lidar model")
    direction = "cw" if sum(d == "cw" for d, _ in spins) * 2 >= len(spins) else "ccw"
    start = math.atan2(sum(math.sin(s) for _, s in spins), sum(math.cos(s) for _, s in spins))
    model = N.spinning_model(
        pts,
        [t for t, _ in scans],
        what,
        LIDAR_COLUMNS,
        start,
        direction,
        el_range_deg=(-60.0, 60.0),
        gap_deg=MODEL_GAP_DEG,
        fit_deg=MODEL_FIT_DEG,
        min_fit=MODEL_MIN_FIT,
    )
    return {**model, "intensity_scale": intensity_scale(top)}


def _lidar_frames(scans: list, model: dict):
    """The scans of one lidar for write_sequence, loaded one at a time, each ray with its (row, column) of the model."""
    import dataset_ncore as N

    for t_us, path in scans:
        got = scan_rays(path, t_us, model["intensity_scale"])
        if got is not None:
            yield (*got, N.model_elements(got[0], model))


# --- the tables -------------------------------------------------------------------------------------------------------
def _rate(ts: list) -> float:
    return round(1e6 / statistics.median(b - a for a, b in zip(ts, ts[1:])), 3)


def scene_tags(scene: dict) -> list:
    """The provider's tags of a scene (its description: group.value separated by semicolons), those of the tag form."""
    desc = scene.get("description")
    return [t for t in desc.split(";") if _TAG.fullmatch(t)][:16] if isinstance(desc, str) else []


def scene_index(tables, name: str, channels) -> dict:
    """The scene.json of one scene, written before its files are read; frames are [UTC µs, member name]. ValueError
    for a scene not in the tables, a camera frame of another size or poses that break off."""
    scene = tables.scene(name)
    t0 = tables.time_base_us(name, CAMERAS.values())
    frames, counts, calib, times = {}, {}, {}, []
    for ch in (*CAMERAS.values(), *LIDARS.values()):
        rows = tables.frames(name, ch)
        counts[ch] = len(rows)
        if not rows:
            continue
        times += [rows[0]["timestamp"], rows[-1]["timestamp"]]
        if ch not in channels:
            continue
        cal = tables.calibration(rows)
        calib[ch] = {"rotation": cal["rotation"], "translation": cal["translation"], "K": cal.get("camera_intrinsic")}
        out = []
        for sd in rows:
            rel = tables.path(sd)
            if ch in CAMERAS.values() and (sd["width"], sd["height"]) != SIZE:
                raise ValueError(f"{rel[:120]}: {sd['width']} x {sd['height']}, not {SIZE[0]} x {SIZE[1]}")
            out.append([sd["timestamp"], rel])
        frames[ch] = out
    poses = tables.poses_between(min(times) - POSE_MARGIN_US, max(times) + POSE_MARGIN_US)
    if len(poses) < 2:
        raise ValueError(f"{name}: fewer than 2 ego poses between its frames")
    steps = [math.dist(a[2], b[2]) for a, b in zip(poses, poses[1:])]
    if max(steps) > POSE_STEP_MAX_M:
        raise ValueError(f"{name}: an ego pose step of {max(steps):.1f} m: poses of another drive between its frames")
    ts = [p[0] for p in poses]
    facts: dict = {
        "ego_pose": {
            "rate_hz": _rate(ts),
            "start_s": round((ts[0] - t0) / 1e6, 3),
            "end_s": round((ts[-1] - t0) / 1e6, 3),
            "largest_gap_s": round(max(b - a for a, b in zip(ts, ts[1:])) / 1e6, 3),
        },
        "trajectory": {"rate_hz": _rate(ts), "horizon_s": round((ts[-1] - ts[0]) / 1e6, 3)},
        "distance_m": round(sum(steps), 1),
    }
    tracks = tables.tracks(name)
    facts["actors"] = {"cuboids": bool(tracks), "tracks": len(tracks)}
    if tracks:
        facts["actors"]["median_track_s"] = round(
            statistics.median((t[-1] - t[0]) / 1e6 for _, t in tracks.values()), 3
        )
    return {
        "token": scene["token"],
        "t0_us": t0,
        "duration_s": max(1, round((max(times) - t0) / 1e6)),
        "frames": frames,
        "counts": counts,
        "calib": calib,
        "poses": [[t, list(r), list(x)] for t, r, x in poses],
        "facts": facts,
        "tags": scene_tags(scene),
    }


# --- the reads of the two zips ----------------------------------------------------------------------------------------
def _name_ok(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and "\0" not in name


def _index(z: zipfile.ZipFile, what: str) -> dict:
    """{name: [ZipInfo]} of a zip index. Refused for a name that _name_ok rejects."""
    import dataset_origin as O

    out: dict = {}
    for i in z.infolist():
        if not _name_ok(i.filename):
            raise O.Refused(f"{what}: the zip index names {i.filename[:120]!r} (an absolute name, '..' or a backslash)")
        out.setdefault(i.filename, []).append(i)
    return out


def _member(index: dict, rel: str, what: str):
    """The ZipInfo of ROOT/<rel>, or of <rel> in a zip without the top folder, or None."""
    import dataset_origin as O

    for name in (f"{ROOT}/{rel}", rel):
        got = index.get(name) or []
        if len(got) > 1:
            raise O.Refused(f"{what}: the zip index lists {name[:120]!r} {len(got)} times")
        if got:
            return got[0]
    return None


def _extract(z: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path, cap: int) -> tuple:
    """One member -> (sha256, bytes) in a new file that the caller names, never the member. Refused over cap
    (counted as it reads) or for another CRC-32."""
    import dataset_origin as O

    if info.file_size > cap:
        raise O.Refused(f"the member {info.filename[:120]!r} is larger than {cap >> 20} MiB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, n = hashlib.sha256(), 0
    try:
        with z.open(info) as src, open(dest, "xb") as out:
            for block in iter(lambda: src.read(1 << 20), b""):
                n += len(block)
                if n > cap:
                    raise O.Refused(f"the member {info.filename[:120]!r} expands beyond {cap >> 20} MiB")
                h.update(block)
                out.write(block)
    except (zipfile.BadZipFile, EOFError, NotImplementedError, zlib.error) as e:
        raise O.Refused(f"the member {info.filename[:120]!r}: {str(e)[:80]}") from None
    return h.hexdigest(), n


class TruckScenes(A.Adapter):
    source, form, origin, upstream = "truckscenes", "frames", "fetched", UPSTREAM
    origin_pins = dict(PINS)
    cameras = tuple(CAMERAS)
    shard_scenes = 2
    ncore = True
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
        missing = [name for role, name in PINS.items() if not pinned.pins.get(role)]
        if missing:
            return [], [f"no pins {', '.join(missing)} of {UPSTREAM}"]
        return [A.Scene(s) for s in SCENES], []

    def plan_lines(self, pinned, scene_ids: list) -> list:
        meta, data = pinned.pins.get("meta_size", "?"), pinned.pins.get("data_size", "?")
        names = META_KEY.rsplit("/", 1)[1], DATA_KEY.rsplit("/", 1)[1]
        return [
            f"read: each shard reads {names[0]} whole ({meta} bytes) and, by ranges, the files of its scenes from "
            f"{names[1]} ({data} bytes for the ten scenes; --ncore adds the lidar scans) of s3://{BUCKET} in {REGION}, "
            "unsigned (a data lake in another Region reads them across Regions: data transfer)"
        ]

    @staticmethod
    def _sizes(origin) -> tuple:
        import dataset_origin as O

        sizes = [str(origin.pins.get(r, "")) for r in ("meta_size", "data_size")]
        if not all(s.isdigit() for s in sizes):
            raise O.Refused(f"{PINS['meta_size']}, {PINS['data_size']}: no size in bytes")
        return int(sizes[0]), int(sizes[1])

    def _meta_body(self, s3, etag: str):
        """GetObject of the metadata zip with IfMatch on the pinned ETag. Refused for another ETag (412) or no key."""
        import dataset_origin as O

        try:
            return s3.get_object(Bucket=BUCKET, Key=META_KEY, IfMatch=f'"{etag}"')["Body"]
        except Exception as e:  # noqa: BLE001  botocore's error
            code = O.error_code(e)
            if code in ("PreconditionFailed", "412", "NoSuchKey", "404"):
                raise O.Refused(
                    f"s3://{BUCKET}/{META_KEY}: not the pinned zip ({code}): read the upstream change, then pin its "
                    f"size and ETag again ({PINS['meta_size']}, {PINS['meta_etag']})"
                ) from None
            raise

    def read_tables(self, origin, s3, work: Path) -> Path:
        """The pinned metadata zip's TABLES in work/tables/. Refused for another zip, ValueError for a missing table."""
        import dataset_origin as O

        meta_size, _ = self._sizes(origin)
        etag, uri = str(origin.pins["meta_etag"]), f"s3://{BUCKET}/{META_KEY}"
        path = origin.download_etag(uri, self._meta_body(s3, etag), etag, meta_size, work / "metadata.zip")
        folder = work / "tables"
        try:
            with zipfile.ZipFile(path) as z:
                index = _index(z, uri)
                for t in TABLES:
                    info = _member(index, f"{VERSION}/{t}.json", uri)
                    if info is None:
                        raise ValueError(f"the metadata zip holds no {VERSION}/{t}.json")
                    _extract(z, info, folder / f"{t}.json", TABLE_MAX)
        except zipfile.BadZipFile:
            raise O.Refused(f"{uri}: not a zip") from None
        return folder

    def fetch(self, origin, scenes: list, work: Path) -> list:
        import dataset_nutables as NT

        want = [sc for sc in scenes if sc.id in SCENES]
        if not want:
            return []  # the job records each scene as not in the origin
        s3, channels = self.upstream_client(), channels_of(origin.want)
        work.mkdir(parents=True, exist_ok=True)
        problem, tables = "", None
        try:
            tables = NT.Tables(self.read_tables(origin, s3, work), limit=TABLE_MAX)
        except ValueError as e:
            problem = f"the tables of {VERSION}: {str(e)[:240]}"
        index: dict = {}
        for sc in want:
            why = problem
            if not why:
                try:
                    index[sc.id] = scene_index(tables, sc.id, channels)
                except ValueError as e:
                    why = str(e)[:300]
            if why:
                index[sc.id] = {"problem": why}
        if any("frames" in i for i in index.values()):
            self._read_files(origin, s3, index, work / "scenes")  # Refused: the shard fails, nothing is written
        out = []
        for sc in want:
            d = work / "scenes" / sc.id
            d.mkdir(parents=True, exist_ok=True)
            scene = {"problem": "", **index[sc.id]}
            (d / "scene.json").write_text(json.dumps(scene))
            t0 = scene.get("t0_us")
            out.append(
                A.Fetched(
                    sc,
                    str(d),
                    None if t0 is None else t0 * 1000,
                    {
                        "dataset": "MAN TruckScenes",
                        "version": VERSION,
                        "split": "mini",
                        "scene_tags": scene.get("tags", []),
                        "anonymisation": "faces and licence plates blurred, time stamps anonymised by the provider "
                        "(the dataset paper)",
                    },
                )
            )
        return out

    def _read_files(self, origin, s3, index: dict, work: Path) -> None:
        """The scenes' frame files, read by ranges of the sensor zip to work/<scene>/<channel>/<NNNNNN>.<jpg|pcd>.
        Sets the local paths in index. A file that the zip lacks refuses its scene."""
        import dataset_origin as O

        _, data_size = self._sizes(origin)
        uri = f"s3://{BUCKET}/{DATA_KEY}"
        view = origin.s3_ranged(s3, BUCKET, DATA_KEY, str(origin.pins["data_etag"]), data_size)
        try:
            with view as f, zipfile.ZipFile(f) as z:
                members = _index(z, uri)
                todo = []
                for sid, scene in index.items():
                    for ch, rows in scene.get("frames", {}).items():
                        ext, cap = ("jpg", JPEG_MAX) if ch in CAMERAS.values() else ("pcd", PCD_MAX)
                        for n, row in enumerate(rows):
                            info = _member(members, row[1], uri)
                            if info is None:
                                scene["problem"] = scene.get("problem") or f"{row[1][:120]}: not in the sensor zip"
                                continue
                            row[1] = str(work / sid / ch.lower() / f"{n:06d}.{ext}")
                            todo.append((info, row[1], cap, sid))
                for info, dest, cap, sid in sorted(todo, key=lambda x: x[0].header_offset):  # the zip's order
                    if index[sid].get("problem"):
                        continue
                    sha, n = _extract(z, info, Path(dest), cap)
                    origin.member(uri, info.filename, n, sha)
        except zipfile.BadZipFile:
            raise O.Refused(f"{uri}: not a zip") from None

    def _scene(self, fetched) -> dict:
        scene = json.loads((Path(fetched.dir) / "scene.json").read_text())
        if scene["problem"]:
            raise ValueError(scene["problem"])
        return scene

    def streams(self, fetched, cameras: list) -> dict:
        scene, out = self._scene(fetched), {}
        for cam in [c for c in self.cameras if c in cameras]:
            rows = scene["frames"].get(CAMERAS[cam])
            if not rows:
                continue  # the job refuses the scene: it lacks a camera of the plan
            frames = []
            for i, (t_us, path) in enumerate(rows):
                try:
                    jpeg_check(path)
                except (OSError, ValueError) as e:
                    raise ValueError(f"frame {i} of {cam}: {str(e)[:80]}") from None
                frames.append(A.Frame((t_us - scene["t0_us"]) * 1000, path))
            out[cam] = A.Camera(frames=tuple(frames))
        return out

    def measure(self, fetched) -> dict:
        return self._scene(fetched)["facts"]

    def to_ncore(self, fetched, out_dir: Path, meta: dict) -> dict:
        import dataset_ncore as N

        did = A.drive_id(self.source, fetched.scene.id)
        scene = json.loads((Path(fetched.dir) / "scene.json").read_text())
        doc = N.checks_doc(
            did,
            self.source,
            meta.get("run"),
            "origin",
            {**meta.get("licence", {}), "modification": NCORE_MODIFICATION},
            int(scene.get("duration_s") or 20),
        )
        base_us = (fetched.time_base_ns or 0) // 1000
        try:
            args = self._ncore_inputs(fetched, scene, doc)
        except ValueError as e:  # a refused input: checks.json says why, and no sequence is written
            return N.refuse(out_dir, doc, [str(e)[:200]], base_us)
        facts = N.measured(args["t_us"], args["T_rig_world"], base_us, args.pop("lidar_us"))
        if "lidar" in facts:
            facts["lidar"]["count"] = len(args["lidars"])
        return {**N.write(out_dir, doc, base_us=base_us, **args), "measured": facts}

    def _ncore_inputs(self, fetched, scene: dict, doc: dict) -> dict:
        """The arguments of dataset_ncore.write for one scene. ValueError for a missing or bad input."""
        import numpy as np

        import dataset_ncore as N

        if scene["problem"]:
            raise ValueError(scene["problem"])
        poses = scene["poses"]
        t_us = np.array([p[0] for p in poses], np.uint64)
        T_world = np.stack([transform(p[1], p[2]) for p in poses])
        T_rig_world = np.linalg.inv(T_world[0]) @ T_world  # re-based: no position in the sequence
        missing = [
            ch for ch in (*CAMERAS.values(), *LIDARS.values()) if scene["counts"].get(ch) and ch not in scene["calib"]
        ]
        if missing:
            raise ValueError(f"the scene's files of {missing[0]} were not read (--ncore)")
        cal = scene["calib"]
        static = {
            sid: transform(cal[ch]["rotation"], cal[ch]["translation"])
            for sid, ch in (*CAMERAS.items(), *LIDARS.items())
            if ch in cal
        }
        frames, crop = self.streams(fetched, list(CAMERAS)), (0, 0, *ncore_size())
        cameras = {
            cam: (
                intrinsics(cal[CAMERAS[cam]]["K"]),
                N.camera_frames(frames[cam].frames, fetched.time_base_ns, cam, crop=crop),
            )
            for cam in CAMERAS
            if cam in frames
        }
        lidars, models, lidar_us, kept = {}, {}, [], {}
        for lid, ch in LIDARS.items():
            scans = [(t, p) for t, p in scene["frames"].get(ch, [])]
            if not scans:
                continue
            try:
                model = lidar_model(scans, lid)
            except ScanError:  # a bad scan file refuses the scene, as in the writer
                raise
            except ValueError as e:  # no rows: a lidar without its model is left out (NuRec needs the model)
                doc["warnings"].append(f"lidar_model:{str(e)[:160]}")
                continue
            lidars[lid] = _lidar_frames(scans, model)
            models[lid] = {k: v for k, v in model.items() if k not in ("fit", "intensity_scale")}
            kept[lid] = {
                "rows": len(model["row_elevations_rad"]),
                "columns": LIDAR_COLUMNS,
                "rate_hz": model["spinning_frequency_hz"],
                "spin": model["spinning_direction"],
                "row_fit": model["fit"],
            }
            lidar_us = lidar_us or [t for t, _ in scans]
        for sid in list(LIDARS):
            if sid not in lidars:
                static.pop(sid, None)
        doc["conversion"] = {
            "rig": "the provider's vehicle frame (ISO 8855), the ego poses re-based to the first one",
            "camera_model": "ideal pinhole of camera_intrinsic, a global shutter at each frame's time",
            "camera_crop": list(crop),
            "lidars": kept,
            "min_range_m": MIN_RANGE_M,
        }
        seq_meta = {
            "source": self.source,
            "drive": doc["drive"],
            "scene": fetched.scene.id,
            "run": doc["run"],
            "window": dict(doc["window"]),
            "camera_source": doc["camera_source"],
            "licence": doc["licence"],
            "conversion": doc["conversion"],
            "vehicle-bbox": VEHICLE_BBOX,
        }
        return {
            "t_us": t_us,
            "T_rig_world": T_rig_world,
            "static": static,
            "cameras": cameras,
            "lidars": lidars,
            "lidar_models": models or None,
            "meta": seq_meta,
            "lidar_us": lidar_us,
        }


def transform(rotation, translation):
    """The 4 x 4 of a rotation (w, x, y, z) and a translation in metres."""
    import numpy as np

    w, x, y, z = (float(v) for v in rotation)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not n:
        raise ValueError("a rotation of zero length")
    w, x, y, z = w / n, x / n, y / n, z / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = [float(v) for v in translation]
    return T


def ncore_size() -> tuple:
    """(width, height) of each NCore frame: SIZE cut to even, as NuRec's default recipe subsamples the pixels by 2.
    The crop starts at (0, 0), so the provider's pinhole stays valid."""
    return SIZE[0] - SIZE[0] % 2, SIZE[1] - SIZE[1] % 2


def intrinsics(K) -> dict:
    """The NCore ideal pinhole of a rectified camera_intrinsic, the principal point plus half a pixel (NCore's
    pixel-corner origin). A global shutter: the provider's time is where the lidar sweep and the rolling shutter meet
    at the image centre. ValueError for another matrix or a principal point outside the cropped frame."""
    ok = (
        isinstance(K, list)
        and len(K) == 3
        and all(isinstance(r, list) and len(r) == 3 for r in K)
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for r in K for v in r)
    )
    size = ncore_size()
    if ok:
        (fx, s, cx), (z1, fy, cy), last = K
        ok = (
            s == 0
            and z1 == 0
            and list(last) == [0, 0, 1]
            and fx > 0
            and fy > 0
            and 0 < cx < size[0]
            and 0 < cy < size[1]
        )
    if not ok:
        raise ValueError("camera_intrinsic: not a rectified pinhole of the frames")
    return {
        "model": "ideal-pinhole",
        "resolution": list(size),
        "focal_length": [float(fx), float(fy)],
        "principal_point": [float(cx) + 0.5, float(cy) + 0.5],
        "shutter_type": "GLOBAL",
    }


ADAPTER = TruckScenes()
