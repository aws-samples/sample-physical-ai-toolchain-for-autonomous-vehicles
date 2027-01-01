#!/usr/bin/env python3
"""recording.py: the probe and the recording job for the operator's recordings (ROS 1 .bag, a ROS 2 bag directory,
.db3, .mcap)

probe: read only the summary of a recording (the MCAP summary, the ROS 1 index, the bag metadata.yaml, the SQLite
tables). Write the channels, types, counts, approximate rates and span to a manifest, the file's verdict
(docs/design/multi-sensor-ingest.md D1, D2; a local probe also prints the start and end).
run: read the rig topics once, write the outputs on one clock (recording_extract.py, D5), check them
(recording_checks.py, D6, D7) and write the verdict. On a pass, hand the camera videos to split
(validated/…/<camera_id>.mp4.qc.json).
The reads use only the low-level readers of rosbags and the built-in typestore of the rig's ros_distro. AnyReader is
not used: it generates Python from the type definitions in the recording and runs it with exec. A .db3 opens as an
untrusted SQLite file (_harden_sqlite below).

Usage:
  Local:    python3 -I containers/recording/recording.py probe --local-file <file|dir>   (a JSON array, one per unit)
            python3 -I containers/recording/recording.py run --local-dir DIR --rig rig.yaml [--out-dir OUT]
            (DIR: the recording folder, or one .mcap, .bag or .db3 file)
            (prints the verdict. OUT gets the outputs in the layout of a run prefix. Without OUT the outputs go to a
            temp dir that is then deleted.)
  Batch:    B is the restricted bucket, C the data lake (the catalogue); D is raw/source=<source>/drive_id=<id>/.
            The run ID comes from the event (PAI_EVENT_TIME, PAI_EVENT_ID; drive_catalog.job_start).
            python3 recording.py probe --bucket B --catalog C --key D<path>   (<path> is .mcap, .bag or .db3)
            -> validated/ or quarantine/source=<source>/drive_id=<id>/<path>.qc.json (stage probe, no run folder)
            python3 recording.py run --bucket B --catalog C --rig-key Drig.yaml   (stage extract)
            -> extracted/source=<source>/drive_id=<id>/run_id=<run>/ (cameras/, lidars/, signals/, masks/; rig.json,
              calibration.json and verdict.json are readable), on a pass the precise start and end in the private
              record, time_base.json (the NCore window's origin) and last validated/…/<camera_id>.mp4.qc.json (it
              starts split), then
              runs/stage=extract/dt=<dt>/run_id=<run>/run.json and the final status
            Each job fences the drive first (its catalog/drives/ record must be active), the extraction again before
            its hand-off. Readers take the newest PASS extraction by run ID (each run has its own folder).
Exit codes: 0 = written (run is PASS), 1 = reasons (a refused recording, FAIL, a drive fenced at the hand-off, or an
            unexpected error written as error:<type>), 2 = a bad key, a fenced drive or no run records (nothing written)
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find the modules next to this one under python3 -I

import apsw  # noqa: E402  (adds settings to the connections that the rosbags SQLite reader uses)
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from rosbags import rosbag1, rosbag2  # noqa: E402
from rosbags.interfaces import ConnectionExtRosbag1, MessageDefinitionFormat  # noqa: E402
from rosbags.typesys import Stores, get_types_from_idl, get_types_from_msg, get_typestore  # noqa: E402

import recording_checks as checks  # noqa: E402
import recording_extract as extract  # noqa: E402
import recording_rig as rig  # noqa: E402
from qc import drive_catalog  # noqa: E402
from recording_s3 import S3Path, error_code, head  # noqa: E402

MANIFEST_SCHEMA = "physical-ai/recording-manifest"
MCAP_MAGIC = b"\x89MCAP0\r\n"


def _harden_sqlite(conn: apsw.Connection) -> None:
    """Settings for an untrusted SQLite file (SQLite's "Defense Against The Dark Arts"). They apply to every connection
    that rosbags opens. rosbags itself opens read-only and immutable."""
    for op, value in (
        (apsw.SQLITE_DBCONFIG_DEFENSIVE, 1),
        (apsw.SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0),
        (apsw.SQLITE_DBCONFIG_ENABLE_TRIGGER, 0),
        (apsw.SQLITE_DBCONFIG_ENABLE_VIEW, 0),
    ):
        conn.config(op, value)
    conn.execute("PRAGMA cell_size_check=ON")
    try:
        conn.execute("PRAGMA mmap_size=0")
    except apsw.VFSFileClosedError:
        pass  # the rosbags S3 VFS refuses file control. It has no xFetch, so mmap never applies


if not any(getattr(h, "__name__", "") == "_harden_sqlite" for h in apsw.connection_hooks):
    apsw.connection_hooks.append(_harden_sqlite)


class Refused(Exception):
    """A reason not to read the recording (the reasons of the manifest)."""


def mcap_precheck(f) -> tuple[str | None, str | None]:
    """The start of an MCAP file by the specification (magic, the profile of the Header record) and the 37-byte Footer
    at the end (summary_start) -> (profile, reason).

    rosbags reads the whole file to open a file without a summary (meta_scan), and refuses profiles other than ros2
    with a generic error. So this function refuses them first. A malformed file returns (None, None), and rosbags
    decides."""
    try:
        f.seek(0)
        start = f.read(17)
        if len(start) < 17 or start[:8] != MCAP_MAGIC or start[8] != 0x01:
            return None, None
        (length,) = struct.unpack_from("<Q", start, 9)
        body = f.read(min(length, 1 << 16))
        (n,) = struct.unpack_from("<I", body)
        profile = re.sub(r"[^A-Za-z0-9_.-]", "?", body[4 : 4 + n].decode("utf-8", "replace"))[:32]
        if profile != "ros2":
            return profile, f"unsupported_mcap_profile:{profile}"
        f.seek(-37, os.SEEK_END)
        footer = f.read(37)
        if len(footer) != 37 or footer[0] != 0x02 or footer[-8:] != MCAP_MAGIC:
            return profile, None
        (summary_start,) = struct.unpack_from("<Q", footer, 9)
        return profile, None if summary_start else "no_summary"
    except (OSError, ValueError, struct.error):
        return None, None


def _check_mcap(path) -> str | None:
    with path.open("rb") as f:
        profile, reason = mcap_precheck(f)
    if reason:
        raise Refused(reason)
    return profile


class _LocalFile(type(Path())):
    """A local recording file named with a suffix that is not lowercase, such as .MCAP (data upload gives its key the
    lowercase one). rosbags picks its reader by the suffix."""

    @property
    def suffix(self) -> str:
        return super().suffix.lower()


def open_unit(path, kind: str):
    """Open a recording unit (a file or a bag directory) -> (the open reader, {"format", "profile",
    "summary_source"}). A refused recording raises Refused."""
    if isinstance(path, Path) and path.suffix != path.suffix.lower():
        path = _LocalFile(path)
    suffix = "dir" if kind == "bag_dir" else path.suffix
    if suffix == ".bag":
        reader, info = rosbag1.Reader(path), {"format": "rosbag1", "profile": "ros1", "summary_source": "rosbag1-index"}
    elif suffix == ".mcap":
        profile = _check_mcap(path)
        reader, info = rosbag2.Reader(path), {"format": "mcap", "profile": profile, "summary_source": "mcap-summary"}
    elif suffix == ".db3":
        reader, info = (
            rosbag2.Reader(path),
            {"format": "rosbag2-sqlite3", "profile": "ros2", "summary_source": "sqlite-tables"},
        )
    elif suffix == "dir":
        try:
            meta = yaml.safe_load((path / rig.BAG_METADATA).read_text())["rosbag2_bagfile_information"]
            storage, names = meta["storage_identifier"], meta["relative_file_paths"]
            mode = str(meta.get("compression_mode") or "").lower()
        except (yaml.YAMLError, KeyError, TypeError) as e:
            raise Refused("unreadable") from e
        # Compression per file: rosbags would unpack the whole recording to the local disk before it reads
        if mode == "file":
            raise Refused("unsupported_compression")
        for name in names:
            if str(name).endswith(".mcap") and (path / PurePosixPath(str(name)).name).exists():
                _check_mcap(path / PurePosixPath(str(name)).name)
        reader = rosbag2.Reader(path)
        info = {
            "format": "rosbag2-sqlite3" if storage == "sqlite3" else str(storage),
            "profile": "ros2",
            "summary_source": "rosbag2-metadata",
        }
    else:
        raise Refused("unreadable")
    try:
        reader.open()
    except (rosbag1.ReaderError, rosbag2.ReaderError, FileNotFoundError) as e:
        raise Refused("unindexed_bag" if "not indexed" in str(e) else "unreadable") from e
    return reader, info


def _manifest(source: dict) -> dict:
    return {
        "schema": MANIFEST_SCHEMA,
        "schema_version": 1,
        "source": source,
        "format": None,
        "profile": None,
        "summary_source": None,
        "start_ns": 0,
        "end_ns": 0,
        "message_count": 0,
        "channels": [],
        "reasons": [],
    }


def _refused_manifest(path, kind: str, source: dict, reason: str) -> dict:
    guess = {".bag": "rosbag1", ".mcap": "mcap", ".db3": "rosbag2-sqlite3"}
    return {
        **_manifest(source),
        "format": "rosbag2" if kind == "bag_dir" else guess.get(path.suffix.lower()),
        "reasons": [reason],
    }


def describe(reader, info: dict, source: dict) -> dict:
    """The summary of an open reader -> a manifest (the rate is count / seconds over the file's span: approximate)."""
    m = {**_manifest(source), **info}
    count = reader.message_count
    if count:
        m.update(start_ns=reader.start_time, end_ns=reader.end_time - 1, message_count=count)
    span_s = (m["end_ns"] - m["start_ns"]) / 1e9
    channels: dict[tuple[str, str], dict] = {}
    for c in reader.connections:
        encoding = "ros1" if isinstance(c.ext, ConnectionExtRosbag1) else c.ext.serialization_format
        e = channels.setdefault(
            (c.topic, c.msgtype),
            {"topic": c.topic, "type": c.msgtype, "encoding": encoding, "count": 0, "definition": "none"},
        )
        e["count"] += c.msgcount
        if c.msgdef.format != MessageDefinitionFormat.NONE:
            e["definition"] = "embedded"
    for e in channels.values():
        e["rate_hz_approx"] = round(e["count"] / span_s, 3) if span_s > 0 else 0.0
        e["supported"] = e["type"] in rig.SUPPORTED_TYPES
    m["channels"] = [channels[k] for k in sorted(channels)]
    return m


def shared_manifest(m: dict) -> dict:
    """The manifest as a readable record: the file's span (span_ns) in place of its start and end (ns since the
    epoch). Absolute times stay out of the shared records (the source's metadata_policy); the private record keeps
    them (_time_base)."""
    out = {k: v for k, v in m.items() if k not in ("start_ns", "end_ns")}
    return {**out, "span_ns": m["end_ns"] - m["start_ns"]}


def probe(path, kind: str, source: dict) -> dict:
    """The manifest of one unit. A refused recording has its reason in reasons (format from the extension)."""
    try:
        reader, info = open_unit(path, kind)
    except Refused as r:
        return _refused_manifest(path, kind, source, str(r))
    try:
        return describe(reader, info, source)
    finally:
        reader.close()


def probe_local(target: str) -> int:
    root = Path(target)
    if root.is_dir():  # the units by their data upload keys
        plan = rig.upload_plan(root)
        rig.warn_links(plan)
        units, errors, where = plan["units"], plan["errors"], lambda u: rig.unit_path(plan, u)
    else:
        units, errors, where = [{"path": root.name, "kind": "file"}], [], lambda u: root
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    manifests = [probe(where(u), u["kind"], {"path": u["path"]}) for u in units]
    print(json.dumps(manifests, indent=1))
    return 1 if errors or any(m["reasons"] for m in manifests) else 0


def _restricted_key(L, key: str, template: str):
    """The event's key, unquoted, and its layout values when it is a key of template whose path the recording readers
    take (recording_rig.REL_PATH); else None."""
    key = urllib.parse.unquote(key or "")
    p = L.parse_key("restricted", key)
    if not p or p["template"] != template or ("path" in p and not rig.REL_PATH.fullmatch(p["path"])):
        return key, None
    return key, p


def _start(dc, s3, catalog: str, stage: str, key: str, drive_id: str, env):
    """(catalogue store, Job) after the fence and the run records; None if refused (printed)."""
    store = dc.RC.Boto3Store(catalog, dc.RC.host_region(env) or "", client=s3)
    try:
        dc.fence(store, drive_id)
        return store, dc.job_start(store, stage, key, env)
    except (ValueError, dc.RC.CatalogError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return None


def _readable(L, doc: dict, trim=()) -> bytes:
    """A readable record's body, under READABLE_MAX_BYTES (else it could archive): the fields of trim are emptied in
    order, and named in trimmed, until it fits."""
    body = json.dumps(doc, indent=1, default=str).encode()
    for k in trim:
        if len(body) < L.READABLE_MAX_BYTES:
            break
        doc = {**doc, k: [] if isinstance(doc.get(k), list) else {}, "trimmed": [*doc.get("trimmed", []), k]}
        body = json.dumps(doc, indent=1, default=str).encode()
    return body


def probe_s3(s3, bucket: str, catalog: str, key: str, env=None) -> int:
    dc = drive_catalog()
    key, p = _restricted_key(dc.L, key, "raw")
    if not p or not key.endswith(rig.RECORDING_SUFFIXES):
        print(f"unexpected key: {key[:200]!r}", file=sys.stderr)
        return 2
    started = _start(dc, s3, catalog, "probe", key, p["drive_id"], env)
    if started is None:
        return 2
    store, job = started
    entry = head(s3, bucket, key)
    source = {"uri": f"s3://{bucket}/{key}", "bytes": None, "etag": None, "version_id": None}
    try:
        if entry is None:
            manifest = {**_manifest(source), "reasons": ["unreadable"]}
        else:
            source.update(bytes=entry["bytes"], etag=entry["etag"], version_id=entry["version_id"])
            manifest = probe(S3Path(s3, bucket, key, {key: entry}), "file", source)
    except Exception as e:  # a result too: a rerun gives the same
        manifest = {**_manifest(source), "reasons": [f"error:{type(e).__name__}"]}
    manifest = shared_manifest(manifest)
    manifest.update(file=p["path"], drive_id=p["drive_id"], run_id=job.run_id, time_base=p["drive_id"])
    passed = not manifest["reasons"]
    out = dc.L.qc_key(passed, p["source"], p["drive_id"], p["path"])
    s3.put_object(Bucket=bucket, Key=out, Body=_readable(dc.L, manifest, ("channels",)), ContentType="application/json")
    print(json.dumps(manifest, indent=1))
    print(f"wrote s3://{bucket}/{out}")
    dc.job_end(store, job, succeeded=True, passed=passed)
    return 0 if passed else 1


# --- The recording job: one read-through, checks, verdict and quarantine --------------------------------------
VERDICT_SCHEMA = "physical-ai/recording-qc"
RUN_SCHEMA = "physical-ai/run-manifest"  # run.json (scripts/lineage/run_manifest.py SCHEMA)
TF_STATIC = "/tf_static"
UPLOAD_THREADS = 8  # LiDAR frame uploads during the read-through (tune from a measured read)
CONTENT_TYPES = {".mp4": "video/mp4", ".parquet": "application/vnd.apache.parquet", ".json": "application/json"}
# ncore_convert.py reads it: the NCore window's START_S counts from it
TIME_BASE_FILE = "time_base.json"


def typestore_for(distro: str):
    """The built-in typestore of the rig's ros_distro (static rosbags modules; no definition from the recording is
    registered)."""
    return get_typestore(Stores.ROS1_NOETIC if distro == "noetic" else Stores[f"ROS2_{distro.upper()}"])


def _embedded_types(conn) -> dict:
    fmt, text = conn.msgdef
    if fmt == MessageDefinitionFormat.MSG:
        return get_types_from_msg(text, conn.msgtype)
    sep = "=" * 80 + "\n"
    parts = [p.split("\n", 1)[1] for p in text.split(sep)[1:]] if text.startswith(f"{sep}IDL: ") else [text]
    types: dict = {}
    for idl in parts:
        types.update(get_types_from_idl(idl))
    return types


def definition_status(conn, typestore, ros_version: int) -> str:
    """Compare the type definitions of the recording with the built-in typestore -> "ok", "mismatch" or "unavailable"
    (a recording without definitions).

    If there is a digest (the ROS 1 md5, the ROS 2 RIHS01), compare it. Else parse the embedded definition for its
    syntax only and compare field by field (the same comparison as AnyReader). Typestore.register is not called: no
    Python generated from the recording's text runs with exec."""
    t = conn.msgtype
    if t not in typestore.fielddefs:
        return "mismatch"
    if conn.digest and (ros_version == 1 or conn.digest.startswith("RIHS01_")):
        want = typestore.generate_msgdef(t)[1] if ros_version == 1 else typestore.hash_rihs01(t)
        return "ok" if conn.digest == want else "mismatch"
    if conn.msgdef.format == MessageDefinitionFormat.NONE:
        return "unavailable"
    try:
        embedded = _embedded_types(conn)
    except Exception:  # an unreadable definition cannot show a match (fail closed)
        return "mismatch"
    if t not in embedded:
        return "mismatch"
    for name, (_, fields) in embedded.items():
        have = typestore.fielddefs.get(name)
        if have and [(f[0].lower(), f[1]) for f in have[1]] != [(f[0].lower(), f[1]) for f in fields]:
            return "mismatch"
    return "ok"


def _info_fields(msg) -> dict:
    """The CameraInfo values to compare (D / K / R / P in ROS 1, d / k / r / p in ROS 2)."""

    def get(name):
        return getattr(msg, name) if hasattr(msg, name) else getattr(msg, name.upper())

    return {
        "width": int(msg.width),
        "height": int(msg.height),
        "distortion_model": str(msg.distortion_model),
        **{n: [float(x) for x in get(n)] for n in ("d", "k", "r", "p")},
        "binning": [int(msg.binning_x), int(msg.binning_y)],
        "roi": [int(msg.roi.x_offset), int(msg.roi.y_offset), int(msg.roi.height), int(msg.roi.width)],
    }


def camera_model(sensor: dict, info: dict | None) -> dict | None:
    """The camera of the clock check -> {"model": "pinhole" | "fisheye", "K", "D", "width"} (None if not usable).
    The values come from recording_extract.intrinsics, as for calibration.json (info = scan's {"first": CameraInfo
    values})."""
    intr, _ = extract.intrinsics(sensor, info)
    if intr is None:
        return None
    (fx, fy), (cx, cy) = intr["focal_length"], intr["principal_point"]
    if fx <= 0 or fy <= 0:
        return None
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    if intr["model"] == "opencv-fisheye":
        model, D = "fisheye", intr["radial_coeffs"]
    else:  # the OpenCV distortion order k1 k2 p1 p2 k3 k4 k5 k6 (ideal-pinhole has no distortion)
        k, p = intr.get("radial_coeffs", [0.0] * 6), intr.get("tangential_coeffs", [0.0, 0.0])
        model, D = "pinhole", [k[0], k[1], *p, *k[2:]]
    return {"model": model, "K": K, "D": np.array(D, float), "width": int(intr["resolution"][0])}


def _scaled(cam: dict, f: int) -> dict:
    """The intrinsics of the image scaled down by 1/f (keeps the pixel centres)."""
    K = cam["K"].copy()
    K[0, 0], K[1, 1] = K[0, 0] / f, K[1, 1] / f
    K[0, 2], K[1, 2] = (K[0, 2] + 0.5) / f - 0.5, (K[1, 2] + 0.5) / f - 0.5
    return {**cam, "K": K}


def _gray(msg, width: int) -> tuple[np.ndarray, int] | None:
    """A scaled-down grey image and its scale factor (width near 800). None for an encoding that cannot be read. JPEG
    and PNG decode at the reduced size. An Image goes through recording_extract.decode_image, as in the extraction."""
    import cv2

    f = 1 if width <= 800 else 2 if width <= 1600 else 4
    if hasattr(msg, "format"):  # CompressedImage
        if not re.search(r"jpe?g|png", str(msg.format), re.I):
            return None
        flag = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4}[f]
        img = cv2.imdecode(np.asarray(msg.data, np.uint8), flag)
        return None if img is None else (img, f)
    try:
        img = extract.decode_image(msg)
    except extract.Unsupported:
        return None
    if img is None:
        return None
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if f > 1:
        h, w = g.shape
        g = cv2.resize(g, (-(-w // f), -(-h // f)), interpolation=cv2.INTER_AREA)
    return g, f


def mid_exposure_us(t_us: int, sensor: dict) -> float:
    """The mid-exposure time (the middle of the same interval as the timing file; t for a global shutter)."""
    start, end = extract.exposure_us(t_us, sensor)
    return (start + end) / 2


class _CameraTrack:
    """For the clock check: decode the frames of a camera with intrinsics at ≤ clock_rate_hz to scaled-down grey, and
    collect the rotation speed between 2 consecutive frames for each interval of mid-exposure times."""

    def __init__(self, sensor: dict):
        self.sensor = sensor
        self.stride = max(1, round(sensor["rate_hz"] / checks.LIMITS["clock_rate_hz"]))
        self.cam = camera_model(sensor, None)  # inline in the rig; scan adds the CameraInfo values from the first one
        self.n, self.prev = 0, None
        self.t0, self.t1, self.rate = [], [], []
        self.undecoded = 0

    def frame(self, msg, t_us: int) -> None:
        self.n += 1
        if self.cam is None or (self.n - 1) % self.stride:
            return
        try:
            decoded = _gray(msg, self.cam["width"])
        except Exception:  # count and skip a broken image (an OpenCV error)
            decoded = None
        if decoded is None:
            self.undecoded += 1
            self.prev = None
            return
        gray, f = decoded
        t = mid_exposure_us(t_us, self.sensor)
        if self.prev is not None and t > self.prev[1]:
            angle = checks.camera_rotation(self.prev[0], gray, _scaled(self.cam, f))
            if angle is not None:
                self.t0.append(self.prev[1])
                self.t1.append(t)
                self.rate.append(angle / ((t - self.prev[1]) / 1e6))
        self.prev = (gray, t)


def decoded_topics(rig_: dict, typestore) -> set[str]:
    """The topics that the read-through decodes: the rig sensors and CameraInfo, and /tf_static (if the distro's
    typestore has TFMessage; the Noetic store does not, so ROS 1 calibration comes from the rig's transforms)."""
    sensors = rig_["sensors"].values()
    tf = {TF_STATIC} if rig.TF_MESSAGE in typestore.fielddefs else set()
    infos = {s["intrinsics"] for s in sensors if isinstance(s.get("intrinsics"), str)}
    return {s["topic"] for s in sensors} | infos | tf


def _decoded(conn, topics: set[str]) -> bool:
    return conn.topic in topics and (conn.topic != TF_STATIC or conn.msgtype == rig.TF_MESSAGE)


def scan(readers, rig_: dict, typestore, ros_version: int, out=None) -> dict:
    """Read only the decoded_topics, once, in log-time order over all readers (heapq.merge). Each message goes to out
    (recording_extract.Extraction) with the time of its sensor (the extraction outputs)."""
    sensors = rig_["sensors"]
    by_topic = {s["topic"]: sid for sid, s in sensors.items()}
    info_of = {
        s["intrinsics"]: sid for sid, s in sensors.items() if s["type"] == "camera" and isinstance(s["intrinsics"], str)
    }
    topics = decoded_topics(rig_, typestore)
    deserialize = typestore.deserialize_ros1 if ros_version == 1 else typestore.deserialize_cdr
    imu = next((sid for sid, s in sensors.items() if s["type"] == "imu"), None)
    series = {sid: {"log_us": [], "stamp_us": [], "frame_id": None, "undecodable": 0} for sid in sensors}
    rotation = {sid: ([], []) for sid, s in sensors.items() if sid == imu or s["type"] == "odometry"}
    tracks = {sid: _CameraTrack(s) for sid, s in sensors.items() if s["type"] == "camera" and imu}
    infos: dict[str, dict] = {}
    tf_undecodable = 0
    streams = []
    for r in readers:
        conns = [c for c in r.connections if _decoded(c, topics)]
        if conns:  # in rosbags an empty list means "all"
            streams.append(r.messages(connections=conns))
    for conn, log_ns, raw in heapq.merge(*streams, key=lambda m: m[1]):
        if conn.topic == TF_STATIC:
            try:
                if out is not None:
                    out.tf_static(deserialize(raw, conn.msgtype))
            except Exception:  # count an unreadable /tf_static (a T_sensor_rig without its edge becomes missing)
                tf_undecodable += 1
            continue
        sid = by_topic.get(conn.topic) or info_of[conn.topic]
        try:
            msg = deserialize(raw, conn.msgtype)
        except Exception:  # count a broken message (format:undecodable)
            series[sid]["undecodable"] += 1
            continue
        if conn.topic in info_of:
            fields = _info_fields(msg)
            if sid not in infos:
                infos[sid] = {"first": fields, "changed": False}
                if sid in tracks and tracks[sid].cam is None:
                    tracks[sid].cam = camera_model(sensors[sid], infos[sid])
            elif fields != infos[sid]["first"]:
                infos[sid]["changed"] = True
            continue
        s, d = sensors[sid], series[sid]
        stamp_us = int(msg.header.stamp.sec) * 10**6 + int(msg.header.stamp.nanosec) // 1000
        d["log_us"].append(log_ns // 1000)
        d["stamp_us"].append(stamp_us)
        d["frame_id"] = d["frame_id"] or str(msg.header.frame_id)
        # A header.stamp before 2000 (a clock since boot) falls back to log time (warning stamp:<id>:<n>:log_time)
        t_us = stamp_us if s["time"] == "header" and stamp_us >= checks.LIMITS["min_stamp_us"] else log_ns // 1000
        if out is not None:
            out.message(sid, msg, t_us, stamp_us, log_ns // 1000)
        if sid in rotation:
            if sid == imu or hasattr(msg, "twist"):  # a PoseStamped has no twist: no rotation series
                w = msg.angular_velocity if sid == imu else msg.twist.twist.angular
                rotation[sid][0].append(t_us)
                rotation[sid][1].append(math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z))
        elif sid in tracks:
            tracks[sid].frame(msg, t_us)
    return {
        "series": series,
        "imu": imu,
        "rotation": rotation,
        "tracks": tracks,
        "camera_info": infos,
        "tf_undecodable": tf_undecodable,
    }


def _sensor_findings(found: dict, rig_: dict) -> tuple[dict, list]:
    """The read-through results -> (the checks of the verdict, the findings)."""
    sensors, series = rig_["sensors"], found["series"]
    logs = [d["log_us"] for d in series.values() if d["log_us"]]
    span_us = (max(x[-1] for x in logs) - min(x[0] for x in logs)) if logs else 0
    out, findings = {"sensors": {}}, []
    for sid, s in sensors.items():
        d = series[sid]
        max_gap = checks.LIMITS["max_gap_s_poses"] if sid == rig_["poses"] else checks.LIMITS["max_gap_s"]
        m, f = checks.sensor_checks(sid, d["log_us"], d["stamp_us"], s["rate_hz"], s["time"], span_us, max_gap)
        m.update(frame_id=d["frame_id"], undecodable=d["undecodable"])
        if d["undecodable"]:
            f.append(checks.Finding(f"format:undecodable:{s['topic']}:{d['undecodable']}", (sid,)))
        out["sensors"][sid] = m
        findings += f
    if found.get("tf_undecodable"):
        findings.append(checks.Finding(f"format:undecodable:{TF_STATIC}:{found['tf_undecodable']}"))
    for sid, info in found["camera_info"].items():
        findings += checks.camera_info_checks(sid, info)
    out["clock"] = []
    imu = found["imu"]
    if imu:
        gyro_t, gyro_w = found["rotation"][imu]
        out["turning_s"] = checks.turning_s(gyro_t, gyro_w)
        pairs = [(sid, t.t0, t.t1, t.rate) for sid, t in found["tracks"].items() if t.cam is not None]
        pairs += [(sid, t, t, w) for sid, (t, w) in found["rotation"].items() if sid != imu and t]
        for sid, t0, t1, rate in pairs:
            res = {"pair": [sid, imu], **checks.clock_lag(t0, t1, rate, gyro_t, gyro_w, 1 / sensors[sid]["rate_hz"])}
            out["clock"].append(res)
            findings += checks.clock_findings((sid, imu), res)
        for sid, t in found["tracks"].items():
            if t.undecoded:
                findings.append(checks.Finding(f"decode:{sid}:{t.undecoded}", (sid,), warn=True))
    return out, findings


def _output_findings(rig_: dict, measured: dict, done: dict) -> tuple[dict, list]:
    """Check the extraction outputs (D6) -> (the checks of the verdict, the findings): the camera frames, the offsets
    between the sensors, the rig origin (a sample of LiDAR points turned into the rig frame), poses, LiDAR point times,
    GNSS. The pose findings, and no camera or LiDAR that the NCore job could take (no_sensors), block NCore only; the
    others are warnings (a camera that NCore cannot take is left out of it)."""
    sensors, cal, inputs = rig_["sensors"], done["calibration"]["sensors"], done["inputs"]
    out, findings, ground, usable = {"calibration": {}, "lidar_timing": {}, "gnss": {}}, [], [], []
    sweeps = {}
    for sid, s in sensors.items():
        f = []
        frames = done["sensors"][sid].get("frames", 0)
        if s["type"] == "camera":
            out["calibration"][sid], f = checks.camera_frame(sid, cal[sid])
            usable += [sid] if frames and not f else []
        elif s["type"] == "lidar":
            usable += [sid] if frames and cal[sid]["T_sensor_rig"] is not None and not s["deskewed"] else []
            d, T = inputs[sid], cal[sid]["T_sensor_rig"]
            out["lidar_timing"][sid], f = checks.lidar_timing(sid, s, d["t_us"], d["start_us"], d["end_us"])
            if not f and len(d["t_us"]):  # point times that the check rejects give no sweep
                sweeps[sid] = checks.lidar_sweep_ms(s, d["t_us"], d["end_us"])
            if T is not None:  # p_rig = R · p_sensor + t
                T = np.asarray(T, float)
                ground.append(d["ground_xyz"] @ T[:3, :3].T + T[:3, 3])
        elif s["type"] == "gnss":
            d = inputs[sid]
            out["gnss"][sid], f = checks.gnss_checks(sid, d["status"], d["cov_0"], d["cov_4"], d["cov_type"])
        findings += f
    medians = {
        sid: m["latency_ms"]["median"]
        for sid, m in measured["sensors"].items()
        if "latency_ms" in m and sensors[sid]["time"] == "header"
    }
    cameras = [sid for sid, s in sensors.items() if s["type"] == "camera"]
    turning_s = checks.low_turning(cameras, measured)
    known, out["sensor_offsets_ms"], f = checks.checked_offsets(
        medians, cameras, sweeps, measured["clock"], turning_s is not None
    )
    out["known_delays_ms"] = {sid: round(v, 1) for sid, v in known.items()}
    findings += f
    if turning_s is not None:
        findings.append(checks.Finding(f"low_turning:{turning_s:.1f}s", warn=True))
    out["rig_origin"], f = checks.rig_origin(np.concatenate(ground) if ground else np.empty((0, 3)))
    findings += f + ([] if usable else [checks.Finding("no_sensors", ncore=True)])
    poses = rig_["poses"]
    return out, findings + checks.poses_checks(poses, measured["sensors"].get(poses), cal.get(poses))


def check_drive(
    units: list[tuple[str, object, str, dict]],
    rig_text: str,
    mask_exists,
    out_dir: Path,
    findings: list | None = None,
    on_file=None,
) -> dict:
    """Extract and check one drive (the same locally and in the recording job). units = [(name, path, kind, source)].

    In order: files (the caller's findings), the rig, the recordings and the ego masks, the formats and type
    definitions, too_long. If any of these gives a FAIL, there is no read-through. The read-through writes the outputs
    to out_dir (each LiDAR frame goes to on_file when it is written), checks the times of each sensor and checks the
    outputs (_output_findings). -> {"verdict", "reasons", "warnings", "ncore_ready", "ncore_blockers", "checks",
    "sources", "rig", "extraction"} (extraction only after a read-through: {"files", "cameras"})"""
    findings = list(findings or [])
    result = {"checks": {"limits": checks.LIMITS}, "sources": [], "rig": None, "extraction": None}
    readers = []
    try:
        if not any(not f.warn for f in findings):
            for name, path, kind, source in units:
                try:
                    reader, info = open_unit(path, kind)
                except Refused as r:
                    result["sources"].append(_refused_manifest(path, kind, source, str(r)))
                    findings.append(checks.Finding(f"format:{r}:{name}"))
                    continue
                readers.append(reader)
                result["sources"].append(describe(reader, info, source))
            rig_, errors = rig.check_rig(rig_text, result["sources"], mask_exists)
            result["rig"] = rig_
            findings += [checks.Finding(f"rig:{e}") for e in errors]
            if rig_ is not None and not errors:
                version = rig.ros_version_of(result["sources"])
                typestore = typestore_for(rig_["ros_distro"])
                wanted = decoded_topics(rig_, typestore)
                status, rank = {}, ("ok", "unavailable", "mismatch")  # for more connections on 1 topic, the worst
                for r in readers:
                    for c in r.connections:
                        if _decoded(c, wanted):
                            st = definition_status(c, typestore, version)
                            status[c.topic] = max(st, status.get(c.topic, "ok"), key=rank.index)
                result["checks"]["definitions"] = status
                findings += [
                    checks.Finding(f"format:type_mismatch:{t}") for t, st in sorted(status.items()) if st == "mismatch"
                ]
                started = [m["start_ns"] for m in result["sources"] if m["message_count"]]
                span_s = (max(m["end_ns"] for m in result["sources"]) - min(started)) / 1e9 if started else 0.0
                if span_s > checks.LIMITS["max_recording_s"]:
                    findings.append(checks.Finding(f"too_long:{span_s:.0f}"))
                if not any(not f.warn for f in findings):
                    out = extract.Extraction(rig_, out_dir, on_file)
                    passed = scan(readers, rig_, typestore, version, out)
                    measured, found = _sensor_findings(passed, rig_)
                    result["checks"].update(measured)
                    done = out.finish(passed["camera_info"])
                    result["checks"]["extraction"] = done["sensors"]
                    result["extraction"] = {"files": done["files"], "cameras": done["cameras"]}
                    checked, outputs = _output_findings(rig_, measured, done)
                    result["checks"].update(checked)
                    findings += found + done["findings"] + outputs
    finally:
        for r in readers:
            r.close()
    result["verdict"], result["reasons"], result["warnings"] = checks.verdict(findings, result["rig"])
    result["ncore_ready"], result["ncore_blockers"] = checks.ncore_readiness(result["verdict"], findings)
    return result


def _ego_masks(result: dict) -> list[str]:
    """The cameras whose ego mask is copied to the run prefix after a read-through (ego_mask: true in the rig)."""
    if result["extraction"] is None:
        return []
    return [sid for sid, s in result["rig"]["sensors"].items() if s.get("ego_mask")]


def run_local(root: Path, rig_path: str, out_dir: str | None) -> int:
    """The same extraction and checks as the recording job, locally. out_dir gets the layout of a run prefix (a temp
    dir if not given)."""
    if out_dir and Path(out_dir).is_dir() and any(Path(out_dir).iterdir()):
        print(f"--out-dir {out_dir} is not empty (an earlier run's files would mix with this one's)", file=sys.stderr)
        return 2
    plan = rig.upload_plan(root)  # the units as data upload sends them
    rig.warn_links(plan)
    units, errors = plan["units"], plan["errors"]
    findings = [checks.Finding(f"files:{e}") for e in errors + ([] if units else ["no_recording_files"])]
    with tempfile.TemporaryDirectory() as td:
        out = Path(out_dir or td)
        out.mkdir(parents=True, exist_ok=True)
        result = check_drive(
            [(u["path"], rig.unit_path(plan, u), u["kind"], {"path": u["path"]}) for u in units],
            Path(rig_path).read_text(),
            lambda sid: (plan["root"] / rig.MASKS_DIR / f"{sid}.png").is_file(),
            out,
            findings,
        )
        for sid in _ego_masks(result):
            (out / rig.MASKS_DIR).mkdir(exist_ok=True)
            shutil.copyfile(plan["root"] / rig.MASKS_DIR / f"{sid}.png", out / rig.MASKS_DIR / f"{sid}.png")
        if result["rig"] is not None:
            (out / "rig.json").write_text(json.dumps({**result["rig"], "source": {"path": rig_path}}, indent=1))
    print(json.dumps(result, indent=1, default=str))
    return 0 if result["verdict"] == "PASS" else 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _listed_files(s3, bucket: str, raw: str) -> tuple[dict, list[str], list]:
    """upload.json (raw/…/upload.json; raw: the drive's raw/ prefix) and a HeadObject of each of its files -> (object
    table, paths, findings). A size that differs is an incomplete_upload."""
    key = f"{raw}upload.json"
    entry = head(s3, bucket, key)
    if entry is None:
        return {}, [], [checks.Finding("files:no_file_list")]
    if entry["bytes"] > rig.RIG_MAX_BYTES:
        return {}, [], [checks.Finding("files:bad_file_list")]
    try:
        files, errors = rig.parse_files(json.loads(S3Path(s3, bucket, key, {key: entry}).read_bytes()))
    except ValueError:
        files, errors = [], ["bad_file_list"]
    table, findings = {}, [checks.Finding(f"files:{e}") for e in errors]
    for path, size in files:
        e = head(s3, bucket, f"{raw}{path}")
        if e is None or e["bytes"] != size:
            findings.append(checks.Finding(f"files:incomplete_upload:{path}"))
        else:
            table[f"{raw}{path}"] = e
    return table, [p for p, _ in files], findings


def _upload(s3, bucket: str, key: str, local: Path) -> None:
    s3.upload_file(
        str(local), bucket, key, ExtraArgs={"ContentType": CONTENT_TYPES.get(local.suffix, "application/octet-stream")}
    )


class _Uploader:
    """During the read-through, upload each LiDAR frame when it is written and delete it (it does not fill the local
    disk). UPLOAD_THREADS threads; when the pending uploads reach twice that, the read-through waits. The first
    failure is raised at the next put or at the end of the with. key_of(rel): the frame's key."""

    def __init__(self, s3, bucket: str, key_of, root: Path):
        self.target = (s3, bucket, key_of, root)
        self.pool = ThreadPoolExecutor(UPLOAD_THREADS)
        self.slots = threading.Semaphore(2 * UPLOAD_THREADS)
        self.error: BaseException | None = None

    def put(self, rel: str) -> None:
        if self.error:
            raise self.error
        self.slots.acquire()
        self.pool.submit(self._one, rel)

    def _one(self, rel: str) -> None:
        try:
            s3, bucket, key_of, root = self.target
            _upload(s3, bucket, key_of(rel), root / rel)
            (root / rel).unlink()
        except BaseException as e:
            self.error = self.error or e
        finally:
            self.slots.release()

    def __enter__(self) -> _Uploader:
        return self

    def __exit__(self, exc_type, *_) -> None:
        self.pool.shutdown(wait=True)
        if exc_type is None and self.error:
            raise self.error


class _Drive(NamedTuple):
    """One drive of the restricted bucket and the extraction run: the layout's keys of its files."""

    L: object
    source: str
    drive_id: str
    run_id: str

    @property
    def raw(self) -> str:
        return self.L.drive_prefix("raw", self.source, self.drive_id)

    @property
    def out(self) -> str:
        return self.L.drive_prefix("extracted", self.source, self.drive_id, self.run_id)

    def key(self, rel: str) -> str:
        """An output of the run: a readable record (EXTRACTED_RECORDS) or a payload file (no reserved name)."""
        if rel in self.L.EXTRACTED_RECORDS:
            return self.L.extracted_record_key(self.source, self.drive_id, self.run_id, rel)
        return self.L.payload_key("extracted", self.source, self.drive_id, rel, run_id=self.run_id)


def _judge(s3, bucket: str, d: _Drive, rig_ref: dict, work: Path) -> dict:
    """Read the rig by version, fix each file of upload.json by version, and run check_drive (outputs go to work and
    are uploaded to the run's folder). Copy the ego masks from raw/ by version, and write rig.json last."""
    entry = head(s3, bucket, rig_ref["key"])
    if entry is None or entry["bytes"] > rig.RIG_MAX_BYTES:
        return check_drive([], "", None, work, [checks.Finding("rig:missing" if entry is None else "rig:too_large")])
    text = S3Path(s3, bucket, rig_ref["key"], {rig_ref["key"]: entry}).read_bytes()
    rig_ref.update(version_id=entry["version_id"], sha256=hashlib.sha256(text).hexdigest())
    table, paths, findings = _listed_files(s3, bucket, d.raw)
    units, _, errors = rig.recording_units(paths)
    findings += [checks.Finding(f"files:{e}") for e in errors + ([] if units or findings else ["no_recording_files"])]

    def unit(u: dict) -> tuple:
        key = d.raw.rstrip("/") + ("" if u["path"] == "." else f"/{u['path']}")
        source = {
            "uri": f"s3://{bucket}/{key}",
            **(
                {"bytes": table[key]["bytes"], "etag": table[key]["etag"], "version_id": table[key]["version_id"]}
                if key in table
                else {}
            ),
        }
        return u["path"], S3Path(s3, bucket, key, table), u["kind"], source

    masks: dict[str, dict] = {}  # the mask versions that the rig check saw: copy those

    def mask_exists(sid: str) -> bool:
        e = head(s3, bucket, f"{d.raw}{rig.MASKS_DIR}/{sid}.png")
        if e is not None:
            masks[sid] = e
        return e is not None

    with _Uploader(s3, bucket, d.key, work) as up:
        result = check_drive(
            [unit(u) for u in units], text.decode("utf-8", "replace"), mask_exists, work, findings, up.put
        )
    for rel in (result["extraction"] or {}).get("files", []):
        _upload(s3, bucket, d.key(rel), work / rel)
    for sid in _ego_masks(result):
        src = {
            "Bucket": bucket,
            "Key": f"{d.raw}{rig.MASKS_DIR}/{sid}.png",
            **({"VersionId": masks[sid]["version_id"]} if masks[sid]["version_id"] else {}),
        }
        s3.copy_object(Bucket=bucket, Key=d.key(f"{rig.MASKS_DIR}/{sid}.png"), CopySource=src)
    if result["rig"] is not None:
        s3.put_object(
            Bucket=bucket,
            Key=d.key("rig.json"),
            ContentType="application/json",
            Body=_readable(d.L, {**result["rig"], "source": rig_ref}),
        )
    return result


def _span(result: dict) -> tuple:
    """(earliest start, latest end) in ns since the epoch of the recording's sources, or (None, None)."""
    got = [m for m in result.get("sources") or () if m.get("message_count")]
    return (min(m["start_ns"] for m in got), max(m["end_ns"] for m in got)) if got else (None, None)


def _time_base(s3, bucket: str, d: _Drive, result: dict) -> int | None:
    """The drive's time base (ns since the epoch) from its private record (only the extract role reads it), else the
    recording's earliest start. The record gets the precise start and end of this extraction with
    If-Match on the version that was read (a failed write keeps the record as it was)."""
    key = d.L.private_drive_key(d.drive_id)
    start, end = _span(result)
    try:
        r = s3.get_object(Bucket=bucket, Key=key)
        doc, etag = json.loads(r["Body"].read(rig.RIG_MAX_BYTES + 1)), r.get("ETag")
    except Exception as e:  # no record, or not readable: the recording's start
        print(
            f"warning: no private record s3://{bucket}/{key} ({error_code(e) or type(e).__name__}): the time base "
            "is the recording's start"
        )
        return start
    base = doc.get("time_base_ns") if isinstance(doc, dict) else None
    if (
        isinstance(doc, dict)
        and start is not None
        and etag
        and (doc.get("start_ns"), doc.get("end_ns")) != (start, end)
    ):
        try:
            s3.put_object(
                Bucket=bucket,
                Key=key,
                IfMatch=etag,
                ContentType="application/json",
                Body=json.dumps(
                    {**doc, "start_ns": start, "end_ns": end, "extract_run_id": d.run_id}, indent=1, sort_keys=True
                ).encode(),
            )
        except Exception as e:
            print(f"warning: the private record keeps its earlier values ({error_code(e) or type(e).__name__})")
    return base if isinstance(base, int) and not isinstance(base, bool) else start


def _run_json(d: _Drive, bucket: str, final: dict, rig_ref: dict, upload: str) -> dict:
    """run.json of the extraction (the fields of scripts/lineage/run_manifest.py that its readers take)."""
    run_uri = f"s3://{bucket}/{d.L.run_prefix('extract', d.run_id, 'restricted')}"
    return {
        "schema": RUN_SCHEMA,
        "schema_version": 2,
        "stage": "extract",
        "run_id": d.run_id,
        "status": "SUCCEEDED",
        "exit_code": 0 if final["verdict"] == "PASS" else 1,
        "started": final["started"],
        "finished": final["finished"],
        "run_uri": run_uri,
        "manifest_uri": run_uri + "run.json",
        "parents": [],
        "inputs": [
            {"uri": f"s3://{bucket}/{rig_ref['key']}", "name": "rig", "version_id": rig_ref["version_id"]},
            {"uri": f"s3://{bucket}/{upload}", "name": "upload"},
        ],
        "outputs": [{"uri": final["outputs"], "name": "extraction"}],
        "models": [],
        "containers": [],
        "params": {
            "drive": d.drive_id,
            "source": d.source,
            "verdict": final["verdict"],
            "ncore_ready": final["ncore_ready"],
        },
        "timings": [],
    }


def run_job(s3, bucket: str, catalog: str, rig_key: str, env=None) -> int:
    """The recording job (for each raw/…/rig.yaml that arrives; docs/design/multi-sensor-ingest.md D4, D6).

    The fence and the run records first. Every run writes its own folder extracted/…/run_id=<run>/, so a later rig
    upload never mixes with an earlier run; readers take the newest PASS by run ID. verdict.json goes after the
    outputs, then on a pass the private record's start and end, the fence again and last
    validated/…/<camera_id>.mp4.qc.json for each camera (split sees only complete videos; t0_ns is the camera's first
    frame after the drive's time base, expected_cameras the cameras that it hands off). run.json and the final status
    end it. A killed job leaves no verdict.json, and its status goes lost after the job timeout."""
    dc = drive_catalog()
    rig_key, p = _restricted_key(dc.L, rig_key, "rig_yaml")
    if not p:
        print(f"unexpected key: {rig_key[:200]!r}", file=sys.stderr)
        return 2
    started_job = _start(dc, s3, catalog, "extract", rig_key, p["drive_id"], env)
    if started_job is None:
        return 2
    store, job = started_job
    d = _Drive(dc.L, p["source"], p["drive_id"], job.run_id)
    ident = {
        "schema": VERDICT_SCHEMA,
        "schema_version": 1,
        "drive": d.drive_id,
        "run": d.run_id,
        "drive_id": d.drive_id,
        "source": d.source,
        "run_id": d.run_id,
        "time_base": d.drive_id,
    }
    started = _now()
    rig_ref = {"key": rig_key, "version_id": None, "sha256": None}
    outputs = f"s3://{bucket}/{d.out}"
    try:
        with tempfile.TemporaryDirectory() as work:
            result = _judge(s3, bucket, d, rig_ref, Path(work))
    except Exception as e:  # an unexpected error is a FAIL verdict too
        result = {
            "verdict": "FAIL",
            "reasons": [f"error:{type(e).__name__}"],
            "warnings": [],
            "checks": {"limits": checks.LIMITS},
            "sources": [],
            "extraction": None,
        }
    cameras = (result["extraction"] or {}).get("cameras", {}) if result["verdict"] == "PASS" else {}
    final = {
        **ident,
        "verdict": result["verdict"],
        "reasons": result["reasons"],
        "warnings": result["warnings"],
        "ncore_ready": result.get("ncore_ready", False),
        "ncore_blockers": result.get("ncore_blockers", []),
        # The cameras that go to split and the anonymise job (their manifests below)
        "passed_cameras": sorted(cameras),
        "checks": result["checks"],
        "s3_source": f"s3://{bucket}/{rig_key}",
        "rig": rig_ref,
        "sources": [shared_manifest(m) for m in result["sources"]],
        "outputs": outputs,
        "started": started,
        "finished": _now(),
    }
    verdict_key = d.key("verdict.json")
    s3.put_object(
        Bucket=bucket,
        Key=verdict_key,
        ContentType="application/json",
        Body=_readable(d.L, final, ("sources", "checks")),
    )
    print(
        json.dumps(
            {
                k: final[k]
                for k in ("drive_id", "run_id", "verdict", "reasons", "warnings", "ncore_ready", "ncore_blockers")
            },
            indent=1,
        )
    )
    print(f"wrote s3://{bucket}/{verdict_key}")
    handed = final["verdict"] == "PASS"
    if handed:
        base = _time_base(s3, bucket, d, result)
        try:
            dc.fence(store, d.drive_id)
        except dc.RC.CatalogError as e:
            print(f"refused: {e}: no camera goes to split", file=sys.stderr)
            handed = False
    if handed:
        if base is not None:  # the window origin of the NCore job (an absolute time, so a payload of the run)
            s3.put_object(
                Bucket=bucket,
                Key=d.key(TIME_BASE_FILE),
                ContentType="application/json",
                Body=json.dumps(
                    {"schema_version": 1, "drive_id": d.drive_id, "time_base": d.drive_id, "time_base_ns": base}
                ).encode(),
            )
        # A QC-format manifest starts split (or the anonymisation). timing maps the clip time to the sensor time
        for sid, cam in cameras.items():
            key = d.L.qc_key(True, d.source, d.drive_id, f"{sid}.mp4")
            t0 = None if base is None or cam.get("t0_us") is None else cam["t0_us"] * 1000 - base
            s3.put_object(
                Bucket=bucket,
                Key=key,
                ContentType="application/json",
                Body=_readable(
                    d.L,
                    {
                        **cam["qc"],
                        "file": cam["mp4"],
                        "s3_source": outputs + cam["mp4"],
                        "timing": outputs + cam["timing"],
                        "extraction": f"s3://{bucket}/{verdict_key}",
                        "run_id": d.run_id,
                        "drive_id": d.drive_id,
                        "source": d.source,
                        "camera": sid,
                        "time_base": d.drive_id,
                        "t0_ns": t0,
                        "expected_cameras": sorted(cameras),
                    },
                    ("checks",),
                ),
            )
            print(f"wrote s3://{bucket}/{key}")
    run_json = _run_json(d, bucket, final, rig_ref, d.L.upload_key(d.source, d.drive_id))
    dc.job_end(
        store,
        job,
        succeeded=True,
        passed=final["verdict"] == "PASS",
        run_store=dc.RC.Boto3Store(bucket, store.region, client=s3),
        run_json=run_json,
    )
    return 0 if handed else 1


def _s3_client():
    import boto3

    return boto3.client("s3")


def main(argv: list[str] | None = None, s3=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="recording manifest of a local recording or of one raw/ object")
    p.add_argument("--local-file", help="a recording file or a directory of recordings")
    p.add_argument("--bucket", help="the restricted bucket")
    p.add_argument("--catalog", help="the data lake bucket (the drive records and the run records)")
    p.add_argument("--key", help="raw/source=<source>/drive_id=<id>/<path>.mcap|.bag|.db3")
    r = sub.add_parser("run", help="extraction and checks of one drive: local (prints the verdict) or the job")
    r.add_argument("--local-dir", help="the recording folder, or one .mcap, .bag or .db3 file")
    r.add_argument("--rig", help="rig.yaml (with --local-dir)")
    r.add_argument("--out-dir", help="an empty directory for the outputs (with --local-dir; default: a temporary one)")
    r.add_argument("--bucket", help="the restricted bucket")
    r.add_argument("--catalog", help="the data lake bucket (the drive records and the run records)")
    r.add_argument("--rig-key", help="raw/source=<source>/drive_id=<id>/rig.yaml")
    args = ap.parse_args(argv)
    if args.cmd == "probe":
        if args.local_file:
            return probe_local(args.local_file)
        if not (args.bucket and args.catalog and args.key):
            ap.error("--local-file, or --bucket, --catalog and --key")
        return probe_s3(s3 or _s3_client(), args.bucket, args.catalog, args.key)
    if args.local_dir:
        if not args.rig:
            ap.error("--local-dir needs --rig")
        return run_local(Path(args.local_dir), args.rig, args.out_dir)
    if not (args.bucket and args.catalog and args.rig_key):
        ap.error("--local-dir and --rig, or --bucket, --catalog and --rig-key")
    return run_job(s3 or _s3_client(), args.bucket, args.catalog, args.rig_key)


if __name__ == "__main__":
    sys.exit(main())
