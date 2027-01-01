#!/usr/bin/env python3
"""ncore_convert.py: the extraction of the operator's recording (one run of the recording job) -> an NCore (V4) sequence

docs/design/multi-sensor-ingest.md D8, D9, D11. It reads the extraction ("Extraction layout"), writes one window as
one sequence the way ncore_write.py does, and checks it with a read-back, projection images and a pair of check videos
(the checks after conversion).

  Window: START_S seconds after the drive's time base (the extraction's time_base.json; without it, the first
      odometry pose), DURATION_S seconds long (default WINDOW_S). The sequence interval is from the first to the last
      pose in the window. world is the first rig pose of the window (re-based as PAI does). The sequence ID is
      <drive>_t<START_S>_d<DURATION_S>.
  Georeference: georeference.json from GNSS (recording_georef.py, D10). If it is ok, also the edge world ->
      world_global (ECEF).
  Sensors: all cameras and LiDARs of the rig (each in its own store). A LiDAR with deskewed: true, a sensor with no
      T_sensor_rig and a camera without intrinsics or an optical frame (recording_checks.camera_frame, the verdict's
      rule) are dropped with a warning. With -c anonymise=true, so is a camera whose video the verdict did not pass
      (passed_cameras): the anonymise job never blurs it. IMU, GNSS and odometry are not NCore sensors (odometry is the
      trajectory; IMU and GNSS stay in signals/).
  Cameras: decode only the window's part of the mp4 (seek to a keyframe) and write each frame that is not filled as
      JPEG (quality 93). The exposure intervals come from the timing file. With -c anonymise=true the source is the
      data lake's anonymised/source=<s>/drive_id=<id>/<camera_id>.mp4 (only if its .anon.json names this run's mp4 as
      original).
  LiDAR: read only the .npy files of the window's frames. Time of each point = start_us + t_rel_us (clipped to the
      frame interval). Each lidar gets a lidar model, which NuRec needs to train on its rays: a regular angle grid
      measured on the window's rays (lidar_grid_model), with each ray's cell; checks.json lidar_models has its size.
  Poses: their jitter between frames (recording_checks.pose_quality, against the IMU's gyro when the rig has one)
      goes into checks.json as pose_quality, and above its limits as the warning poses:jitter:p95=<deg>deg,max=<deg>deg.
      Their path (recording_checks.pose_path): odometry jumps and turns back, with their times and the longest clean
      span, go into checks.json as pose_path, and as the warnings poses:jump:… and poses:foldback:….

Usage:
  Local:    python3 -I containers/recording/ncore_convert.py convert --extraction-dir DIR --drive D [--start-s S]
              [--duration-s N] --out OUT     (DIR = the output of recording.py run --out-dir. OUT gets the layout of
              an NCore run: sequence/ and checks/. The window counts from the first pose. No verdict gate. Needs
              nvidia-ncore and the CPU torch.)
  Batch:    python3 ncore_convert.py prefix --catalog C   (run_ncore.sh, first: the IDs, the window and the drive's
              fence; prints the output folder ncore/source=<s>/drive_id=<id>/run_id=<RUN_ID>/)
            python3 ncore_convert.py job --bucket B --catalog C --camera-source extracted|anonymised --records FILE
              (B the restricted bucket, C the data lake; env RUN_ID, NCORE_SOURCE, NCORE_DRIVE, NCORE_EXTRACT_RUN,
              NCORE_START_S, NCORE_DURATION_S from data ncore)
              -> s3://B/ncore/source=<s>/drive_id=<id>/run_id=<RUN_ID>/sequence/, georeference.json,
              checks/projection_*.png, checks/camera_<camera>.mp4 and checks/lidar_bev_<lidar>.mp4 (bev_video), and
              last checks/checks.json (readable: no absolute time, no position)
Exit codes: 0 = PASS, 1 = FAIL (a refused input, a failed read-back, an unexpected error: checks.json has the reason;
            or a drive fenced before checks.json), 2 = a bad env var or argument, or a fenced drive (nothing written)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
# The sibling modules under python3 -I: the job's /tmp, or scripts/ and scripts/transfer_ncore/ in the repository
for _d in (
    HERE,
    os.path.normpath(os.path.join(HERE, "..", "..", "scripts")),
    os.path.normpath(os.path.join(HERE, "..", "..", "scripts", "transfer_ncore")),
):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

import recording_rig as rig  # noqa: E402  (both use the standard library only: sync-plan runs without numpy)
from recording_s3 import RangeReader, head  # noqa: E402

WINDOW_S = 20  # the PhysicalAI-AV clip length, which the NuRec presets match
JPEG_QUALITY = 93  # the same as the PAI converter
SAMPLE_FRAMES = 5  # JPEG frames per camera for the size estimate
RAY_BYTES = 32  # one LiDAR ray (direction 12, time 8, distance 4, intensity 4, model element 4; uncompressed)
# lidar_grid_model: a regular grid fits any lidar, also a flash lidar whose rows bend. Above LIDAR_GRID_SHARED of a
# frame's rays in one cell, the grid is coarser than the lidar
LIDAR_MODEL_FRAMES = 10
LIDAR_GRID_DEG = 0.25
LIDAR_GRID_SHARED = 0.02
DISK_SHARE = 0.9  # of the output volume's free space
STANDSTILL_MPS = 0.2  # projection images: standstill below this rig speed
MOTION_MPS = 2.0  # projection images: motion at or above this rig speed
# The check videos (bev_video). BEV_RANGE_M is the metres on each side of the rig origin
VIDEO_FPS_MAX = 10
VIDEO_S_MAX = 20
VIDEO_MAX_W, VIDEO_MAX_H = 1280, 720
VIDEO_CRF = 23
BEV_CRF = 30  # dense lidar rings cost many bits: at 30 they still read, at about half the size of 23
BEV_RANGE_M = 50.0
BEV_PX = 720
BEV_HEIGHT_M = 4.0
BEV_SCALE_M = 10  # the scale bar
# Height colours from the ground up (RGB), the same as scripts/annotation/overlay.py
BEV_COLOURS = ((40, 60, 200), (0, 200, 255), (60, 220, 60), (255, 230, 0), (255, 40, 40))
CHECKS_SCHEMA = "physical-ai/ncore-checks"
CAMERA_SOURCES = ("extracted", "anonymised")
NPY = re.compile(r"\d+\.npy")  # lidars/<id>/<end_us>.npy (goes into a key)
# A payload, not a record: it holds an absolute time
TIME_BASE_FILE = "time_base.json"
# What checks.json keeps of georeference.json: no position, no matrices
GEOREF_FIELDS = (
    "status",
    "reasons",
    "gnss_sensor",
    "fixes_used",
    "sigma_m",
    "baseline_m",
    "rms_m",
    "z_rms_m",
    "limits",
)
READABLE_MAX_BYTES = 128 * 1024  # = stacks/layout.py READABLE_MAX_BYTES: checks.json is a readable record
# What `data ncore-export` copies besides the sequence and checks.json
EXPORT_EXTRA = re.compile(
    rf"georeference\.json|checks/projection_{rig.SENSOR_ID.pattern}_(?:standstill|motion)\.png"
    rf"|checks/(?:camera|lidar_bev)_{rig.SENSOR_ID.pattern}\.mp4"
)
# The sequence's content identity (an S3 ETag is no content hash). data ncore-export checks each copied file against
# it, and NuRec records its dataset input by it
SEQUENCE_SHA256 = "sequence.sha256"
_HEX64 = re.compile(r"[0-9a-f]{64}")


class Refused(Exception):
    """A reason not to convert (the reasons of checks.json; args holds the reasons). convert() sets warnings: the
    per-sensor warnings gathered before the refusal, so a FAIL says which sensors were skipped and why."""

    warnings: tuple[str, ...] = ()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def sequence_sha256(seq_dir: Path) -> str | None:
    """Write seq_dir/sequence.sha256 (the sorted <file><TAB><sha256> lines of the other files of the folder) and return
    its own sha256; None without the folder."""
    if not seq_dir.is_dir():
        return None
    files = sorted(p.name for p in seq_dir.iterdir() if p.is_file() and p.name != SEQUENCE_SHA256)
    body = "".join(f"{name}\t{file_sha256(seq_dir / name)}\n" for name in files).encode()
    (seq_dir / SEQUENCE_SHA256).write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def sequence_lines(body: bytes, want_sha256: str) -> dict[str, str] | None:
    """The bytes of a sequence.sha256 -> {file: sha256}; None unless they hash to want_sha256 (checks.json) and every
    line is <file><TAB><64 hex>."""
    if hashlib.sha256(body).hexdigest() != want_sha256:
        return None
    out = {}
    for line in body.decode("utf-8", "replace").splitlines():
        name, _, sha = line.partition("\t")
        if not (name and _HEX64.fullmatch(sha)):
            return None
        out[name] = sha
    return out


def sequence_id(drive: str, start_s: int, duration_s: int) -> str:
    return f"{drive}_t{start_s}_d{duration_s}"


def store_pattern(seq: str) -> re.Pattern:
    """Store names of a sequence, <seq>.ncore4[-<sensor_id>].zarr.itar (the ncore_write.py layout; data sync-ncore
    copies them)."""
    return re.compile(rf"{re.escape(seq)}\.ncore4(?:-{rig.SENSOR_ID.pattern})?\.zarr\.itar")


# --- Input: a local extraction, and an extraction run in the restricted bucket ------------------------------------
class LocalRun:
    """The output of recording.py run --out-dir (the same layout as an extraction run)."""

    def __init__(self, root):
        self.root = Path(root)

    def has(self, rel: str) -> bool:
        return (self.root / rel).is_file()

    def read(self, rel: str) -> bytes:
        return (self.root / rel).read_bytes()

    def video(self, cid: str):
        return open(self.root / "cameras" / f"{cid}.mp4", "rb")


class S3Run:
    """extracted/…/run_id=<run>/ of the restricted bucket (prefix) and, with -c anonymise=true, the drive's blurred
    videos in the data lake (lake, anonymised: the drive's anonymised/ prefix). It reads named keys only and never
    lists. Every read is of the version that one HeadObject returned. inputs are the run.json inputs (URI, name,
    version read)."""

    def __init__(self, s3, bucket: str, prefix: str, lake: str | None = None, anonymised: str = ""):
        self.s3, self.bucket, self.prefix, self.lake, self.anonymised = s3, bucket, prefix, lake, anonymised
        self.entries: dict[tuple[str, str], dict] = {}
        self.videos: dict[str, tuple[str, str]] = {}  # camera -> (bucket, key) of its anonymised mp4
        self.inputs: list[tuple[str, str, dict]] = []

    def head(self, key: str, bucket: str | None = None) -> dict | None:
        b = bucket or self.bucket
        if (b, key) not in self.entries:
            entry = head(self.s3, b, key)
            if entry is None:
                return None
            self.entries[(b, key)] = entry
        return self.entries[(b, key)]

    def _entry(self, key: str, bucket: str | None = None) -> dict:
        entry = self.head(key, bucket)
        if entry is None:
            raise Refused(f"missing:{key}")
        return entry

    def has(self, rel: str) -> bool:
        return self.head(self.prefix + rel) is not None

    def read_key(self, key: str, bucket: str | None = None) -> bytes:
        b = bucket or self.bucket
        entry = self._entry(key, b)
        version = {"VersionId": entry["version_id"]} if entry.get("version_id") else {}
        data = self.s3.get_object(Bucket=b, Key=key, **version)["Body"].read()
        if not NPY.fullmatch(key.rsplit("/", 1)[-1]):  # for LiDAR frames the table (frames.parquet) is the record
            self._record(b, key)
        return data

    def read(self, rel: str) -> bytes:
        return self.read_key(self.prefix + rel)

    def video(self, cid: str):
        b, key = self.videos.get(cid, (self.bucket, f"{self.prefix}cameras/{cid}.mp4"))
        reader = io.BufferedReader(RangeReader(self.s3, b, key, self._entry(key, b)))
        self._record(b, key)
        return reader

    def _record(self, b: str, key: str) -> None:
        """Add an input to run.json once: the URI, the name (the path relative to the run prefix) and the version."""
        uri = f"s3://{b}/{key}"
        if any(u == uri for u, *_ in self.inputs):
            return
        e = self.entries[(b, key)]
        name = key[len(self.prefix) :] if b == self.bucket and self.prefix and key.startswith(self.prefix) else key
        self.inputs.append(
            (
                uri,
                name,
                {"resolved": True, "etag": e["etag"].strip('"'), "version_id": e["version_id"], "size": e["bytes"]},
            )
        )

    def use_anonymised(self, cid: str, frames: int) -> None:
        """Use the data lake's anonymised/…/<cid>.mp4 as the camera video. Only if the .anon.json is PASS, names this
        run's cameras/<cid>.mp4 as original, and the masked mp4 has the frame count of the timing file (each fails
        closed)."""
        key = f"{self.anonymised}{cid}.mp4"
        if (
            not (self.lake and self.anonymised)
            or self.head(f"{key}.anon.json", self.lake) is None
            or self.head(key, self.lake) is None
        ):
            raise Refused(f"anonymised_missing:{cid}")
        if not anonymised_fresh(
            json.loads(self.read_key(f"{key}.anon.json", self.lake)),
            f"s3://{self.bucket}/{self.prefix}cameras/{cid}.mp4",
        ):
            raise Refused(f"anonymised_stale:{cid}")
        self.videos[cid] = (self.lake, key)
        import av

        with self.video(cid) as f, av.open(f, format="mp4") as c:  # the one MP4 demuxer, not a probe
            if c.streams.video[0].frames != frames:
                raise Refused(f"anonymised_frames:{cid}")


def anonymised_fresh(doc, original: str) -> bool:
    """An anonymised/…/<cid>.mp4.anon.json of the data lake (anonymise.py writes it last) is PASS and names original
    (this extraction run's cameras/<cid>.mp4 in the restricted bucket)."""
    return isinstance(doc, dict) and doc.get("verdict") == "PASS" and (doc.get("original") or {}).get("uri") == original


def passed_cameras(verdict: dict) -> set[str] | None:
    """The cameras whose video the verdict passed to split and to the anonymise job (None for a verdict written before
    the list: then every rig camera counts, fail closed)."""
    cams = verdict.get("passed_cameras")
    return set(cams) if isinstance(cams, list) and all(isinstance(c, str) for c in cams) else None


def anonymised_waiting(rig_doc: dict, anon_json, extracted: str, passed: set[str] | None = None) -> list[str]:
    """With -c anonymise=true: the rig cameras that the verdict passed (passed_cameras; None: every one) whose blurred
    video the job would refuse (use_anonymised), because the anonymise job has not written it for this extraction run
    yet. anon_json(cid) -> the .anon.json document or None; extracted: s3://<restricted bucket>/<the run's
    extracted/…/run_id=<run>/>. data ncore and data status wait for an empty list."""
    return [
        cid
        for cid, s in sorted((rig_doc.get("sensors") or {}).items())
        if isinstance(s, dict)
        and s.get("type") == "camera"
        and (passed is None or cid in passed)
        and not anonymised_fresh(anon_json(cid), f"{extracted}cameras/{cid}.mp4")
    ]


# --- Window, cameras, LiDAR ---------------------------------------------------------------------------------------
def _table(data: bytes, columns: list[str] | None = None) -> dict:
    import pyarrow.parquet as pq

    return pq.read_table(io.BytesIO(data), columns=columns).to_pydict()


def rig_trajectory(odom: dict, T_child_rig, start_s: int, duration_s: int, base_us: int | None = None):
    """Odometry parquet columns (t_us x y z qx qy qz qw) and T_child_rig -> (t_us uint64 (N,), T_rig_world float32
    (N, 4, 4)).

    Window = [start_s, start_s + duration_s) seconds from the drive's time base (base_us; None: the first pose).
    T_rig_odom = T_child_odom · T_child_rig⁻¹;
    world is the first pose of the window (T_rig_world(t) = T_rig_odom(t₀)⁻¹ · T_rig_odom(t)). Fewer than 2 poses in
    the window give window_outside_poses. The window and the poses use the same functions as the georeference
    (recording_georef), so the world_global edge points to the same world."""
    import numpy as np
    from recording_georef import rig_poses, window_us

    t = np.asarray(odom["t_us"], np.int64)
    if not len(t):
        raise Refused("window_outside_poses")
    start, end = window_us(t, start_s, duration_s, base_us)
    idx = np.flatnonzero((t >= start) & (t < end))
    if len(idx) < 2:
        raise Refused("window_outside_poses")
    T = rig_poses({k: np.asarray(odom[k])[idx] for k in ("x", "y", "z", "qx", "qy", "qz", "qw")}, T_child_rig)
    T = np.linalg.inv(T[0]) @ T
    T[:, 3, :] = (0.0, 0.0, 0.0, 1.0)
    return t[idx].astype(np.uint64), T.astype(np.float32)


def gyro_window(run, imu: str, interval: tuple[int, int]) -> tuple:
    """signals/<imu>.parquet -> (t_us, ω (N, 3) in rad/s) of the samples within 1 s of the interval, or () with fewer
    than two (pose_quality then measures without the gyro)."""
    import numpy as np
    import pyarrow.parquet as pq

    tab = pq.read_table(io.BytesIO(run.read(f"signals/{imu}.parquet")), columns=["t_us", "wx", "wy", "wz"])
    t = tab.column("t_us").to_numpy()
    w = np.column_stack([tab.column(c).to_numpy(zero_copy_only=False) for c in ("wx", "wy", "wz")]).astype(float)
    keep = (t >= interval[0] - 10**6) & (t <= interval[1] + 10**6) & np.isfinite(w).all(axis=1)
    return (t[keep], w[keep]) if keep.sum() >= 2 else ()


def _overlaps(start: int, end: int, interval: tuple[int, int]) -> bool:
    return end >= interval[0] and start <= interval[1]


def camera_rows(timing: dict, interval: tuple[int, int]) -> dict[int, tuple[int, int]]:
    """Timing file columns -> {mp4 frame number: (start_us, end_us)}: the recorded frames (not filled) that overlap
    the interval."""
    return {
        int(i): (int(s), int(e))
        for i, s, e, filled in zip(timing["frame"], timing["start_us"], timing["end_us"], timing["filled"])
        if not filled and _overlaps(int(s), int(e), interval)
    }


def ncore_intrinsics(intr: dict) -> dict:
    """One camera of calibration.json -> its NCore intrinsics. calibration.json keeps the values as ROS CameraInfo,
    OpenCV and the rig's inline intrinsics give them: pixel centres at whole numbers. NCore's pinhole and fisheye
    models start at 0.0 at the top-left corner of the first pixel (NCore docs/data/conventions.rst), so the principal
    point moves by half a pixel."""
    cx, cy = intr["principal_point"]
    return {**intr, "principal_point": [float(cx) + 0.5, float(cy) + 0.5]}


def camera_frames(file, rows: dict[int, tuple[int, int]], rate_hz: float, quality: int = JPEG_QUALITY):
    """Only the rows frames of the mp4 -> iter of (JPEG, "jpeg", start_us, end_us). It seeks to the keyframe before
    the first frame (a ranged-read file reads only the window and 1 GOP). mp4 frame number =
    round(pts × time_base × rate)."""
    if not rows:
        return
    import av
    import cv2

    rate = Fraction(rate_hz).limit_denominator(1001)  # the same frame rate as recording_extract.CameraWriter
    first, last = min(rows), max(rows)
    with av.open(file, format="mp4") as c:  # the one MP4 demuxer: a crafted file cannot pick another
        vs = c.streams.video[0]
        c.seek(int(Fraction(first) / rate / vs.time_base), stream=vs, backward=True, any_frame=False)
        for frame in c.decode(vs):
            i = round(frame.pts * vs.time_base * rate)
            if i > last:
                break
            if i in rows:
                ok, jpeg = cv2.imencode(".jpg", frame.to_ndarray(format="bgr24"), [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise ValueError(f"jpeg encode of frame {i}")
                yield (jpeg.tobytes(), "jpeg", *rows[i])


def lidar_rows(table: dict, interval: tuple[int, int]) -> list[tuple[str, int, int, int]]:
    """LiDAR frame table -> the frames that overlap the interval [(file, start_us, end_us, points)]."""
    out = []
    for f, s, e, n in zip(table["file"], table["start_us"], table["end_us"], table["points"]):
        if _overlaps(int(s), int(e), interval):
            if not NPY.fullmatch(str(f)):
                raise ValueError(f"lidar frame name {f!r}")
            out.append((str(f), int(s), int(e), int(n)))
    return out


def lidar_frames(run, lid: str, rows):
    """Read only the .npy files of rows (allow_pickle=False) -> iter of (xyz, intensity, t_us uint64, start_us,
    end_us)."""
    import numpy as np

    for f, start, end, _n in rows:
        pts = np.load(io.BytesIO(run.read(f"lidars/{lid}/{f}")), allow_pickle=False)
        if pts.ndim != 2 or pts.shape[1] != 5:
            raise ValueError(f"lidar frame {lid}/{f}: shape {pts.shape}")
        pts = pts[np.linalg.norm(pts[:, :3], axis=1) > 0]
        t = np.clip(start + np.rint(pts[:, 4].astype(np.float64)), start, end).astype(np.uint64)
        yield pts[:, :3], pts[:, 3], t, start, end


def _angles_deg(xyz):
    """(elevation, azimuth) in degrees of each ray of xyz (N, 3) in the lidar's frame."""
    import numpy as np

    d = np.asarray(xyz, np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    return np.degrees(np.arcsin(np.clip(d[:, 2], -1.0, 1.0))), np.degrees(np.arctan2(d[:, 1], d[:, 0]))


def _wrap_deg(a):
    """Angles in degrees -> [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def lidar_grid_model(run, lid: str, rows) -> dict | None:
    """The lidar model of lid (LIDAR_GRID_DEG above; ncore_write.lidar_parameters reads its NCore keys): rows of
    descending elevation and columns of clockwise azimuth, LIDAR_GRID_DEG apart, over the rays of up to
    LIDAR_MODEL_FRAMES of the window's frames (rows of lidar_rows), and the median frame rate as the spin rate (a
    flash lidar takes all its rays at once). Also grid_deg, frames, and shared: the largest share of one sampled
    frame's rays that share a cell. None for fewer than 2 frames or no rays."""
    import math

    import numpy as np

    if len(rows) < 2:
        return None
    pick = sorted({round(i) for i in np.linspace(0, len(rows) - 1, min(LIDAR_MODEL_FRAMES, len(rows)))})
    frames = [xyz for xyz, *_ in lidar_frames(run, lid, [rows[i] for i in pick]) if len(xyz)]
    if not frames:
        return None
    el, az = _angles_deg(np.vstack(frames))
    centre = math.degrees(math.atan2(np.sin(np.radians(az)).mean(), np.cos(np.radians(az)).mean()))
    rel = _wrap_deg(az - centre)
    step = LIDAR_GRID_DEG
    top, first = min(float(el.max()), 90.0), float(rel.max())
    # the nearest cell of each ray (lidar_grid_elements rounds) lies inside the grid
    n_rows = round((top - float(el.min())) / step) + 1
    n_cols = min(round((first - float(rel.min())) / step) + 1, round(360 / step))
    rate = 1e6 / float(np.median(np.diff([end for _f, _s, end, _n in rows])))
    model = {
        "spinning_frequency_hz": round(rate, 3),
        "spinning_direction": "cw",
        "row_elevations_rad": [math.radians(top - k * step) for k in range(n_rows)],
        "column_azimuths_rad": [math.radians(float(_wrap_deg(centre + first - k * step))) for k in range(n_cols)],
        "row_azimuth_offsets_rad": [0.0] * n_rows,
        "grid_deg": step,
        "frames": len(frames),
    }
    shared = 0.0
    for xyz in frames:
        e = lidar_grid_elements(xyz, model).astype(np.int64)
        _, n = np.unique(e[:, 0] * n_cols + e[:, 1], return_counts=True)
        shared = max(shared, float(n[n > 1].sum()) / len(e))
    return {**model, "shared": round(shared, 4)}


def lidar_grid_elements(xyz, model: dict):
    """(row, column) uint16 (N, 2) of lidar_grid_model's grid for each ray: its nearest row and column, clipped to the
    grid (a ray outside the sampled frames' field of view gets the nearest edge)."""
    import math

    import numpy as np

    el, az = _angles_deg(xyz)
    step, n_rows, n_cols = model["grid_deg"], len(model["row_elevations_rad"]), len(model["column_azimuths_rad"])
    top, first = math.degrees(model["row_elevations_rad"][0]), math.degrees(model["column_azimuths_rad"][0])
    gap = max(0.0, 360.0 - n_cols * step) / 2  # the azimuths that the grid does not cover, half on each side
    row = np.clip(np.rint((top - el) / step), 0, n_rows - 1)
    col = np.clip(np.rint((np.mod(first - az + gap, 360.0) - gap) / step), 0, n_cols - 1)
    return np.stack([row, col], axis=1).astype(np.uint16)


def with_elements(frames, model: dict):
    """The frames of lidar_frames with each ray's (row, column) of the model (ncore_write.write_sequence stores it)."""
    for xyz, intensity, t, start, end in frames:
        yield xyz, intensity, t, start, end, lidar_grid_elements(xyz, model)


def free_bytes(path) -> int:
    return shutil.disk_usage(path).free


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _mask(run, cid: str, resolution) -> object:
    """The ego mask (the supplier's file comes from raw/ as it is). Open only a file with the PNG signature, with the
    Pillow PNG plugin only, and check the size in the header before the decode (no other format decoder gets it)."""
    from PIL import Image

    data = run.read(f"{rig.MASKS_DIR}/{cid}.png")
    if not data.startswith(PNG_SIGNATURE):
        raise Refused(f"mask_not_png:{cid}")
    img = Image.open(io.BytesIO(data), formats=["PNG"])
    if list(img.size) != [int(x) for x in resolution]:
        raise Refused(f"mask_size:{cid}")
    img.load()
    return img


def convert(
    run,
    drive: str,
    start_s: int,
    duration_s: int,
    out: Path,
    camera_source: str = "extracted",
    meta: dict | None = None,
    base_us: int | None = None,
    passed: set[str] | None = None,
) -> dict:
    """Extraction -> out/sequence/ (the sequence) and out/checks/ (the projection images). Returns the checks.json
    items other than the verdict, with reasons and warnings (georeference: its state and fit counts). base_us: the
    drive's time base (µs), where the window's START_S counts from (None: the first pose). passed: the verdict's
    passed_cameras (anonymised source only). An input refused before any write is Refused (nothing written), with the
    warnings gathered until then."""
    warnings: list[str] = []
    try:
        return _convert(run, drive, start_s, duration_s, out, camera_source, meta, base_us, passed, warnings)
    except Refused as r:
        r.warnings = tuple(warnings)
        raise


def _convert(
    run,
    drive: str,
    start_s: int,
    duration_s: int,
    out: Path,
    camera_source: str,
    meta: dict | None,
    base_us: int | None,
    passed: set[str] | None,
    warnings: list[str],
) -> dict:
    from recording_checks import camera_frame, pose_path, pose_quality

    rig_doc = json.loads(run.read("rig.json"))
    cal = json.loads(run.read("calibration.json"))["sensors"]
    cams, lids = [], []
    for sid, s in rig_doc["sensors"].items():
        if s["type"] not in ("camera", "lidar"):
            continue
        if not rig.SENSOR_ID.fullmatch(sid):  # a sensor ID becomes part of keys and store names
            raise Refused("bad_sensor_id")
        entry = cal.get(sid) or {}
        data = f"cameras/{sid}.frames.parquet" if s["type"] == "camera" else f"lidars/{sid}.frames.parquet"
        if s["type"] == "lidar" and s.get("deskewed"):
            warnings.append(f"lidar_deskewed_skipped:{sid}")  # NCore and NuRec would correct it again by point time
        elif s["type"] == "camera" and (skip := [f.reason for f in camera_frame(sid, entry)[1]]):
            warnings += skip  # the verdict's own warnings
        elif entry.get("T_sensor_rig") is None:
            warnings.append(f"no_T_sensor_rig_skipped:{sid}")
        elif s["type"] == "camera" and camera_source == "anonymised" and passed is not None and sid not in passed:
            warnings.append(f"not_anonymised_skipped:{sid}")  # its video did not pass, so nothing blurs it
        elif not run.has(data):
            warnings.append(f"no_frames_skipped:{sid}")
        else:
            (cams if s["type"] == "camera" else lids).append(sid)
    if not cams and not lids:
        raise Refused("no_sensors")
    poses = rig_doc.get("poses")
    if not poses or (cal.get(poses) or {}).get("T_sensor_rig") is None or not run.has(f"signals/{poses}.parquet"):
        raise Refused("poses:missing")

    timing = {
        cid: _table(run.read(f"cameras/{cid}.frames.parquet"), ["frame", "start_us", "end_us", "filled"])
        for cid in cams
    }
    if camera_source == "anonymised":
        for cid in cams:
            run.use_anonymised(cid, len(timing[cid]["frame"]))
    odom = _table(run.read(f"signals/{poses}.parquet"), ["t_us", "x", "y", "z", "qx", "qy", "qz", "qw"])
    t_us, T_rig_world = rig_trajectory(odom, cal[poses]["T_sensor_rig"], start_s, duration_s, base_us)
    interval = (int(t_us[0]), int(t_us[-1]))
    # NuRec trains on these poses: jitter is a warning
    imu = next(
        (sid for sid, s in rig_doc["sensors"].items() if s["type"] == "imu" and run.has(f"signals/{sid}.parquet")), None
    )
    jitter, quality = pose_quality(t_us, T_rig_world, *(gyro_window(run, imu, interval) if imu else ()))
    warnings += jitter
    # AlpaSim's recorded route refuses odometry jumps and turns back
    path_warnings, path = pose_path(t_us, T_rig_world)
    warnings += path_warnings
    rows = {cid: camera_rows(timing[cid], interval) for cid in cams}
    lrows = {lid: lidar_rows(_table(run.read(f"lidars/{lid}.frames.parquet")), interval) for lid in lids}
    lmodels = {lid: lidar_grid_model(run, lid, lrows[lid]) for lid in lids}
    for lid, m in lmodels.items():
        if m is None:
            warnings.append(f"lidar_model_none:{lid}")  # fewer than 2 frames: NuRec trains on it only without it
        elif m["shared"] > LIDAR_GRID_SHARED:
            warnings.append(f"lidar_model_shared:{lid}")
    rates = {cid: rig_doc["sensors"][cid]["rate_hz"] for cid in cams}
    masks = {
        cid: _mask(run, cid, cal[cid]["intrinsics"]["resolution"])
        for cid in cams
        if rig_doc["sensors"][cid].get("ego_mask")
    }

    # Refuse a window too large for the disk before any write
    estimate = sum(n for lid in lids for *_, n in lrows[lid]) * RAY_BYTES
    for cid in cams:
        with run.video(cid) as f:
            sample = [len(b) for b, *_ in itertools.islice(camera_frames(f, rows[cid], rates[cid]), SAMPLE_FRAMES)]
        estimate += int(sum(sample) / len(sample) * len(rows[cid])) if sample else 0
    out.mkdir(parents=True, exist_ok=True)
    budget = int(free_bytes(out) * DISK_SHARE)
    window = {"start_s": start_s, "duration_s": duration_s, "start_us": interval[0], "end_us": interval[1]}
    if estimate > budget:
        raise Refused("window_too_large")

    # georeference.json always. The world -> world_global edge only with status ok (D10)
    from recording_georef import from_run

    georef = from_run(
        rig_doc, cal, lambda rel: run.read(rel) if run.has(rel) else None, start_s, duration_s, base_us=base_us
    )
    (out / "georeference.json").write_text(json.dumps(georef, indent=1))
    if georef["status"] not in ("ok", "no_gnss"):
        warnings.append(f"georef:{georef['status']}")

    from ncore_write import write_sequence

    seq = sequence_id(drive, start_s, duration_s)
    static = {sid: cal[sid]["T_sensor_rig"] for sid in cams + lids}
    files = {cid: run.video(cid) for cid in cams}
    try:
        written = write_sequence(
            out / "sequence",
            seq,
            t_us,
            T_rig_world,
            static,
            {
                cid: (ncore_intrinsics(cal[cid]["intrinsics"]), camera_frames(files[cid], rows[cid], rates[cid]))
                for cid in cams
            },
            {
                lid: lidar_frames(run, lid, lrows[lid])
                if lmodels[lid] is None
                else with_elements(lidar_frames(run, lid, lrows[lid]), lmodels[lid])
                for lid in lids
            },
            masks,
            {
                **(meta or {}),
                "drive": drive,
                "window": window,
                "camera_source": camera_source,
                **({"vehicle-bbox": rig_doc["vehicle_bbox"]} if rig_doc.get("vehicle_bbox") else {}),
            },
            T_world_global=georef["T_world_world_global"] if georef["status"] == "ok" else None,
            lidar_models={lid: m for lid, m in lmodels.items() if m is not None},
        )
    finally:
        for f in files.values():
            f.close()
    reasons = [f"no_frames:{sid}" for sid, n in written["counts"].items() if not n["written"]]
    checked = (
        read_back(out, seq, {sid: n["written"] for sid, n in written["counts"].items()}, cams, lids, t_us, T_rig_world)
        if not reasons
        else {"reasons": [], "warnings": [], "projection": {}}
    )
    return {
        "reasons": reasons + checked["reasons"],
        "warnings": warnings + checked["warnings"],
        "sequence_id": seq,
        "sequence_sha256": sequence_sha256(out / "sequence"),
        "window": window,
        "estimate_bytes": estimate,
        "sensors": written["counts"],
        "sequence_meta": written["meta"],
        "projection": checked["projection"],
        "bev_video": checked.get("bev_video"),
        "pose_quality": quality,
        "pose_path": path,
        "lidar_models": {
            lid: m
            and {
                "rows": len(m["row_elevations_rad"]),
                "columns": len(m["column_azimuths_rad"]),
                **{k: m[k] for k in ("grid_deg", "spinning_frequency_hz", "frames", "shared")},
            }
            for lid, m in lmodels.items()
        },
        "georeference": {k: georef.get(k) for k in GEOREF_FIELDS},
        "files": sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
    }


# --- Checks after conversion (D9) -------------------------------------------------------------------------------
def read_back(out: Path, seq: str, written: dict, cams: list[str], lids: list[str], t_us, T_rig_world) -> dict:
    """Read back from <seq>.json with SequenceComponentGroupsReader and SequenceLoaderV4 with default arguments (the
    open checks the version, the group overlaps, and that the sequence ID and the interval match). The sensor IDs and
    frame counts must equal what was written, and the poses from the rig and each sensor to world must resolve at both
    ends of the interval. The writer of the pinned nvidia-ncore (NCORE_VERSION) checks the data invariants (intensity
    in [0, 1], point times inside the frame, start ≤ end) when it writes. The projection images and the check videos
    (bev_video) give warnings only."""
    import numpy as np
    from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

    reasons: list[str] = []
    try:
        loader = SequenceLoaderV4(SequenceComponentGroupsReader([out / "sequence" / f"{seq}.json"]))
        if sorted(loader.camera_ids) != sorted(cams):
            reasons.append("read_back:camera_ids")
        if sorted(loader.lidar_ids) != sorted(lids):
            reasons.append("read_back:lidar_ids")
        for sid in cams:
            if loader.get_camera_sensor(sid).frames_count != written[sid]:
                reasons.append(f"read_back:frames:{sid}")
        for sid in lids:
            if loader.get_lidar_sensor(sid).frames_count != written[sid]:
                reasons.append(f"read_back:frames:{sid}")
        ends = np.array([t_us[0], t_us[-1]], np.uint64)
        for node in ("rig", *cams, *lids):
            if not np.isfinite(loader.pose_graph.evaluate_poses(node, "world", ends)).all():
                reasons.append(f"read_back:pose:{node}")
    except Exception as e:  # a FAIL, and the output stays for a look
        return {"reasons": [f"read_back:{type(e).__name__}"], "warnings": [], "projection": {}}
    if reasons:
        return {"reasons": reasons, "warnings": [], "projection": {}}
    warnings, projection = projections(loader, out / "checks", cams, lids, t_us, T_rig_world)
    video_warnings, video = bev_video(loader, out / "checks", cams, lids, int(t_us[0]))
    return {"reasons": [], "warnings": warnings + video_warnings, "projection": projection, "bev_video": video}


def draw_points(bgr, pts, depth, near_m: float = 1.0, far_m: float = 75.0):
    """Draw the projected points on the image, coloured by depth (near = red, far = blue)."""
    import cv2
    import numpy as np

    img = np.ascontiguousarray(bgr)
    if pts is None or not len(pts):
        return img
    inv = (1.0 / np.clip(depth, near_m, far_m) - 1.0 / far_m) / (1.0 / near_m - 1.0 / far_m)
    colours = cv2.applyColorMap((inv * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
    h, w = img.shape[:2]
    for (u, v), c in zip(pts, colours):
        if 0 <= u < w and 0 <= v < h:
            cv2.circle(img, (int(u), int(v)), 2, tuple(int(x) for x in c), -1)
    return img


def projections(loader, out: Path, cams: list[str], lids: list[str], t_us, T_rig_world) -> tuple[list, dict]:
    """Two images per camera: the first LiDAR projected onto a standstill frame and a motion frame
    (load_and_project_lidar_frame of scripts/transfer_ncore/ncore_lidar_render.py: rolling-shutter poses). The rig
    speed selects the frames (standstill if the slowest frame is below STANDSTILL_MPS, motion if the fastest is at or
    above MOTION_MPS). An offset at standstill means calibration; an offset only in motion means time (the rule of the
    NCore conversion guide)."""
    import cv2
    import numpy as np
    from ncore.sensors import camera_model_from_parameters
    from ncore_lidar_render import load_and_project_lidar_frame

    if not lids:
        return ["projection:no_lidar"], {}
    out.mkdir(parents=True, exist_ok=True)
    lidar = loader.get_lidar_sensor(lids[0])
    t = t_us.astype(np.int64)
    pose_mid = (t[1:] + t[:-1]) / 2
    pose_speed = np.linalg.norm(np.diff(T_rig_world[:, :3, 3].astype(float), axis=0), axis=1) / (np.diff(t) / 1e6)
    warnings, projection = [], {}
    for cid in cams:
        cam = loader.get_camera_sensor(cid)
        ts = cam.frames_timestamps_us.astype(np.int64)
        mid = (ts[:, 0] + ts[:, 1]) // 2
        speed = np.interp(mid, pose_mid, pose_speed)
        picks = {
            "standstill": int(np.argmin(speed)) if speed.min() < STANDSTILL_MPS else None,
            "motion": int(np.argmax(speed)) if speed.max() >= MOTION_MPS else None,
        }
        projection[cid] = {}
        for kind, fi in picks.items():
            projection[cid][kind] = None
            if fi is None:
                warnings.append(f"projection:{cid}:no_{kind}")
                continue
            try:
                model = camera_model_from_parameters(cam.model_parameters, device="cpu")
                li = lidar.get_closest_frame_index(int(mid[fi]), relative_frame_time=0.5)
                pts, depth = load_and_project_lidar_frame(lidar, cam, model, li, fi, 1.0, 1.0)
                rgb = np.asarray(cam.get_frame_image(fi).convert("RGB"))
                cv2.imwrite(str(out / f"projection_{cid}_{kind}.png"), draw_points(rgb[:, :, ::-1], pts, depth))
            except Exception as e:  # a check aid: it never fails the sequence
                warnings.append(f"projection:{cid}:{kind}:{type(e).__name__}")
                continue
            n = 0 if pts is None else int(len(pts))
            projection[cid][kind] = {
                "frame": fi,
                "lidar_frame": int(li),
                "speed_mps": round(float(speed[fi]), 2),
                "points": n,
            }
            if not n:
                warnings.append(f"projection:{cid}:{kind}:no_points")
    return warnings, projection


def front_camera(T_sensor_rig: dict) -> str | None:
    """The camera that looks most forward: the largest x of its optical axis (the camera's z) in the rig frame, the
    first ID on a tie. T_sensor_rig {camera: 4 x 4 or None}."""
    import numpy as np

    def ahead(cid: str) -> float:
        T = T_sensor_rig[cid]
        return -2.0 if T is None else float(np.asarray(T, float)[0, 2])

    return max(sorted(T_sensor_rig), key=ahead) if T_sensor_rig else None


def height_colours(z, ground: float):
    """RGB uint8 (N, 3) of the heights z: BEV_COLOURS from the ground to BEV_HEIGHT_M above it."""
    import numpy as np

    s = np.clip((np.asarray(z, np.float64) - ground) / BEV_HEIGHT_M, 0.0, 1.0)
    stops, c = np.linspace(0.0, 1.0, len(BEV_COLOURS)), np.asarray(BEV_COLOURS, np.float64)
    return np.stack([np.interp(s, stops, c[:, k]) for k in range(3)], axis=1).astype(np.uint8)


def bev_image(xyz, ground: float, t_s: float):
    """The points (N, 3) of the rig frame from above -> RGB uint8 (BEV_PX, BEV_PX, 3): x forward up the image, y to
    the left, each point 2 x 2 pixels in its height colour (the higher point on top), a white triangle at the rig
    origin pointing forward, a scale bar of BEV_SCALE_M and the frame's time (t_s after the window's start)."""
    import cv2
    import numpy as np

    px, k = BEV_PX, BEV_PX / (2 * BEV_RANGE_M)  # pixels per metre
    img = np.zeros((px, px, 3), np.uint8)
    p = np.asarray(xyz, np.float64).reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1) & (np.abs(p[:, 0]) < BEV_RANGE_M) & (np.abs(p[:, 1]) < BEV_RANGE_M)]
    p = p[np.argsort(p[:, 2], kind="stable")]
    row = np.clip(((BEV_RANGE_M - p[:, 0]) * k).astype(np.int64), 0, px - 2)
    col = np.clip(((BEV_RANGE_M - p[:, 1]) * k).astype(np.int64), 0, px - 2)
    rgb = height_colours(p[:, 2], ground)
    for dr in (0, 1):
        for dc in (0, 1):
            img[row + dr, col + dc] = rgb
    o = px // 2
    car = np.array([[o, o - 2.3 * k], [o - 0.95 * k, o + 2.3 * k], [o + 0.95 * k, o + 2.3 * k]], np.int32)
    cv2.fillPoly(img, [car], (255, 255, 255))
    x0, y0 = 16, px - 20
    cv2.line(img, (x0, y0), (x0 + round(BEV_SCALE_M * k), y0), (255, 255, 255), 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, f"{BEV_SCALE_M} m", (x0, y0 - 8), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{t_s:.1f} s", (px - 80, 24), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class Mp4:
    """An H.264 yuv420p mp4 with its index first (faststart: a browser plays it while it loads), at rate frames a
    second (a Fraction), each frame scaled to width x height (even)."""

    def __init__(self, path, width: int, height: int, rate, crf: int = VIDEO_CRF):
        import av

        self.container = av.open(str(path), "w", format="mp4", container_options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=rate, options={"crf": str(crf), "preset": "fast"})
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
        self.rate, self.frames = rate, 0

    def write(self, rgb) -> None:
        import av
        import numpy as np

        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24").reformat(
            width=self.stream.width, height=self.stream.height, format="yuv420p"
        )
        frame.pts, frame.time_base = self.frames, 1 / self.rate
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames += 1

    def close(self) -> None:
        try:
            for packet in self.stream.encode(None):
                self.container.mux(packet)
        finally:
            self.container.close()


def video_size(width: int, height: int) -> tuple[int, int]:
    """A camera's frame size fitted into VIDEO_MAX_W x VIDEO_MAX_H (aspect kept, never larger), each side even."""
    s = min(1.0, VIDEO_MAX_W / width, VIDEO_MAX_H / height)
    return max(2, int(width * s) // 2 * 2), max(2, int(height * s) // 2 * 2)


def bev_video(
    loader, out: Path, cams: list[str], lids: list[str], start_us: int, front: str | None = None
) -> tuple[list, dict | None]:
    """The check videos of the window into out (VIDEO_* and BEV_* above): camera_<camera>.mp4, the frames of the front
    camera (front when it is one of cams: the dataset's own front camera; else front_camera), and
    lidar_bev_<lidar>.mp4, the first lidar from above in the rig frame at each of those frames' times (the sweep
    nearest to the frame's mid-exposure, as the projection takes it). Both have the same frames, rate and times:
    frame N of each is the same moment. Returns (warnings, the checks.json entry bev_video or None). Without a camera
    or a lidar, nothing (the projection says no_lidar). A failure is the warning bev_video:<error> and leaves no
    video; a pair whose sweeps hold no point warns bev_video:no_points."""
    if not cams or not lids:
        return [], None
    files = []
    try:
        cams_ = {c: loader.get_camera_sensor(c) for c in cams}
        cid = front if front in cams_ else front_camera({c: s.T_sensor_rig for c, s in cams_.items()})
        lid = lids[0]
        files = [out / f"camera_{cid}.mp4", out / f"lidar_bev_{lid}.mp4"]
        got = _bev_video(cams_[cid], loader.get_lidar_sensor(lid), files, start_us)
    except Exception as e:  # a check aid: it never fails the sequence
        for f in files:
            f.unlink(missing_ok=True)
        return [f"bev_video:{type(e).__name__}"], None
    entry = {
        "camera": cid,
        "lidar": lid,
        "camera_video": f"checks/{files[0].name}",
        "lidar_video": f"checks/{files[1].name}",
        **got,
    }
    return (["bev_video:no_points"] if got["frames_without_points"] == got["frames"] else []), entry


def _bev_video(cam, lidar, files: list, start_us: int) -> dict:
    import math

    import numpy as np

    ts = np.asarray(cam.frames_timestamps_us, np.int64)
    mid = (ts[:, 0] + ts[:, 1]) // 2
    # the mean rate: the steps of a camera can alternate (a 12 Hz camera written at 50 and 100 ms steps)
    rate_hz = (len(mid) - 1) * 1e6 / float(mid[-1] - mid[0]) if len(mid) > 1 and mid[-1] > mid[0] else VIDEO_FPS_MAX
    step = max(1, math.ceil(rate_hz / VIDEO_FPS_MAX * 0.98))  # 2 % above VIDEO_FPS_MAX is still every frame
    rate = Fraction(max(1, round(rate_hz / step * 100)), 100)
    picks = list(range(0, len(mid), step))[: max(1, math.floor(VIDEO_S_MAX * rate))]
    T = np.asarray(lidar.T_sensor_rig, np.float64)
    files[0].parent.mkdir(parents=True, exist_ok=True)
    videos, ground, empty, size = [], None, 0, None
    try:
        for fi in picks:
            rgb = np.asarray(cam.get_frame_image(fi).convert("RGB"))
            if not videos:
                size = video_size(rgb.shape[1], rgb.shape[0])
                videos = [Mp4(files[0], *size, rate), Mp4(files[1], BEV_PX, BEV_PX, rate, BEV_CRF)]
            li = lidar.get_closest_frame_index(int(mid[fi]), relative_frame_time=0.5)
            pc = lidar.get_frame_point_cloud(li, motion_compensation=True, with_start_points=False)
            xyz = np.asarray(pc.xyz_m_end, np.float64).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
            if ground is None and len(xyz):
                ground = float(np.percentile(xyz[:, 2], 2))
            empty += not len(xyz)
            videos[0].write(rgb)
            videos[1].write(bev_image(xyz, 0.0 if ground is None else ground, (int(mid[fi]) - start_us) / 1e6))
    finally:
        for v in videos:
            v.close()
    return {
        "fps": float(rate),
        "frames": len(picks),
        "frame_step": step,
        # the camera frame's mid-exposure, s after the window's first pose
        "t_s": [round((int(mid[fi]) - start_us) / 1e6, 3) for fi in picks],
        "frames_without_points": empty,
        "camera_size": list(size),
        "lidar_size": [BEV_PX, BEV_PX],
        "range_m": BEV_RANGE_M,
    }


# --- Job, local run, operator checks ----------------------------------------------------------------------------
def window_args(drive: str, start: str, duration: str) -> tuple[int, int] | None:
    """Check the drive ID and the window (decimal seconds) -> (start_s, duration_s). Both up to the recording limit
    (max_recording_s)."""
    from recording_checks import LIMITS

    if not (
        rig.DRIVE_ID.fullmatch(drive or "")
        and re.fullmatch(r"[0-9]{1,7}", start or "")
        and re.fullmatch(r"[0-9]{1,7}", duration or "")
    ):
        return None
    s, d = int(start), int(duration)
    return (s, d) if s < LIMITS["max_recording_s"] and 0 < d <= LIMITS["max_recording_s"] else None


def verdict_reasons(doc: dict, drive: str, run: str | None = None) -> list[str]:
    """An extraction run's verdict.json -> the reasons to refuse (recording_checks.ncore_input, and the verdict must
    name this drive and run: run, else any run ID by the rules)."""
    from recording_checks import ncore_input

    reasons = ncore_input(doc)
    named = str(doc.get("run_id") or doc.get("run"))
    if not reasons and (
        doc.get("drive_id", doc.get("drive")) != drive
        or not rig.RUN_ID.fullmatch(named)
        or run is not None
        and named != run
    ):
        reasons = ["verdict:run"]
    return reasons


def drive_catalog():
    """scripts/drive_catalog.py next to this file (the job's /tmp), else in the checkout, by path: the drive fence and
    stacks/layout.py (its L)."""
    for path in (os.path.join(HERE, "drive_catalog.py"), os.path.join(HERE, "..", "..", "scripts", "drive_catalog.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_drive_catalog", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("drive_catalog.py")


def job_ids(L, env) -> dict | None:
    """The job's values from data ncore (env): RUN_ID (allocated by the launcher), the drive's source and ID, the
    extraction run, the window. None if one breaks its rule."""
    v = {k: env.get(k) or "" for k in ("RUN_ID", "NCORE_SOURCE", "NCORE_DRIVE", "NCORE_EXTRACT_RUN")}
    window = window_args(
        v["NCORE_DRIVE"], env.get("NCORE_START_S") or "0", env.get("NCORE_DURATION_S") or str(WINDOW_S)
    )
    if window is None or not (
        L.RUN_ID_RE.fullmatch(v["RUN_ID"])
        and L.RUN_ID_RE.fullmatch(v["NCORE_EXTRACT_RUN"])
        and L.SOURCE_RE.fullmatch(v["NCORE_SOURCE"])
        and L.DRIVE_ID_RE.fullmatch(v["NCORE_DRIVE"])
    ):
        print(
            "unexpected environment: "
            + " ".join(f"{k}={v[k][:80]!r}" for k in v)
            + f" NCORE_START_S={env.get('NCORE_START_S')!r} NCORE_DURATION_S={env.get('NCORE_DURATION_S')!r}",
            file=sys.stderr,
        )
        return None
    return {
        "run_id": v["RUN_ID"],
        "source": v["NCORE_SOURCE"],
        "drive": v["NCORE_DRIVE"],
        "extract_run": v["NCORE_EXTRACT_RUN"],
        "window": window,
    }


def _checks(drive: str, run_id: str | None, start_s: int, duration_s: int, camera_source: str) -> dict:
    return {
        "schema": CHECKS_SCHEMA,
        "schema_version": 1,
        "verdict": "FAIL",
        "reasons": [],
        "warnings": [],
        "drive": drive,
        "recording_run": None,
        "run": run_id,
        "sequence_id": sequence_id(drive, start_s, duration_s),
        "window": {"start_s": start_s, "duration_s": duration_s},
        "camera_source": camera_source,
        "sensors": {},
        "sequence_sha256": None,
        "sequence_meta": None,
        "files": [],
        "projection": {},
        "bev_video": None,
        "pose_quality": None,
        "pose_path": None,
        "lidar_models": {},
    }


def readable_checks(doc: dict, base_us: int | None) -> bytes:
    """checks.json as a readable record of the restricted bucket (stacks/layout.py RESTRICTED_READABLE): the window
    relative to the drive's time base (t_start_ns, t_end_ns; no absolute time), the georeference's state and fit
    counts (no position, no matrices), the sequence meta's store names and sensors only. Under READABLE_MAX_BYTES:
    files, then projection, then bev_video are emptied (and named in trimmed) until it fits."""
    w = doc.get("window") or {}
    window = {k: w[k] for k in ("start_s", "duration_s") if k in w}
    if isinstance(w.get("start_us"), int) and isinstance(w.get("end_us"), int):
        window["poses_s"] = round((w["end_us"] - w["start_us"]) / 1e6, 3)
        if base_us is not None:
            window.update(t_start_ns=(w["start_us"] - base_us) * 1000, t_end_ns=(w["end_us"] - base_us) * 1000)
    meta = doc.get("sequence_meta") if isinstance(doc.get("sequence_meta"), dict) else None
    stores = (
        None
        if meta is None
        else {
            "component_stores": [
                {
                    "path": str(st.get("path")),
                    "components": {
                        k: sorted(v) for k, v in (st.get("components") or {}).items() if isinstance(v, (dict, list))
                    },
                }
                for st in meta.get("component_stores") or []
                if isinstance(st, dict)
            ]
        }
    )
    out = {**doc, "window": window, "sequence_meta": stores, "time_base": doc.get("drive")}
    body = json.dumps(out, indent=1, default=str).encode()
    for k in ("files", "projection", "bev_video"):
        if len(body) < READABLE_MAX_BYTES:
            break
        out = {**out, k: {"files": [], "projection": {}}.get(k), "trimmed": [*out.get("trimmed", []), k]}
        body = json.dumps(out, indent=1, default=str).encode()
    return body


def time_base_us(run, drive: str) -> int | None:
    """The drive's time base in µs from the extraction's time_base.json (None without one: an extraction that wrote no
    time base). One that names another drive or has no whole number is Refused."""
    if not run.has(TIME_BASE_FILE):
        return None
    doc = json.loads(run.read(TIME_BASE_FILE))
    ns = doc.get("time_base_ns") if isinstance(doc, dict) else None
    if doc.get("time_base") != drive or not isinstance(ns, int) or isinstance(ns, bool):
        raise Refused("time_base:bad")
    return ns // 1000


def write_records(path: str, doc: dict, inputs: list) -> None:
    """The lines that run_ncore.sh records in run.json (tab-separated, no empty fields): param, code (the installed
    nvidia-ncore version), input (URI, name, JSON of the version read)."""
    from importlib.metadata import PackageNotFoundError, version

    lines = [
        f"param\t{k}\t{doc[k]}"
        for k in ("drive", "source", "recording_run", "sequence_id", "camera_source")
        if doc.get(k) is not None
    ]
    lines += [f"param\t{k}\t{doc['window'][k]}" for k in ("start_s", "duration_s")]
    try:
        lines.append(f"code\tnvidia-ncore\tpypi:nvidia-ncore\t{version('nvidia-ncore')}")
    except PackageNotFoundError:
        pass
    lines += [f"input\t{uri}\t{name}\t{json.dumps(res, separators=(',', ':'))}" for uri, name, res in inputs]
    Path(path).write_text("".join(f"{line}\n" for line in lines))


CONTENT_TYPES = {".json": "application/json", ".png": "image/png", ".mp4": "video/mp4"}


def _fenced(dc, store, drive: str) -> str | None:
    """The fence's refusal (the drive is not active, or its record cannot be read), else None."""
    try:
        dc.fence(store, drive)
    except (ValueError, dc.RC.CatalogError) as e:
        return str(e)
    return None


def plan_prefix(catalog: str, env=os.environ, s3=None) -> int:
    """run_ncore.sh's first step: the values of data ncore and the drive's fence, then the output folder
    ncore/source=<s>/drive_id=<id>/run_id=<RUN_ID>/ on stdout. 2 with nothing written when one fails."""
    dc = drive_catalog()
    ids = job_ids(dc.L, env)
    if ids is None:
        return 2
    store = dc.RC.Boto3Store(catalog, dc.RC.host_region(env) or "", client=s3)
    why = _fenced(dc, store, ids["drive"])
    if why:
        print(f"refused: {why}", file=sys.stderr)
        return 2
    print(dc.L.drive_prefix("ncore", ids["source"], ids["drive"], ids["run_id"]))
    return 0


def run_job(s3, bucket: str, catalog: str, camera_source: str, records: str, env=os.environ) -> int:
    """The NCore job (data ncore submits it with the run ID that it allocated; docs/design/multi-sensor-ingest.md D8,
    D9, D11).

    The drive's fence first. It reads by key only the extraction run NCORE_EXTRACT_RUN of the restricted bucket, whose
    verdict.json must be an NCore-ready PASS of this drive and run (data ncore checked the same before it submitted),
    and its time_base.json. Output in ncore/…/run_id=<RUN_ID>/: sequence/, georeference.json, checks/projection_*.png
    and the check videos, then, after the fence again, checks/checks.json last (readable_checks). A refused input and
    an unexpected error write only the FAIL checks.json. A failed read-back keeps the output and is a FAIL."""
    dc = drive_catalog()
    L = dc.L
    ids = job_ids(L, env)
    if ids is None or camera_source not in CAMERA_SOURCES:
        return 2
    src, drive, run_id, ext_run, window = (ids[k] for k in ("source", "drive", "run_id", "extract_run", "window"))
    store = dc.RC.Boto3Store(catalog, dc.RC.host_region(env) or "", client=s3)
    why = _fenced(dc, store, drive)
    if why:
        print(f"refused: {why}", file=sys.stderr)
        return 2
    doc = {**_checks(drive, run_id, *window, camera_source), "source": src, "drive_id": drive, "run_id": run_id}
    run = S3Run(
        s3,
        bucket,
        L.drive_prefix("extracted", src, drive, ext_run),
        lake=catalog,
        anonymised=L.drive_prefix("anonymised", src, drive),
    )
    base_us = None
    try:
        key = L.extracted_record_key(src, drive, ext_run, "verdict.json")
        if run.head(key) is None:
            raise Refused("verdict:missing")
        verdict = json.loads(run.read_key(key))
        refused = verdict_reasons(verdict, drive, ext_run)
        if refused:
            raise Refused(*refused)
        doc["recording_run"] = ext_run
        base_us = time_base_us(run, drive)
        if base_us is None:
            doc["warnings"].append("time_base:first_pose")
        with tempfile.TemporaryDirectory() as work:
            got = convert(
                run,
                drive,
                *window,
                Path(work),
                camera_source,
                {"recording_run": ext_run, "run": run_id},
                base_us=base_us,
                passed=passed_cameras(verdict),
            )
            doc.update(got, warnings=doc["warnings"] + got["warnings"])
            for rel in sorted(doc["files"], key=lambda r: (not r.startswith("sequence/"), r)):  # the sequence first
                s3.upload_file(
                    str(Path(work) / rel),
                    bucket,
                    L.payload_key("ncore", src, drive, rel, run_id=run_id),
                    ExtraArgs={"ContentType": CONTENT_TYPES.get(Path(rel).suffix, "application/octet-stream")},
                )
    except Refused as r:  # keep the warnings: a FAIL says what was skipped
        doc["reasons"], doc["warnings"] = list(r.args), doc["warnings"] + list(r.warnings)
    except Exception as e:  # an unexpected error is a FAIL verdict too
        doc["reasons"] = [f"error:{type(e).__name__}"]
    finally:
        write_records(records, doc, run.inputs)
    doc["verdict"] = "FAIL" if doc["reasons"] else "PASS"
    why = _fenced(dc, store, drive)
    if why:
        print(f"refused: {why}: no checks.json", file=sys.stderr)
        return 1
    out = L.ncore_checks_key(src, drive, run_id)
    s3.put_object(Bucket=bucket, Key=out, Body=readable_checks(doc, base_us), ContentType="application/json")
    print(json.dumps({k: doc[k] for k in ("drive", "run", "sequence_id", "verdict", "reasons", "warnings")}, indent=1))
    print(f"wrote s3://{bucket}/{out}")
    return 0 if doc["verdict"] == "PASS" else 1


def run_local(extraction_dir: str, drive: str, start: str, duration: str, out_dir: str) -> int:
    """The same conversion and checks as the job, locally (no verdict gate; the window counts from the first pose).
    OUT gets sequence/ and checks/."""
    window = window_args(drive, start, duration)
    out = Path(out_dir)
    if window is None:
        print(f"bad --drive or window: {drive!r} {start!r} {duration!r}", file=sys.stderr)
        return 2
    if out.is_dir() and any(out.iterdir()):
        print(
            f"--out {out_dir} is not empty (an earlier conversion's files would mix with this one's)", file=sys.stderr
        )
        return 2
    doc = _checks(drive, None, *window, "extracted")
    try:
        doc.update(convert(LocalRun(extraction_dir), drive, *window, out, "extracted", {"recording_run": None}))
    except Refused as r:
        doc["reasons"], doc["warnings"] = list(r.args), list(r.warnings)
    doc["verdict"] = "FAIL" if doc["reasons"] else "PASS"
    (out / "checks").mkdir(parents=True, exist_ok=True)
    (out / "checks" / "checks.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc, indent=1))
    return 0 if doc["verdict"] == "PASS" else 1


def sync_files(doc: dict, run_id: str) -> tuple[list[str], list[str]]:
    """checks.json -> (the sequence files that data ncore-export copies, the reasons to refuse). It must be PASS, with
    a drive, run and sequence ID by the rules and a sequence_sha256 of 64 hex (else the reason sequence_sha256: the
    export cannot check the files, so the window is converted again), and the files are sequence.sha256, <seq>.json
    and the component_stores[].path of the sequence meta as they are (names <seq>.ncore4[-<sensor_id>].zarr.itar)."""
    if doc.get("schema") != CHECKS_SCHEMA or doc.get("verdict") != "PASS":
        return [], [f"verdict:{doc.get('verdict')}"]
    errors = []
    drive, seq = str(doc.get("drive")), str(doc.get("sequence_id"))
    if not rig.RUN_ID.fullmatch(run_id) or doc.get("run") != run_id:
        errors.append("run")
    if not (rig.DRIVE_ID.fullmatch(drive) and re.fullmatch(rf"{re.escape(drive)}_t[0-9]+_d[0-9]+", seq)):
        return [], errors + ["sequence_id"]
    stores = [str(s.get("path")) for s in ((doc.get("sequence_meta") or {}).get("component_stores") or [])]
    names = store_pattern(seq)
    errors += [f"store:{s[:64]!r}" for s in stores if not names.fullmatch(s)]
    if f"{seq}.ncore4.zarr.itar" not in stores or len(set(stores)) != len(stores):
        errors.append("stores")
    digest = doc.get("sequence_sha256")
    if not (isinstance(digest, str) and _HEX64.fullmatch(digest)):
        errors.append("sequence_sha256")
    # sequence.sha256 first: the export checks the other files against it
    return ([] if errors else [SEQUENCE_SHA256, f"{seq}.json", *stores]), errors


def export_files(doc: dict, run_id: str) -> tuple[list[str], list[str]]:
    """checks.json -> (the files of the run that data ncore-export copies, relative to its ncore/…/run_id=<run>/
    folder, checks/checks.json last; the reasons to refuse): the sequence (sync_files) with sensor IDs by the rule
    and, of the files that checks.json lists, only georeference.json, the projection images and the check videos
    (EXPORT_EXTRA)."""
    files, errors = sync_files(doc, run_id)
    if not errors:
        errors = [
            f"sensor_id:{s[:64]!r}"
            for c in ("cameras", "lidars")
            for s in sensor_ids(doc["sequence_meta"], c)
            if not rig.SENSOR_ID.fullmatch(s)
        ]
    if errors:
        return [], errors
    listed = doc.get("files") if isinstance(doc.get("files"), list) else []
    extra = sorted({f for f in listed if isinstance(f, str) and EXPORT_EXTRA.fullmatch(f)})
    return [*(f"sequence/{f}" for f in files), *extra, "checks/checks.json"], []


def sensor_ids(meta: dict, component: str) -> list[str]:
    """The sensors in the stores of the sequence meta (component = "cameras" or "lidars")."""
    return sorted({sid for st in meta["component_stores"] for sid in (st.get("components") or {}).get(component, {})})


def launch_values(doc: dict, dataset_s3: str) -> list[str]:
    """The launch nurec / launch autolabel values of an exported PASS checks.json (DATASET_S3: the copy's sequence/
    folder), one KEY=VALUE line each; [] when a sensor ID breaks its rule."""
    cams, lids = (sensor_ids(doc["sequence_meta"], c) for c in ("cameras", "lidars"))
    if any(not rig.SENSOR_ID.fullmatch(s) for s in cams + lids):
        return []
    return [
        f"DATASET_S3={dataset_s3}",
        f"CAMERAS={','.join(cams)}",
        f"LIDAR={lids[0] if lids else 'none'}",
        *([f"LIDAR_ID={lids[0]}"] if lids else []),
    ]


def _s3_client():
    import boto3

    return boto3.client("s3")


def main(argv: list[str] | None = None, s3=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="convert a local extraction (recording.py run --out-dir) into OUT")
    c.add_argument("--extraction-dir", required=True)
    c.add_argument("--drive", required=True)
    c.add_argument("--start-s", default="0")
    c.add_argument("--duration-s", default=str(WINDOW_S))
    c.add_argument("--out", required=True, help="an empty directory: OUT/sequence/ and OUT/checks/")
    p = sub.add_parser("prefix", help="the job's values and the drive's fence, then its output folder (run_ncore.sh)")
    p.add_argument("--catalog", required=True, help="the data lake bucket (the drive records)")
    j = sub.add_parser(
        "job",
        help="the NCore job (env RUN_ID, NCORE_SOURCE, NCORE_DRIVE, NCORE_EXTRACT_RUN, "
        "NCORE_START_S, NCORE_DURATION_S)",
    )
    j.add_argument("--bucket", required=True, help="the restricted bucket")
    j.add_argument("--catalog", required=True, help="the data lake bucket (the drive records, anonymised/)")
    j.add_argument("--camera-source", required=True, choices=CAMERA_SOURCES)
    j.add_argument("--records", required=True, help="file for the run.json records (run_ncore.sh)")
    args = ap.parse_args(argv)
    if args.cmd == "convert":
        return run_local(args.extraction_dir, args.drive, args.start_s, args.duration_s, args.out)
    if args.cmd == "prefix":
        return plan_prefix(args.catalog, s3=s3)
    return run_job(s3 or _s3_client(), args.bucket, args.catalog, args.camera_source, args.records)


if __name__ == "__main__":
    sys.exit(main())
