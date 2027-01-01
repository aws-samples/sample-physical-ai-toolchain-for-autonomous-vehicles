#!/usr/bin/env python3
"""adapter_tartan.py: the import adapter of TartanDrive 2.0 (source tartan, form frames, origin fetched;
docs/design/datasets.md D2, D3, D13).

TartanDrive 2.0 (Carnegie Mellon University, AirLab) is off-road driving of an all-terrain vehicle, in the public
container tartandrive2 of the AirLab's object store (an OpenStack Swift API on port 8080 of HOST). The job reads it
without credentials over https: GET and HEAD of fixed keys, never a listing. The container has one prefix per
recording in its KITTI-style export (kitti/all_topics/<recording>/) and one in its ROS bag export (bags/<recording>/).
The recording names are RECORDINGS, the provider's index (assets/files.yaml of castacks/tartan_drive_2.0, the
recordings that have the left colour camera). RECORDINGS, RECT_P, VEHICLE_HEAD and HEAD_OPTICAL hold values of
castacks/tartan_drive_2.0 (MIT License); its copyright and permission notice are in the root NOTICE.

A scene is one whole recording, its ID the recording name. The import takes the PNG frames of the MultiSense left
colour camera (image_left_color.tar: <nnnnnn>.png with timestamps.txt, the UTC seconds of each image, one row per
image). The provider does not blur faces or plates, so the source is pii unredacted and each scene takes the raw/
route of the operator's upload: QC, EgoBlur with -c anonymise=true, then split (D3).

The pins (pins/pins.toml, the job's pins.env; the adapter's origin_pins): ACCOUNT_PIN, the store's account in each
URL, and one manifest sha256 per scene of SCENES. A scene's manifest is the canonical JSON of {key, size, sha256} of
the files of FILES (sorted by key): the size from a HEAD, the sha256 of the bytes that the job reads; for a file of
PREFIX_FILES, the sha256 of its first LIDAR_PREFIX bytes, with that count as prefix (an HTTP Range request). The store's ETag
is not used: for a Swift large object (the camera tar) it is not a hash of the bytes. The store keeps no versions: a
later upstream change gives another manifest and refuses the scene.
- The pin mode (pai data import tartan --pin --scenes <recording>,…; D13): the job reads every file of FILES
  (dataset_origin.Pinned.download_hashed: its size and sha256), makes the manifest, checks that the camera tar is the
  documented export, and writes the pins.toml and SCENES lines to pins.txt of its run folder. It writes nothing else.
  The operator reads the lines, adds them, and deploys PhysicalAiAutoIngest.
- The plan (python3 -I): the scenes of SCENES with a pin value, from the pins alone (no read of the store).
- The import: every file of FILES read the same way, the manifest made again from those reads, and a sha256 that is
  not the pin refuses the scene before any of its bytes is used. run.json lists each file's URL, size and sha256. The
  camera tar's members go through dataset_origin.extract (regular files only, no '..', no link).
- streams(): timestamps.txt must have one strictly increasing row per image, the images 000000.png to the last with no
  gap; each frame an 8-bit RGB PNG without interlace of SIZE (its IHDR, then PIL with formats=["PNG"]); a frame less
  than DUP_US after the frame before it is dropped; an interval of the first QC_FRAMES frames above QC_GAP_FACTOR
  times the mean interval refuses the scene, as QC would refuse its video (containers/quality_check/qc.py).
- measure(): the ego poses of super_odom (odometry.npy: rows x, y, z, qx, qy, qz, qw, ...; float, no pickle, with
  timestamps.txt): their rate, start, end and largest gap against the first frame, and the distance.
- The time base is the first frame. The sidecars' origin holds the recording and the camera: no exact time and no
  position. gps_odom and gps.npy are in the manifest (they give the split audit of the Edge SFT recipe its locations)
  but the import writes nothing of them.

NCore (V4) (--ncore; docs/design/multi-sensor-ingest.md D8, D9, through dataset_ncore.py): one sequence of the
whole recording, <drive>_t0_d<seconds>: the camera only, or for a recording of LIDAR_SCENES the camera and the lidar.
- Lidar (LIDAR_SCENES only): the pin and the import read the whole velodyne_0.tar (no prefix in the manifest), at most
  LIDAR_TAR_MAX bytes. Each scan 000000.npy (or .bin) with its row of the tar's timestamps.txt (lidar_scans) becomes a
  frame of LIDAR, the points in the vehicle frame (the frame that rig_height measures on the same scans), so the
  lidar's T_sensor_rig is the rig's shift up to the vehicle frame. The export keeps one time per scan, so the rays are
  not deskewed; returns closer than LIDAR_MIN_RANGE_M (the vehicle itself) are left out (scan_rays).
- Rig: the vehicle frame of super_odom (x forward, y left, z up; the Edge SFT recipe reads the poses the same way, with
  no change of axes), moved down to the ground, as NCore's rig origin is: the vehicle frame is at the roof lidars
  (calibration/extrinsics.yaml: vehicle to velodyne_1 is the identity). The height is the ground of the first
  LIDAR_SCANS scans of velodyne_0.tar (its first LIDAR_PREFIX bytes, pinned as a prefix in the manifest), used only
  inside RIG_HEIGHT_M on level ground (rig_height). Else the rig stays at the vehicle frame, with the warning
  rig_height:unmeasured:<why>; the pin run's pins.txt names the height or the reason.
- Poses: the super_odom poses from POSE_MARGIN_US before the first frame to as long after the last one, re-based to
  the first pose; at least the NCore job's pose rate and no longer gap (recording_checks.LIMITS).
- Camera camera_left: T_sensor_rig from calibration/extrinsics.yaml (vehicle -> multisense/head -> left optical frame);
  the rectified pinhole RECT_P (P of image_rect_color's camera_info) with half a pixel added for NCore's pixel-corner
  origin, a global shutter. Camera source origin: the PNG frames; anonymised (-c anonymise=true): the anonymise job's
  blurred video of the scene's raw/ video (dataset_ncore.camera_frames). Thus with the blur on, import the recording
  first, wait for its anonymise job, then import it again with --ncore.

PROFILE (stacks/modalities.py) states the facts of the provider's documented format (the dataset paper, the
repository's calibration/): one front pinhole camera of 1024 x 544 (calibration/multisense_intrinsics.txt) with its
extrinsic (calibration/extrinsics.yaml), three lidars, an IMU, GNSS, ego poses from odometry (super_odom) in a local
frame, no labels, no map, no blur. The rest stays unknown.

The pin helper, for a host that reaches HOST on port 8080 (the job's pin mode is the same code):
  python3 containers/dataset_import/adapter_tartan.py pins <recording> ...

Standard library at import (bin/data_stage.py and bin/data_import.py load it with python3 -I); PIL and numpy are
imported in the job's methods.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

import dataset_adapters as A

HOST, PORT = "airlab-cloud.andrew.cmu.edu", 8080
CONTAINER = "tartandrive2"
ACCOUNT_PIN = "TARTAN_SWIFT_ACCOUNT"
_ACCOUNT = re.compile(r"AUTH_[0-9a-f]{32}")
UPSTREAM = f"https://{HOST}:{PORT}/swift/v1/<account>/{CONTAINER}/"
CAMERA = "camera_left"
SIZE = (1024, 544)
DUP_US = 10_000  # a frame this close after the one before it is a near-duplicate
# The QC rule that the scene's video must pass (containers/quality_check/qc.py: a test compares them)
QC_FRAMES, QC_GAP_FACTOR = 60, 3.0
TIMEOUT = 120  # seconds of one request
MANIFEST_SCHEMA = 2  # 2: the first LIDAR_PREFIX bytes of the lidar tar (PREFIX_FILES)
STAMPS_MAX = 16 << 20  # bytes of a timestamps.txt (a row per image or pose)
_PNG = b"\x89PNG\r\n\x1a\n"
_FRAME_NAME = re.compile(r"[0-9]{6}\.png")  # an image of the camera tar, in its one folder
# The files of one recording (key templates; <r> is the recording name). Fixed keys: the job never lists the store
FILES = (
    "bags/<r>/gps.npy",
    "bags/<r>/info.yaml",
    "kitti/all_topics/<r>/gps_odom/odometry.npy",
    "kitti/all_topics/<r>/gps_odom/timestamps.txt",
    "kitti/all_topics/<r>/image_left_color.tar",
    "kitti/all_topics/<r>/super_odom/odometry.npy",
    "kitti/all_topics/<r>/super_odom/timestamps.txt",
    "kitti/all_topics/<r>/velodyne_0.tar",
)
# The files of FILES that the job reads in part: their first LIDAR_PREFIX bytes, which hold the first scans of the
# recording (its first members), so the pin and the import read megabytes, not the whole lidar archive
PREFIX_FILES = ("kitti/all_topics/<r>/velodyne_0.tar",)
LIDAR_PREFIX = 32 << 20
LIDAR_SCANS = 5  # the scans that measure the ground below the rig
LIDAR_SCAN_MAX = 32 << 20  # bytes of one scan member
# The recordings whose NCore sequence also gets the scans of velodyne_0 as the lidar LIDAR: the pin and the import read
# their whole velodyne_0.tar (no prefix), so the other pins keep their manifests. A short recording only: the job keeps
# the whole tar on its disk (LIDAR_TAR_MAX)
LIDAR_SCENES = frozenset({"turnpike_flat_2023-09-12-14-16-06"})
LIDAR = "lidar_top"
LIDAR_TAR_MAX = 8 << 30
LIDAR_MIN_RANGE_M = 2.0  # returns this close come from the vehicle itself
# The lidar model that NuRec needs to train on the rays (lidar_model): measured on the scans, not taken from a sensor
# sheet. The rows: peaks of the points' elevation in LIDAR_ROW_BIN_DEG bins, at least LIDAR_ROW_GAP_DEG apart, that
# hold LIDAR_ROW_MIN_FIT of the points within LIDAR_ROW_FIT_DEG; the columns: one turn in LIDAR_COLUMNS steps
LIDAR_MODEL_SCANS = 20
LIDAR_ROW_BIN_DEG = 0.05
LIDAR_ROW_GAP_DEG = 0.2
LIDAR_ROW_FIT_DEG = 0.2
LIDAR_ROW_MIN_FIT = 0.8
LIDAR_ROWS = (8, 128)
LIDAR_COLUMNS = 1800  # 0.2 deg, the azimuth step of a Velodyne at 10 Hz
LIDAR_START_RAD = 3.141592653589793  # the first column: behind the vehicle
# The rig's height over the ground, measured on the scans: outside this range, or on ground that is not level within
# GROUND_TILT_DEG, it is not used (rig_height:unmeasured with the reason)
RIG_HEIGHT_M = (0.8, 3.0)
GROUND_TILT_DEG = 6.0
_SCAN = re.compile(r"(?:.*/)?([0-9]{6})\.(npy|bin)")
# The recordings of the KITTI-style export that have image_left_color.tar (the provider's index, assets/files.yaml of
# castacks/tartan_drive_2.0; gupta_2023-09-14-10-47-09 has no colour camera)
RECORDINGS = (
    "2023-10-26-14-42-35_turnpike_afternoon_fall",
    "2023-11-02-16-00-43_down_meadows",
    "2023-11-14-14-24-21_gupta",
    "2023-11-14-14-26-22_gupta",
    "2023-11-14-14-34-53_gupta",
    "2023-11-14-14-45-20_gupta",
    "2023-11-14-14-52-22_gupta",
    "2023-11-14-15-02-21_figure_8",
    "2023-11-14-15-11-49_rough_rider_turnpike_loop",
    "2023-11-14-15-22-01_figure_8",
    "figure_8_2023-09-13-17-23-35",
    "figure_8_2023-09-13-17-24-26",
    "figure_8_2023-09-14-11-37-49",
    "figure_8_morning_2023-09-12-10-37-17",
    "figure_8_morning_slow_2023-09-12-11-06-32",
    "figure_8_to_turnpike_2023-09-12-12-22-45",
    "figure_8_to_turnpike_pt2_2023-09-12-12-28-48",
    "figure_8_turnpike_2023-09-13-17-40-27",
    "figure_8_turnpike_2023-09-13-17-47-52",
    "gupta_2023-09-14-10-46-16",
    "gupta_2023-09-14-11-12-19",
    "gupta_skydio_2023-09-14-11-03-09",
    "gupta_warehouse_2023-09-13-19-12-49",
    "meadows_2023-09-14-11-45-21",
    "meadows_2023-09-14-12-07-28",
    "meadows_2023-09-14-12-08-57",
    "meadows_2023-09-14-12-17-25",
    "meadows_2023-09-14-12-18-22",
    "sam_loop_2023-09-27-12-42-17",
    "sam_loop_2023-09-27-13-04-54",
    "slag_heap_2023-09-14-12-23-05",
    "slag_heap_skydio_2023-09-14-12-32-13",
    "slag_heap_skydio_2023-09-14-12-36-46",
    "turnpike_2023-09-12-12-39-19",
    "turnpike_2023-09-12-12-42-49",
    "turnpike_2023-09-12-12-47-34",
    "turnpike_2023-09-12-12-53-32",
    "turnpike_2023-09-13-17-59-09",
    "turnpike_2023-09-13-18-09-45",
    "turnpike_2023-09-13-18-15-03",
    "turnpike_flat_2023-09-12-13-08-55",
    "turnpike_flat_2023-09-12-13-11-44",
    "turnpike_flat_2023-09-12-13-42-26",
    "turnpike_flat_2023-09-12-14-16-06",
    "turnpike_flat_2023-09-12-14-21-03",
    "turnpike_skydio_2023-09-13-18-00-11",
    "turnpike_skydio_2023-09-14-13-57-56",
    "turnpike_to_gupta_flat_2023-09-12-14-31-21",
    "turnpike_warehouse_2023-09-13-19-03-05",
    "turnpike_warehouse_2023-09-14-14-05-14",
    "turnpike_warehouse_2023-09-14-14-07-12",
    "warehouse_gupta_2023-09-13-16-23-26",
    "warehouse_gupta_2023-09-13-16-28-57",
    "warehouse_to_fence_2023-09-12-10-19-17",
)
# The pinned scenes: recording -> the pin of its manifest's sha256 (pins/pins.toml). The pin mode prints the line of
# each recording. At most 15: plan.json and every sidecar carry each pin of the origin (dataset_import.plan_errors)
SCENES: dict = {
    # Only an import reads a pin: a recording that is already imported trains from its NCore run and recipe data in
    # S3, so its pin can leave this list to make room for another (MAX_SCENES)
    "turnpike_flat_2023-09-12-13-11-44": "TARTAN_TURNPIKE_FLAT_2023_09_12_13_11_44_MANIFEST_SHA256",
    "turnpike_flat_2023-09-12-14-16-06": "TARTAN_TURNPIKE_FLAT_2023_09_12_14_16_06_MANIFEST_SHA256",
    "turnpike_flat_2023-09-12-14-21-03": "TARTAN_TURNPIKE_FLAT_2023_09_12_14_21_03_MANIFEST_SHA256",
    "turnpike_2023-09-12-12-47-34": "TARTAN_TURNPIKE_2023_09_12_12_47_34_MANIFEST_SHA256",
    "warehouse_to_fence_2023-09-12-10-19-17": "TARTAN_WAREHOUSE_TO_FENCE_2023_09_12_10_19_17_MANIFEST_SHA256",
    "turnpike_2023-09-12-12-42-49": "TARTAN_TURNPIKE_2023_09_12_12_42_49_MANIFEST_SHA256",
    "turnpike_2023-09-12-12-53-32": "TARTAN_TURNPIKE_2023_09_12_12_53_32_MANIFEST_SHA256",
    "turnpike_flat_2023-09-12-13-42-26": "TARTAN_TURNPIKE_FLAT_2023_09_12_13_42_26_MANIFEST_SHA256",
    "turnpike_to_gupta_flat_2023-09-12-14-31-21": "TARTAN_TURNPIKE_TO_GUPTA_FLAT_2023_09_12_14_31_21_MANIFEST_SHA256",
    "warehouse_gupta_2023-09-13-16-28-57": "TARTAN_WAREHOUSE_GUPTA_2023_09_13_16_28_57_MANIFEST_SHA256",
    "gupta_2023-09-14-11-12-19": "TARTAN_GUPTA_2023_09_14_11_12_19_MANIFEST_SHA256",
    "meadows_2023-09-14-12-07-28": "TARTAN_MEADOWS_2023_09_14_12_07_28_MANIFEST_SHA256",
    "meadows_2023-09-14-12-17-25": "TARTAN_MEADOWS_2023_09_14_12_17_25_MANIFEST_SHA256",
    "slag_heap_skydio_2023-09-14-12-32-13": "TARTAN_SLAG_HEAP_SKYDIO_2023_09_14_12_32_13_MANIFEST_SHA256",
}
MAX_SCENES = 15

PROFILE = {
    "cameras": [
        {
            "id": CAMERA,
            "lens": "pinhole",
            "width": SIZE[0],
            "height": SIZE[1],
            "extrinsic": True,
        }
    ],
    "camera_coverage": "front",
    "lidar": {"count": 3},
    "imu": {"present": True},
    "gnss": {"present": True},
    "ego_pose": {"source": "odometry", "frame": "local"},
    "labels": {
        "boxes_2d": False,
        "cuboids_3d": False,
        "tracks": False,
        "semantic_segmentation": False,
        "panoptic_segmentation": False,
    },
    "map": {"native": False},
    "anonymisation": "not_blurred",
}


def pin_name(recording: str) -> str:
    """The pin of a recording's manifest sha256 (pins/pins.toml)."""
    return "TARTAN_" + re.sub(r"[^A-Z0-9]", "_", recording.upper()) + "_MANIFEST_SHA256"


def keys(recording: str) -> list:
    """The keys of FILES of one recording. ValueError for a name that is not in RECORDINGS."""
    if recording not in RECORDINGS:
        raise ValueError(f"{str(recording)[:60]!r}: not a recording of TartanDrive 2.0 with the colour camera")
    return [f.replace("<r>", recording) for f in FILES]


def url(account: str, key: str) -> str:
    if not _ACCOUNT.fullmatch(str(account)):
        raise ValueError(f"{ACCOUNT_PIN}: an account of the form AUTH_<32 hex>")
    return f"https://{HOST}:{PORT}/swift/v1/{account}/{CONTAINER}/{urllib.parse.quote(key, safe='/')}"


# --- the store (https only; dataset_origin.https_opener) --------------------------------------------------------------
class Store:
    """HEAD and GET of fixed keys of the container, unsigned (no credentials leave the job). opener: a urllib opener of
    https only (a test gives a fake one)."""

    def __init__(self, account: str, opener=None):
        import dataset_origin as O

        self.account = account
        self._opener = opener or O.https_opener()

    def _open(self, key: str, method: str, headers=None):
        import dataset_origin as O

        req = urllib.request.Request(url(self.account, key), method=method, headers=dict(headers or {}))
        try:
            return self._opener.open(req, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise O.Missing(f"{key[:160]}: not in the store") from None
            raise RuntimeError(f"{key[:160]}: the store answered HTTP {e.code}") from None
        except (urllib.error.URLError, OSError) as e:
            raise RuntimeError(
                f"the store {HOST}:{PORT} did not answer ({type(e).__name__}): the import job's egress to it"
            ) from None

    def head(self, key: str) -> int:
        """The size of one object."""
        r = self._open(key, "HEAD")
        try:
            size = r.headers.get("Content-Length")
        finally:
            r.close()
        if not (size and str(size).isdigit()):
            raise RuntimeError(f"{key[:160]}: the store gives no size")
        return int(size)

    def get(self, key: str, nbytes: int | None = None):
        """The body of one object, or of its first nbytes (an HTTP Range request)."""
        return self._open(key, "GET", {"Range": f"bytes=0-{nbytes - 1}"} if nbytes else None)


def manifest(recording: str, files: list) -> dict:
    """The manifest of a recording (the module doc) from the {key, size, sha256} of each file read."""
    files = sorted(
        ({k: e[k] for k in ("key", "size", "sha256", "prefix") if k in e} for e in files), key=lambda e: e["key"]
    )
    return {"schema_version": MANIFEST_SCHEMA, "upstream": UPSTREAM, "scene": recording, "files": files}


def read_all(origin, store: Store, recording: str, d: Path) -> tuple:
    """Every file of FILES of a recording into d (dataset_origin.Pinned.download_hashed): ({path under the recording:
    local path}, the manifest). The caller compares the manifest with its pin before it uses a byte of the files."""
    local, files = {}, []
    prefixed = set() if recording in LIDAR_SCENES else {f.replace("<r>", recording) for f in PREFIX_FILES}
    for key in keys(recording):
        size = store.head(key)
        if key.endswith("/velodyne_0.tar") and key not in prefixed and size > LIDAR_TAR_MAX:
            raise ValueError(f"velodyne_0.tar: {size} bytes, more than LIDAR_TAR_MAX ({LIDAR_TAR_MAX})")
        part = min(size, LIDAR_PREFIX) if key in prefixed else None
        body = store.get(key, part) if part is not None and part < size else store.get(key)
        path, sha = origin.download_hashed(
            url(store.account, key), body, size if part is None else part, d / key.replace("/", "_")
        )
        local[key.split(f"/{recording}/", 1)[1]] = path
        files.append({"key": key, "size": size, "sha256": sha, **({"prefix": part} if part is not None else {})})
    return local, manifest(recording, files)


# --- the rig's height over the ground (the first lidar scans; numpy inside the functions) ---------------------------
_UNSHOWN = re.compile(r"[^A-Za-z0-9._/-]")


def shown(name: str, keep: int = 24) -> str:
    """A tar member name as the pin line and a reason show it: its last `keep` characters, each one outside
    [A-Za-z0-9._/-] as "?". The operator pastes the pin lines into pins/pins.toml, so upstream text adds no line."""
    return _UNSHOWN.sub("?", name[-keep:])


def scans(prefix_path: Path, n: int = LIDAR_SCANS) -> tuple:
    """([xyz float64 (N, 3)] of the first n scans of a lidar tar's first bytes, [their member names]): the members
    000000.npy (a float array of rows x y z ..., or a structured array with x, y and z; no pickle) or 000000.bin
    (float32 rows x y z intensity, KITTI's form), each whole inside the bytes and at most LIDAR_SCAN_MAX. The scan files
    are read from memory, never extracted. A member of another name is skipped and named."""
    import io

    import numpy as np
    import dataset_origin as O

    got, names, seen = [], [], []
    # A stream read: the first members only, also of a whole lidar tar (LIDAR_SCENES)
    try:
        with open(prefix_path, "rb") as fh, tarfile.open(fileobj=fh, mode="r|") as tar:
            for m in tar:
                if not O._member_ok(m.name):
                    raise ValueError(f"lidar tar member {m.name[:80]!r}: an absolute name or '..'")
                seen.append(m.name)
                k = _SCAN.fullmatch(m.name)
                if not m.isfile() or not k or m.size > LIDAR_SCAN_MAX:
                    continue
                f = tar.extractfile(m)
                raw = f.read() if f else b""
                if len(raw) != m.size:
                    break  # the member runs past the prefix
                try:
                    if k[2] == "npy":
                        a = np.load(io.BytesIO(raw), allow_pickle=False)
                        xyz = (
                            np.stack([a[c] for c in ("x", "y", "z")], axis=-1)
                            if a.dtype.names and {"x", "y", "z"} <= set(a.dtype.names)
                            else np.asarray(a, np.float64)[:, :3]
                            if a.ndim == 2 and a.shape[1] >= 3
                            else None
                        )
                    else:
                        xyz = np.frombuffer(raw, "<f4").reshape(-1, 4)[:, :3] if len(raw) % 16 == 0 else None
                except (ValueError, TypeError, OSError):
                    xyz = None
                if xyz is None:
                    continue
                xyz = np.asarray(xyz, np.float64)
                got.append(xyz[np.isfinite(xyz).all(axis=1)])
                names.append(m.name)
                if len(got) >= n:
                    break
    except tarfile.ReadError:
        pass  # the stream ends inside the prefix
    return got, names or seen[:4]


def _xyzi(a):
    """(xyz (N, 3), intensity (N,) or None) of one scan array: a structured array with x, y, z (and intensity), or
    rows x y z [intensity ...]. None for another form."""
    import numpy as np

    if a.dtype.names:
        if not {"x", "y", "z"} <= set(a.dtype.names):
            return None
        xyz = np.stack([np.asarray(a[c], np.float64) for c in ("x", "y", "z")], axis=-1)
        inten = np.asarray(a["intensity"], np.float64) if "intensity" in a.dtype.names else None
        return xyz, inten
    if a.ndim != 2 or a.shape[1] < 3:
        return None
    a = np.asarray(a, np.float64)
    return a[:, :3], (a[:, 3] if a.shape[1] >= 4 else None)


def lidar_scans(tar_path: Path, dest: Path) -> list:
    """[(t_us, local scan path)] of a whole velodyne_0.tar (LIDAR_SCENES), extracted under dest
    (dataset_origin.extract): the scans 000000.npy (or .bin) to the last with no gap, in one folder, and one strictly
    increasing row of the timestamps.txt beside them (or at the top) each, as the camera tar. ValueError otherwise."""
    import dataset_origin as O

    with tarfile.open(tar_path) as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
    folders: dict = {}
    for m in members:
        k = _SCAN.fullmatch(m.name)
        if k and m.size <= LIDAR_SCAN_MAX:
            folders.setdefault(str(PurePosixPath(m.name).parent), []).append(m.name)
    others = sorted(m.name for m in members if not _SCAN.fullmatch(m.name))
    layout = f"{len(members)} files: scans in {sorted(folders)[:3]}; other files {others[:6]}"[:280]
    if len(folders) != 1:
        raise ValueError(f"velodyne_0.tar: want the scans in one folder ({layout})")
    ((folder, names),) = folders.items()
    by_path = {str(PurePosixPath(n)): n for n in others}
    stamps_name = next(
        (by_path[p] for p in (str(PurePosixPath(folder, "timestamps.txt")), "timestamps.txt") if p in by_path), None
    )
    if stamps_name is None:
        raise ValueError(f"velodyne_0.tar has no timestamps.txt beside its scans ({layout})")
    with tarfile.open(tar_path) as tar:
        O.extract(tar, dest, (set(names) | {stamps_name}).__contains__)
    names = sorted(names, key=lambda n: int(_SCAN.fullmatch(n)[1]))
    stamps = seconds((dest / stamps_name).read_bytes(), "velodyne_0 timestamps.txt")
    if [int(_SCAN.fullmatch(n)[1]) for n in names] != list(range(len(stamps))):
        raise ValueError(
            f"{len(names)} scans and {len(stamps)} rows of timestamps.txt: want one row per scan, 000000 to the last "
            "with no gap"
        )
    if any(b < a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("velodyne_0 timestamps.txt: the times go backwards")
    # Some Tartan scans share a timestamp. Keep the first scan at that time, like poses() does for super_odom.
    keep = [0]
    for i in range(1, len(stamps)):
        if stamps[i] > stamps[keep[-1]]:
            keep.append(i)
    names = [names[i] for i in keep]
    stamps = [stamps[i] for i in keep]
    return [(t, str(dest / n)) for t, n in zip(stamps, names)]


def scan_rays(path, t_us: int):
    """One scan of lidar_scans -> (xyz float32 (N, 3) in the vehicle frame, intensity float32 in [0, 1], t_us uint64,
    start_us, end_us) for ncore_write: one time per scan (the export keeps no point times, so no deskew), the returns
    closer than LIDAR_MIN_RANGE_M left out; None without a point beyond it. ValueError for a file of another form."""
    import io

    import numpy as np

    raw = Path(path).read_bytes()
    try:
        if str(path).endswith(".npy"):
            got = _xyzi(np.load(io.BytesIO(raw), allow_pickle=False))
        else:
            got = _xyzi(np.frombuffer(raw, "<f4").reshape(-1, 4)) if len(raw) % 16 == 0 else None
    except (ValueError, TypeError, OSError):
        got = None
    if got is None:
        raise ValueError(f"lidar: {Path(path).name} is not rows of x, y, z [, intensity]")
    xyz, inten = got
    ok = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) >= LIDAR_MIN_RANGE_M)
    if inten is not None:
        ok &= np.isfinite(inten)
    if not ok.any():
        return None
    if inten is None:
        inten = np.zeros(len(xyz))
    inten = inten[ok]
    if inten.size and inten.max() > 1.0:  # 0-255 counts
        inten = inten / 255.0
    n = int(ok.sum())
    t = np.full(n, t_us, np.uint64)
    return xyz[ok].astype(np.float32), np.clip(inten, 0, 1).astype(np.float32), t, int(t_us), int(t_us)


def _elevations(xyz):
    import numpy as np

    return np.arcsin(np.clip(xyz[:, 2] / np.linalg.norm(xyz, axis=1), -1, 1))


def lidar_model(scans: list) -> dict:
    """The structured spinning model of the lidar (NCore's RowOffsetStructuredSpinningLidarModelParameters as
    ncore_write.lidar_parameters takes it), measured on up to LIDAR_MODEL_SCANS scans spread over the recording: the
    rows are the peaks of the points' elevations (a spinning lidar fires each laser at one fixed elevation), the
    columns LIDAR_COLUMNS steps of one turn, clockwise (a Velodyne spins clockwise seen from above), the rate the
    median scan interval. The points must be in the lidar's own frame (velodyne_0 is the vehicle frame, the frame of
    velodyne_1, calibration/extrinsics.yaml). ValueError when the rows do not hold LIDAR_ROW_MIN_FIT of the points
    within LIDAR_ROW_FIT_DEG (another frame, or not one spinning lidar), or their count is outside LIDAR_ROWS."""
    import math

    import numpy as np

    if len(scans) < 2:
        raise ValueError("velodyne_0: fewer than 2 scans for the lidar model")
    pick = sorted({round(i) for i in np.linspace(0, len(scans) - 1, min(LIDAR_MODEL_SCANS, len(scans)))})
    pts = [got[0] for i in pick if (got := scan_rays(scans[i][1], scans[i][0])) is not None]
    if not pts:
        raise ValueError("velodyne_0: no points for the lidar model")
    el = np.degrees(_elevations(np.vstack(pts).astype(np.float64)))
    edges = np.arange(-45.0, 45.0 + LIDAR_ROW_BIN_DEG, LIDAR_ROW_BIN_DEG)
    h, _ = np.histogram(el, edges)
    h = np.convolve(h, [1, 2, 1], "same")
    floor = h.max() * 0.01
    peaks = [i for i in range(1, len(h) - 1) if h[i] >= floor and h[i] >= h[i - 1] and h[i] > h[i + 1]]
    merged: list = []
    for i in peaks:  # one row per laser: peaks closer than LIDAR_ROW_GAP_DEG are one row
        if merged and (i - merged[-1]) * LIDAR_ROW_BIN_DEG < LIDAR_ROW_GAP_DEG:
            if h[i] > h[merged[-1]]:
                merged[-1] = i
            continue
        merged.append(i)
    centres = []
    for i in merged:
        c = (edges[i] + edges[i + 1]) / 2
        near = el[np.abs(el - c) <= LIDAR_ROW_GAP_DEG / 2]
        centres.append(float(near.mean()) if len(near) else float(c))
    rows = np.array(sorted(set(centres), reverse=True))
    if not LIDAR_ROWS[0] <= len(rows) <= LIDAR_ROWS[1]:
        raise ValueError(f"velodyne_0: {len(rows)} rows of elevation, not {LIDAR_ROWS[0]} to {LIDAR_ROWS[1]}")
    fit = float(np.mean(np.min(np.abs(el[:, None] - rows[None, :]), axis=1) <= LIDAR_ROW_FIT_DEG))
    if fit < LIDAR_ROW_MIN_FIT:
        raise ValueError(
            f"velodyne_0: only {fit:.0%} of the points lie within {LIDAR_ROW_FIT_DEG} deg of {len(rows)} rows: "
            "not one spinning lidar in its own frame"
        )
    t = np.array([s[0] for s in scans], np.float64)
    rate = 1e6 / float(np.median(np.diff(t)))
    step = 2 * math.pi / LIDAR_COLUMNS
    cols = [
        math.atan2(math.sin(LIDAR_START_RAD - k * step), math.cos(LIDAR_START_RAD - k * step))
        for k in range(LIDAR_COLUMNS)
    ]
    return {
        "spinning_frequency_hz": round(rate, 3),
        "spinning_direction": "cw",
        "row_elevations_rad": [math.radians(r) for r in rows],
        "column_azimuths_rad": cols,
        "row_azimuth_offsets_rad": [0.0] * len(rows),
        "fit": round(fit, 3),
    }


def lidar_elements(xyz, model: dict):
    """(row, column) uint16 (N, 2) of the model for each point: the nearest row elevation, and the column of its
    azimuth, counted clockwise from the model's first column."""
    import math

    import numpy as np

    rows = np.asarray(model["row_elevations_rad"], np.float64)
    el = _elevations(np.asarray(xyz, np.float64))
    row = np.argmin(np.abs(el[:, None] - rows[None, :]), axis=1)
    az = np.arctan2(xyz[:, 1], xyz[:, 0]).astype(np.float64)
    start = float(model["column_azimuths_rad"][0])
    n = len(model["column_azimuths_rad"])
    rel = np.mod(start - az, 2 * math.pi)
    col = np.clip(np.floor(rel / (2 * math.pi / n)).astype(np.int64), 0, n - 1)
    return np.stack([row, col], axis=1).astype(np.uint16)


def _lidar_frames(scans: list, model: dict | None = None):
    """The scans for write_sequence, loaded one at a time; with a model, each ray's (row, column) too."""
    for t_us, path in scans:
        got = scan_rays(path, t_us)
        if got is not None:
            yield got if model is None else (*got, lidar_elements(got[0], model))


def rig_height(points) -> tuple:
    """(the height of the scans' origin over the ground in m, or None, the reason): the ground of recording_checks
    (a low percentile of z in the ring around the car, through dataset_ncore.ground_z), used only inside RIG_HEIGHT_M
    and when the ground points near it fit a plane within GROUND_TILT_DEG of level (a lidar of another frame or tilt
    fails here, never gives a wrong height)."""
    import math

    import numpy as np
    import dataset_ncore as N

    p = np.vstack(points) if points else np.zeros((0, 3))
    ground = N.ground_z(p) if len(p) else None
    if ground is None:
        return None, "no_ring_points"
    h = -ground
    if not RIG_HEIGHT_M[0] <= h <= RIG_HEIGHT_M[1]:
        return None, f"{h:.2f}m"
    r = np.hypot(p[:, 0], p[:, 1])
    near = p[(np.abs(p[:, 2] - ground) < 0.3) & (r > 3) & (r < 15)]
    if len(near) < 50:
        return None, "few_ground_points"
    A = np.c_[near[:, 0], near[:, 1], np.ones(len(near))]
    (a, b, _), *_ = np.linalg.lstsq(A, near[:, 2], rcond=None)
    tilt = math.degrees(math.atan(math.hypot(a, b)))
    if tilt > GROUND_TILT_DEG:
        return None, f"tilt:{tilt:.1f}deg"
    return round(float(h), 3), ""


def canonical(doc: dict) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


def manifest_sha256(doc: dict) -> str:
    return hashlib.sha256(canonical(doc)).hexdigest()


# --- the frames ----------------------------------------------------------------------------------------------------
def png_head(path) -> tuple:
    """(width, height, depth, colour type, interlace) of a PNG's IHDR. ValueError for a file that is no PNG."""
    with open(path, "rb") as f:
        head = f.read(33)
    if len(head) < 33 or head[:8] != _PNG or head[12:16] != b"IHDR":
        raise ValueError("not a PNG")
    width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", head[16:29])
    return width, height, depth, colour, interlace


def png_check(path) -> None:
    """ValueError unless the file is an 8-bit RGB PNG without interlace of SIZE (its IHDR, then PIL)."""
    width, height, depth, colour, interlace = png_head(path)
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


def seconds(data: bytes, what: str) -> list:
    """The microseconds of a timestamps.txt (one number of seconds a row). ValueError for another file."""
    if len(data) > STAMPS_MAX:
        raise ValueError(f"{what}: more than {STAMPS_MAX} bytes")
    try:
        rows = [ln.split() for ln in data.decode("ascii").splitlines() if ln.strip()]
        out = [round(float(r[0]) * 1_000_000) for r in rows if len(r) == 1]
    except (UnicodeDecodeError, ValueError, OverflowError):
        raise ValueError(f"{what}: not one number of seconds a row") from None
    if len(out) != len(rows) or not out:
        raise ValueError(f"{what}: not one number of seconds a row")
    return out


def camera_frames(tar_path: Path, dest: Path) -> list:
    """[(t_us, local PNG path)] of image_left_color.tar, extracted under dest (dataset_origin.extract): the images
    000000.png to the last with no gap, in one folder of any name or at the top, and one strictly increasing row of the
    timestamps.txt beside them (or at the top) each. ValueError otherwise, with the tar's layout in its text."""
    import dataset_origin as O

    with tarfile.open(tar_path) as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
    # The images may sit in a folder of any name, or at the top (the provider's exports differ): one folder for all
    frames = {}
    for m in members:
        p = PurePosixPath(m.name)
        if _FRAME_NAME.fullmatch(p.name):
            frames.setdefault(str(p.parent), []).append(m.name)
    others = sorted(m.name for m in members if not _FRAME_NAME.fullmatch(PurePosixPath(m.name).name))
    layout = (
        f"{len(members)} files: {sum(map(len, frames.values()))} images in {sorted(frames)[:3]}; "
        f"other files {others[:6]}"
    )[:280]
    if len(frames) != 1:
        raise ValueError(f"image_left_color.tar: want the images in one folder ({layout})")
    ((folder, names),) = frames.items()
    # A name as a path ("./x" is "x"): the timestamps.txt in the images' folder, else at the top
    by_path = {str(PurePosixPath(n)): n for n in others}
    stamps_name = next(
        (by_path[p] for p in (str(PurePosixPath(folder, "timestamps.txt")), "timestamps.txt") if p in by_path), None
    )
    if stamps_name is None:
        raise ValueError(f"image_left_color.tar has no timestamps.txt beside its images ({layout})")
    want = set(names) | {stamps_name}
    O.extract(tarfile.open(tar_path), dest, want.__contains__)
    index = sorted(int(PurePosixPath(n).stem) for n in names)
    stamps = seconds((dest / stamps_name).read_bytes(), "image_left_color timestamps.txt")
    base = "" if folder == "." else folder + "/"
    if index != list(range(len(stamps))):
        raise ValueError(
            f"{len(index)} images and {len(stamps)} rows of timestamps.txt: want one row per image, "
            "000000.png to the last with no gap"
        )
    bad = next((i for i, (a, b) in enumerate(zip(stamps, stamps[1:])) if b <= a), None)
    if bad is not None:
        raise ValueError(f"timestamps.txt row {bad + 1}: the times do not increase")
    return [(t, str(dest / f"{base}{i:06d}.png")) for i, t in enumerate(stamps)]


def frames_of(stamps: list, t0_us: int) -> list:
    """[(index, t_ns after t0_us)] of the frames to keep (adapter_boreas.frames_of: the near-duplicates dropped, the
    QC rule on the first QC_FRAMES intervals)."""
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


def poses(odometry: Path, stamps: Path) -> tuple:
    """(t_us (N,), xyz (N, 3)) of super_odom. ValueError for files of another form."""
    import numpy as np

    t = np.asarray(seconds(stamps.read_bytes(), "super_odom/timestamps.txt"), np.int64)
    try:
        a = np.load(odometry, allow_pickle=False)
    except (ValueError, OSError):
        raise ValueError("super_odom/odometry.npy is not a numpy array") from None
    if a.ndim != 2 or a.shape[1] < 7 or len(a) != len(t) or not np.isfinite(a[:, :7]).all() or np.any(np.diff(t) < 0):
        raise ValueError("super_odom: want finite rows x, y, z, qx, qy, qz, qw, one per non-decreasing timestamp")
    keep = np.r_[True, np.diff(t) > 0]
    return t[keep], a[keep, :3].astype(np.float64)


# --- NCore (V4) (--ncore): numpy inside the functions ----------------------------------------------------------------
# The camera of image_left_color: the rectified left image of the MultiSense (its ROS topic image_rect_color), whose
# pinhole is P of that topic's camera_info (castacks/tartan_drive_2.0 calibration/multisense_intrinsics.txt): fx = fy,
# the principal point in OpenCV's pixel-centre convention, no distortion. The MultiSense S21 has a global shutter
RECT_P = (477.6049499511719, 477.6049499511719, 499.5, 252.0)  # fx, fy, cx, cy
# calibration/extrinsics.yaml: each entry "from A to B" is the pose of B in A (translation x y z, quaternion x y z w)
VEHICLE_HEAD = ((-0.0949, 0.0641, -0.136), (-0.0119, 0.1131, 0.0003, 0.9935))
HEAD_OPTICAL = ((0.005, 0.105, 0.000), (-0.500, 0.500, -0.500, 0.500))
POSE_MARGIN_US = 200_000  # the rig poses kept before the first frame and after the last
# The ego box of the TartanDrive 2.0 vehicle (a Yamaha Viking side-by-side: about 3.13 m long, 1.58 m wide, 1.94 m
# tall), in rig coordinates on the ground below the roof lidars, centred on them in x and y (an estimate: the provider
# gives no box). It becomes NCore's generic_meta_data["vehicle-bbox"] (as recording_rig's vehicle_bbox), which NuRec
# writes as the scene's rig_bbox: AlpaSim's ego collision box, so a launch needs no --wiz-extra vehicle box
VEHICLE_BBOX = {"centroid": [0.0, 0.0, 0.97], "dim": [3.13, 1.58, 1.94], "rot": [0.0, 0.0, 0.0]}
NCORE_MODIFICATION = (
    "converted to NCore V4: the left colour camera's frames as JPEG with the rectified pinhole of the provider's "
    "calibration, and the super_odom poses as the rig trajectory (the rig is the vehicle frame of super_odom)"
)


def quat_matrix(q):
    """The 3 x 3 rotation of a quaternion (x, y, z, w), normalised."""
    import numpy as np

    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rigid(t, q):
    import numpy as np

    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_matrix(q), t
    return T


def T_vehicle_camera():
    """The camera (OpenCV optical axes: z forward, x right, y down) in the vehicle frame of super_odom."""
    return rigid(*VEHICLE_HEAD) @ rigid(*HEAD_OPTICAL)


def intrinsics() -> dict:
    """The NCore intrinsics of the camera: an ideal pinhole of SIZE, the principal point plus half a pixel (NCore's
    pixel-corner origin, as ncore_convert.ncore_intrinsics), a global shutter."""
    fx, fy, cx, cy = RECT_P
    return {
        "model": "ideal-pinhole",
        "resolution": [SIZE[0], SIZE[1]],
        "focal_length": [fx, fy],
        "principal_point": [cx + 0.5, cy + 0.5],
        "shutter_type": "GLOBAL",
    }


def rig_poses(odometry: Path, stamps: Path, lo_us: int, hi_us: int) -> tuple:
    """(t_us int64 (N,), T_world_vehicle float64 (N, 4, 4)) of the super_odom poses from lo_us to hi_us. ValueError for
    files of another form (poses())."""
    import numpy as np

    t = np.asarray(seconds(stamps.read_bytes(), "super_odom/timestamps.txt"), np.int64)
    a = np.load(odometry, allow_pickle=False)
    if a.ndim != 2 or a.shape[1] < 7 or len(a) != len(t) or not np.isfinite(a[:, :7]).all() or np.any(np.diff(t) < 0):
        raise ValueError("super_odom: want finite rows x, y, z, qx, qy, qz, qw, one per non-decreasing timestamp")
    keep = np.r_[True, np.diff(t) > 0] & (t >= lo_us) & (t <= hi_us)
    T = np.stack([rigid(r[:3], r[3:7]) for r in a[keep]]) if keep.any() else np.zeros((0, 4, 4))
    return t[keep], T


class Tartan(A.Adapter):
    source, form, origin = "tartan", "frames", "fetched"
    upstream = f"https://{HOST}:{PORT}/swift/v1/"
    origin_pins = {"account": ACCOUNT_PIN, **SCENES}
    cameras = (CAMERA,)
    shard_scenes = 1  # a recording's camera tar is read whole
    pinnable = RECORDINGS  # the scenes of the pin mode
    ncore = True
    ncore_blurred = True  # dataset_ncore.camera_frames takes the blurred video of camera_left
    modification = "re-encoded from the PNG frames to MP4 (H.264)"
    profile = PROFILE

    def to_ncore(self, fetched, out_dir: Path, meta: dict) -> dict:
        import dataset_ncore as N

        did = A.drive_id(self.source, fetched.scene.id)
        source = meta.get("camera_source", "origin")
        changes = (
            NCORE_MODIFICATION
            + (
                "; the velodyne_0 scans as the lidar lidar_top, without the returns within "
                f"{LIDAR_MIN_RANGE_M:g} m, with a lidar model measured on the scans"
                if fetched.scene.id in LIDAR_SCENES
                else ""
            )
            + ("; faces and licence plates blurred (EgoBlur)" if source == "anonymised" else "")
        )
        base_us = fetched.time_base_ns // 1000 if fetched.time_base_ns is not None else 0
        try:
            frames = self.streams(fetched, [CAMERA])[CAMERA].frames
            duration = max(1, -(-(frames[-1].t_ns // 1000) // 1_000_000))  # whole seconds, rounded up
        except (ValueError, OSError) as e:
            doc = N.checks_doc(did, self.source, meta.get("run"), source, {**meta.get("licence", {})}, 1)
            return N.refuse(out_dir, doc, [str(e)[:200]], base_us)
        doc = N.checks_doc(
            did, self.source, meta.get("run"), source, {**meta.get("licence", {}), "modification": changes}, duration
        )
        try:
            args = self._ncore_inputs(fetched, frames, doc, meta)
        except ValueError as e:  # a refused input: checks.json says why, and no sequence is written
            return N.refuse(out_dir, doc, [str(e)[:200]], base_us)
        lidar_us = args.pop("lidar_us", [])
        facts = N.measured(args["t_us"], args["T_rig_world"], base_us, lidar_us)
        return {**N.write(out_dir, doc, base_us=base_us, **args), "measured": facts}

    def _ncore_inputs(self, fetched, frames, doc: dict, meta: dict) -> dict:
        """The values of dataset_ncore.write of one recording: the super_odom poses that cover the frames (the rig:
        the vehicle frame, x forward, y left, z up, moved down to the ground by the height that the first lidar scans
        measure (rig_height); without a measurement the vehicle frame itself, with the warning), the camera's
        T_sensor_rig, its intrinsics and its frames. ValueError for an input that is missing or not of its form."""
        import numpy as np
        import dataset_ncore as N
        from recording_checks import LIMITS

        d, k = Path(fetched.dir), f"kitti_all_topics_{fetched.scene.id}_super_odom_"
        odo, stamps = d / f"{k}odometry.npy", d / f"{k}timestamps.txt"
        if not (odo.is_file() and stamps.is_file()):
            raise ValueError("super_odom: not in the fetched files")
        base_us = fetched.time_base_ns // 1000
        first, last = base_us + frames[0].t_ns // 1000, base_us + frames[-1].t_ns // 1000
        t_us, T_world = rig_poses(odo, stamps, first - POSE_MARGIN_US, last + POSE_MARGIN_US)
        if len(t_us) < 2 or t_us[0] >= last or t_us[-1] <= first:
            raise ValueError("window_outside_poses")
        # The camera and super_odom start and stop a few ms apart: NCore's writer counts a frame outside the poses and
        # leaves it out (ncore_write.write_sequence), so the warning only names how many
        outside = sum(1 for f in frames if not t_us[0] <= base_us + f.t_ns // 1000 <= t_us[-1])
        if outside:
            doc["warnings"].append(f"frames_outside_poses:{outside}")
        gap, rate = np.diff(t_us).max() / 1e6, 1e6 / np.median(np.diff(t_us))
        if gap > LIMITS["max_gap_s_poses"] or rate < LIMITS["poses_min_rate_hz"]:
            raise ValueError(
                f"poses: {rate:.0f} Hz with a gap of {gap:.2f} s (at least {LIMITS['poses_min_rate_hz']:g} "
                f"Hz, gaps up to {LIMITS['max_gap_s_poses']:g} s)"
            )
        lidar = d / f"kitti_all_topics_{fetched.scene.id}_velodyne_0.tar"
        pts, names = scans(lidar) if lidar.is_file() else ([], [])
        h, why = rig_height(pts) if pts else (None, "no_scans:" + ",".join(shown(n) for n in names[:3]))
        if h is None:
            doc["warnings"].append(f"rig_height:unmeasured:{why}"[:120])
        T_rig_vehicle = N.Tz(h or 0.0)  # the rig: the vehicle frame moved down to the ground
        T_rig_world = T_world @ np.linalg.inv(T_rig_vehicle)
        T_rig_world = np.linalg.inv(T_rig_world[0]) @ T_rig_world  # re-based to the first pose, as dataset_ncore wants
        video = (meta.get("videos") or {}).get(CAMERA)
        if video is None and meta.get("camera_source") == "anonymised":  # never the PNGs in place of the blurred video
            raise ValueError(f"anonymised_missing:{CAMERA}")
        # LIDAR_SCENES: every scan of velodyne_0 inside the poses, in the vehicle frame (the frame that rig_height
        # measures on the same scans), so T_sensor_rig is the rig's shift up to the vehicle frame
        lidar_list: list = []
        model: dict = {}
        if fetched.scene.id in LIDAR_SCENES:
            if not lidar.is_file():
                raise ValueError("velodyne_0.tar: not in the fetched files")
            import dataset_origin as O

            try:
                lidar_list = [s for s in lidar_scans(lidar, d / "lidar") if t_us[0] <= s[0] <= t_us[-1]]
            except (O.Refused, tarfile.TarError) as e:  # a refused input of this scene, not a failed shard
                raise ValueError(f"velodyne_0.tar: {str(e)[:160]}") from None
            if not lidar_list:
                raise ValueError("velodyne_0: no scan inside the poses")
            model = lidar_model(lidar_list)
        doc["conversion"] = {
            "rig": "super_odom vehicle frame on the ground",
            "rig_height_m": h,
            "lidar_scans": len(pts),
            "camera_model": "rectified pinhole (P)",
            **(
                {
                    "lidar": f"velodyne_0 as {LIDAR}: {len(lidar_list)} scans in the vehicle frame, one time per scan",
                    "lidar_model": {
                        "rows": len(model["row_elevations_rad"]),
                        "columns": LIDAR_COLUMNS,
                        "rate_hz": model["spinning_frequency_hz"],
                        "row_fit": model["fit"],
                    },
                }
                if lidar_list
                else {}
            ),
        }
        if h is not None and "modification" in doc["licence"]:  # the box is an estimate, not the provider's data
            doc["licence"]["modification"] += "; an estimated ego box (vehicle-bbox)"
        seq_meta = {
            "source": self.source,
            "drive": doc["drive"],
            "scene": fetched.scene.id,
            "run": doc["run"],
            "window": {"start_s": 0, "duration_s": doc["window"]["duration_s"]},
            "camera_source": doc["camera_source"],
            "licence": doc["licence"],
            "conversion": doc["conversion"],
            # The box stands on the ground: without a measured rig height the rig is the roof lidars' frame, so no box
            **({"vehicle-bbox": VEHICLE_BBOX} if h is not None else {}),
        }
        return {
            "t_us": t_us,
            "T_rig_world": T_rig_world,
            "static": {CAMERA: T_rig_vehicle @ T_vehicle_camera(), **({LIDAR: T_rig_vehicle} if lidar_list else {})},
            "cameras": {CAMERA: (intrinsics(), N.camera_frames(frames, fetched.time_base_ns, CAMERA, video))},
            "lidars": {LIDAR: _lidar_frames(lidar_list, model)} if lidar_list else {},
            "lidar_models": {LIDAR: {k: v for k, v in model.items() if k != "fit"}} if lidar_list else None,
            "meta": seq_meta,
            "lidar_us": [t for t, _ in lidar_list],
        }

    def store(self, account: str) -> Store:
        return Store(account)

    def scenes(self, pinned) -> tuple:
        return [A.Scene(s) for s in SCENES if pinned.pins.get(s)], []

    def pin(self, origin, scenes: list, work: Path) -> dict:
        """The pin mode (the module doc): {"lines": the pins.toml and SCENES lines, "failed": {scene: why}}."""
        import dataset_origin as O

        store, lines, failed = self.store(origin.pins["account"]), [], {}
        for sc in scenes:
            d = work / "pin" / str(len(lines) + len(failed))
            d.mkdir(parents=True)
            try:
                local, doc = read_all(origin, store, sc.id, d)
                frames = camera_frames(local["image_left_color.tar"], d / "camera")
                w, h, depth, colour, interlace = png_head(frames[0][1])
                span = (frames[-1][0] - frames[0][0]) / 1e6
                pts, names = scans(local["velodyne_0.tar"])
                height, why = rig_height(pts) if pts else (None, "no scans")
                lidar = (
                    f"rig height {height:.2f} m" if height is not None else f"rig height not measured ({why})"
                ) + f" from {len(pts)} scans of velodyne_0.tar ({', '.join(shown(n) for n in names[:2])})"
                lines += [
                    f"# {sc.id}: {len(doc['files'])} files, {sum(e['size'] for e in doc['files'])} bytes; "
                    f"{len(frames)} frames of {w} x {h} (PNG depth {depth}, colour type {colour}, interlace "
                    f"{interlace}) over {span:.1f} s; {lidar}",
                    f'{pin_name(sc.id)} = "{manifest_sha256(doc)}"',
                    f'# SCENES of adapter_tartan.py: "{sc.id}": "{pin_name(sc.id)}",',
                ]
            except (O.Refused, O.Missing, ValueError, RuntimeError, tarfile.TarError) as e:
                failed[sc.id] = str(e)[:300]
            shutil.rmtree(d)  # the next recording gets the disk
        return {"lines": lines, "failed": failed}

    def fetch(self, origin, scenes: list, work: Path) -> list:
        import dataset_origin as O

        store, out = self.store(origin.pins["account"]), []
        for sc in scenes:
            if sc.id not in SCENES or not origin.pins.get(sc.id):
                continue  # not a pinned scene: the job records that the origin does not hold it
            d = work / str(len(out))
            d.mkdir(parents=True)
            problem, frames, t0 = "", [], None
            try:
                local, doc = read_all(origin, store, sc.id, d)
                got = manifest_sha256(doc)
                if got != origin.pins[sc.id]:
                    raise O.Refused(
                        f"the upstream files are not the pinned ones (manifest sha256 {got[:12]}, pinned "
                        f"{origin.pins[sc.id][:12]}): read the change, then pin it again (pai data import tartan "
                        "--pin)"
                    )
                frames = camera_frames(local["image_left_color.tar"], d / "camera")
                local["image_left_color.tar"].unlink()
                t0 = frames[0][0] * 1000
            except (O.Refused, O.Missing, ValueError, RuntimeError, tarfile.TarError) as e:
                problem = str(e)[:300]
            (d / "scene.json").write_text(json.dumps({"problem": problem, "frames": frames}))
            out.append(
                A.Fetched(
                    sc,
                    str(d),
                    t0,
                    {
                        "dataset": "TartanDrive 2.0",
                        "recording": sc.id,
                        "camera": "multisense left colour",
                        "anonymisation": "none by the provider",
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
                raise ValueError(f"frame {i} of image_left_color: {str(e)[:80]}") from None
            out.append(A.Frame(t_ns, scene["frames"][i][1]))
        return {CAMERA: A.Camera(frames=tuple(out))}

    def measure(self, fetched) -> dict:
        import numpy as np

        d = Path(fetched.dir)
        k = f"kitti_all_topics_{fetched.scene.id}_super_odom_"
        odo, stamps = d / f"{k}odometry.npy", d / f"{k}timestamps.txt"
        if not (odo.is_file() and stamps.is_file() and fetched.time_base_ns is not None):
            return {}
        t, xyz = poses(odo, stamps)
        if len(t) < 2:
            return {}
        base = fetched.time_base_ns / 1e9
        gaps = np.diff(t) / 1e6
        return {
            "ego_pose": {
                "rate_hz": round(float(1 / np.median(gaps)), 2),
                "start_s": round(float(t[0] / 1e6 - base), 3),
                "end_s": round(float(t[-1] / 1e6 - base), 3),
                "largest_gap_s": round(float(gaps.max()), 3),
            },
            "distance_m": round(float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()), 1),
        }


ADAPTER = Tartan()


# --- the pin helper -------------------------------------------------------------------------------------------------
def _pin_value(name: str):
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "stacks", "pins.py")
    spec = importlib.util.spec_from_file_location("_pai_pins_tartan", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        return mod.value(name)
    except KeyError:
        return None


def main(argv=None) -> int:
    import tempfile

    import dataset_origin as O

    ap = argparse.ArgumentParser(description="the pins.toml lines of TartanDrive 2.0 recordings (a read of the store)")
    ap.add_argument("command", choices=["pins"])
    ap.add_argument("recordings", nargs="+", help="recording names (RECORDINGS)")
    args = ap.parse_args(argv)
    account = _pin_value(ACCOUNT_PIN)
    if not account:
        print(f"ERROR: no {ACCOUNT_PIN} in pins/", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as td:
        got = ADAPTER.pin(
            O.Pinned({"account": account}, ADAPTER.upstream), [A.Scene(r) for r in args.recordings], Path(td)
        )
    print("\n".join(got["lines"]))
    for rec, why in got["failed"].items():
        print(f"ERROR: {rec}: {why}", file=sys.stderr)
    return 1 if got["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
