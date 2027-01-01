#!/usr/bin/env python3
"""ncore_samples.py: the job of `data samples`: one NCore (V4) sequence -> one sample set of the Alpamayo 2 Edge
open-loop bench (docs/design/alpamayo2-edge.md D10) in ncore/ of the artifacts bucket of one GPU Region
(docs/design/multi-sensor-ingest.md D11). The sequence is a PASS NCore run of the restricted bucket (--drive --run),
or a sequence folder of that artifacts bucket (--sequence-s3): the sequence/ of an NCore run under ncore/ (a dataset
import's sequence, or the copy of data ncore-export), or a folder under datasets/ (an operator's own sequence).

  python3 ncore_samples.py --bucket B --catalog C
      B the restricted bucket, C the data lake (the catalogue). env from data samples: RUN_ID (allocated by the
      launcher), DEST_REGION, SAMPLES_NAME, SAMPLES_T0_US (each t0 in µs after the sequence's first rig pose,
      comma-separated), and NCORE_SOURCE, NCORE_DRIVE, NCORE_RUN (a run of the restricted bucket) or SAMPLES_SEQUENCE
      (the folder's key), SAMPLES_STORES (the store files to read, comma-separated: the plan picks them from the
      folder's meta JSON) and, for an NCore run's sequence/, SAMPLES_PARENT (<stage>/<run>: the run that wrote it);
      from the job definition: NCORE_EXPORT_TARGETS.

A mode of the export job: the same role (it reads the restricted ncore/, the store files and checks.json of the
artifacts buckets' ncore/ and the store files under their datasets/, and writes only ncore/* of the artifacts buckets
and its runs/stage=ncore-export/ folder) and the same stage. It fences the drive (a sequence of a drive) and claims the
run first. A run of the restricted bucket: it reads checks.json (a PASS of this drive and run only) and downloads only
<seq>.json, the default store and the stores of the cameras that have a name of upstream's profile
(camera_front_wide_120fov …), each against its sequence.sha256 line. A sequence folder: an NCore run's sequence/ needs a
PASS checks.json of its drive and run beside it; the job downloads only the stores of SAMPLES_STORES, each with its
sha256. When that checks.json names a sequence_sha256 (an ncore-export copy), sequence.sha256 comes first and each store
must match its line; a dataset import's checks.json and a folder of datasets/ have none to match.
Per t0, from nvidia-ncore's SequenceLoaderV4:
  - the 20 rig poses from t0 - 1.9 s to t0 at 0.1 s and the 64 logged positions 0.1 s to 6.4 s after t0, in the rig
    frame at t0 (NCore's rig: x forward, y left, z up), so the last history pose is the origin and the identity;
  - for each camera of the profile that the sequence has at the front wide camera's size, the frame at or before each
    of the loader's request times and less than 100 ms before it (the stored JPEG bytes, not decoded again); every other
    camera is a uniform grey PNG at the request time, listed in uniform_cameras. SAMPLES_FRONT_CAMERA (--front-camera)
    names the sequence's camera of the front wide slot when it has another name (camera_front of a Boreas import);
  - the pinhole calibration of each real camera (the converter's intrinsics with the principal point back in
    OpenCV's pixel-centre convention, T_ego_cam its sensor-to-rig pose), and the navigation text from the logged path, as a route gives it: "Turn left in <d>m", "Turn right in
    <d>m" or "Continue straight".
Times count from the sequence's first rig pose, so the set holds no absolute time. The set passes samples.py
check_local (the bench's checks) before any write; then the files go up with the class unredacted (the NCore copy's)
and, after the fence again, manifest.json last, to ncore/…/run_id=<run>/samples/<name>/ beside the NCore run, or to
ncore/datasets/<folder>/samples/<name>/ for a folder datasets/<folder>/ (layout.sequence_samples_prefix). Its manifest
names the drive and the NCore run, or the folder and the sha256 of the store files that it read (source), so pai data
find and erase find the copy that pai data sync-samples makes in datasets/. run.json in runs/stage=ncore-export/ names
the NCore run as its parent (a folder of datasets/: its input, with that sha256) and the set as its output.
SAMPLES_FORMAT recipe (data samples --format recipe; a sequence folder, no t0; docs/design/alpamayo2-edge.md D14): in
place of a set, the driving data of the Alpamayo 2 Edge SFT recipe of the whole sequence (build_recipe: the layout of
the recipe's TartanDriveDataset, the front camera's JPEGs and the rig poses, with absolute times for the recipe's split
audit), recipe.json last, to recipe/<name>/ beside where the set would go (layout.sequence_recipe_prefix).
SAMPLES_FORMAT labelling (pai labels export; a sequence folder, no t0; docs/design/external-labelling.md): in place of a
set, a labelling package of the whole sequence (build_labelling, the formats of scripts/labelling/package.py):
SAMPLES_FRAMES lidar frames spread evenly over the poses, each with the nearest frame of each pinhole camera unless
SAMPLES_CAMERAS=0 (else a sequence with cameras is refused unless the checks.json beside it says camera_source
anonymised), to labelling/<name>/ beside where the set would go (layout.sequence_labelling_prefix): package/
(no drive, sequence ID or absolute time) and batch.json last (the sequence, its lidar and the absolute times and rig
poses of the frames, which the import of the labels needs).
Exit codes: 0 written, 1 refused or failed (run.json says why), 2 a bad env var, a fenced drive or no claim (nothing
            written)
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import importlib.util
import json
import math
import os
import re
import struct
import sys
import tempfile
import zlib
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # find the modules next to this one under python3 -I

import ncore_convert as NC  # noqa: E402  (standard library at import: recording_rig, recording_s3)
import ncore_export as EX  # noqa: E402
from recording_s3 import error_code  # noqa: E402


def _module(name: str, here: str, checkout: str):
    """A standard-library module of the repository: here, next to this file in the job's /tmp, else checkout in the
    checkout."""
    for path in (os.path.join(HERE, here), os.path.join(HERE, "..", "..", *checkout.split("/"))):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(here)


def _samples():
    """scripts/alpamayo2edge/samples.py: the bench's format and checks."""
    return _module("_pai_a2e_samples", "samples.py", "scripts/alpamayo2edge/samples.py")


S = _samples()
# The one rule of what PhysicalAI-AV data is
SRC = _module("_pai_lineage_sources", "lineage_sources.py", "scripts/lineage/sources.py")
# The formats of external labelling
PK = _module("_pai_labelling_package", "labelling_package.py", "scripts/labelling/package.py")
STAGE = EX.STAGE
STEP_US = 100_000  # the 10 Hz step of the history and the logged future
HISTORY_US = tuple((i - (S.HISTORY_STEPS - 1)) * STEP_US for i in range(S.HISTORY_STEPS))  # -1.9 s .. 0
FUTURE_US = tuple((i + 1) * STEP_US for i in range(S.WAYPOINTS))  # 0.1 s .. 6.4 s
BEFORE_US = max(-min(S.FRONT_OFFSETS_US), -HISTORY_US[0])  # 2 s: the camera history
AFTER_US = FUTURE_US[-1]
T0_TEXT = re.compile(r"[0-9]{1,5}(?:\.[0-9]{1,3})?")  # seconds, to the millisecond
GREY = 128
TURN_DEG = 30.0  # a heading change at the end of the logged path from which the route says "turn"
MOVING_M = 0.05  # a 0.1 s step shorter than this has no heading (standstill)
CONTENT_TYPES = {
    ".json": "application/json",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".pcd": "application/octet-stream",
}
FORMATS = {"jpeg": "jpg", "jpg": "jpg", "png": "png"}  # NCore's encoded image format -> the file extension
# A store file of a sequence folder: one plain name, as it is the job's file name on disk
STORE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.zarr\.itar")
SEQUENCE_STORES_MAX = 32
# A store of only these, with no camera of the profile, holds nothing that a sample reads
SENSOR_COMPONENTS = {"cameras", "lidars", "radars"}
# The runs that write an NCore run's sequence/ in the artifacts bucket (data ncore via ncore-export, the dataset import)
PARENT_STAGES = ("ncore", "dataset-import")
# --front-camera: the FRONT_CAMERA format of stacks/sfn_runner/stages.py
CAMERA_ID = re.compile(r"[a-z0-9][a-z0-9_]{0,63}")


class Refused(Exception):
    """A reason not to write the set (run.json's reasons)."""


class _Done(Exception):
    """The recipe's data is written (SAMPLES_FORMAT recipe): the run ends as a set's would."""


# --- the window and the sample's numbers (standard library: the launcher's plan and the tests use them) ------------
def parse_t0s(text: str) -> list[int]:
    """--t0 4.0,9.5 (seconds after the sequence's first rig pose) -> [µs]; ValueError for a value that breaks the rule,
    a repeated one, or more than MAX_SAMPLES."""
    words = [w.strip() for w in str(text or "").split(",")]
    if not words or not all(T0_TEXT.fullmatch(w) for w in words):
        raise ValueError(
            f"{str(text)[:80]!r}: want seconds after the sequence's first rig pose, comma-separated (4.0,9.5)"
        )
    out = [int(round(float(w) * 1_000_000)) for w in words]
    if len(set(out)) != len(out) or not 1 <= len(out) <= S.MAX_SAMPLES:
        raise ValueError(f"{len(out)} t0 value(s), or one twice: a set has 1 to {S.MAX_SAMPLES} distinct ones")
    return out


def t0_us_values(text: str) -> list[int] | None:
    """SAMPLES_T0_US of the job (µs, comma-separated), checked; None if one breaks its rule."""
    words = str(text or "").split(",")
    if not all(re.fullmatch(r"[0-9]{1,12}", w) for w in words):
        return None
    out = [int(w) for w in words]
    return out if 1 <= len(out) <= S.MAX_SAMPLES and len(set(out)) == len(out) else None


def window_errors(t0s: list[int], span_us: int) -> list[str]:
    """Why a t0 does not fit a sequence of span_us µs of poses: each needs 2 s before it (the camera history, and the
    loader's smallest t0) and 6.4 s of logged future after it."""
    out = []
    for t in t0s:
        if t < max(BEFORE_US, S.MIN_T0_US):
            out.append(f"t0 {t / 1e6:g} s: a sample needs {BEFORE_US / 1e6:g} s of history before it")
        elif t + AFTER_US > span_us:
            out.append(
                f"t0 {t / 1e6:g} s: the poses end at {span_us / 1e6:g} s, before t0 + {AFTER_US / 1e6:g} s "
                "(the logged future)"
            )
    return out


def front_camera_ok(front: str | None) -> bool:
    """A --front-camera by its rule: a camera ID that is not the name of another slot of the profile (that camera
    keeps its own slot, so it would fill two)."""
    others = {n.lower() for n in S.NAMES if n != S.FRONT_WIDE}
    return not front or CAMERA_ID.fullmatch(front) is not None and front not in others


def camera_ids(front: str | None = None) -> dict:
    """{profile name: the sequence's camera ID of its slot}: each name in lower case, the front wide one front when
    given (--front-camera)."""
    return {n: front if front and n == S.FRONT_WIDE else n.lower() for n in S.NAMES}


def sequence_stores(meta, front: str | None = None) -> tuple[list[str], list[str], int | None, list[str]]:
    """The meta JSON of a sequence folder (<seq>.json: sequence_timestamp_interval_us and component_stores, each with
    its path and components) -> (the store files that a set needs, in the meta's order: each store except one of
    sensor components only with no camera of a slot of the profile (camera_ids(front)); the camera IDs of the
    sequence; its span in µs, from the first to the last rig pose, as NCore's writer sets the interval, or None without
    one; the reasons to refuse)."""
    if not isinstance(meta, dict) or not isinstance(meta.get("component_stores"), list):
        return [], [], None, ["meta:component_stores"]
    profile, stores, cams, errors = set(camera_ids(front).values()), [], [], []
    for st in meta["component_stores"]:
        comps = st.get("components") if isinstance(st, dict) else None
        comps = comps if isinstance(comps, dict) else {}
        name = str(st.get("path") if isinstance(st, dict) else "").rsplit("/", 1)[-1]
        if not STORE_NAME.fullmatch(name) or name in stores:
            errors.append(f"store:{name[:64]!r}")
            continue
        cameras = comps.get("cameras")
        here = [str(c) for c in cameras] if isinstance(cameras, (dict, list)) else []
        cams += [c for c in here if c not in cams]
        if not (comps and set(comps) <= SENSOR_COMPONENTS and not {c.lower() for c in here} & profile):
            stores.append(name)
    if not stores or len(stores) > SEQUENCE_STORES_MAX:
        errors.append(f"stores:{len(stores)}")
    iv = meta.get("sequence_timestamp_interval_us")
    start, stop = (iv.get("start"), iv.get("stop")) if isinstance(iv, dict) else (None, None)
    ints = all(isinstance(x, int) and not isinstance(x, bool) for x in (start, stop))
    span = stop - 1 - start if ints and stop > start else None  # the interval is half-open: [first, last + 1)
    return stores, cams, span, errors


def labelling_stores(meta, cameras: bool) -> tuple[list[str], list[str], list[str], list[str]]:
    """The meta JSON of a sequence folder (sequence_stores' form) -> (the store files that a labelling package needs,
    in the meta's order: every store, but with cameras False none of camera components only; the camera IDs; the
    lidar IDs; the reasons to refuse)."""
    if not isinstance(meta, dict) or not isinstance(meta.get("component_stores"), list):
        return [], [], [], ["meta:component_stores"]
    stores, cams, lidars, errors = [], [], [], []
    for st in meta["component_stores"]:
        comps = st.get("components") if isinstance(st, dict) else None
        comps = comps if isinstance(comps, dict) else {}
        name = str(st.get("path") if isinstance(st, dict) else "").rsplit("/", 1)[-1]
        if not STORE_NAME.fullmatch(name) or name in stores:
            errors.append(f"store:{name[:64]!r}")
            continue
        for kind, ids in (("cameras", cams), ("lidars", lidars)):
            got = comps.get(kind)
            ids += [str(c) for c in (got if isinstance(got, (dict, list)) else []) if str(c) not in ids]
        if cameras or set(comps) != {"cameras"}:
            stores.append(name)
    if not stores or len(stores) > SEQUENCE_STORES_MAX:
        errors.append(f"stores:{len(stores)}")
    if not lidars:
        errors.append("lidars:none")
    return stores, cams, lidars, errors


def stores_sha256(hashes: dict) -> str:
    """The sha256 of the sorted <file><TAB><sha256> lines of the store files that a set was made from (the format of
    ncore_convert's sequence.sha256): the content identity of a sequence folder in the manifest's source."""
    return hashlib.sha256("".join(f"{n}\t{h}\n" for n, h in sorted(hashes.items())).encode()).hexdigest()


def sample_id(t0: int) -> str:
    """t0 in ms after the sequence's first rig pose: t004000."""
    return f"t{t0 // 1000:06d}"


def _mat(T) -> list[list[float]]:
    return [[float(T[i][j]) for j in range(4)] for i in range(4)]


def _inverse(T: list[list[float]]) -> list[list[float]]:
    """The inverse of a rigid 4x4 transform: [R^T, -R^T t]."""
    R = [[T[j][i] for j in range(3)] for i in range(3)]
    t = [-sum(R[i][k] * T[k][3] for k in range(3)) for i in range(3)]
    return [[*R[0], t[0]], [*R[1], t[1]], [*R[2], t[2]], [0.0, 0.0, 0.0, 1.0]]


def _mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def ego_track(pose, t0: int) -> tuple[list, list, list]:
    """(ego_history_xyz [20][3], ego_history_rot [20][3][3], logged_future_xyz [64][3]) in the rig frame at t0.
    pose(t): the rig -> world 4x4 at t µs after the sequence's first rig pose."""
    to_ego = _inverse(_mat(pose(t0)))
    hist = [_mul(to_ego, _mat(pose(t0 + dt))) for dt in HISTORY_US]
    fut = [_mul(to_ego, _mat(pose(t0 + dt))) for dt in FUTURE_US]
    r = lambda x: round(x, 6)  # noqa: E731
    return (
        [[r(T[i][3]) for i in range(3)] for T in hist],
        [[[r(T[i][j]) for j in range(3)] for i in range(3)] for T in hist],
        [[r(T[i][3]) for i in range(3)] for T in fut],
    )


def pick(times: list[int], request: int) -> int | None:
    """The index of the newest frame (times ascending) at or before request and less than FRAME_WINDOW_US before it,
    as the loader picks a frame; None without one."""
    i = bisect.bisect_right(times, request) - 1
    return i if i >= 0 and times[i] > request - S.FRAME_WINDOW_US else None


def nav_text(future: list) -> str:
    """The route's instruction from the logged positions ([64][3], ego frame at t0): a turn when the heading of the
    path's last moving step differs from the ego's by TURN_DEG or more, at the distance along the path where the
    heading has turned half of it; else "Continue straight" (also at a standstill)."""
    pts = [(0.0, 0.0)] + [(p[0], p[1]) for p in future]
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    moving = [(dx, dy) for dx, dy in steps if math.hypot(dx, dy) >= MOVING_M]
    if not moving:
        return "Continue straight"
    final = math.degrees(math.atan2(moving[-1][1], moving[-1][0]))
    if abs(final) < TURN_DEG:
        return "Continue straight"
    dist = 0.0
    for dx, dy in steps:
        dist += math.hypot(dx, dy)
        if math.hypot(dx, dy) >= MOVING_M and abs(math.degrees(math.atan2(dy, dx))) >= abs(final) / 2:
            break
    return f"Turn {'left' if final > 0 else 'right'} in {max(1, round(dist))}m"


def calibration(params, T_cam_rig) -> tuple[dict | None, str | None]:
    """(the sample's calibration of one camera, None) for an OpenCV or ideal pinhole model, else (None, why): the
    sample format has no other model of the operator's cameras. NCore's principal point counts from the top-left
    corner of the first pixel (ncore_convert.ncore_intrinsics adds half a pixel, multi-sensor-ingest D8), and the
    sample format's from that pixel's centre (OpenCV, ROS K), so cx and cy move back by half a pixel."""
    if T_cam_rig is None:
        return None, "no_T_sensor_rig"
    if getattr(params, "external_distortion_parameters", None) is not None:
        return None, "external_distortion"
    kind = type(params).__name__
    if kind == "OpenCVPinholeCameraModelParameters":
        k = [float(x) for x in params.radial_coeffs] + [0.0] * 6
        p = [float(x) for x in params.tangential_coeffs] + [0.0] * 2
        if any(float(x) for x in params.thin_prism_coeffs):
            return None, "thin_prism"
        dist = [k[0], k[1], p[0], p[1], k[2]] + (k[3:6] if any(k[3:6]) else [])
    elif kind == "IdealPinholeCameraModelParameters":
        dist = [0.0, 0.0, 0.0, 0.0]
    else:
        return None, f"model:{kind}"
    (fx, fy), (cx, cy) = ([float(x) for x in params.focal_length[:2]], [float(x) for x in params.principal_point[:2]])
    T = _mat(T_cam_rig)
    T[3] = [0, 0, 0, 1]
    return {
        "model": "opencv_pinhole",
        "fx": fx,
        "fy": fy,
        "cx": cx - 0.5,
        "cy": cy - 0.5,
        "distortion": dist,
        "resolution": [int(v) for v in params.resolution[:2]],
        "T_ego_cam": T,
    }, None


def uniform_png(width: int, height: int, value: int = GREY) -> bytes:
    """A PNG of one grey value (8-bit RGB), with the standard library only: the frames of a uniform camera."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    raw = (b"\x00" + bytes([value]) * (3 * width)) * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def build_set(seq, t0s: list[int], root: Path, source: dict, front: str | None = None) -> dict:
    """Write one set into the new folder root and check it (samples.check_local, the bench's checks); Refused when a
    sample cannot be made or the set does not pass. seq: camera_ids, pose(t), camera(id) with times (µs after the
    first rig pose, ascending), frame(i) -> (bytes, jpg or png), resolution (w, h), params and T_cam_rig. front: the
    camera of the front wide slot (default camera_front_wide_120fov), which keeps its own calibration. Returns
    {manifest, sha256, docs, cameras (the real ones), uniform, warnings}."""
    have, ids = set(seq.camera_ids), camera_ids(front)
    if ids[S.FRONT_WIDE] not in have:
        raise Refused("cameras:front_wide")
    cams = {n: seq.camera(ids[n]) for n in S.NAMES if ids[n] in have}
    size = tuple(cams[S.FRONT_WIDE].resolution)
    warnings = [f"size:{ids[n]}" for n, c in cams.items() if tuple(c.resolution) != size]  # one size per sample
    real = {n: c for n, c in cams.items() if tuple(c.resolution) == size}
    uniform = [n for n in S.NAMES if n not in real]
    cal = {}
    for n, c in real.items():
        entry, why = calibration(c.params, c.T_cam_rig)
        if entry:
            cal[n] = entry
        else:
            warnings.append(f"calibration:{ids[n]}:{why}")
    fill = uniform_png(*size) if uniform else b""
    root.mkdir(parents=True)
    for t0 in t0s:
        sid = sample_id(t0)
        try:
            hist_xyz, hist_rot, future = ego_track(seq.pose, t0)
        except (ValueError, KeyError, IndexError, AssertionError) as e:
            raise Refused(f"poses:{sid}:{type(e).__name__}") from e
        cameras = []
        for name in S.NAMES:
            frames = []
            for off in S.offsets(name):
                request = t0 + off
                if name in real:
                    i = pick(real[name].times, request)
                    if i is None:
                        raise Refused(f"frames:{sid}:{name.lower()}")
                    t, (data, ext) = real[name].times[i], real[name].frame(i)
                else:
                    t, data, ext = request, fill, "png"
                rel = f"frames/{name}/{t}.{ext}"
                (root / sid / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / sid / rel).write_bytes(data)
                frames.append({"t_us": t, "file": rel})
            cameras.append({"name": name, "frames": frames})
        # display_frames are for the video only: the model reads only the frames above
        shown, used = [], set()
        front_cam = real[S.FRONT_WIDE]
        for step in range(HISTORY_US[0], AFTER_US + 1, STEP_US):
            i = pick(front_cam.times, t0 + step)
            if i is None or i in used:
                continue
            used.add(i)
            t, (data, ext) = front_cam.times[i], front_cam.frame(i)
            rel = f"display/{t}.{ext}"
            (root / sid / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / sid / rel).write_bytes(data)
            shown.append({"t_us": t, "file": rel})
        doc = {
            "schema": S.SCHEMA,
            "sample_id": sid,
            "t0_us": t0,
            "nav_text": nav_text(future),
            "cameras": cameras,
            "ego_history_xyz": hist_xyz,
            "ego_history_rot": hist_rot,
            "logged_future_xyz": future,
            **({"calibration": cal} if cal else {}),
            **({"uniform_cameras": uniform} if uniform else {}),
            **({"display_frames": shown} if shown else {}),
        }
        (root / sid / S.SAMPLE_JSON).write_text(json.dumps(doc, separators=(",", ":")))
    try:
        data, sha, docs = S.check_local(root, source=source)
    except S.BadSet as e:
        raise Refused(f"check:{str(e)[:200]}") from e
    (root / S.MANIFEST).write_bytes(data)
    return {
        "manifest": data,
        "sha256": sha,
        "docs": docs,
        "cameras": sorted(real),
        "uniform": uniform,
        "warnings": warnings,
    }


# --- the SFT recipe's driving data (SAMPLES_FORMAT recipe; docs/design/alpamayo2-edge.md D14) -----------------------
RECIPE_SCHEMA = 1
RECIPE_FORMAT = "alpamayo2edge_sft/tartan"  # the recipe's TartanDriveDataset layout (driving_datasets.py)
RECIPE_JSON = "recipe.json"
RECIPE_POSE_STEP_US = 10_000  # the rig poses at 100 Hz: the recipe interpolates between them
RECORDING_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def recording_id(v: dict) -> str:
    """The recording's name in the recipe's layout and split manifest: the drive ID, or the last segment of a folder of
    datasets/ in lower case (Refused recording:<name> when that breaks RECORDING_ID)."""
    rec = v["drive"] or v["sequence"].rstrip("/").rsplit("/", 1)[-1].lower()
    if not RECORDING_ID.fullmatch(rec):
        raise Refused(f"recording:{rec[:40]}")
    return rec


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


def build_recipe(seq, root: Path, rec: str, source: dict, front: str | None = None) -> dict:
    """The recipe's driving data of one sequence into the new folder root (the layout of the recipe's
    TartanDriveDataset, so the recipe runs unchanged; D14):
      <rec>/image_left_color.tar   image_left_color/000000.jpg … (the front camera's stored JPEGs, not decoded again)
                                   and image_left_color/timestamps.txt (UTC seconds, one row per image)
      <rec>/super_odom/odometry.npy, timestamps.txt   the rig poses (x, y, z, qx, qy, qz, qw; NCore's rig: x forward,
                                   y left, z up, on the ground) every RECIPE_POSE_STEP_US over the sequence's interval
      recipe.json                  the format, the recording and its time span (the split manifest's start and end),
                                   the counts, the source and the sha256 of each file (written last)
    Absolute times: the recipe's split audit needs the recordings' Unix times. The files are unredacted, as the NCore
    copy. Refused without the front camera or with no frame inside the poses."""
    import io
    import tarfile

    import numpy as np

    cid = camera_ids(front)[S.FRONT_WIDE]
    if cid not in set(seq.camera_ids):
        raise Refused(f"cameras:{cid}")
    cam = seq.camera(cid)
    span = seq.end_us - seq.start_us
    keep = [i for i, t in enumerate(cam.times) if 0 <= t <= span]
    if not keep:
        raise Refused("frames:none_inside_the_poses")
    d = root / rec
    (d / "super_odom").mkdir(parents=True)
    tar_path = d / "image_left_color.tar"
    stamps = []
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tar:
        for n, i in enumerate(keep):
            data, ext = cam.frame(i)
            if ext != "jpg":
                raise Refused(f"format:{ext}")
            info = tarfile.TarInfo(f"image_left_color/{n:06d}.jpg")
            info.size, info.mtime = len(data), 0
            tar.addfile(info, io.BytesIO(data))
            stamps.append(seq.start_us + cam.times[i])
        text = "".join(f"{t // 1_000_000}.{t % 1_000_000:06d}\n" for t in stamps).encode()
        info = tarfile.TarInfo("image_left_color/timestamps.txt")
        info.size, info.mtime = len(text), 0
        tar.addfile(info, io.BytesIO(text))
    ts = list(range(0, span + 1, RECIPE_POSE_STEP_US))
    if ts[-1] != span:
        ts.append(span)
    rows = []
    for t in ts:
        T = np.asarray(seq.pose(t), np.float64)
        rows.append([*T[:3, 3], *rot_quat(T[:3, :3])])
    odo = np.asarray(rows, np.float64)
    if not np.isfinite(odo).all():
        raise Refused("poses:not_finite")
    np.save(d / "super_odom" / "odometry.npy", odo, allow_pickle=False)
    (d / "super_odom" / "timestamps.txt").write_text(
        "".join(f"{(seq.start_us + t) // 1_000_000}.{(seq.start_us + t) % 1_000_000:06d}\n" for t in ts)
    )
    files = {p.relative_to(root).as_posix(): NC.file_sha256(p) for p in sorted(d.rglob("*")) if p.is_file()}
    doc = {
        "schema": RECIPE_SCHEMA,
        "format": RECIPE_FORMAT,
        "recording": rec,
        "camera": cid,
        "start_time_us": int(min(stamps[0], seq.start_us)),
        "end_time_us": int(max(stamps[-1], seq.end_us)),
        "frames": len(stamps),
        "frames_outside_poses": len(cam.times) - len(keep),
        "poses": len(ts),
        "pose_step_us": RECIPE_POSE_STEP_US,
        "source": source,
        "files": files,
    }
    data = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode()
    (root / RECIPE_JSON).write_bytes(data)
    return {"doc": doc, "data": data, "sha256": hashlib.sha256(data).hexdigest()}


LABELLING_CAMERA_GAP_US = 100_000  # a camera frame further than this from its lidar frame is not in the package


def labelling_frames(times: list[int], span: int, n: int) -> list[int]:
    """The indexes of n lidar frames (times: their end times, µs after the first rig pose) spread evenly over the frames
    inside the poses (0 <= t <= span): all of them when there are n or fewer."""
    inside = [i for i, t in enumerate(times) if 0 <= t <= span]
    if len(inside) <= n:
        return inside
    if n == 1:
        return inside[:1]
    return sorted({inside[round(k * (len(inside) - 1) / (n - 1))] for k in range(n)})


def build_labelling(seq, root: Path, sequence: dict, frames: int, cameras: bool) -> dict:
    """A labelling package of one sequence into the new folder root (the formats of scripts/labelling/package.py):
    root/package/ for the labelling tool and root/batch.json, which ties it to the sequence. seq: start_us, end_us,
    pose(t), lidar_ids, lidar(id) with times and points(i) (N x 4 float32 x y z intensity in the rig frame),
    camera_ids and camera(id) as for build_set. sequence: the batch's {"uri", "sequence_id", "drive", "ncore_run"}.
    The package and sample IDs are random, times count from the first frame and positions from its rig position.
    Refused without a lidar or a frame inside the poses, or for a camera frame that is not a JPEG."""
    import secrets

    import numpy as np

    if not seq.lidar_ids:
        raise Refused("lidars:none")
    lid = seq.lidar_ids[0]
    lidar = seq.lidar(lid)
    idx = labelling_frames(lidar.times, seq.end_us - seq.start_us, frames)
    if not idx:
        raise Refused("lidar:no_frame_inside_the_poses")
    warnings = [f"{len(seq.lidar_ids)} lidars: the package has {lid}"] if len(seq.lidar_ids) > 1 else []
    cams, calib, slots = {}, {}, {}
    for cid in seq.camera_ids if cameras else ():
        cam = seq.camera(cid)
        cal, why = calibration(cam.params, cam.T_cam_rig)
        if cal is None:
            warnings.append(f"camera {cid}: {why}: not in the package")
            continue
        slot = f"c{len(slots)}"
        T = cal["T_ego_cam"]
        calib[slot] = {
            "model": "opencv_pinhole",
            "width": cal["resolution"][0],
            "height": cal["resolution"][1],
            **{k: cal[k] for k in ("fx", "fy", "cx", "cy", "distortion")},
            "T_rig_cam": {
                "translation": [round(float(T[i][3]), 6) for i in range(3)],
                "rotation_xyzw": [round(v, 9) for v in PK.rot_quat([row[:3] for row in T[:3]])],
            },
        }
        cams[slot], slots[slot] = cam, cid
        if len(slots) == PK.SLOTS_MAX:
            break
    pkg_id, sid = secrets.token_hex(16), secrets.token_hex(16)
    t_first = int(lidar.times[idx[0]])
    origin = np.asarray(seq.pose(t_first), np.float64)[:3, 3]
    out = root / PK.PACKAGE_DIR
    rows, batch_rows, files, missing = [], [], {}, 0
    for k, i in enumerate(idx):
        t = int(lidar.times[i])
        pts = np.ascontiguousarray(np.asarray(lidar.points(i))[:, :4], dtype="<f4")
        rel = f"lidar/{sid}/{k:06d}.pcd"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(PK.pcd_bytes(len(pts), pts.tobytes()))
        files[rel] = NC.file_sha256(out / rel)
        T = np.asarray(seq.pose(t), np.float64)
        shots = []
        for slot, cam in cams.items():
            j = bisect.bisect_left(cam.times, t)
            near = min((x for x in (j - 1, j) if 0 <= x < len(cam.times)), key=lambda x: abs(cam.times[x] - t))
            if abs(cam.times[near] - t) > LABELLING_CAMERA_GAP_US:
                missing += 1
                continue
            data, ext = cam.frame(near)
            if ext != "jpg":
                raise Refused(f"format:{slots[slot]}:{ext}")
            crel = f"camera/{sid}/{slot}/{k:06d}.jpg"
            (out / crel).parent.mkdir(parents=True, exist_ok=True)
            (out / crel).write_bytes(data)
            files[crel] = NC.file_sha256(out / crel)
            shots.append({"slot": slot, "file": crel, "t_ns": (int(cam.times[near]) - t_first) * 1000})
        rows.append(
            {
                "index": k,
                "t_ns": (t - t_first) * 1000,
                "lidar": {"file": rel, "points": int(len(pts))},
                "ego_pose": {
                    "translation": [round(float(v), 6) for v in T[:3, 3] - origin],
                    "rotation_xyzw": [round(v, 9) for v in PK.rot_quat(T[:3, :3])],
                },
                "cameras": shots,
            }
        )
        batch_rows.append(
            {"index": k, "timestamp_us": seq.start_us + t, "T_world_rig": [[round(float(x), 9) for x in r] for r in T]}
        )
    if missing:
        warnings.append(
            f"{missing} camera frames further than {LABELLING_CAMERA_GAP_US // 1000} ms from their lidar frame"
        )
    package = {
        "schema": PK.PACKAGE_SCHEMA,
        "package": pkg_id,
        "conventions": PK.CONVENTIONS,
        "classes": list(PK.CLASSES),
        "cameras": calib,
        "samples": [{"sample": sid, "frames": rows}],
        "files": files,
    }
    errors = PK.package_errors(package)
    if errors:
        raise Refused(*(f"package:{e}" for e in errors))
    pkg_bytes = PK.dumps(package)
    (out / PK.PACKAGE_JSON).write_bytes(pkg_bytes)
    batch = {
        "schema": PK.BATCH_SCHEMA,
        "package": pkg_id,
        "package_sha256": hashlib.sha256(pkg_bytes).hexdigest(),
        "sequence": sequence,
        "lidar_id": lid,
        "reference_frame_id": "rig",
        "origin_world": [float(v) for v in origin],
        "cameras": slots,
        "samples": [{"sample": sid, "frames": batch_rows}],
    }
    errors = PK.batch_errors(batch, package, batch["package_sha256"])
    if errors:
        raise Refused(*(f"batch:{e}" for e in errors))
    batch_bytes = PK.dumps(batch)
    (root / PK.BATCH_JSON).write_bytes(batch_bytes)
    return {
        "package": package,
        "package_bytes": pkg_bytes,
        "batch": batch,
        "batch_bytes": batch_bytes,
        "warnings": warnings,
        "sha256": batch["package_sha256"],
    }


# --- the NCore sequence (nvidia-ncore, numpy: the job's pins) --------------------------------------------------------
class NCoreSequence:
    """The reads of one downloaded NCore (V4) sequence for build_set: nvidia-ncore's SequenceLoaderV4 at its defaults
    on the stores that are on disk (the poses, intrinsics, masks and cuboids of the default store, and the cameras).
    source: the sequence's <seq>.json, or the list of its downloaded store files (a sequence folder)."""

    def __init__(self, source):
        import numpy as np
        from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

        if isinstance(source, (list, tuple)):
            stores = [Path(p) for p in source]
        else:
            stores = [
                p for p in SequenceComponentGroupsReader.expand_component_group_paths([Path(source)]) if p.exists()
            ]
        self._np = np
        reader = SequenceComponentGroupsReader(stores)
        self.loader = SequenceLoaderV4(reader)
        self.sequence_id = str(reader.sequence_id)
        iv = self.loader.sequence_timestamp_interval_us
        self.start_us, self.end_us = int(iv.start), int(iv.end)
        self.camera_ids = list(self.loader.camera_ids)
        self.lidar_ids = list(self.loader.lidar_ids)

    def pose(self, t: int):
        if not 0 <= t <= self.end_us - self.start_us:
            raise ValueError(f"t {t} us: outside the sequence's poses")
        np = self._np
        return self.loader.pose_graph.evaluate_poses("rig", "world", np.array([self.start_us + t], np.uint64))[0]

    def camera(self, cid: str) -> "_NCoreCamera":
        return _NCoreCamera(self.loader.get_camera_sensor(cid), self.start_us)

    def lidar(self, lid: str) -> "_NCoreLidar":
        return _NCoreLidar(self.loader.get_lidar_sensor(lid), lid, self.loader.pose_graph, self.start_us)


class _NCoreLidar:
    def __init__(self, sensor, lid: str, pose_graph, start_us: int):
        self._sensor, self._id, self._graph, self._start = sensor, lid, pose_graph, start_us
        self.times = [int(t) - start_us for t in sensor.frames_timestamps_us[:, 1]]  # the frame's end, as NCore keys it

    def points(self, i: int):
        """The valid points of frame i (N x 4 float32: x y z intensity) in the rig frame at the frame's end time,
        motion-compensated (as scripts/annotation/ncore_frames.py lidar_points)."""
        import numpy as np

        ts = np.array([self._start + self.times[i]], np.uint64)
        pc = self._sensor.get_frame_point_cloud(i, motion_compensation=True, with_start_points=False)
        xyz = np.asarray(pc.xyz_m_end, dtype=np.float64)
        inten = np.asarray(self._sensor.get_frame_ray_bundle_return_intensity(i), dtype=np.float32)
        valid = np.asarray(self._sensor.get_frame_ray_bundle_return_valid_mask(i), dtype=bool)
        T = np.asarray(self._graph.evaluate_poses(self._id, "rig", ts)[0], np.float64)
        xyz = xyz @ T[:3, :3].T + T[:3, 3]
        valid &= np.all(np.isfinite(xyz), axis=1)
        inten = np.clip(np.nan_to_num(inten[valid]), 0.0, 1.0)
        return np.column_stack([xyz[valid], inten]).astype(np.float32)


class _NCoreCamera:
    def __init__(self, sensor, start_us: int):
        self._sensor = sensor
        self.times = [int(t) - start_us for t in sensor.frames_timestamps_us[:, 1]]  # the frame's end, as NCore keys it
        self.params = sensor.model_parameters
        self.resolution = tuple(int(v) for v in self.params.resolution[:2])
        self.T_cam_rig = sensor.T_sensor_rig

    def frame(self, i: int) -> tuple[bytes, str]:
        data = self._sensor.get_frame_handle(i).get_data()
        ext = FORMATS.get(str(data.get_encoded_image_format()).lower())
        if ext is None:
            raise Refused(f"format:{str(data.get_encoded_image_format())[:20]}")
        return data.get_encoded_image_data(), ext


# --- the job ---------------------------------------------------------------------------------------------------------
def job_values(L, env) -> dict | None:
    """The values of data samples, each by its rule; None (printed) if one breaks it. sequence: the key of a sequence
    folder of the artifacts bucket (None: a run of the restricted bucket), with its stores and the parent run of an
    NCore run's sequence/ (<stage>/<run>); source, drive and ncore_run are None for a folder of datasets/."""
    name, t0s = env.get("SAMPLES_NAME") or "", t0_us_values(env.get("SAMPLES_T0_US"))
    fmt = env.get("SAMPLES_FORMAT") or "bench"
    if fmt in ("recipe", "labelling") and not env.get("SAMPLES_T0_US"):
        t0s = []  # these are of the whole sequence: no t0
    frames = env.get("SAMPLES_FRAMES") or str(PK.FRAMES_DEFAULT)
    frames = int(frames) if frames.isdigit() and 1 <= int(frames) <= PK.FRAMES_MAX else None
    cams = env.get("SAMPLES_CAMERAS") or "1"
    front = env.get("SAMPLES_FRONT_CAMERA") or ""
    seq = env.get("SAMPLES_SEQUENCE") or ""
    if seq:
        got, rid = L.sequence_folder(seq), env.get("RUN_ID") or ""
        stores = (env.get("SAMPLES_STORES") or "").split(",")
        parent = env.get("SAMPLES_PARENT") or ""
        drive = got or {}
        ok = (
            got is not None
            and L.RUN_ID_RE.fullmatch(rid)
            and 1 <= len(stores) <= SEQUENCE_STORES_MAX
            and len(set(stores)) == len(stores)
            and all(STORE_NAME.fullmatch(s) for s in stores)
            and (parent in (f"{s}/{drive['run_id']}" for s in PARENT_STAGES) if "run_id" in drive else parent == "")
        )
        v = (
            {
                "run_id": rid,
                "source": drive.get("source"),
                "drive": drive.get("drive_id"),
                "ncore_run": drive.get("run_id"),
                "region": env.get("DEST_REGION") or "",
                "sequence": seq,
                "stores": stores,
                "parent": parent or None,
            }
            if ok
            else None
        )
        if v is None:
            print(
                f"unexpected environment: RUN_ID={rid[:80]!r} SAMPLES_SEQUENCE={seq[:200]!r} "
                f"SAMPLES_STORES={str(env.get('SAMPLES_STORES'))[:300]!r} SAMPLES_PARENT={parent[:80]!r}",
                file=sys.stderr,
            )
    else:
        v = EX.job_values(L, env)
        v = {**v, "sequence": None, "stores": [], "parent": None} if v is not None else None
    whole = fmt in ("recipe", "labelling")
    bad_fmt = (
        fmt not in ("bench", "recipe", "labelling")
        or (whole and (t0s or v is None or not v["sequence"]))
        or (fmt == "labelling" and (frames is None or cams not in ("0", "1")))
    )
    if v is None or not S.NAME.fullmatch(name) or t0s is None or not front_camera_ok(front) or bad_fmt:
        print(
            f"unexpected environment: SAMPLES_NAME={name[:80]!r} SAMPLES_T0_US={str(env.get('SAMPLES_T0_US'))[:200]!r}"
            f" SAMPLES_FRONT_CAMERA={front[:80]!r} SAMPLES_FORMAT={fmt[:20]!r} SAMPLES_FRAMES="
            f"{str(env.get('SAMPLES_FRAMES'))[:20]!r} SAMPLES_CAMERAS={cams[:5]!r} (recipe and labelling: a sequence "
            f"folder, no t0; labelling: 1-{PK.FRAMES_MAX} frames, cameras 0 or 1)",
            file=sys.stderr,
        )
        return None
    # The plan refuses PhysicalAI-AV data too. The job checks again: a set's outputs are operator data
    if any(SRC.confidential_source(x) for x in (v["sequence"], v["source"], v["drive"], *v["stores"]) if x):
        print("refused: PhysicalAI-AV data (scripts/lineage/sources.py): nothing is written", file=sys.stderr)
        return None
    return {
        **v,
        "name": name,
        "t0s": t0s,
        "front": front or None,
        "format": fmt,
        "frames": frames,
        "cameras": cams == "1",
    }


def sequence_files(doc: dict, run_id: str, front: str | None = None) -> tuple[list[str], str]:
    """checks.json -> (the files of sequence/ that the set needs: sequence.sha256, <seq>.json, the default store and
    the stores of the cameras of a slot of the profile (camera_ids(front)); the <seq>.json name). Refused unless it is
    a PASS with a sequence_sha256 and names by the export's rules."""
    files, errors = NC.export_files(doc, run_id)
    if errors:
        raise Refused(*(f"checks:{e}" for e in errors))
    seq = doc["sequence_id"]
    names = set(camera_ids(front).values())
    keep = {f"{seq}.ncore4.zarr.itar"} | {
        str(st.get("path"))
        for st in doc["sequence_meta"]["component_stores"]
        if (cams := set((st.get("components") or {}).get("cameras") or {})) and cams <= names
    }
    wanted = [
        f
        for f in files
        if f.startswith("sequence/") and f.removeprefix("sequence/") in {NC.SEQUENCE_SHA256, f"{seq}.json", *keep}
    ]
    return wanted, f"{seq}.json"


def _download(s3, bucket: str, prefix: str, files: list[str], work: Path, doc: dict) -> None:
    """The sequence files into work/sequence/, sequence.sha256 first, each other file against its line (as the export
    checks them; another file is Refused sha256:<file>)."""
    lines = None
    for rel in files:
        local = work / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, prefix + rel, str(local))
        name = rel.removeprefix("sequence/")
        if name == NC.SEQUENCE_SHA256:
            lines = NC.sequence_lines(local.read_bytes(), doc["sequence_sha256"])
            if lines is None:
                raise Refused(f"sha256:{name}")
        elif lines is None or NC.file_sha256(local) != lines.get(name):
            raise Refused(f"sha256:{name}")


def _artifacts_checks(dest_s3, dest: str, v: dict, L) -> dict:
    """The checks.json beside an NCore run's sequence/ in the artifacts bucket: a PASS of this drive and run (and of its
    source where it names one), else Refused."""
    got = dest_s3.get_object(Bucket=dest, Key=L.ncore_checks_key(v["source"], v["drive"], v["ncore_run"]))
    body = got["Body"].read(NC.READABLE_MAX_BYTES + 1)
    if len(body) > NC.READABLE_MAX_BYTES:
        raise Refused("checks:too_large")
    doc = json.loads(body)
    if not isinstance(doc, dict) or doc.get("drive") != v["drive"] or doc.get("source", v["source"]) != v["source"]:
        raise Refused("checks:drive")
    if doc.get("verdict") != "PASS":
        raise Refused(f"checks:verdict:{str(doc.get('verdict'))[:20]}")
    return doc


def _download_stores(dest_s3, dest: str, folder: str, stores: list[str], work: Path, digest=None) -> dict:
    """The store files of a sequence folder into work/ -> {file: sha256}. digest: the sequence_sha256 of the PASS
    checks.json (an ncore-export copy has it, an import's has none): then sequence.sha256 first, which must hash to it,
    and each store against its line (Refused sha256:<file>), as for a run of the restricted bucket."""
    work.mkdir(parents=True, exist_ok=True)
    lines = None
    if digest is not None:
        dest_s3.download_file(dest, folder + NC.SEQUENCE_SHA256, str(work / NC.SEQUENCE_SHA256))
        lines = NC.sequence_lines((work / NC.SEQUENCE_SHA256).read_bytes(), digest)
        if lines is None:
            raise Refused(f"sha256:{NC.SEQUENCE_SHA256}")
    out = {}
    for name in stores:
        dest_s3.download_file(dest, folder + name, str(work / name))
        out[name] = NC.file_sha256(work / name)
        if lines is not None and lines.get(name) != out[name]:
            raise Refused(f"sha256:{name}")
    return out


def _run_json(v: dict, bucket: str, catalog: str, dest: str, ncore_prefix: str, out: str, final: dict, L) -> dict:
    """run.json of the export's samples mode: the export's fields, the set as the output. A sequence folder: its parent
    is the run that wrote the NCore run's sequence/ (none for a folder of datasets/), its input the folder with the
    sha256 of the store files that the set was made from."""
    # A folder of datasets/ has no NCore run: a stand-in run ID that the lines below replace
    doc = EX._run_json({**v, "ncore_run": v["ncore_run"] or v["run_id"]}, bucket, dest, ncore_prefix, final, L)
    ok = not final["reasons"]
    recipe, mode = (
        v.get("format") == "recipe",
        {"recipe": "recipe", "labelling": "labelling"}.get(v.get("format"), "samples"),
    )
    doc["outputs"] = [{"uri": f"s3://{dest}/{out}", "name": mode}] if ok else []
    doc["params"].update(
        mode=mode,
        name=v["name"],
        t0_us=v["t0s"],
        manifest_sha256=final.get("sha256"),
        cameras=final.get("cameras", []),
        warnings=final.get("warnings", []),
        **({"front_camera": v["front"]} if v["front"] else {}),
        **(
            {"recipe": {k: x for k, x in final["recipe"].items() if k not in ("files", "source")}}
            if recipe and final.get("recipe")
            else {}
        ),
        **({"frames": v["frames"], "with_cameras": v["cameras"]} if mode == "labelling" else {}),
    )
    if v["sequence"] is None:
        return doc
    stage, _, run = (v["parent"] or "").partition("/")
    home = {"restricted": bucket, "datalake": catalog}.get(L.stage_bucket(stage) or "")
    doc["parents"] = (
        [{"stage": stage, "run_id": run, "run_uri": f"s3://{home}/{L.run_prefix(stage, run)}"}] if home else []
    )
    digest = final.get("sequence_sha256")
    doc["inputs"] = [
        {"uri": f"s3://{dest}/{v['sequence']}", "name": "sequence", **({"sha256": digest} if digest else {})},
        *([{"uri": f"s3://{dest}/{ncore_prefix}checks/checks.json", "name": "checks"}] if v["drive"] else []),
    ]
    doc["params"].update(sequence=v["sequence"], stores=v["stores"])
    if not v["drive"]:
        for k in ("drive", "source", "ncore_run"):
            doc["params"].pop(k, None)
    return doc


def run_job(s3, bucket: str, catalog: str, env=os.environ, dest_s3=None, opener=NCoreSequence) -> int:
    """The samples job (module doc). s3: the client of the home Region (the restricted bucket and the catalogue);
    dest_s3: the client of DEST_REGION (default: a boto3 client there); opener: <seq>.json, or the list of the store
    files of a sequence folder -> the sequence of build_set."""
    dc = NC.drive_catalog()
    L, RC = dc.L, dc.RC
    v = job_values(L, env)
    if v is None:
        return 2
    dest = EX.targets(env.get("NCORE_EXPORT_TARGETS", "")).get(v["region"])
    if not dest:
        print(
            f"refused: DEST_REGION={v['region'][:40]!r} has no artifacts bucket of this deployment "
            f"(NCORE_EXPORT_TARGETS: the GPU Regions of [global] gpu_regions in pai.toml)",
            file=sys.stderr,
        )
        return 2
    store = RC.Boto3Store(catalog, RC.host_region(env) or "", client=s3)
    drive = v["drive"]  # None: a sequence folder of datasets/, which no drive record fences
    why = NC._fenced(dc, store, drive) if drive else None
    try:
        if why:
            raise RC.Refused(why)
        rec, _ = RC.claim(
            store, STAGE, v["run_id"], compute=RC.compute_ids(env, RC.Imds({"AWS_EC2_METADATA_DISABLED": "true"}))
        )
    except (ValueError, RC.CatalogError) as e:
        print(f"refused: {e}: nothing is written", file=sys.stderr)
        return 2
    job = dc.Job(STAGE, v["run_id"], rec["attempt"])
    prefix = L.drive_prefix("ncore", v["source"], drive, v["ncore_run"]) if drive else v["sequence"]
    out = (
        L.sequence_recipe_prefix(v["sequence"], v["name"])
        if v["format"] == "recipe"
        else L.sequence_labelling_prefix(v["sequence"], v["name"])
        if v["format"] == "labelling"
        else L.sequence_samples_prefix(v["sequence"], v["name"])
        if v["sequence"]
        else L.ncore_samples_prefix(v["source"], drive, v["ncore_run"], v["name"])
    )
    final = {"started": EX._now(), "copied": [], "reasons": []}
    try:
        if dest_s3 is None:
            import boto3

            dest_s3 = boto3.client("s3", region_name=v["region"])
        put, pii = dc.s3_put().put, L.PII_CLASSES[0]  # the NCore copy's class: the camera pixels and the poses
        with tempfile.TemporaryDirectory() as work:
            checks: dict = {}
            if v["sequence"] is None:  # a run of the restricted bucket
                got = s3.get_object(Bucket=bucket, Key=L.ncore_checks_key(v["source"], drive, v["ncore_run"]))
                body = got["Body"].read(NC.READABLE_MAX_BYTES + 1)
                if len(body) > NC.READABLE_MAX_BYTES:
                    raise Refused("checks:too_large")
                doc = json.loads(body)
                EX.plan(doc, v)  # a PASS of this source, drive and run
                files, meta = sequence_files(doc, v["ncore_run"], v["front"])
                _download(s3, bucket, prefix, files, Path(work), doc)
                seq = opener(Path(work) / "sequence" / meta)
                source = {"drive": drive, "ncore_run": v["ncore_run"]}
            else:  # a sequence folder of the artifacts bucket
                # An ncore-export copy's checks.json names the sha256 of sequence.sha256. An import's names none
                checks = _artifacts_checks(dest_s3, dest, v, L) if drive else {}
                digest = checks.get("sequence_sha256") if drive else None
                if digest is not None and not (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
                    raise Refused("checks:sequence_sha256")
                hashes = _download_stores(dest_s3, dest, v["sequence"], v["stores"], Path(work) / "sequence", digest)
                final["sequence_sha256"] = stores_sha256(hashes)
                seq = opener([Path(work) / "sequence" / n for n in v["stores"]])
                source = (
                    {"drive": drive, "ncore_run": v["ncore_run"]}
                    if drive
                    else {"sequence": v["sequence"], "sha256": final["sequence_sha256"]}
                )
            if v["format"] == "labelling":
                # Labellers see the camera frames: the job checks again after the plan
                if v["cameras"] and seq.camera_ids and checks.get("camera_source") != "anonymised":
                    raise Refused("cameras:not_anonymised")
                ident = {"uri": f"s3://{dest}/{v['sequence']}", "sequence_id": seq.sequence_id}
                ident.update(
                    {"drive": drive, "ncore_run": v["ncore_run"]} if drive else {"sha256": final["sequence_sha256"]}
                )
                made = build_labelling(seq, Path(work) / "labelling", ident, v["frames"], v["cameras"])
                final.update(sha256=made["sha256"], cameras=sorted(made["batch"]["cameras"].values()))
                final.update(
                    warnings=made["warnings"], labelling={"frames": len(made["batch"]["samples"][0]["frames"])}
                )
                base = Path(work) / "labelling" / PK.PACKAGE_DIR
                for rel, want in sorted(made["package"]["files"].items()):
                    if NC.file_sha256(base / rel) != want:
                        raise Refused(f"sha256:{rel}")
                    put(
                        dest_s3,
                        dest,
                        f"{out}{PK.PACKAGE_DIR}/{rel}",
                        path=base / rel,
                        pii=pii,
                        run=v["run_id"],
                        content_type=CONTENT_TYPES.get(Path(rel).suffix, "application/octet-stream"),
                    )
                    final["copied"].append(f"{PK.PACKAGE_DIR}/{rel}")
                rel = f"{PK.PACKAGE_DIR}/{PK.PACKAGE_JSON}"
                put(
                    dest_s3,
                    dest,
                    out + rel,
                    body=made["package_bytes"],
                    pii=pii,
                    run=v["run_id"],
                    content_type="application/json",
                )
                final["copied"].append(rel)
                why = NC._fenced(dc, store, drive) if drive else None  # batch.json last, only while the drive is active
                if why:
                    raise Refused(f"fenced:{why}")
                put(
                    dest_s3,
                    dest,
                    out + PK.BATCH_JSON,
                    body=made["batch_bytes"],
                    pii=pii,
                    run=v["run_id"],
                    content_type="application/json",
                )
                final["copied"].append(PK.BATCH_JSON)
                raise _Done()
            if v["format"] == "recipe":
                made = build_recipe(seq, Path(work) / "recipe", recording_id(v), source, v["front"])
                final.update(sha256=made["sha256"], cameras=[made["doc"]["camera"]], warnings=[], recipe=made["doc"])
                for rel, want in sorted(made["doc"]["files"].items()):
                    local = Path(work) / "recipe" / rel
                    if NC.file_sha256(local) != want:
                        raise Refused(f"sha256:{rel}")
                    put(
                        dest_s3,
                        dest,
                        out + rel,
                        path=local,
                        pii=pii,
                        run=v["run_id"],
                        content_type="application/octet-stream",
                    )
                    final["copied"].append(rel)
                why = (
                    NC._fenced(dc, store, drive) if drive else None
                )  # recipe.json last, only while the drive is active
                if why:
                    raise Refused(f"fenced:{why}")
                put(
                    dest_s3,
                    dest,
                    out + RECIPE_JSON,
                    body=made["data"],
                    pii=pii,
                    run=v["run_id"],
                    content_type="application/json",
                )
                final["copied"].append(RECIPE_JSON)
                raise _Done()
            errors = window_errors(v["t0s"], seq.end_us - seq.start_us)
            if errors:
                raise Refused(*(f"window:{e}" for e in errors))
            made = build_set(seq, v["t0s"], Path(work) / "set", source, v["front"])
            final.update(sha256=made["sha256"], cameras=[n.lower() for n in made["cameras"]], warnings=made["warnings"])
            for entry in json.loads(made["manifest"])["samples"]:
                for rel in sorted(entry["files"]):
                    local = Path(work) / "set" / entry["id"] / rel
                    if NC.file_sha256(local) != entry["files"][rel]:
                        raise Refused(f"sha256:{entry['id']}/{rel}")
                    put(
                        dest_s3,
                        dest,
                        f"{out}{entry['id']}/{rel}",
                        path=local,
                        pii=pii,
                        run=v["run_id"],
                        content_type=CONTENT_TYPES.get(Path(rel).suffix, "application/octet-stream"),
                    )
                    final["copied"].append(f"{entry['id']}/{rel}")
            why = NC._fenced(dc, store, drive) if drive else None  # the manifest last, only while the drive is active
            if why:
                raise Refused(f"fenced:{why}")
            put(
                dest_s3,
                dest,
                out + S.MANIFEST,
                body=made["manifest"],
                pii=pii,
                run=v["run_id"],
                content_type="application/json",
            )
            final["copied"].append(S.MANIFEST)
    except _Done:
        pass
    except (Refused, EX.Refused) as r:  # EX.plan refuses with the export's class
        final["reasons"] = list(r.args)
    except Exception as e:  # an unexpected error fails the run too
        final["reasons"] = [f"error:{error_code(e) or type(e).__name__}"]
    dc.job_end(
        store,
        job,
        succeeded=True,
        passed=not final["reasons"],
        run_store=RC.Boto3Store(bucket, store.region, client=s3),
        run_json=_run_json(v, bucket, catalog, dest, prefix, out, final, L),
    )
    if final["reasons"]:
        for r in final["reasons"]:
            print(f"refused: {r}", file=sys.stderr)
        print(f"wrote {len(final['copied'])} files before it stopped (manifest.json last: the set is not complete)")
        return 1
    if v["format"] == "labelling":
        print(
            f"wrote the labelling package of {final['labelling']['frames']} frames, {len(final['copied'])} files: "
            f"s3://{dest}/{out} (batch.json last; package.json sha256 {final['sha256']})"
        )
        for w in final["warnings"]:
            print(f"warning: {w}")
        return 0
    if v["format"] == "recipe":
        r = final["recipe"]
        print(
            f"wrote the recipe's data of {r['recording']}: {r['frames']} frames, {r['poses']} poses, "
            f"{len(final['copied'])} files: s3://{dest}/{out} (recipe.json sha256 {final['sha256']})"
        )
        return 0
    print(
        f"wrote {len(made['docs'])} sample(s), {len(final['copied'])} files: s3://{dest}/{out} (manifest sha256 "
        f"{made['sha256']})"
    )
    for w in made["warnings"]:
        print(f"warning: {w}")
    return 0


def main(argv: list[str] | None = None, s3=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--bucket", required=True, help="the restricted bucket")
    ap.add_argument("--catalog", required=True, help="the data lake bucket (the drive records and the run records)")
    args = ap.parse_args(argv)
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    return run_job(s3, args.bucket, args.catalog)


if __name__ == "__main__":
    sys.exit(main())
