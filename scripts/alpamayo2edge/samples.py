#!/usr/bin/env python3
"""samples.py — operator sample sets for the Alpamayo 2 Edge open-loop bench (docs/design/alpamayo2-edge.md D10).

  samples.py check <dir>                  a local set: the checks and the sha256 of the manifest that they make
  samples.py check <dir> --sha256 <hex>   a downloaded set: the manifest against its key, every file against it
  samples.py fetch <new dir> --s3 s3://<bucket>/datasets/alpamayo2edge/samples/<name>/<sha256>/ --sha256 <hex>
                                          download the manifest, then only the files it names, and check the set

One file for the format, its checks and upstream's raw sample dict. bin/upload_samples.py (`pai data upload-samples`)
checks a local set with check_local and uploads the manifest that it makes; its `sync` (`pai data sync-samples`)
copies a set that containers/recording/ncore_samples.py (`pai data samples`) made from an NCore sequence, which names
its drive and NCore run, or its datasets/ folder and sha256, in the manifest's source. alpamayo2edge_bench.sh runs
`fetch` with the system Python before the set-up, the one full check, and bench2edge.py run calls check_set and
raw_sample. The checks use the standard library only; raw_sample also needs numpy and Pillow (upstream's lock) and the
bench's torch.from_numpy. The script prints no navigation text. Exit codes of check and fetch: 0 the set passes, 1 a
download failed, 2 it is refused.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

SCHEMA = 1
PREFIX = "datasets/alpamayo2edge/samples"
MANIFEST, SAMPLE_JSON = "manifest.json", "sample.json"
# Upstream's _CAMERAS of load_physical_aiavdataset at A2E_REF (camera ID, name), in its order. The raw sample has its
# frames camera-major in this order, each camera's frames by time
CAMERAS = (
    (0, "CAMERA_CROSS_LEFT_120FOV"),
    (1, "CAMERA_FRONT_WIDE_120FOV"),
    (2, "CAMERA_CROSS_RIGHT_120FOV"),
    (3, "CAMERA_REAR_LEFT_70FOV"),
    (5, "CAMERA_REAR_RIGHT_70FOV"),
    (6, "CAMERA_FRONT_TELE_30FOV"),
)
NAMES = tuple(name for _, name in CAMERAS)
FRONT_WIDE = "CAMERA_FRONT_WIDE_120FOV"
# The loader's requests (µs from t0): five frames for the two front cameras (IDs 1 and 6), three for the others. It
# takes the frame at or before each request, so a frame here is at or before its request and less than one 10 Hz
# step before it
FRONT_OFFSETS_US = (-2_000_000, -1_000_000, -500_000, -100_000, 0)
OTHER_OFFSETS_US = (-1_000_000, -100_000, 0)
FRONT_CAMERAS = ("CAMERA_FRONT_WIDE_120FOV", "CAMERA_FRONT_TELE_30FOV")
# The frames of AlpaJudge-RF (RF_CAMERAS of scripts/alpajudge/judge.py): a sample with one of them as a uniform fill
# gets no RF score
RF_CAMERAS = FRONT_CAMERAS
FRAME_WINDOW_US = 100_000
HISTORY_STEPS, WAYPOINTS = 20, 64
# The loader's t0 range: int64, with the full 2 s camera history
MIN_T0_US, MAX_INT64 = 2_000_000, 2**63 - 1
MAX_SAMPLES, MAX_NAV_CHARS = 50, 200
MAX_SAMPLE_JSON = 1 << 20
# A manifest of 50 samples is about 150 kB: a larger one is refused before it is read
MAX_MANIFEST = 1 << 20
# The nesting of a manifest (4 levels) and of a sample.json (5): deeper JSON is refused before json.loads, so the
# refusal does not depend on the interpreter's recursion limit
MAX_JSON_DEPTH = 32
_JSON_STRING = re.compile(rb'"(?:[^"\\]|\\.)*"')
_JSON_BRACKET = re.compile(rb"[\[\]{}]")
# The frame limits, checked from the file and its header before any decode (a 4K camera fits): the bytes of one
# frame, its width and height, and the pixels of a sample's 22 frames (22 x 3840 x 2160, about 550 MB as RGB uint8)
MAX_FRAME_BYTES = 32 << 20
MAX_SIDE = 4096
MAX_SAMPLE_PIXELS = 22 * 3840 * 2160
# The pixel budget of the loader's driving sample (load_physical_aiavdataset at A2E_REF)
MIN_PIXELS, MAX_PIXELS, INPUT_PROFILE = 163840, 196608, "camera_subsampled"
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SHA256 = re.compile(r"[0-9a-f]{64}")
# The manifest's optional source, a set made from an NCore sequence (`pai data samples`): its catalogue drive and
# NCore run, by the rules of DRIVE_ID_RE and RUN_ID_RE of stacks/layout.py (a run of your drive or of a dataset import),
# or the key of its sequence folder under datasets/ and the sha256 of the files that the set was made from. pai data
# find and erase find the set by the drive, or by a run ID in the folder's key
SOURCE_KEYS = {"drive", "ncore_run"}
SOURCE_SEQUENCE_KEYS = {"sequence", "sha256"}
SOURCE_DRIVE = re.compile(r"[a-z0-9][a-z0-9-]{2,62}")
SOURCE_RUN = re.compile(r"[0-7][0-9a-hjkmnp-tv-z]{25}")
# 1 to 32 segments: stacks/layout.py SEQUENCE_DEPTH (this file cannot load it on the instance)
SOURCE_SEQUENCE = re.compile(r"datasets/(?:[0-9A-Za-z_.=-]{1,255}/){1,32}")
SOURCE_RULE = (
    "source must be {drive, ncore_run} (a catalogue drive ID and an NCore run ID) or {sequence, sha256} (the key of "
    "a datasets/ folder and a sha256)"
)
# A set's key in a bucket: s3://<bucket>/datasets/alpamayo2edge/samples/<name>/<sha256>/ (bucket, key prefix)
S3_PREFIX = re.compile(
    r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(" + re.escape(PREFIX) + r"/[A-Za-z0-9_-]{1,64}/[0-9a-f]{64}/)"
)
# The downloads of fetch: parallel aws s3 cp calls (a set has at most 50 x (23 + MAX_DISPLAY) files), each with a time
# limit
FETCH_WORKERS, GET_TIMEOUT_S = 16, 120
FRAME_FILE = re.compile(r"frames/(CAMERA_[A-Z0-9_]+)/(\d{1,19})\.(jpg|png)")
# The optional display frames (display_frames): more images of the front wide camera, for the bench's video only
# (the model never sees them), from the first history pose to the end of the logged future, one per 0.1 s at most
DISPLAY_FILE = re.compile(r"display/(\d{1,19})\.(jpg|png)")
MAX_DISPLAY = 90
DISPLAY_FROM_US, DISPLAY_TO_US = -2_000_000, 6_400_000  # around t0
MAX_DISPLAY_PIXELS = MAX_DISPLAY * 1920 * 1080
FORMATS = {"jpg": "JPEG", "png": "PNG"}
KEYS = {"schema", "sample_id", "t0_us", "nav_text", "cameras", "ego_history_xyz", "ego_history_rot"}
OPTIONAL = {
    "logged_future_xyz",
    "calibration",
    "uniform_cameras",
    "reference_cot",
    "meta_action_history",
    "meta_action_future",
    "display_frames",
}
# The judge's optional texts (design D12): a reference reasoning text for AlpaJudge-RB, and the meta-action texts of
# AlpaJudge-RF, the two together, each line "<category>: <intervals and labels>" as in AlpaJudge's README
# ("  Longitudinal: [-1.6,0.0) Gentle Deceleration")
MAX_JUDGE_CHARS = 2000
META_ACTION_LINE = re.compile(r" *(Longitudinal|Lateral|Lane): \S.{0,199}")
CALIBRATION = {
    "ftheta": {"fw_poly", "principal_point", "resolution", "T_ego_cam"},
    "opencv_pinhole": {"fx", "fy", "cx", "cy", "distortion", "resolution", "T_ego_cam"},
}
DISTORTION_LENGTHS = (4, 5, 8)  # OpenCV order: k1 k2 p1 p2 [k3 [k4 k5 k6]]
# The last history pose is the ego at t0 in its own frame: the origin and the identity rotation
POSE_TOL_M, ROT_TOL = 0.01, 1e-3


class BadSet(ValueError):
    """A sample set that the bench does not take (exit 2)."""


def canonical(doc) -> bytes:
    """The manifest's bytes: sorted keys, no spaces, a newline at the end."""
    return (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prefix(name: str, sha: str) -> str:
    """The key prefix of a set in the artifacts bucket (a slash at the end)."""
    return f"{PREFIX}/{name}/{sha}/"


def parse_ref(ref: str) -> tuple[str, str]:
    """<name>/<sha256> (the launch tag AlpamayoSamples) -> (name, sha256)."""
    name, _, sha = str(ref).partition("/")
    if not NAME.fullmatch(name) or not SHA256.fullmatch(sha):
        raise BadSet(f"{str(ref)[:140]!r}: want <name>/<sha256>, the name 1-64 of [A-Za-z0-9_-]")
    return name, sha


def offsets(camera: str) -> tuple[int, ...]:
    return FRONT_OFFSETS_US if camera in FRONT_CAMERAS else OTHER_OFFSETS_US


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _array(x, shape: tuple[int, ...]) -> bool:
    """x is nested lists of this shape with finite numbers."""
    if not shape:
        return _num(x)
    return isinstance(x, list) and len(x) == shape[0] and all(_array(y, shape[1:]) for y in x)


def _calibration(sid: str, name: str, c) -> None:
    where = f"{sid}: calibration {name}"
    if not isinstance(c, dict) or not isinstance(c.get("model"), str) or c["model"] not in CALIBRATION:
        raise BadSet(f"{where}: model must be one of {', '.join(CALIBRATION)}")
    want = CALIBRATION[c["model"]] | {"model"}
    if set(c) != want:
        raise BadSet(f"{where}: want the keys {', '.join(sorted(want))}")
    res, T = c["resolution"], c["T_ego_cam"]
    if not (isinstance(res, list) and len(res) == 2 and all(type(v) is int and v > 0 for v in res)):
        raise BadSet(f"{where}: resolution must be [w, h] in pixels")
    if not _array(T, (4, 4)) or T[3] != [0, 0, 0, 1]:
        raise BadSet(f"{where}: T_ego_cam must be a finite 4x4 matrix with the last row [0, 0, 0, 1]")
    if c["model"] == "ftheta":
        poly = c["fw_poly"]
        if not (isinstance(poly, list) and 1 <= len(poly) <= 8 and all(map(_num, poly))):
            raise BadSet(f"{where}: fw_poly must be 1-8 finite numbers, lowest order first")
        if not _array(c["principal_point"], (2,)):
            raise BadSet(f"{where}: principal_point must be [x, y]")
        return
    if not all(_num(c[k]) for k in ("fx", "fy", "cx", "cy")) or c["fx"] <= 0 or c["fy"] <= 0:
        raise BadSet(f"{where}: fx and fy must be positive and cx and cy finite")
    d = c["distortion"]
    if not (isinstance(d, list) and len(d) in DISTORTION_LENGTHS and all(map(_num, d))):
        raise BadSet(f"{where}: distortion must be 4, 5 or 8 finite numbers in OpenCV order (k1 k2 p1 p2 k3 ...)")


def load_json(data: bytes, what: str):
    """The JSON of `data`, or BadSet: not JSON, or nested deeper than MAX_JSON_DEPTH (counted over the brackets
    outside strings, before the parser runs)."""
    depth = deepest = 0
    for m in _JSON_BRACKET.finditer(_JSON_STRING.sub(b'""', data)):
        depth += 1 if m.group(0) in (b"[", b"{") else -1
        deepest = max(deepest, depth)
        if deepest > MAX_JSON_DEPTH:
            raise BadSet(f"{what}: nested deeper than {MAX_JSON_DEPTH} levels")
    try:
        return json.loads(data)
    except (ValueError, RecursionError) as e:
        raise BadSet(f"{what}: not JSON ({type(e).__name__})") from e


def check_doc(doc, sid: str) -> list[str]:
    """sample.json of sample `sid`, checked (BadSet), and the frame files that it names, in upstream's camera order."""
    if not isinstance(doc, dict):
        raise BadSet(f"{sid}: sample.json is not an object")
    if not KEYS <= set(doc) or set(doc) - KEYS - OPTIONAL:
        raise BadSet(
            f"{sid}: sample.json wants the keys {', '.join(sorted(KEYS))} and can have "
            f"{', '.join(sorted(OPTIONAL))} (other keys: {', '.join(sorted(set(doc) - KEYS - OPTIONAL))})"
        )
    if doc["schema"] != SCHEMA or type(doc["schema"]) is not int:
        raise BadSet(f"{sid}: schema must be {SCHEMA}")
    if doc["sample_id"] != sid:
        raise BadSet(f"{sid}: sample_id must be the folder name")
    t0, nav = doc["t0_us"], doc["nav_text"]
    if type(t0) is not int or not MIN_T0_US <= t0 <= MAX_INT64:
        raise BadSet(f"{sid}: t0_us must be an int64 of {MIN_T0_US} us or more (the 2 s camera history)")
    if not isinstance(nav, str) or not nav.strip() or len(nav) > MAX_NAV_CHARS:
        raise BadSet(f"{sid}: nav_text must be a text of 1 to {MAX_NAV_CHARS} characters")
    cams = doc["cameras"]
    if not (
        isinstance(cams, list)
        and all(isinstance(c, dict) and set(c) == {"name", "frames"} and isinstance(c["name"], str) for c in cams)
    ):
        raise BadSet(f"{sid}: cameras must be a list of {{name, frames}}")
    by = {c["name"]: c["frames"] for c in cams}
    if len(cams) != len(NAMES) or set(by) != set(NAMES):
        raise BadSet(f"{sid}: cameras must be the six of upstream's profile, each once: {', '.join(NAMES)}")
    files = []
    for name in NAMES:
        frames, want = by[name], offsets(name)
        if not (
            isinstance(frames, list)
            and len(frames) == len(want)
            and all(isinstance(f, dict) and set(f) == {"t_us", "file"} for f in frames)
        ):
            raise BadSet(f"{sid}: {name} must have {len(want)} frames {{t_us, file}} (the 22-frame profile)")
        for f, off in zip(frames, want):
            t, rel = f["t_us"], f["file"]
            if type(t) is not int or not t0 + off - FRAME_WINDOW_US < t <= t0 + off:
                raise BadSet(
                    f"{sid}: {name} frame for t0 {off / 1e6:+.1f} s: t_us must be at or before "
                    f"{t0 + off} and less than {FRAME_WINDOW_US} us before it"
                )
            m = FRAME_FILE.fullmatch(rel) if isinstance(rel, str) else None
            if not m or m.group(1) != name or int(m.group(2)) != t:
                raise BadSet(f"{sid}: {name} frame {t}: file must be frames/{name}/{t}.jpg or .png")
            files.append(rel)
    if not _array(doc["ego_history_xyz"], (HISTORY_STEPS, 3)) or not _array(
        doc["ego_history_rot"], (HISTORY_STEPS, 3, 3)
    ):
        raise BadSet(
            f"{sid}: ego_history_xyz must be [{HISTORY_STEPS}][3] and ego_history_rot "
            f"[{HISTORY_STEPS}][3][3] finite numbers"
        )
    last, rot = doc["ego_history_xyz"][-1], doc["ego_history_rot"][-1]
    if max(map(abs, last)) > POSE_TOL_M or any(abs(rot[i][j] - (i == j)) > ROT_TOL for i in range(3) for j in range(3)):
        raise BadSet(
            f"{sid}: the last history pose must be the origin with the identity rotation (the ego frame at t0)"
        )
    if "logged_future_xyz" in doc and not _array(doc["logged_future_xyz"], (WAYPOINTS, 3)):
        raise BadSet(f"{sid}: logged_future_xyz must be [{WAYPOINTS}][3] finite numbers")
    cal = doc.get("calibration", {})
    if not isinstance(cal, dict) or set(cal) - set(NAMES):
        raise BadSet(f"{sid}: calibration must map camera names of the profile to a camera model")
    for name, c in cal.items():
        _calibration(sid, name, c)
    uni = doc.get("uniform_cameras", [])
    if (
        not (isinstance(uni, list) and all(isinstance(u, str) for u in uni))
        or len(set(uni)) != len(uni)
        or not set(uni) <= set(NAMES)
    ):
        raise BadSet(f"{sid}: uniform_cameras must list camera names of the profile, each once")
    ref = doc.get("reference_cot")
    if ref is not None and (not isinstance(ref, str) or not ref.strip() or len(ref) > MAX_JUDGE_CHARS):
        raise BadSet(f"{sid}: reference_cot must be a text of 1 to {MAX_JUDGE_CHARS} characters")
    meta = [k for k in ("meta_action_history", "meta_action_future") if k in doc]
    if len(meta) == 1:
        raise BadSet(f"{sid}: meta_action_history and meta_action_future go together")
    for k in meta:
        v = doc[k]
        if (
            not isinstance(v, str)
            or not v.strip()
            or len(v) > MAX_JUDGE_CHARS
            or not all(META_ACTION_LINE.fullmatch(line) for line in v.splitlines())
        ):
            raise BadSet(
                f"{sid}: {k} must be at most {MAX_JUDGE_CHARS} characters of lines '<category>: …' with "
                "the category Longitudinal, Lateral or Lane (AlpaJudge's interval form)"
            )
    shown = doc.get("display_frames")
    if shown is not None:
        if not (
            isinstance(shown, list)
            and 1 <= len(shown) <= MAX_DISPLAY
            and all(isinstance(f, dict) and set(f) == {"t_us", "file"} for f in shown)
        ):
            raise BadSet(f"{sid}: display_frames must be 1 to {MAX_DISPLAY} {{t_us, file}}")
        last = None
        for f in shown:
            t, rel = f["t_us"], f["file"]
            if (
                type(t) is not int
                or not t0 + DISPLAY_FROM_US <= t <= t0 + DISPLAY_TO_US
                or (last is not None and t <= last)
            ):
                raise BadSet(
                    f"{sid}: display_frames: each t_us increases, from t0 {DISPLAY_FROM_US / 1e6:+.1f} s to t0 "
                    f"{DISPLAY_TO_US / 1e6:+.1f} s"
                )
            m = DISPLAY_FILE.fullmatch(rel) if isinstance(rel, str) else None
            if not m or int(m.group(1)) != t:
                raise BadSet(f"{sid}: display frame {t}: file must be display/{t}.jpg or .png")
            last = t
            files.append(rel)
    return files


def image_size(path) -> tuple[str, int, int] | None:
    """(jpg or png, width, height) from the file's header, without a decode; None for another file."""
    with open(path, "rb") as f:
        head = f.read(24)
        if head.startswith(b"\x89PNG\r\n\x1a\n") and head[12:16] == b"IHDR":
            w, h = struct.unpack(">II", head[16:24])
            return "png", w, h
        if not head.startswith(b"\xff\xd8"):
            return None
        f.seek(2)
        while True:
            b = f.read(1)
            if b != b"\xff":
                return None
            while b == b"\xff":  # fill bytes
                b = f.read(1)
            if not b:
                return None
            m = b[0]
            if m == 0x01 or 0xD0 <= m <= 0xD7:  # no length
                continue
            if m in (0xD9, 0xDA):  # the end, or the scan before any frame header
                return None
            n = f.read(2)
            if len(n) < 2:
                return None
            if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):  # a start of frame
                sof = f.read(5)
                if len(sof) < 5:
                    return None
                h, w = struct.unpack(">HH", sof[1:5])
                return "jpg", w, h
            f.seek(struct.unpack(">H", n)[0] - 2, 1)


def read_sample(folder, sid: str) -> tuple[dict, list[str], tuple[int, int]]:
    """sample.json of a sample folder with its checks and the frame files' headers: (doc, frame files, (w, h))."""
    folder = Path(folder)
    p = folder / SAMPLE_JSON
    if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_SAMPLE_JSON:
        raise BadSet(f"{sid}: no sample.json of at most {MAX_SAMPLE_JSON} bytes")
    try:
        raw = p.read_bytes()
    except OSError as e:
        raise BadSet(f"{sid}: sample.json: {e.strerror or e}") from e
    doc = load_json(raw, f"{sid}: sample.json")
    files = check_doc(doc, sid)
    size, pixels, shown = None, 0, 0
    for rel in files:
        fp = folder / rel
        if fp.is_symlink() or not fp.is_file():
            raise BadSet(f"{sid}/{rel}: not a regular file")
        if fp.stat().st_size > MAX_FRAME_BYTES:
            raise BadSet(f"{sid}/{rel}: more than {MAX_FRAME_BYTES} bytes")
        got = image_size(fp)
        if got is None or got[0] != rel.rsplit(".", 1)[1] or min(got[1:]) <= 0:
            raise BadSet(f"{sid}/{rel}: not a {FORMATS[rel.rsplit('.', 1)[1]]} image")
        if rel.startswith("display/"):  # the video's frames have their own budget: the model never reads them
            shown += got[1] * got[2]
        else:
            pixels += got[1] * got[2]
        if max(got[1:]) > MAX_SIDE or pixels > MAX_SAMPLE_PIXELS or shown > MAX_DISPLAY_PIXELS:
            raise BadSet(
                f"{sid}/{rel}: {got[1]}x{got[2]}: a frame is at most {MAX_SIDE} px wide and high, and a "
                f"sample's frames at most {MAX_SAMPLE_PIXELS} px (its display frames at most {MAX_DISPLAY_PIXELS} px)"
            )
        if size is not None and got[1:] != size:
            raise BadSet(
                f"{sid}/{rel}: {got[1]}x{got[2]}, the other frames are {size[0]}x{size[1]} (upstream's "
                "loader needs one size)"
            )
        size = got[1:]
    return doc, files, size


def _local_files(folder: Path, sid: str) -> set[str]:
    """The regular files under a sample folder (relative paths; dot files left out). A link is refused."""
    out = set()
    for d, dirs, names in os.walk(folder):
        for x in dirs + names:
            if os.path.islink(os.path.join(d, x)):
                raise BadSet(f"{sid}: {os.path.relpath(os.path.join(d, x), folder)} is a symbolic link")
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        out |= {
            os.path.relpath(os.path.join(d, x), folder).replace(os.sep, "/") for x in names if not x.startswith(".")
        }
    return out


def _malformed(fn):
    """A check that refuses a malformed set with BadSet (exit 2), also for a JSON type that the explicit checks miss,
    never with a traceback."""

    def checked(*args, **kw):
        try:
            return fn(*args, **kw)
        except (TypeError, AttributeError, KeyError, IndexError, RecursionError) as e:
            raise BadSet(f"a malformed set ({type(e).__name__})") from e

    checked.__name__, checked.__doc__ = fn.__name__, fn.__doc__
    return checked


def _source_ok(source) -> bool:
    if isinstance(source, dict) and set(source) == SOURCE_SEQUENCE_KEYS:
        folder, sha = source["sequence"], source["sha256"]
        return (
            isinstance(folder, str)
            and len(folder) <= 1024
            and SOURCE_SEQUENCE.fullmatch(folder) is not None
            and not {".", ".."} & set(folder.split("/"))
            and isinstance(sha, str)
            and SHA256.fullmatch(sha) is not None
        )
    return (
        isinstance(source, dict)
        and set(source) == SOURCE_KEYS
        and isinstance(source["drive"], str)
        and SOURCE_DRIVE.fullmatch(source["drive"]) is not None
        and isinstance(source["ncore_run"], str)
        and SOURCE_RUN.fullmatch(source["ncore_run"]) is not None
    )


@_malformed
def check_local(root, source: dict | None = None) -> tuple[bytes, str, list[dict]]:
    """A local set (the sample folders and an optional manifest.json): (the manifest's bytes, its sha256, the
    sample.json docs). Each folder holds only sample.json and the frames it names; dot files are left out. source:
    the drive and NCore run, or the datasets/ folder and its sha256, of a set made from an NCore sequence, which the
    manifest names."""
    root = Path(root)
    if source is not None and not _source_ok(source):
        raise BadSet(SOURCE_RULE)
    if root.is_symlink() or not root.is_dir():
        raise BadSet(f"{root}: not a folder")
    ids, other = [], []
    for p in sorted(root.iterdir()):
        if p.name.startswith("."):
            continue
        if p.is_symlink():
            raise BadSet(f"{p.name}: a symbolic link")
        if p.name == MANIFEST and not p.is_file():
            raise BadSet(f"{MANIFEST} is not a regular file")
        if p.is_dir():
            ids.append(p.name)
        elif p.name != MANIFEST:
            other.append(p.name)
    if other:
        raise BadSet("not part of a sample set (only <sample-id>/ folders and manifest.json): " + ", ".join(other[:5]))
    if not 1 <= len(ids) <= MAX_SAMPLES:
        raise BadSet(f"{len(ids)} sample folders: a set has 1 to {MAX_SAMPLES}")
    entries, docs = [], []
    for sid in ids:
        if not SAMPLE_ID.fullmatch(sid):
            raise BadSet(f"{sid[:80]!r}: a sample ID is 1-64 of [A-Za-z0-9_.-] and starts with a letter or a digit")
        doc, files, _ = read_sample(root / sid, sid)
        named = {SAMPLE_JSON, *files}
        extra = sorted(_local_files(root / sid, sid) - named)
        if extra:
            raise BadSet(f"{sid}: files that sample.json does not name: {', '.join(extra[:5])}")
        entries.append({"id": sid, "files": {rel: sha256_file(root / sid / rel) for rel in sorted(named)}})
        docs.append(doc)
    data = canonical({"schema": SCHEMA, "samples": entries, **({"source": source} if source is not None else {})})
    m = root / MANIFEST
    if m.is_file() and (m.stat().st_size > MAX_MANIFEST or m.read_bytes() != data):
        raise BadSet("manifest.json is not the manifest of these files: remove it, and the check makes it again")
    return data, hashlib.sha256(data).hexdigest(), docs


def read_manifest(root, sha: str) -> list[tuple[str, dict]]:
    """manifest.json of a downloaded set at <prefix>/<sha>/, checked: 1 MiB or less, its sha256 the key's, canonical,
    and of the manifest's form, with only valid sample IDs and file paths (no path can leave the set's folder), and a
    source by its rules. Returns (sample ID, {path: sha256}) in the manifest's order."""
    m = Path(root) / MANIFEST
    if m.is_symlink() or not m.is_file():
        raise BadSet(f"no {MANIFEST} (a regular file) in the set")
    if m.stat().st_size > MAX_MANIFEST:
        raise BadSet(f"{MANIFEST}: larger than {MAX_MANIFEST} bytes")
    data = m.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise BadSet(f"{MANIFEST}: its sha256 is not the key's {sha}")
    doc = load_json(data, MANIFEST)
    if canonical(doc) != data:
        raise BadSet(f"{MANIFEST}: not canonical JSON (sorted keys, no spaces, a newline at the end)")
    if not isinstance(doc, dict) or set(doc) - {"source"} != {"schema", "samples"} or doc["schema"] != SCHEMA:
        raise BadSet(f"{MANIFEST}: want {{schema: {SCHEMA}, samples}} and an optional source")
    if "source" in doc and not _source_ok(doc["source"]):
        raise BadSet(f"{MANIFEST}: {SOURCE_RULE}")
    samples = doc["samples"]
    if not isinstance(samples, list) or not 1 <= len(samples) <= MAX_SAMPLES:
        raise BadSet(f"{MANIFEST}: samples must be a list of 1 to {MAX_SAMPLES}")
    seen, out = set(), []
    for e in samples:
        sid = e.get("id") if isinstance(e, dict) and set(e) == {"id", "files"} else None
        if not isinstance(sid, str) or not SAMPLE_ID.fullmatch(sid) or sid in seen:
            raise BadSet(f"{MANIFEST}: each sample is {{id, files}} with a unique ID of [A-Za-z0-9_.-]")
        seen.add(sid)
        files = e["files"]
        if not (
            isinstance(files, dict)
            and SAMPLE_JSON in files
            and all(
                (k == SAMPLE_JSON or FRAME_FILE.fullmatch(k) or DISPLAY_FILE.fullmatch(k))
                and isinstance(v, str)
                and SHA256.fullmatch(v)
                for k, v in files.items()
            )
        ):
            raise BadSet(f"{sid}: the manifest's files must map sample.json and frames/… to sha256s")
        out.append((sid, files))
    return out


@_malformed
def check_set(root, sha: str, hashes: bool = True) -> list[dict]:
    """A downloaded set at <prefix>/<sha>/: read_manifest, and every file it names has its sha256 (hashes=False: the
    files were hashed already, by `fetch` on the same disk), and each sample passes read_sample. Only those files are
    read. Returns the sample.json docs in the manifest's order."""
    root, docs = Path(root), []
    for sid, files in read_manifest(root, sha):
        for rel, want in sorted(files.items()):
            fp = root / sid / rel
            if fp.is_symlink() or not fp.is_file() or (hashes and sha256_file(fp) != want):
                raise BadSet(f"{sid}/{rel}: missing, or its sha256 is not the manifest's")
        doc_s, frames, _ = read_sample(root / sid, sid)
        if set(files) != {SAMPLE_JSON, *frames}:
            raise BadSet(f"{sid}: the manifest's files are not sample.json and the frames it names")
        docs.append(doc_s)
    return docs


class FetchError(RuntimeError):
    """A download that failed (exit 1)."""


def _get(*args: str) -> None:
    """One aws CLI download (args: the words after aws)."""
    try:
        rc = subprocess.run(["aws", *args], stdout=subprocess.DEVNULL, timeout=GET_TIMEOUT_S).returncode
    except subprocess.TimeoutExpired as e:
        raise FetchError(f"aws {args[0]} {args[1]}: over {GET_TIMEOUT_S} s") from e
    if rc:
        raise FetchError(f"aws {args[0]} {args[1]}: exit {rc}")


@_malformed
def fetch(root, url: str, sha: str) -> list[dict]:
    """Download the set at `url` (s3://<bucket>/<prefix>/<sha>/) into the new folder `root`, then check_set: the
    bench's one full check. manifest.json comes alone, at most MAX_MANIFEST + 1 bytes, and read_manifest checks it.
    Then only the files that it names come, one object key each, to their paths under root (a path outside root is
    refused). No listing: every other object under the prefix is ignored."""
    m = S3_PREFIX.fullmatch(str(url))
    if not m or not url.rstrip("/").endswith(sha):
        raise BadSet(f"{str(url)[:200]!r}: want s3://<bucket>/{PREFIX}/<name>/<sha256>/ of this sha256")
    return _fetch(root, m.group(1), m.group(2), sha)[0]


@_malformed
def fetch_staged(root, bucket: str, key: str, files: bool = True) -> tuple[list[dict], str]:
    """A set that `pai data samples` staged at s3://bucket/key (a prefix that ends in /, its manifest's sha256 not in
    it) into the new folder root, as fetch does: (the sample docs, the manifest's sha256). files=False: the manifest
    only, checked by read_manifest (the docs are then [])."""
    if not key.endswith("/") or "//" in key or ".." in key.split("/"):
        raise BadSet(f"{key[:200]!r}: want a key prefix that ends in /")
    return _fetch(root, bucket, key, None, files)


def _fetch(root, bucket: str, key: str, sha: str | None, files: bool = True) -> tuple[list[dict], str]:
    """fetch and fetch_staged: the manifest alone, then (files) only the keys that it names, then check_set. sha None:
    the sha256 of the manifest that came."""
    root = Path(root)
    if root.exists():
        raise FetchError(f"{root}: the set goes to a new folder")
    root.mkdir(parents=True)
    base = root.resolve()
    _get(
        "s3api",
        "get-object",
        "--bucket",
        bucket,
        "--key",
        key + MANIFEST,
        "--range",
        f"bytes=0-{MAX_MANIFEST}",
        str(base / MANIFEST),
    )
    if sha is None:
        sha = sha256_file(base / MANIFEST)
    jobs = []
    for sid, named in read_manifest(base, sha):
        for rel in sorted(named) if files else ():
            dest = (base / sid / rel).resolve()
            if base not in dest.parents:
                raise BadSet(f"{sid}/{rel}: outside the set's folder")
            dest.parent.mkdir(parents=True, exist_ok=True)
            jobs.append(["s3", "cp", f"s3://{bucket}/{key}{sid}/{rel}", str(dest), "--only-show-errors"])
    with concurrent.futures.ThreadPoolExecutor(FETCH_WORKERS) as ex:
        futures = [ex.submit(_get, *j) for j in jobs]
        try:
            for f in futures:
                f.result()
        except FetchError:
            for f in futures:
                f.cancel()
            raise
    return (check_set(base, sha) if files else []), sha


def decode_frame(path):
    """One checked frame as RGB uint8 [H, W, 3]: Pillow with the plugin of its extension only, its
    DecompressionBombWarning as an error, and the size of Pillow's header against MAX_SIDE before the decode."""
    import warnings
    import numpy as np
    from PIL import Image

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(path, formats=[FORMATS[str(path).rsplit(".", 1)[-1]]]) as im:
                if max(im.size) > MAX_SIDE:
                    raise BadSet(f"{Path(path).name}: {im.size[0]}x{im.size[1]} is larger than {MAX_SIDE} px")
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        except (Image.DecompressionBombWarning, Image.DecompressionBombError) as e:
            raise BadSet(f"{Path(path).name}: Pillow's decompression bomb limit ({type(e).__name__})") from e


def raw_sample(doc: dict, folder, provenance: dict, *, from_numpy, pixel_bounds) -> dict:
    """Upstream's raw driving sample (the dict of load_physical_aiavdataset at A2E_REF) of a checked sample, for
    upstream's validate_sample. The frames decode as RGB uint8 into image_frames [22, 1, 3, H, W], camera-major in
    CAMERAS order; absolute_timestamps are their t_us. sample_id takes the place of clip_id. from_numpy:
    torch.from_numpy; pixel_bounds: upstream's CAMERA_PIXEL_BOUNDS."""
    sid, folder = doc["sample_id"], Path(folder)
    by = {c["name"]: c["frames"] for c in doc["cameras"]}
    uniform = set(doc.get("uniform_cameras") or ())
    frames, shape = {}, None
    for _, name in CAMERAS:
        frames[name] = []
        for f in by[name]:
            a = decode_frame(folder / f["file"])
            if shape is not None and a.shape != shape:
                raise BadSet(f"{sid}/{f['file']}: decodes to another size than the other frames")
            shape = a.shape
            if name in uniform and not (a == a[:1, :1]).all():
                raise BadSet(f"{sid}: {name} is in uniform_cameras, but {f['file']} is not one colour")
            frames[name].append((f["t_us"], a))
    return raw_from_frames(
        frames,
        doc["ego_history_xyz"],
        doc["ego_history_rot"],
        doc["nav_text"],
        doc["t0_us"],
        sid,
        provenance,
        from_numpy=from_numpy,
        pixel_bounds=pixel_bounds,
    )


def raw_from_frames(
    frames: dict,
    ego_history_xyz,
    ego_history_rot,
    nav_text: str,
    t0_us: int,
    sample_id: str,
    provenance: dict,
    *,
    from_numpy,
    pixel_bounds,
) -> dict:
    """Upstream's raw driving sample from decoded frames: frames maps each name of CAMERAS to its (t_us, RGB uint8
    [H, W, 3]) frames at the profile's offsets, oldest first; the history is [HISTORY_STEPS][3] and
    [HISTORY_STEPS][3][3] in the ego frame at t0. raw_sample (an operator set) and the AlpaSim driver
    (scripts/alpasim_a2e_driver/worker.py) use it, so both give upstream the same layout: image_frames
    [22, 1, 3, H, W], camera-major in CAMERAS order, and absolute_timestamps the frames' t_us."""
    import numpy as np

    groups, ids, stamps = [], [], []
    for cam_id, name in CAMERAS:
        got = frames[name]
        ids += [cam_id] * len(got)
        stamps += [int(t) for t, _ in got]
        groups.append(np.stack([a for _, a in got]).transpose(0, 3, 1, 2)[:, None])  # [n, 1, 3, H, W], as the loader
    return {
        "image_frames": from_numpy(np.ascontiguousarray(np.concatenate(groups))),
        "camera_indices": from_numpy(np.asarray(ids, dtype=np.int64)),
        "absolute_timestamps": from_numpy(np.asarray(stamps, dtype=np.int64)),
        "ego_history_xyz": from_numpy(np.asarray(ego_history_xyz, dtype=np.float32)[None]),
        "ego_history_rot": from_numpy(np.asarray(ego_history_rot, dtype=np.float32)[None]),
        "nav_text": [nav_text.strip()],
        "camera_pixel_bounds": dict(pixel_bounds),
        "min_pixels": MIN_PIXELS,
        "max_pixels": MAX_PIXELS,
        "input_profile": INPUT_PROFILE,
        "history_num_steps": HISTORY_STEPS,
        "sample_id": sample_id,
        "t0_us": t0_us,
        "provenance": {**provenance, "sample_id": sample_id, "t0_us": t0_us},
    }


def summary(docs: list[dict], sha: str, files: int | None = None) -> list[str]:
    """What check prints: the set, then per sample its frame size, future, calibration, uniform cameras and the judge's
    texts it has (never the navigation text, a reference or a meta-action text)."""
    short = lambda names: ", ".join(n.removeprefix("CAMERA_") for n in names) or "none"  # noqa: E731
    lines = [
        f"set: {len(docs)} sample(s)" + (f", {files} file(s)" if files is not None else "") + f"; manifest sha256 {sha}"
    ]
    for d in docs:
        lines.append(
            f"sample {d['sample_id']}: t0 {d['t0_us']} us, logged future "
            f"{'yes' if 'logged_future_xyz' in d else 'no (no scores)'}, calibration "
            f"{short(d.get('calibration', {}))}, uniform {short(d.get('uniform_cameras', []))}, "
            f"judge {_judge(d, short)}"
        )
    return lines


def _judge(d: dict, short) -> str:
    """The judge's scores of a sample: RB with a reference, RF with meta-action text and real RF_CAMERAS frames."""
    filled = [c for c in RF_CAMERAS if c in (d.get("uniform_cameras") or ())]
    rf = "meta_action_history" in d
    out = " and ".join(t for t, on in (("RB", "reference_cot" in d), ("RF", rf and not filled)) if on) or "none"
    return out + (f" (RF skipped: {short(filled)} is a uniform fill)" if rf and filled else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("dir")
    c.add_argument("--sha256", help="a downloaded set: the sha256 of its key")
    f = sub.add_parser("fetch")
    f.add_argument("dir")
    f.add_argument("--s3", required=True)
    f.add_argument("--sha256", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "fetch":
            docs, sha = fetch(args.dir, args.s3, args.sha256), args.sha256
        elif args.sha256:
            docs, sha = check_set(args.dir, args.sha256), args.sha256
        else:
            _, sha, docs = check_local(args.dir)
    except BadSet as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    except FetchError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print("\n".join(summary(docs, sha)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
