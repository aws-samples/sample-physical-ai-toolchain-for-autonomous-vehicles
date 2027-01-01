#!/usr/bin/env python3
"""data_upload.py — the CLI's data upload: one camera video or recording into the restricted bucket, with its drive,
upload and private records (docs/design/multi-sensor-ingest.md).

  [SOURCE=<source>] FILE=<video.mp4|.mov|.m4v> CAMERA=<camera> [START=<UTC>] [VEHICLE=<vehicle>] [DRIVE=<drive>] \\
    [REGION=<data-lake region>] [DRY_RUN=1] python3 -I bin/data_upload.py
  [SOURCE=<source>] DIR=<recording folder, or one .mcap/.bag/.db3> RIG=<rig.yaml> [VEHICLE=<vehicle>] \\
    [DRIVE=<drive>] [REGION=<data-lake region>] [DRY_RUN=1] python3 -I bin/data_upload.py
  [SOURCE=<source>] DIR=<…> VEHICLE=<vehicle> | MOUNT=<mount> [CALIBRATION=<calibration>] … (a catalogue rig)

Each local file is read once for its sha256 and must be the same file and bytes when it goes up. An opaque drive ID
comes from the files' sha256, so a retry resumes the drive. The write order is a contract: catalog/drives/<id>.json
(If-None-Match claims the ID), the payload, upload.json, private/drives/<id>.json, and last the file that starts the
next job (rig.yaml or the video's .mp4). The operator cannot read the private record back. DRY_RUN=1 writes nothing.
Exit codes: 0 done, 1 an AWS call failed or a part is not deployed, 2 refused.
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import importlib.util
import io
import json
import os
import posixpath
import re
import runpy
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple, Optional

ROOT = Path(__file__).resolve().parent.parent
# The command name for hints, by path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
RECORDING_PY = ROOT / "containers/recording/recording.py"
RIG_PY = ROOT / "containers/recording/recording_rig.py"
_PAI_AV = re.compile(r"physicalai-autonomous-vehicles", re.I)  # HF nvidia/PhysicalAI-Autonomous-Vehicles* and its cache
_MODULE = re.compile(r"ModuleNotFoundError: No module named '([A-Za-z0-9_.]+)'")
_MASK = re.compile(r"[a-z][a-z0-9_]*\.png")  # the mask names that the recording job reads
_EXT = re.compile(r"\.[a-z0-9][a-z0-9-]{0,15}")
_SAFE = re.compile(r"[^A-Za-z0-9_./:-]")
# FFmpeg's mp4 demuxer (QC, split, anonymise) also reads QuickTime .mov and .m4v
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v")
MAC_EPOCH_S = 2082844800  # from 1904-01-01, the mp4 clock, to 1970-01-01
PLAUSIBLE_S = 946684800  # 2000-01-01: an earlier mp4 creation time is a camera without a set clock
PARTS_MAX, DIRS_MAX = 9999, 99
ALT_IDS = 20  # the next drive IDs to try when the ID holds another drive
# A source without a source record gets DEFAULT_POLICY, with a warning (docs/organisation-rollout.md)
DEFAULT_SOURCE = "own"
DEFAULT_POLICY = {
    "licence": "an own recording (no source record)",
    "pii": "unredacted",
    "private_places": False,
    "drive_id_format": "opaque",
    "metadata_policy": "date-only",
}
MP4_BOXES_MAX = 4096
CHUNK = 8 << 20
# Below this, one PutObject from memory; else a multipart upload
PUT_MAX = 8 << 20
# A failed part makes the rerun send the file from byte 0, so a part gets more attempts than a record write (4:
# botocore's max_attempts 3 counts the retries only). PART_ATTEMPTS counts the first attempt too (total_max_attempts).
# Fewer parts at once than boto3's 10 keep each connection sending on a slow uplink.
PART_ATTEMPTS = 10
PARTS_AT_ONCE = 4
# A symbolic link in any part of a local path is refused, not followed
_NOFOLLOW = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_DIR = _NOFOLLOW | getattr(os, "O_DIRECTORY", 0)
_FILE = _NOFOLLOW | getattr(os, "O_NONBLOCK", 0)  # a FIFO put in place does not block the open
CONTENT_TYPES = {".mp4": "video/mp4", ".png": "image/png", ".yaml": "application/x-yaml"}
SAY = {"create": "create", "there": "there (equal content: an earlier try of this upload)"}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DC = _load("pai_drive_catalog", ROOT / "scripts/drive_catalog.py")
RC, L = DC.RC, DC.L
RIG = DC._rig_reader()  # containers/recording/recording_rig.py (standard library at import)


@functools.cache
def _anon() -> dict:
    """bin/lib/anonymise_setup.py (the anonymise gate and model files)."""
    return runpy.run_path(str(ROOT / "bin/lib/anonymise_setup.py"))


class Refused(ValueError):
    """Exit 2: nothing was written."""


class Gap(RuntimeError):
    """The deployment lacks a part that the drive needs (exit 1): nothing was written."""


class Changed(RuntimeError):
    """A local file changed after its sha256 was read (exit 2): the upload stops at that file."""


def _safe(v) -> str:
    return _SAFE.sub("?", str(v))[:64]


# --- the request ---------------------------------------------------------------------------------------------------
class Request(NamedTuple):
    kind: str  # video | recording
    path: Path
    source: str
    drive: str
    vehicle: str
    mount: str
    calibration: str
    camera: str
    start_ns: Optional[int]
    rig: Optional[Path] = None  # RIG


def _linked(path: str) -> bool:
    """A symbolic link in any part of an absolute path (as pipeline_cli/lib/ingest.py linked)."""
    return os.path.realpath(path) != os.path.normpath(path)


def _id(what: str, value: str, check) -> str:
    try:
        check(value)
    except ValueError:
        raise Refused(f"{what}={_safe(value)!r} breaks its rule (stacks/layout.py)") from None
    return value


def request(environ) -> Request:
    """The values of the environment, checked before any read."""
    file, folder = environ.get("FILE", ""), environ.get("DIR", "")
    if bool(file) == bool(folder):
        raise Refused("set FILE=<video> or DIR=<recording folder, or one .mcap, .bag or .db3 file>, one of them")
    path = file or folder
    if not os.path.isabs(path):
        raise Refused(f"{'FILE' if file else 'DIR'}: an absolute path on this computer")
    if _PAI_AV.search(path):
        raise Refused(
            "PhysicalAI-AV data is not uploaded: the GPU stages fetch a clip by its ID "
            f"({CLI} launch nurec --clip-id <uuid>)"
        )
    if _linked(path):
        raise Refused(
            "the path has a symbolic link in it (the file or folder, or a folder above it): give the path "
            "that the link points to (links are not followed)"
        )
    kind = "video" if file else "recording"
    if kind == "video" and not (os.path.isfile(path) and path.lower().endswith(VIDEO_SUFFIXES)):
        raise Refused("FILE: an existing video, .mp4, .mov or .m4v in any case (each goes up as <camera>.mp4)")
    if kind == "recording" and not (os.path.isdir(path) or os.path.isfile(path) and RIG.is_recording(path)):
        raise Refused("DIR: an existing recording folder, or one .mcap, .bag or .db3 file")
    v = {
        k: environ.get(k, "") for k in ("SOURCE", "DRIVE", "VEHICLE", "MOUNT", "CALIBRATION", "CAMERA", "START", "RIG")
    }
    v["SOURCE"] = v["SOURCE"] or DEFAULT_SOURCE
    if v["SOURCE"] == RC.PHYSICALAI_AV:
        raise Refused(f"{RC.PHYSICALAI_AV} is not uploaded: the GPU stages fetch its clips by ID")
    _id("SOURCE", v["SOURCE"], L.source_key)
    for key, check in (
        ("DRIVE", L.drive_key),
        ("VEHICLE", L.vehicle_key),
        ("MOUNT", lambda x: L.key_for("mount", mount_id=x)),
        ("CALIBRATION", lambda x: L.key_for("calibration", calibration_id=x)),
    ):
        if v[key]:
            _id(key, v[key], check)
    start_ns, rig = None, None
    if v["RIG"]:
        rig = Path(v["RIG"])
        if kind == "video" or v["MOUNT"] or v["CALIBRATION"]:
            raise Refused(
                "RIG is a recording's own rig file: not for a video, and not with MOUNT or CALIBRATION "
                "(the catalogue's rig)"
            )
        if not os.path.isabs(v["RIG"]) or _linked(v["RIG"]) or not os.path.isfile(v["RIG"]):
            raise Refused("RIG: an existing rig.yaml on this computer, by its absolute path (links are not followed)")
        if rig.stat().st_size > RIG.RIG_MAX_BYTES:
            raise Refused(f"RIG: more than {RIG.RIG_MAX_BYTES} bytes, which the recording job does not read")
    if kind == "video":
        if not v["CAMERA"]:
            raise Refused("CAMERA=<camera> is required for a video: its file becomes raw/…/<camera>.mp4")
        if not re.fullmatch(L._FIELDS["camera"], v["CAMERA"]):
            raise Refused(f"CAMERA={_safe(v['CAMERA'])!r}: lower-case letters, digits, _ and -")
        if v["MOUNT"] or v["CALIBRATION"]:
            raise Refused("MOUNT and CALIBRATION are for a recording: a video drive has no rig")
        if v["START"]:
            s = RC.parse_time(v["START"])
            if s is None:
                raise Refused(f"START={_safe(v['START'])!r}: an ISO 8601 UTC time, YYYY-MM-DDThh:mm:ssZ")
            start_ns = round(s * 1e6) * 1000
    elif v["CAMERA"] or v["START"]:
        raise Refused("CAMERA and START are for a video: a recording's own start is its time base")
    elif not (rig or v["VEHICLE"] or v["MOUNT"]):
        raise Refused(
            "a recording needs its rig file (RIG=<rig.yaml>), or VEHICLE or MOUNT for the rig that the "
            "catalogue's mount renders"
        )
    return Request(
        kind,
        Path(path),
        v["SOURCE"],
        v["DRIVE"],
        v["VEHICLE"],
        v["MOUNT"],
        v["CALIBRATION"],
        v["CAMERA"],
        start_ns,
        rig,
    )


# --- the local files -----------------------------------------------------------------------------------------------
class Local(NamedTuple):
    """A payload file: its open folder, path under it, and the identity that the sha256 pass read."""

    folder: int
    rel: str
    ident: tuple


class Item(NamedTuple):
    path: str  # under raw/source=<src>/drive_id=<id>/
    local: object  # what goes up: a Local, or the bytes of a rewritten metadata.yaml
    bytes: int
    sha256: str
    original: str  # the local name (the private record only)
    original_sha256: str  # differs from sha256 for a rewritten metadata.yaml


def _ident(st: os.stat_result) -> tuple:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def open_under(folder: int, rel: str, error=Changed, kind: str = "file") -> int:
    """rel under folder, one O_NOFOLLOW part at a time: a link in any part, even one put in place after the listing,
    raises error. A file must be regular."""
    parts, fd = rel.split("/"), folder
    try:
        for n, part in enumerate(parts, 1):
            nxt = os.open(part, _FILE if n == len(parts) and kind == "file" else _DIR, dir_fd=fd)
            if fd != folder:
                os.close(fd)
            fd = nxt
    except OSError as e:
        if fd != folder:
            os.close(fd)
        raise error(f"{_safe(rel)}: it cannot be opened without following a symbolic link ({e.strerror})") from None
    if kind == "file" and not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise error(f"{_safe(rel)}: not a regular file")
    return fd


def open_folder(path: Path) -> int:
    """The folder at path, opened from / without following a symbolic link (Refused)."""
    top, rel = os.open("/", _DIR), os.path.normpath(str(path)).strip("/")
    if not rel:
        return top
    try:
        return open_under(top, rel, Refused, kind="folder")
    finally:
        os.close(top)


def _digest(f, folder: int, rel: str, keep: bool = False) -> tuple:
    """(Local, sha256, the bytes when keep) of one read of the open file f from its start."""
    f.seek(0)
    h, n, kept = hashlib.sha256(), 0, []
    for block in iter(lambda: f.read(CHUNK), b""):
        h.update(block)
        n += len(block)
        if keep:
            kept.append(block)
    st = os.fstat(f.fileno())
    if n != st.st_size:
        raise Refused(f"{_safe(rel)}: it changed while its sha256 was read")
    return Local(folder, rel, _ident(st)), h.hexdigest(), b"".join(kept) if keep else None


def read_local(folder: int, rel: str, keep: bool = False) -> tuple:
    with os.fdopen(open_under(folder, rel, Refused), "rb") as f:
        return _digest(f, folder, rel, keep)


class _Hashed:
    """`size` bytes of fd for upload_fileobj (pread: no shared position). boto3 reads each part once and in order, so
    the sha256 of what it reads is of the bytes sent; another order makes sent() None."""

    def __init__(self, fd: int, size: int):
        self.fd, self.size, self.pos, self.done, self.h = fd, size, 0, 0, hashlib.sha256()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        chunks, at = [], self.pos
        while at < end:
            block = os.pread(self.fd, end - at, at)
            if not block:
                break
            chunks.append(block)
            at += len(block)
        data = b"".join(chunks)
        if self.pos == self.done:
            self.h.update(data)
            self.done += len(data)
        elif data:
            self.done = -1
        self.pos += len(data)
        return data

    def sent(self) -> Optional[str]:
        return self.h.hexdigest() if self.done == self.size else None


def send(rs, item: Item, key: str, content_type: str) -> None:
    """item's bytes to key; Changed if the file or the bytes sent are not those of the sha256 pass. A file below
    PUT_MAX then does not go up; after a larger one, no later write happens."""
    if isinstance(item.local, bytes):  # a rewritten metadata.yaml, from memory
        rs.upload(io.BytesIO(item.local), key, content_type)
        return
    loc = item.local
    fd = open_under(loc.folder, loc.rel)
    try:
        if _ident(os.fstat(fd)) != loc.ident:
            raise Changed(f"{_safe(loc.rel)}: another file, or the file changed, since its sha256 was read")
        body = _Hashed(fd, item.bytes)
        if item.bytes < PUT_MAX:  # one PutObject: S3 gets the bytes checked here
            data = body.read()
            if body.sent() != item.sha256:
                raise Changed(f"{_safe(loc.rel)}: it changed since its sha256 was read")
            rs.upload(io.BytesIO(data), key, content_type)
            return
        rs.upload(body, key, content_type)
    finally:
        os.close(fd)
    if body.sent() != item.sha256:
        raise Changed(
            f"{_safe(loc.rel)}: it changed while it went up, so s3://{rs.bucket}/{key} does not hold the "
            "bytes of the sha256 in the drive record"
        )


def mp4_times(f) -> tuple[Optional[int], Optional[int]]:
    """(creation time after the epoch, duration) in ns from the mp4's moov/mvhd box, each None if unknown."""
    total = os.fstat(f.fileno()).st_size

    def boxes(start: int, end: int):
        pos = start
        for _ in range(MP4_BOXES_MAX):
            if pos + 8 > end:
                return
            f.seek(pos)
            size, typ = struct.unpack(">I4s", f.read(8))
            head = 8
            if size == 1:
                if pos + 16 > end:
                    return
                (size,), head = struct.unpack(">Q", f.read(8)), 16
            elif size == 0:
                size = end - pos
            if size < head or pos + size > end:
                return
            yield typ, pos + head, pos + size
            pos += size

    for typ, start, end in boxes(0, total):
        if typ != b"moov":
            continue
        for sub, s, e in boxes(start, end):
            if sub != b"mvhd":
                continue
            f.seek(s)
            body = f.read(min(e - s, 32))
            if len(body) >= 32 and body[0] == 1:
                created, _, scale, duration = struct.unpack(">QQIQ", body[4:32])
                unknown = 1 << 64
            elif len(body) >= 20 and body[0] == 0:
                created, _, scale, duration = struct.unpack(">IIII", body[4:20])
                unknown = 1 << 32
            else:
                return None, None
            at = created - MAC_EPOCH_S
            at_ns = at * 10**9 if PLAUSIBLE_S <= at <= time.time() + 86400 else None
            dur_ns = duration * 10**9 // scale if scale and 0 < duration < unknown - 1 else None
            return at_ns, dur_ns
    return None, None


def neutral_names(units: list, neutral: bool) -> dict:
    """{key path: path under raw/…/}; neutral: part-NNNN.<ext> files and dir-NN/ bag folders. A bag at the top goes
    into dir-00/, else it would own every other unit's files."""
    if not neutral:
        return {f: f for u in units for f in u["files"]}
    out, dirs, parts = {}, 0, 0
    for u in units:
        base = ""
        if u["kind"] == "bag_dir" and u["path"] == ".":
            base = "dir-00/"
        elif u["kind"] == "bag_dir":
            dirs += 1
            base = f"dir-{dirs:02d}/"
        for f in sorted(u["files"]):
            name = posixpath.basename(f)
            if u["kind"] == "bag_dir" and name == RIG.BAG_METADATA:
                out[f] = base + name
                continue
            parts += 1
            ext = posixpath.splitext(name)[1].lower()
            out[f] = f"{base}part-{parts:04d}{ext if _EXT.fullmatch(ext) else ''}"
    if dirs > DIRS_MAX or parts > PARTS_MAX:
        raise Refused(
            f"{parts} files in {dirs} bag folders: at most {PARTS_MAX} files and {DIRS_MAX} bag folders in "
            "one drive with neutral names; split the recording into drives"
        )
    return out


def _reserved(path: str) -> bool:
    return ("/" + path).endswith(tuple("/" + n for n in L.RESERVED_NAMES))


def safe_names(names: dict) -> tuple:
    """(names, notes): a file name that the read allow-list would make readable (RESERVED_NAMES), at any depth, gets
    _ in front until it is free."""
    out, notes, taken = {}, [], set(names.values())
    for f, p in names.items():
        new = p
        while _reserved(new) or (new != p and new in taken):
            d, b = posixpath.split(new)
            new = posixpath.join(d, "_" + b)
        if new != p:
            taken.add(new)
            notes.append(f"warning: {_safe(p)} is a reserved name in the restricted bucket: it goes up as {_safe(new)}")
        out[f] = new
    return out, notes


def rewrite_metadata(text: bytes, renames: dict) -> bytes:
    """A ROS 2 bag's metadata.yaml with its relative_file_paths and files[].path renamed ({old name: new name})."""
    try:
        import yaml
    except ImportError:
        raise Refused(
            "PyYAML is not installed, and the bag's metadata.yaml needs it (nothing was uploaded): "
            f"{sys.executable} -m pip install -r requirements-dev.txt"
        ) from None
    doc = yaml.safe_load(text)
    info = doc.get("rosbag2_bagfile_information") if isinstance(doc, dict) else None
    if not isinstance(info, dict) or not isinstance(info.get("relative_file_paths"), list):
        raise Refused("a metadata.yaml is not a ROS 2 bag description (rosbag2_bagfile_information)")

    def new(p):
        if not isinstance(p, str) or p not in renames:
            raise Refused(f"a metadata.yaml names {_safe(p)!r}, which is not a file of its bag folder")
        return renames[p]

    info["relative_file_paths"] = [new(p) for p in info["relative_file_paths"]]
    for f in info.get("files") or ():
        if isinstance(f, dict) and "path" in f:
            f["path"] = new(f["path"])
    return yaml.safe_dump(doc, sort_keys=False).encode("utf-8")


def _tool(py: str, args: list, what: str) -> subprocess.CompletedProcess:
    """A local check of containers/recording/ under PY; a missing module is named with the pip line."""
    if not (os.path.isabs(py) and os.path.isfile(py) and os.access(py, os.X_OK)):
        raise Refused(f"PYTHON={_safe(py)!r} is not the absolute path of a Python interpreter (nothing was uploaded)")
    # nosemgrep: dangerous-subprocess-use-audit - the CLI's Python, an absolute executable path (checked above)
    r = subprocess.run([py, "-I", *args], capture_output=True, text=True)
    m = _MODULE.search(r.stderr)
    if r.returncode and m:
        raise Refused(
            f"{py} has no module '{m.group(1)}', which {what} needs (nothing was uploaded): {py} -m pip "
            f"install -r requirements-dev.txt, or run {CLI} data upload from a checkout with its .venv"
        )
    return r


class Recording(NamedTuple):
    root: Path  # of one recording file: its folder, which holds masks/
    files: list  # [(key path, bytes)]
    local: dict  # key path -> local path under root
    units: list  # recording_rig.recording_units of the key paths
    masks: list  # [(masks/<camera_id>.png, its path under root, bytes)]
    times: dict  # unit path -> (start_ns, end_ns) after the epoch
    renamed: list  # upload_plan's "name in the key" notes
    folder: int  # root, opened


def local_recording(path: Path, py: str, root: Path, folder: int) -> Recording:
    """The recording at path; folder is root opened (path, or the folder of one file)."""
    try:
        plan = RIG.upload_plan(path)
    except ImportError:
        raise Refused(
            "PyYAML is not installed, and a bag folder's metadata.yaml needs it (nothing was uploaded): "
            f"{sys.executable} -m pip install -r requirements-dev.txt"
        ) from None
    if plan["root"] != root:
        raise Refused("the path changed while it was read: run the upload again")
    doc, errors = RIG.files_doc(plan)
    renamed = [n for n in plan["notes"] if n.startswith("name in the key: ")]
    for note in plan["notes"]:  # the files left local
        if note not in renamed and not note.startswith(f"not a recording file, not uploaded: {RIG.MASKS_DIR}/"):
            print(note, file=sys.stderr)
    if errors:
        raise Refused("the recording: " + ", ".join(map(_safe, errors)))
    files = [(f["path"], f["bytes"]) for f in doc["files"]]
    root = plan["root"]
    masks, mdir = [], root / RIG.MASKS_DIR
    if mdir.is_dir() and not mdir.is_symlink():
        for m in sorted(mdir.iterdir()):
            if m.is_symlink() or not m.is_file() or m.suffix != ".png":
                continue
            if _MASK.fullmatch(m.name):
                masks.append((f"{RIG.MASKS_DIR}/{m.name}", f"{RIG.MASKS_DIR}/{m.name}", m.stat().st_size))
            else:
                print(f"not a camera mask, not uploaded: {RIG.MASKS_DIR}/{m.name}", file=sys.stderr)
    r = _tool(py, [str(RECORDING_PY), "probe", "--local-file", str(path)], "the local probe")
    try:
        manifests = json.loads(r.stdout)
        times = {m["source"]["path"]: (m["start_ns"], m["end_ns"]) for m in manifests if m.get("message_count")}
    except (ValueError, TypeError, KeyError):
        sys.stderr.write(r.stderr)
        raise Refused("the local probe printed no manifests (errors above)") from None
    if path.is_file():  # the probe names one file by its local name; its unit is its key
        times = {plan["units"][0]["path"]: t for t in times.values()}
    return Recording(root, files, plan["local"], plan["units"], masks, times, renamed, folder)


def rig_check(rig_text: str, root: Path, py: str, own: bool = False) -> None:
    """Check the rig (own: RIG; else the catalogue's) against the local recording and masks (recording_rig.py check)."""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(rig_text)
    try:
        r = _tool(py, [str(RIG_PY), "check", f.name, str(root)], "the local rig check")
    finally:
        os.unlink(f.name)
    if r.returncode:
        for line in r.stderr.splitlines():
            if line.startswith("error: "):
                print(line, file=sys.stderr)
        if own:
            raise Refused(
                "the rig file RIG does not match the recording (errors above): fix it "
                "(docs/design/multi-sensor-ingest.md#rig-file)"
            )
        raise Refused(
            "the rig that the catalogue renders does not match the recording (errors above): fix the "
            f"records ({CLI} data catalog import) or name another MOUNT / CALIBRATION"
        )


# --- AWS -----------------------------------------------------------------------------------------------------------
class UploadStore(DC.Store):
    """drive_catalog.Store with upload(): payload files go up on their own client with PART_ATTEMPTS."""

    def __init__(self, bucket: str, region: str, client=None, payload_client=None):
        super().__init__(bucket, region, client)
        self._pc = payload_client

    def _payload_client(self):
        if self._pc is None:
            import boto3
            from botocore.config import Config

            self._pc = boto3.session.Session(region_name=self.region).client(
                "s3",
                region_name=self.region,
                config=Config(retries={"mode": "standard", "total_max_attempts": PART_ATTEMPTS}),
            )
        return self._pc

    def upload(self, body, key: str, content_type: str) -> None:
        """The classic transfer client reads body once and in order, as _Hashed needs."""
        from boto3.s3.transfer import TransferConfig

        config = TransferConfig(
            multipart_threshold=PUT_MAX,
            multipart_chunksize=PUT_MAX,
            max_concurrency=PARTS_AT_ONCE,
            preferred_transfer_client="classic",
        )
        try:
            self._payload_client().upload_fileobj(
                body, self.bucket, key, ExtraArgs={"ContentType": content_type}, Config=config
            )
        except Exception as e:  # noqa: BLE001 (boto3's S3UploadFailedError, ClientError, the network)
            raise RC.Unavailable(f"the upload of {key} failed: {e}") from e


class Aws:
    """The SSM contract and the buckets, with the operator's credentials."""

    def __init__(self, region: str):
        try:
            import boto3
        except ImportError as e:
            raise RC.Unavailable("boto3 is not installed: run with the CLI's Python (PYTHON)") from e
        self.session = boto3.session.Session(region_name=region or None)
        self.region = self.session.region_name or ""

    def param(self, component: str, key: str) -> Optional[str]:
        """The value of /pai-auto/<component>/<key>, None when it is not there; any other error raises."""
        try:
            got = self.session.client("ssm").get_parameter(Name=f"/pai-auto/{component}/{key}")
        except Exception as e:  # noqa: BLE001
            code = ((getattr(e, "response", None) or {}).get("Error") or {}).get("Code")
            if code == "ParameterNotFound":
                return None
            raise RC.Unavailable(f"SSM /pai-auto/{component}/{key}: {e}") from e
        value = got["Parameter"]["Value"]
        return value if value and value != "None" else None

    def store(self, bucket: str) -> UploadStore:
        return UploadStore(bucket, self.region)


def deployment(aws, kind: str, lake: str, environ) -> None:
    """Gap if a recording has no queue, or the drive would reach clips/ unblurred while the settings turn anonymise
    on, or fail its anonymisation for a missing model."""
    if kind == "recording" and aws.param("ingest", "recording-job-queue") is None:
        raise Gap(
            "PhysicalAiAutoIngest has no recording queue: set [stages.recordings] enabled = true in pai.toml and "
            f"deploy it first ({CLI} infra diff PhysicalAiAutoIngest); nothing was uploaded"
        )
    anon = _anon()
    # stacks/config.py effective: what the CLI passed, else pai.toml and cdk.json
    gate = anon["gate"](runpy.run_path(str(ROOT / "stacks/config.py"))["effective"](ROOT, environ))
    if aws.param("ingest", "anonymise-job-queue") is not None:
        have = set(aws.store(lake).keys(anon["PREFIX"]))
        missing = [f for f in anon["FILES"] if anon["PREFIX"] + f not in have]
        if missing:
            raise Gap(
                f"PhysicalAiAutoIngest anonymises every upload, and s3://{lake}/{anon['PREFIX']} lacks "
                f"{' '.join(missing)}: the anonymisation would fail after QC. Upload the models first ({CLI} "
                f"data anonymise-upload --dir <folder>; {CLI} preflight lists the steps); nothing was uploaded"
            )
    elif gate == "on":
        raise Gap(
            "pai.toml turns anonymise on, and PhysicalAiAutoIngest has no anonymisation queue: the video would "
            f"reach clips/ unblurred. Deploy PhysicalAiAutoIngest first ({CLI} infra diff PhysicalAiAutoIngest, "
            f"then {CLI} infra deploy PhysicalAiAutoIngest); nothing was uploaded"
        )


def record(store, kind: str, rid: str, what: str, needed: bool = True) -> Optional[dict]:
    """A catalogue record that passes its rules; Refused if it breaks them, or is needed and absent."""
    key = f"catalog/{kind}/{rid}.json"
    try:
        got = DC.read(store, key)
    except RC.BadRecord as e:
        raise Refused(f"{key}: unreadable ({e})") from None
    if got is None:
        if not needed:
            return None
        raise Refused(
            f"no {what} record {key}: write it first ({CLI} data catalog import <records.yaml>; "
            f"{CLI} data catalog list)"
        )
    errors = DC.validate(kind, got[0])
    if errors or DC.record_key(kind, got[0]) != key:
        raise Refused(f"{key} breaks the record rules ({_safe(errors[0]) if errors else 'another key'})")
    return got[0]


def source_of(store, name: str, region: str) -> dict:
    """The source record, else DEFAULT_POLICY with a warning. Refused if its allowed_regions lack the data lake's."""
    source = record(store, "sources", name, "source", needed=False)
    if source is None:
        print(
            f"warning: no source record catalog/sources/{name}.json: the built-in policy (opaque drive IDs, the "
            'local file names, the date only, a rig file of its own; docs/organisation-rollout.md "Uploads '
            f'without a source record"). A source record sets another ({CLI} data catalog import)',
            file=sys.stderr,
        )
        return {"source": name, **DEFAULT_POLICY, "allowed_regions": [region] if region else []}
    if region and region not in source["allowed_regions"]:
        raise Refused(
            f"the source {name} allows {', '.join(source['allowed_regions'])}, and the data lake is in {region}"
        )
    return source


def vehicle_of(store, vehicle_id: str) -> Optional[dict]:
    """VEHICLE's record, else the vehicle ID alone with a warning."""
    if not vehicle_id:
        return None
    got = record(store, "vehicles", vehicle_id, "vehicle", needed=False)
    if got is None:
        print(
            f"warning: no vehicle record catalog/vehicles/{vehicle_id}.json: the drive record holds the vehicle ID "
            "only",
            file=sys.stderr,
        )
    return got or {"vehicle_id": vehicle_id}


class Rig(NamedTuple):
    text: str
    mount: Optional[dict]  # None: RIG
    revision: Optional[dict]
    calibration: Optional[dict]
    vehicle: Optional[dict]


def choose_rig(store, req: Request, source: dict, t0_ns: Optional[int]) -> Rig:
    """RIG as it is, else the catalogue's (pick_rig). A source with catalog_rig: true refuses RIG."""
    if source.get("catalog_rig") is True:
        if req.rig:
            raise Refused(
                f"the source {source['source']} takes its rig from the catalogue (catalog_rig: true): name "
                "VEHICLE or MOUNT instead of RIG"
            )
        return pick_rig(store, req, t0_ns)
    if not req.rig:
        return pick_rig(store, req, t0_ns)
    folder = open_folder(req.rig.parent)  # opened as the payload is: a link put in place since request() is refused
    try:
        with os.fdopen(open_under(folder, req.rig.name, Refused), "rb") as f:
            data = f.read(RIG.RIG_MAX_BYTES + 1)
    except OSError as e:
        raise Refused(f"RIG cannot be read ({e.strerror})") from None
    finally:
        os.close(folder)
    if len(data) > RIG.RIG_MAX_BYTES:
        raise Refused(f"RIG: more than {RIG.RIG_MAX_BYTES} bytes, which the recording job does not read")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused("RIG cannot be read as UTF-8 text (UnicodeDecodeError)") from None
    return Rig(text, None, None, None, vehicle_of(store, req.vehicle))


def pick_rig(store, req: Request, t0_ns: Optional[int]) -> Rig:
    """rig.yaml of MOUNT (else VEHICLE's at the start), its revision and vehicle, and CALIBRATION (else the newest)."""
    t = None if t0_ns is None else t0_ns / 1e9
    if req.mount:
        mount = record(store, "mounts", req.mount, "mount")
    elif not req.vehicle:
        raise Refused("a recording needs VEHICLE (the mount on it that holds at the drive's start) or MOUNT")
    elif t is None:
        raise Refused("the recording has no start time, so no mount can be picked by time: name it with MOUNT")
    else:
        found = DC.mounts_at(store, req.vehicle, t)
        if not found:
            raise Refused(
                f"no mount on {req.vehicle} holds at the drive's start: import one, or name it with MOUNT "
                f"({CLI} data catalog list --type mounts)"
            )
        if len(found) > 1:
            raise Refused(
                f"the mounts {', '.join(m['mount_id'] for m in found)} on {req.vehicle} hold at the drive's "
                "start: name one with MOUNT"
            )
        mount = found[0]
    if req.vehicle and mount["vehicle_id"] != req.vehicle:
        raise Refused(f"the mount {mount['mount_id']} is on {mount['vehicle_id']}, not on {req.vehicle}")
    revision = record(store, "rig-revisions", DC._rev_id(mount["rig_id"], mount["rig_rev"]), "rig revision")
    vehicle = record(store, "vehicles", mount["vehicle_id"], "vehicle")
    if req.calibration:
        calibration = record(store, "calibrations", req.calibration, "calibration")
    else:
        calibration = None if t is None else DC.calibration_at(store, mount["rig_id"], mount["rig_rev"], t)
    try:
        text = DC.render_rig_yaml(revision, calibration, mount, vehicle)
    except ValueError as e:
        raise Refused(f"the records do not render a rig.yaml: {_safe(e)}") from None
    return Rig(text, mount, revision, calibration, vehicle)


# --- the records ---------------------------------------------------------------------------------------------------
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(rec: dict) -> bytes:
    return (json.dumps(rec, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _opaque(seed: bytes, n: int = 0) -> str:
    """The opaque drive ID of seed; n > 0: the n-th next one."""
    data = seed if n == 0 else seed + f"\n{n}".encode()
    return L.opaque_drive_id(int.from_bytes(hashlib.sha256(data).digest()[:7], "big") >> 6)  # 50 bits


def next_id(up, n: int) -> str:
    """The n-th drive ID after up's (n >= 1): another opaque ID of the same files, else <id>-r<n>."""
    if up.opaque:
        return _opaque(up.seed, n)
    out = f"{up.drive_id}-r{n}"
    try:
        L.drive_key(out)
    except ValueError:
        raise Refused(
            f"the drive ID {up.drive_id} holds another drive, and {_safe(out)} breaks the rule: give another DRIVE"
        ) from None
    return out


def with_id(up, did: str):
    """up with another drive ID in its three records."""
    return up._replace(
        drive_id=did,
        drive={**up.drive, "drive_id": did},
        upload={**up.upload, "drive_id": did, "time_base": did},
        private={**up.private, "drive_id": did},
    )


def drive_id(req: Request, source: dict, vehicle_id: Optional[str], t0_ns: Optional[int], seed: bytes) -> str:
    """DRIVE, or the ID of the source's drive_id_format."""
    if req.drive:
        if source["drive_id_format"] == "opaque" and L.READABLE_DRIVE_ID_RE.fullmatch(req.drive):
            raise Refused(
                f"DRIVE={req.drive}: the source {source['source']} has opaque drive IDs, and this one holds "
                "a vehicle and a time"
            )
        return req.drive
    if source["drive_id_format"] == "readable":
        if not vehicle_id or t0_ns is None:
            raise Refused(
                f"the source {source['source']} has readable drive IDs, which need the vehicle (VEHICLE) "
                "and the drive's start (START for a video without a creation time), or DRIVE"
            )
        try:
            return L.readable_drive_id(vehicle_id, t0_ns // 10**9)
        except ValueError as e:
            raise Refused(str(e)) from None
    return _opaque(seed)


def _date(t0_ns: int) -> datetime.datetime:
    return datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(microseconds=t0_ns // 1000)


class Upload(NamedTuple):
    drive_id: str
    drive: dict  # catalog/drives/<id>.json (shared)
    upload: dict  # raw/…/upload.json (readable)
    private: dict  # private/drives/<id>.json
    items: list  # [Item]: the payload, in upload order
    masks: list  # [Item]
    rig: Optional[Rig]
    seed: bytes = b""  # the sha256 input of an opaque ID
    opaque: bool = False


def build(
    req: Request,
    source: dict,
    items: list,
    masks: list,
    units: list,
    t0_ns: Optional[int],
    end_ns: Optional[int],
    rig: Optional[Rig],
    vehicle: Optional[dict],
) -> Upload:
    """The three records of the drive. items' paths are final; units: [(path under raw/…/, start_ns, end_ns)]."""
    listing = [[i.path, i.bytes, i.sha256] for i in (*items, *masks)]
    files_sha = _sha(json.dumps(listing, separators=(",", ":")).encode())
    seed = "\n".join([source["source"], req.kind, req.camera, files_sha]).encode()
    vehicle_id = vehicle["vehicle_id"] if vehicle else None
    did = drive_id(req, source, vehicle_id, t0_ns, seed)
    drive = {
        "schema_version": DC.SCHEMA_VERSION,
        "drive_id": did,
        "source": source["source"],
        "kind": req.kind,
        "pii": source["pii"],
        "status": "active",
        "files": len(items) + len(masks),
        "bytes": sum(i.bytes for i in (*items, *masks)),
        "files_sha256": files_sha,
    }
    if vehicle:
        drive.update(
            vehicle_id=vehicle["vehicle_id"], **({"platform": vehicle["platform"]} if "platform" in vehicle else {})
        )
    if rig and rig.mount is None:  # the operator's own rig file
        drive["rig_sha256"] = _sha(rig.text.encode("utf-8"))
    elif rig:
        m = {
            "mount_id": rig.mount["mount_id"],
            "rig_id": rig.mount["rig_id"],
            "rig_rev": rig.mount["rig_rev"],
            "rig_sha256": _sha(rig.text.encode("utf-8")),
        }
        if rig.calibration:
            m.update(
                calibration_id=rig.calibration["calibration_id"], calibration_sha256=_sha(_canonical(rig.calibration))
            )
        drive["mounts"] = [m]
    if req.kind == "video":
        drive["cameras"] = [req.camera]
    if t0_ns is not None and end_ns is not None and end_ns >= t0_ns:
        drive["duration_s"] = round((end_ns - t0_ns) / 1e9, 3)
    if t0_ns is not None:
        d = _date(t0_ns)
        if source["metadata_policy"] == "month-only":
            drive["month"] = f"{d.year:04d}-{d.month:02d}"
        else:
            drive["date"] = f"{d.year:04d}-{d.month:02d}-{d.day:02d}"
        if source["metadata_policy"] == "precise":
            drive.update(time_base_ns=t0_ns, recording_id=req.path.name)
    for p in DC._vins(drive):  # a drive ID with a VIN is refused earlier (stacks/layout.py)
        print(
            f"warning: the drive record's {p} {DC.VIN_WHY} (written anyway; docs/organisation-rollout.md "
            '"VIN-like text in records")',
            file=sys.stderr,
        )
    up = {
        "schema": RIG.FILES_SCHEMA,
        "schema_version": 1,
        "drive_id": did,
        "source": source["source"],
        "kind": req.kind,
        "time_base": did,
        "files": [{"path": i.path, "bytes": i.bytes, "sha256": i.sha256} for i in items],
        "masks": [{"path": i.path, "bytes": i.bytes, "sha256": i.sha256} for i in masks],
        "units": [{"path": p, "t_start_ns": s, "t_end_ns": e} for p, s, e in units],
    }
    private = {
        "schema_version": DC.SCHEMA_VERSION,
        "drive_id": did,
        "source": source["source"],
        "recording_id": req.path.name,
        "time_base_ns": t0_ns,
        "time_base_from": None
        if t0_ns is None
        else ("recording" if req.kind == "recording" else "start" if req.start_ns is not None else "mp4"),
        "files": [{"path": i.path, "original": i.original, "sha256": i.original_sha256} for i in items],
    }
    opaque = not req.drive and source["drive_id_format"] == "opaque"
    return Upload(did, drive, up, private, items, masks, rig, seed, opaque)


# --- the flow ------------------------------------------------------------------------------------------------------
def video_items(req: Request, folder: int) -> tuple:
    """([Item], units, t0_ns, end_ns) of a video; the time base is START, else the mvhd creation time."""
    with os.fdopen(open_under(folder, req.path.name, Refused), "rb") as f:
        created, duration = mp4_times(f)
        loc, sha, _ = _digest(f, folder, req.path.name)
    t0 = req.start_ns if req.start_ns is not None else created
    path = f"{req.camera}.mp4"
    item = Item(path, loc, loc.ident[2], sha, req.path.name, sha)
    units = [(path, 0, duration)] if duration is not None else []
    return [item], units, t0, None if t0 is None or duration is None else t0 + duration


def recording_items(req: Request, rec: Recording, neutral: bool) -> tuple:
    """([Item], [mask Item], units, t0_ns, end_ns) of a recording; unit times are after the time base."""
    names, notes = safe_names(neutral_names(rec.units, neutral))
    items = []
    for note in [*(() if neutral else rec.renamed), *notes]:  # neutral names replace the others
        print(note, file=sys.stderr)
    for u in rec.units:
        renames = {posixpath.basename(f): posixpath.basename(names[f]) for f in u["files"]}
        renamed = any(old != new for old, new in renames.items())
        for f in sorted(u["files"]):
            new, original = names[f], rec.local[f]
            meta = u["kind"] == "bag_dir" and posixpath.basename(f) == RIG.BAG_METADATA and renamed
            loc, sha, text = read_local(rec.folder, original, keep=meta)
            if meta:
                body = rewrite_metadata(text, renames)
                items.append(Item(new, body, len(body), _sha(body), original, sha))
            else:
                items.append(Item(new, loc, loc.ident[2], sha, original, sha))
    masks = []
    for p, rel, _ in rec.masks:
        loc, sha, _ = read_local(rec.folder, rel)
        masks.append(Item(p, loc, loc.ident[2], sha, p, sha))
    if not rec.times:
        return items, masks, [], None, None
    t0, end = min(s for s, _ in rec.times.values()), max(e for _, e in rec.times.values())
    units = []
    for u in rec.units:
        if u["path"] in rec.times:
            s, e = rec.times[u["path"]]
            where = (posixpath.dirname(names[u["files"][0]]) or ".") if u["kind"] == "bag_dir" else names[u["path"]]
            units.append((where, s - t0, e - t0))
    return items, masks, units, t0, end


def _time_base_line(req: Request, t0_ns: Optional[int]) -> str:
    if t0_ns is None:
        return "time base: none (no start time: shared records carry no date)"
    where = {"recording": "the recording's start"}.get(req.kind) or (
        "START" if req.start_ns is not None else "the mp4's creation time"
    )
    return f"time base: {where} (the private record keeps it; shared records hold times after it)"


def _compact(doc: dict) -> bytes:
    return json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")


def upload_body(doc: dict) -> bytes:
    """upload.json under READABLE_MAX_BYTES (a readable record never archives): if too long, without the sha256s (the
    private record keeps them) and the unit times. Refused if the paths and sizes alone do not fit."""
    body = _compact(doc)
    if len(body) < L.READABLE_MAX_BYTES:
        return body
    slim = {
        **doc,
        "units": [],
        "files": [{"path": f["path"], "bytes": f["bytes"]} for f in doc["files"]],
        "masks": [{"path": f["path"], "bytes": f["bytes"]} for f in doc["masks"]],
    }
    body = _compact(slim)
    if len(body) >= L.READABLE_MAX_BYTES:
        raise Refused(
            f"upload.json would have {len(body)} bytes even without the sha256 of each file: a readable "
            f"record has less than {L.READABLE_MAX_BYTES}; split the recording into drives"
        )
    print(
        f"note: upload.json lists {len(doc['files'])} files without their sha256 and times, to stay under "
        f"{L.READABLE_MAX_BYTES} bytes (the private record keeps them)",
        file=sys.stderr,
    )
    return body


def claim_id(up: Upload, cat) -> tuple:
    """(up with its drive ID, "create" or "there"): the first of its ID and ALT_IDS next ones that is free or holds
    this drive (an earlier try resumes)."""
    taken = []
    for n in range(ALT_IDS + 1):
        cand = up if n == 0 else with_id(up, next_id(up, n))
        try:
            got = DC.read(cat, L.drive_key(cand.drive_id))
        except RC.BadRecord:
            got = (None, None)
        if got is None or got[0] == cand.drive:
            if taken:
                print(
                    f"warning: the drive ID {taken[0]} holds another drive (or the same files with other records, "
                    f"such as another rig): this upload is the drive {cand.drive_id}",
                    file=sys.stderr,
                )
            return cand, "create" if got is None else "there"
        taken.append(cand.drive_id)
    raise Refused(f"the drive IDs {taken[0]} to {taken[-1]} hold other drives: give another DRIVE")


def _write(up: Upload, req: Request, source: dict, cat, rs, dry: bool) -> int:
    up, action = claim_id(up, cat)
    src, did = source["source"], up.drive_id
    keys = {
        "drive": L.drive_key(did),
        "upload": L.upload_key(src, did),
        "private": L.private_drive_key(did),
        "rig": L.rig_yaml_key(src, did),
    }
    upload_json = upload_body(up.upload)
    print(
        f"drive {did}"
        + (
            " (DRIVE)"
            if req.drive
            else " (readable: the vehicle and the start)"
            if source["drive_id_format"] == "readable"
            else " (opaque: from the sha256 of the files; the same files give the same drive)"
        )
    )
    print(_time_base_line(req, up.private["time_base_ns"]))
    if up.rig and up.rig.mount is None:
        print(f"rig.yaml: the rig file RIG (sha256 {_sha(up.rig.text.encode('utf-8'))[:12]}…)")
    elif up.rig:
        cal = up.rig.calibration["calibration_id"] if up.rig.calibration else "none"
        print(
            f"rig.yaml: mount {up.rig.mount['mount_id']} ({DC._rev_id(up.rig.mount['rig_id'], up.rig.mount['rig_rev'])}"
            f" on {up.rig.mount['vehicle_id']}), calibration {cal}"
        )
    if up.rig:
        rig_body = up.rig.text.encode("utf-8")
        there = rs.get(keys["rig"], limit=len(rig_body) + 1)
        if action == "there" and there is not None and there[0] == rig_body:
            print(
                f"uploaded already: s3://{rs.bucket}/{keys['rig']}, written last, is there with the same content; "
                "nothing to write"
            )
            print(f"DRIVE_ID={did}")
            print(f"next: {CLI} data status --drive {did}")
            return 0
    raw = f"s3://{rs.bucket}/{L.drive_prefix('raw', src, did)}"
    payload = [*up.items, *up.masks] if req.kind == "recording" else []
    last = up.items if req.kind == "video" else []
    say = "would " if dry else ""
    steps = [
        (f"{say}{SAY[action]}", f"s3://{cat.bucket}/{keys['drive']}"),
        *((f"{say}upload", f"{raw}{i.path} ({i.bytes} bytes)") for i in payload),
        (f"{say}write", f"s3://{rs.bucket}/{keys['upload']} ({len(up.upload['files'])} files)"),
        (f"{say}create", f"s3://{rs.bucket}/{keys['private']} (only the extract job reads it)"),
        *((f"{say}upload", f"{raw}{i.path} ({i.bytes} bytes; last: it starts QC)") for i in last),
        *(((f"{say}write", f"s3://{rs.bucket}/{keys['rig']} (last: it starts the recording job)"),) if up.rig else ()),
    ]
    if dry:
        for verb, what in steps:
            print(f"{verb}: {what}")
        print("dry run: nothing written")
        return 0
    if not RC._create(cat, keys["drive"], up.drive):
        raise Refused(
            f"the drive ID {did} was taken while this upload ran: run the upload again (it takes the next free ID)"
        )
    print(f"{'created' if action == 'create' else 'there'}: s3://{cat.bucket}/{keys['drive']}")
    for i in payload:
        send(
            rs,
            i,
            L.payload_key("raw", src, did, i.path),
            CONTENT_TYPES.get(posixpath.splitext(i.path)[1], "application/octet-stream"),
        )
        print(f"uploaded: {raw}{i.path} ({i.bytes} bytes)")
    rs.put(keys["upload"], upload_json, tags={L.PII_TAG: RC.RECORD_PII})
    print(f"written: s3://{rs.bucket}/{keys['upload']}")
    try:
        rs.put(keys["private"], _canonical(up.private), if_none_match=True)
        print(f"created: s3://{rs.bucket}/{keys['private']}")
    except (RC.PreconditionFailed, RC.Conflict):
        print(f"there: s3://{rs.bucket}/{keys['private']} (an earlier try wrote it; it cannot be read back)")
    for i in last:
        send(rs, i, L.payload_key("raw", src, did, i.path), CONTENT_TYPES[".mp4"])
        print(f"uploaded: {raw}{i.path} ({i.bytes} bytes; it starts QC)")
    if up.rig:
        rs.put(keys["rig"], up.rig.text.encode("utf-8"), tags={L.PII_TAG: RC.RECORD_PII})
        print(f"written: s3://{rs.bucket}/{keys['rig']} (it starts the recording job)")
    print(f"DRIVE_ID={did}")
    print(f"next: {CLI} data status --drive {did}")
    return 0


def _upload(req: Request, rec: Optional[Recording], aws, dry: bool, py: str, environ, folder: int) -> int:
    lake, restricted = aws.param("datalake", "bucket"), aws.param("datalake", "restricted-bucket")
    if not lake or not restricted:
        raise Gap(
            f"no data lake or restricted bucket{' in ' + aws.region if aws.region else ''} (SSM "
            "/pai-auto/datalake/bucket, restricted-bucket): deploy PhysicalAiAutoDataLake"
        )
    deployment(aws, req.kind, lake, environ)
    cat, rs = aws.store(lake), aws.store(restricted)
    source = source_of(cat, req.source, aws.region)
    neutral = source.get("neutral_names") is True
    print(
        f"source {req.source}: {source['drive_id_format']} drive IDs, metadata {source['metadata_policy']}, class "
        f"{source['pii']}, {'neutral' if neutral else 'local'} file names"
    )
    if req.kind == "video":
        vehicle, rig = vehicle_of(cat, req.vehicle), None
    else:
        t0 = min((s for s, _ in rec.times.values()), default=None)
        rig = choose_rig(cat, req, source, t0)
        rig_check(rig.text, req.path, py, own=rig.mount is None)
        vehicle = rig.vehicle
    n = len(rec.files) + len(rec.masks) if rec else 1
    size = sum(b for _, b in rec.files) + sum(b for _, _, b in rec.masks) if rec else req.path.stat().st_size
    print(f"reading {n} files ({size} bytes) for their sha256")
    if req.kind == "video":
        items, units, t0, end = video_items(req, folder)
        masks = []
    else:
        items, masks, units, t0, end = recording_items(req, rec, neutral)
    bad = [i.path for i in (*items, *masks) if not L.payload_name_ok(i.path)]
    if bad:  # safe_names() renames the reserved names, so this is a character outside the key's set
        raise Refused(f"{_safe(bad[0])}: a character outside [0-9A-Za-z_.=-] in a name that is kept: rename it")
    return _write(build(req, source, items, masks, units, t0, end, rig, vehicle), req, source, cat, rs, dry)


def main(environ=None, aws=None) -> int:
    """aws: a fake in tests, else Aws(REGION)."""
    environ = os.environ if environ is None else environ
    dry, py = environ.get("DRY_RUN") == "1", environ.get("PYTHON") or sys.executable
    started, folder = False, None
    try:
        req = request(environ)
        root = req.path if req.path.is_dir() else req.path.parent
        folder = open_folder(root)
        rec = local_recording(req.path, py, root, folder) if req.kind == "recording" else None
        aws = Aws(environ.get("REGION", "")) if aws is None else aws
        started = not dry
        return _upload(req, rec, aws, dry, py, environ, folder)
    except (Refused, RC.Refused) as e:
        print(f"ERROR: {e} (nothing was written)", file=sys.stderr)
        return 2
    except Changed as e:
        print(
            f"ERROR: {e}. The upload stopped at this file: make sure that no other account or program writes the "
            "folder, then run the upload again",
            file=sys.stderr,
        )
        return 2
    except Gap as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except RC.CatalogError as e:
        print(
            f"ERROR: {e}"
            + (
                " (the writes before it are done: run the upload again; it keeps the drive ID and sends each file again)"
                if started
                else ""
            ),
            file=sys.stderr,
        )
        return 1
    finally:
        if folder is not None:
            os.close(folder)


if __name__ == "__main__":
    sys.exit(main())
