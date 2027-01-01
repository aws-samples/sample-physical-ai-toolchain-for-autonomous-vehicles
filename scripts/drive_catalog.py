#!/usr/bin/env python3
"""drive_catalog.py: the catalogue's records of where a drive comes from (catalog/ in the data lake bucket of the home
Region; docs/design/multi-sensor-ingest.md "Catalogue records"): sources, licences (docs/design/datasets.md D1),
vehicles, rig revisions, calibrations and mounts, the rig.yaml of a drive rendered from them, and the drive fence of
the ingest jobs.

- validate(): the rules of one record, with the VIN check (stacks/layout.py vin_like) on its IDs; a token like a VIN
  in any other text or key only warns (vin_warnings(), warnings()).
- plan() and apply(): `pai data catalog import` (bin/catalog_import.py). plan() checks a file of records, renders the
  rig.yaml of each rig revision, calibration and mount through the recording job's own rig reader, and reads the
  catalogue. apply() then writes each record that is not there once (create(): If-None-Match; a record of equal
  content there counts as done), closes each mount that the file gives with its end (close_mount(): If-Match on the
  record it read), and creates the other mounts last. A rig has at most one open mount (open_mounts()).
- render_rig_yaml(): the recording job's rig.yaml from a rig revision, a calibration, a mount and a vehicle.
  mounts_at() and calibration_at(): the records that hold at a drive's start (`pai data upload`, bin/data_upload.py).
- current_licence(), first_import_at(), licence_expires_at() and licence_terms(): the licence record that applies to
  a source (the highest catalog/licences/<src>-l<NNN>.json), the start and the end of its optional term, and the
  pai preflight lines of the terms (docs/design/datasets.md D1, D4). A licence record is information that the import
  carries with the data: the code never decides or enforces a licence, and an ended term is a warning only.
- fence(): a job's check that the drive's shared record catalog/drives/<drive_id>.json is active.
- job_start() and job_end(): the run records of an ingest job that an EventBridge rule starts on one object of a
  drive (QC, the probe, the extraction, the split): its run ID from the event, the register and status records, the
  claim, and the end (conclude, or finish with run.json for the extraction's run folder).

Standard library, with no syntax newer than Python 3.8: the ingest jobs load it by path. It loads run_catalog.py next
to this file (and through it stacks/layout.py), and reuses its stores and conditional writes. Store (boto3) adds the
key listing that open_mounts() needs; only the operator's import lists. recording_rig.py (the rig reader) is loaded
only by plan(), from containers/recording/ of the checkout.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import sys
import time
from typing import NamedTuple, Optional

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, *paths):
    """The module of the first file that exists, by path: no package, and sys.path as it was (recording_rig.py puts
    its own folder there)."""
    for p in paths:
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            saved = list(sys.path)
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.path[:] = saved
            return mod
    raise ImportError(f"{name}: none of {', '.join(paths)}")


RC = _load("_pai_run_catalog", os.path.join(HERE, "run_catalog.py"))
L = RC.L


def s3_put():
    """scripts/s3_put.py next to this file, the lake writers' one write path (the PII tag, the run, the storage class).
    Loaded when a job writes a clip, a sidecar or a manifest, so a job that does not write them needs no copy of it."""
    if "_pai_s3_put" not in sys.modules:
        sys.modules["_pai_s3_put"] = _load("_pai_s3_put", os.path.join(HERE, "s3_put.py"))
    return sys.modules["_pai_s3_put"]


# a reader refuses a version that it does not know
SCHEMA_VERSION = 1
# catalog/ folder -> key template of stacks/layout.py, in the order of the writes: a calibration names its rig
# revision, a mount its revision and its vehicle
TYPES = {
    "sources": "source",
    "licences": "licence",
    "vehicles": "vehicle",
    "rig-revisions": "rig_revision",
    "calibrations": "calibration",
    "mounts": "mount",
}
RECORD_MAX_BYTES = 64 * 1024
MOUNTS_MAX = 1000  # mounts_at reads this many records at most
FILE_MAX_BYTES = 1 << 20
# fence() keeps an active drive record this long, so the writes of one job do not each read it
FENCE_TTL_S = 60
# the rig.yaml values of a rig revision; the calibration, the mount and the vehicle add the rest (render_rig)
RIG_FROM_REVISION = ("ros_distro", "rig_frame", "time", "poses")

_REGION = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]")  # REGION_RE of pipeline_cli/core/env.py
_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


class Refused(RC.Refused):
    """A record that the rules or the catalogue refuse: nothing more is written."""


class Fenced(RC.Refused):
    """The drive is not active (no shared record, erasing or erased): the job stops before it writes."""


class Step(NamedTuple):
    action: str  # create, there (equal content in the catalogue already) or close (the mount gets its end)
    kind: str  # a TYPES folder
    id: str
    key: str
    record: dict


class Store(RC.Boto3Store):
    """run_catalog.py's Boto3Store with keys(): the import lists the mounts of a rig."""

    def keys(self, prefix: str, limit: int = 1000) -> list:
        """The keys under prefix, at most limit (ListObjectsV2 pages). A LIST that fails raises."""
        out, kw = [], {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            r, _ = self._call("list_objects_v2", **kw)
            out += [o["Key"] for o in r.get("Contents") or ()]
            if len(out) >= limit or not r.get("IsTruncated"):
                return out[:limit]
            kw["ContinuationToken"] = r["NextContinuationToken"]

    def oldest(self, prefix: str) -> Optional[float]:
        """The LastModified (seconds after the epoch) of the oldest key under prefix, or None for none (ListObjectsV2
        pages). A LIST that fails raises."""
        best, kw = None, {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            r, _ = self._call("list_objects_v2", **kw)
            for o in r.get("Contents") or ():
                t = o["LastModified"].timestamp()
                best = t if best is None or t < best else best
            if not r.get("IsTruncated"):
                return best
            kw["ContinuationToken"] = r["NextContinuationToken"]


# --- the rules of each record ----------------------------------------------------------------------------------------
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _nums(v, n: int) -> bool:
    return isinstance(v, list) and len(v) == n and all(_num(x) for x in v)


def _text(n: int):
    return lambda v: isinstance(v, str) and 0 < len(v) <= n and not _CTRL.search(v)


def _one_of(values):
    return lambda v: isinstance(v, str) and v in values


def _time(v) -> bool:
    return RC.parse_time(v) is not None


def _regions(v) -> bool:
    return (
        isinstance(v, list)
        and 0 < len(v) == len(set(map(str, v)))
        and all(isinstance(r, str) and _REGION.fullmatch(r) for r in v)
    )


def _geometry(v) -> bool:
    return isinstance(v, dict) and all(isinstance(k, str) and _NAME.fullmatch(k) and _num(x) for k, x in v.items())


def _bbox(v) -> bool:
    return (
        isinstance(v, dict)
        and set(v) == {"centroid", "dim"}
        and _nums(v["centroid"], 3)
        and _nums(v["dim"], 3)
        and all(x > 0 for x in v["dim"])
    )


def _sensors(v) -> bool:
    return isinstance(v, dict) and len(v) > 0 and all(isinstance(s, dict) for s in v.values())


def _intrinsics(v) -> bool:
    return isinstance(v, dict) and all(isinstance(x, (dict, str)) for x in v.values())


def _mappings(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, dict) for x in v)


def _rev(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 99


def _https(v) -> bool:
    return _text(512)(v) and v.startswith("https://") and " " not in v


def _days(v) -> bool:
    return v is None or (isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 36500)


def _bool(v) -> bool:
    return isinstance(v, bool)


_ID = _text(64)  # the IDs themselves are checked through their keys (record_key)
_SCHEMA = {"schema_version": lambda v: v == SCHEMA_VERSION and not isinstance(v, bool)}
# kind -> (required, optional): field -> check. Times are ISO 8601 UTC text, in quotes: YAML reads a bare one as a date.
RULES = {
    "sources": (
        {
            "source": _ID,
            "licence": _text(256),
            "pii": _one_of(L.PII_CLASSES),
            "private_places": lambda v: isinstance(v, bool),
            "drive_id_format": _one_of(L.DRIVE_ID_FORMATS),
            "metadata_policy": _one_of(L.METADATA_POLICIES),
            "allowed_regions": _regions,
        },
        # opt-in: neutral_names (part-NNNN, dir-NN keys, not the local names), catalog_rig (rig.yaml from the
        # catalogue's mount only; bin/data_upload.py)
        {
            "no_person_identifiable": lambda v: isinstance(v, bool),
            "neutral_names": lambda v: isinstance(v, bool),
            "catalog_rig": lambda v: isinstance(v, bool),
            **_SCHEMA,
        },
    ),
    # A record of a source's licence, which each operator reads and accepts for their own use: the import carries
    # its texts with the data, and no code decides or enforces anything from it
    "licences": (
        {"licence_record": _ID, "source": _ID, "licence_id": _text(64), "url": _https, "attribution": _text(1024)},
        {"expires_days": _days, "notice": _text(4096), "citation": _text(1024), "supersedes": _ID, **_SCHEMA},
    ),
    "vehicles": (
        {"vehicle_id": _ID, "platform": lambda v: isinstance(v, str) and bool(_SLUG.fullmatch(v))},
        {"geometry": _geometry, "vehicle_bbox": _bbox, **_SCHEMA},
    ),
    "rig-revisions": (
        {"rig_id": _ID, "rig_rev": _rev, "sensors": _sensors},
        {**{k: lambda v: isinstance(v, str) for k in RIG_FROM_REVISION}, **_SCHEMA},
    ),
    "calibrations": (
        {
            "calibration_id": _ID,
            "rig_id": _ID,
            "rig_rev": _rev,
            "kind": _one_of(L.CALIBRATION_KINDS),
            "valid_from": _time,
        },
        {"supersedes": _ID, "intrinsics": _intrinsics, "transforms": _mappings, **_SCHEMA},
    ),
    "mounts": (
        {"mount_id": _ID, "rig_id": _ID, "rig_rev": _rev, "vehicle_id": _ID, "start": _time},
        {"end": _time, "transforms": _mappings, **_SCHEMA},
    ),
}
TIME_FIELDS = ("valid_from", "start", "end")
TIME_HINT = ': an ISO 8601 UTC time in quotes ("YYYY-MM-DDThh:mm:ssZ")'
# Why a source needs no_person_identifiable: true
READABLE_WHY = (
    "drive_id_format readable or metadata_policy precise puts the vehicle and the drive's time into shared "
    "keys and records: set no_person_identifiable: true only when no person can be identified from them "
    "(a robot of your own)"
)


def _safe(v) -> str:
    """A user value for a message: safe characters only, limited length."""
    return re.sub(r"[^A-Za-z0-9_./-]", "?", str(v))[:64]


# ID fields go into S3 keys, which anyone who can list the bucket sees: a token like a VIN there is refused. In any
# other text it only warns.
KEY_FIELDS = ("source", "licence_record", "vehicle_id", "rig_id", "calibration_id", "mount_id", "supersedes")
_LICENCE_NO = re.compile(r"-l([0-9]{3})")
VIN_WHY = "holds a token like a VIN, which can identify a person's vehicle: use a pseudonym"


def _vins(v, path: str = "") -> list:
    """The paths of the texts and keys in v that hold a token like a VIN. A path never shows such a key itself."""
    if isinstance(v, str):
        return [path] if L.vin_like(v) else []
    out = []
    if isinstance(v, dict):
        for k, x in v.items():
            vin = L.vin_like(str(k))
            sub = f"{path}.{'<key>' if vin else _safe(k)}".lstrip(".")
            out += ([sub] if vin else []) + _vins(x, sub)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            out += _vins(x, f"{path}[{i}]")
    return out


def _rev_id(rig_id, rig_rev) -> str:
    return f"{rig_id}-r{rig_rev:02d}"


def record_key(kind: str, rec: dict) -> str:
    """catalog/<kind>/<id>.json of a record whose fields passed RULES. Raises ValueError for an ID that breaks its
    rule in stacks/layout.py, or that does not start with its rig ID."""
    if kind == "sources":
        return L.source_key(rec["source"])
    if kind == "licences":
        L.source_key(rec["source"])  # the source ID's rule
        n = rec["licence_record"][len(rec["source"]) :] if rec["licence_record"].startswith(rec["source"]) else ""
        if not _LICENCE_NO.fullmatch(n):
            raise ValueError(f"licence_record={rec['licence_record']!r}: expected {rec['source']}-l<NNN>")
        return L.licence_key(rec["source"], int(n[2:]))
    if kind == "vehicles":
        return L.vehicle_key(rec["vehicle_id"])
    L.rig_revision_key(rec["rig_id"], rec["rig_rev"])  # the rig ID's rule
    if kind == "rig-revisions":
        return L.rig_revision_key(rec["rig_id"], rec["rig_rev"])
    field, mark = {"calibrations": ("calibration_id", "-cal"), "mounts": ("mount_id", "-m")}[kind]
    if not rec[field].startswith(rec["rig_id"] + mark):
        raise ValueError(f"{field}={rec[field]!r}: expected {rec['rig_id']}{mark}<NNN>")
    if kind == "mounts":
        L.vehicle_key(rec["vehicle_id"])
    return L.key_for(TYPES[kind], **{field: rec[field]})


def record_id(key: str) -> str:
    return key.rsplit("/", 1)[1][: -len(".json")]


def vin_warnings(rec) -> list:
    """The warnings of a record's texts and keys that hold a token like a VIN, outside its ID fields (KEY_FIELDS, which
    validate() refuses). A 17-character token can also be a serial number or a recording name, so the record is
    written anyway (docs/organisation-rollout.md "VIN-like text in records")."""
    if not isinstance(rec, dict):
        return []
    return [f"{p}: {VIN_WHY}" for p in _vins({k: v for k, v in rec.items() if k not in KEY_FIELDS})]


def validate(kind: str, rec) -> list:
    """The errors of one record of a TYPES folder ([] when it passes): a closed set of fields, each with its rule, the
    IDs with the rules of stacks/layout.py and no token like a VIN in an ID (KEY_FIELDS; other texts only warn,
    vin_warnings()), and the source's confirmation."""
    if kind not in RULES:
        return [f"{_safe(kind)}: not a record type ({', '.join(TYPES)})"]
    if not isinstance(rec, dict):
        return ["not a mapping"]
    need, may = RULES[kind]
    errors = [f"unknown field {_safe(k)}" for k in sorted(map(str, rec)) if k not in need and k not in may]
    errors += [f"missing field {k}" for k in need if k not in rec]
    errors += [
        f"bad value of {k}" + (TIME_HINT if k in TIME_FIELDS else "")
        for k, ok in {**need, **may}.items()
        if k in rec and not ok(rec[k])
    ]
    errors += [f"{k}: {VIN_WHY}" for k in KEY_FIELDS if k in rec and L.vin_like(rec[k])]
    if errors:
        return errors
    if kind == "sources":
        if rec["source"] == RC.PHYSICALAI_AV and rec["pii"] != "redacted":
            # The runs that read its clips by ID take the class redacted (run_catalog.pii_of): its record says the same
            errors.append(
                f"{RC.PHYSICALAI_AV}: pii redacted (NVIDIA states reasonable efforts to anonymize the dataset; the "
                "runs that read its clips by ID take that class)"
            )
        if (rec["drive_id_format"] == "readable" or rec["metadata_policy"] == "precise") and rec.get(
            "no_person_identifiable"
        ) is not True:
            errors.append(READABLE_WHY)
    if kind == "calibrations" and rec.get("supersedes") == rec["calibration_id"]:
        errors.append("supersedes names the calibration itself")
    if kind == "licences":
        if "supersedes" in rec and licence_no(rec["source"], rec["supersedes"]) is None:
            errors.append(f"supersedes: expected an earlier {rec['source']}-l<NNN> of the same source")
    if kind == "mounts" and "end" in rec and RC.parse_time(rec["end"]) <= RC.parse_time(rec["start"]):
        errors.append("end is not after start")
    if kind == "rig-revisions" and any("intrinsics" in s for s in rec["sensors"].values()):
        errors.append("a sensor has intrinsics: they are the calibration's (intrinsics.<sensor>)")
    try:
        record_key(kind, rec)
        size = len(json.dumps(canonical(rec), separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8"))
    except ValueError as e:
        errors.append(str(e))
    except TypeError:
        errors.append("holds a value that is not text, a number, a list or a mapping (quote a time or a date)")
    else:
        if size >= RECORD_MAX_BYTES:
            errors.append(f"{size} bytes: a record has less than {RECORD_MAX_BYTES}")
    return errors


def canonical(rec: dict) -> dict:
    """The record as it is written: its fields and the schema version."""
    return {**rec, "schema_version": SCHEMA_VERSION}


# --- licence records ------------------------------------------------------------------------------------------------
def licence_no(source: str, record_id) -> Optional[int]:
    """NNN of <source>-l<NNN>, or None for another text."""
    rest = record_id[len(source) :] if isinstance(record_id, str) and record_id.startswith(source) else ""
    m = _LICENCE_NO.fullmatch(rest)
    return int(m[1]) if m else None


def licence_records(store, source: str) -> list:
    """The licence records of a source in the catalogue that pass the rules and sit at their key, by number."""
    out = []
    for key in store.keys(f"catalog/licences/{source}-l"):
        got = read(store, key) if key.endswith(".json") else None
        rec = got[0] if got else None
        if rec and rec.get("source") == source and not validate("licences", rec) and record_key("licences", rec) == key:
            out.append(rec)
    return sorted(out, key=lambda r: licence_no(source, r["licence_record"]))


def current_licence(store, source: str) -> Optional[dict]:
    """The licence record that applies to a source: its highest number (each later record supersedes the one before
    it), or None. A source without one cannot be imported (docs/design/datasets.md D1)."""
    recs = licence_records(store, source)
    return recs[-1] if recs else None


def first_import_at(store, source: str) -> Optional[float]:
    """The start of a source's licence term: when the account first imported it, the time of its oldest drive record
    catalog/drives/<source>-… (seconds after the epoch; D2 prefixes every imported drive ID with its source). None
    before the first import. A source whose ID is the start of another's (zod, zod-x) counts the other's drives too,
    so its term only ends earlier."""
    return store.oldest(f"catalog/drives/{source}-")


def licence_expires_at(rec: dict, first_import: Optional[float]) -> Optional[float]:
    """The end (seconds after the epoch) of a licence's term: expires_days after the source's first import. None: no
    term (expires_days null), or nothing imported yet."""
    if rec.get("expires_days") is None or first_import is None:
        return None
    return first_import + rec["expires_days"] * 86400


def _day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(t))


def term_line(rec: dict, first_import: Optional[float], now: Optional[float] = None) -> tuple:
    """(PASS or WARN, the line) of one licence's term, for the import plan and pai preflight. An ended term is a
    warning: each operator checks the licence; nothing is refused."""
    now = time.time() if now is None else now
    end = licence_expires_at(rec, first_import)
    if rec.get("expires_days") is None:
        return "PASS", f"{rec['licence_record']}: no term"
    if end is None:
        return "PASS", f"{rec['licence_record']}: a term of {rec['expires_days']} days from the first import (none yet)"
    if end <= now:
        return "WARN", (
            f"{rec['licence_record']}: its term of {rec['expires_days']} days from the first import "
            f"({_day(first_import)}) ended on {_day(end)}: read the licence (the copies, a renewal)"
        )
    return "PASS", (
        f"{rec['licence_record']}: its term of {rec['expires_days']} days from the first import "
        f"({_day(first_import)}) ends on {_day(end)}"
    )


def licence_terms(store, now: Optional[float] = None) -> list:
    """[(PASS|WARN|SKIP, line)] of the current licence record of each source in catalog/licences/ (pai preflight)."""
    sources = sorted({record_id(k).rsplit("-l", 1)[0] for k in store.keys("catalog/licences/") if k.endswith(".json")})
    out = []
    for src in sources:
        rec = current_licence(store, src)
        if rec is not None:
            first = first_import_at(store, src) if rec.get("expires_days") is not None else None
            out.append(term_line(rec, first, now))
    return out or [("SKIP", "no licence record in catalog/licences/ (a public dataset's source has one)")]


# --- the rig.yaml of a drive ----------------------------------------------------------------------------------------
def render_rig(
    revision: dict, calibration: Optional[dict] = None, mount: Optional[dict] = None, vehicle: Optional[dict] = None
) -> dict:
    """The rig.yaml mapping of one rig revision with a calibration, a mount and a vehicle (each optional). Raises
    ValueError when they do not belong together."""
    rev = (revision["rig_id"], revision["rig_rev"])
    for name, r in (("calibration", calibration), ("mount", mount)):
        if r is not None and (r["rig_id"], r["rig_rev"]) != rev:
            raise ValueError(f"the {name} is of another rig revision than {_rev_id(*rev)}")
    if mount is not None and vehicle is not None and mount["vehicle_id"] != vehicle["vehicle_id"]:
        raise ValueError(f"the mount is on another vehicle than {vehicle['vehicle_id']}")
    rig = {"schema_version": 1, **{k: revision[k] for k in RIG_FROM_REVISION if k in revision}}
    sensors = copy.deepcopy(revision["sensors"])
    for sid, intrinsics in ((calibration or {}).get("intrinsics") or {}).items():
        if sid not in sensors:
            raise ValueError(f"the calibration has intrinsics of {_safe(sid)}, a sensor that the revision has not")
        sensors[sid]["intrinsics"] = copy.deepcopy(intrinsics)
    transforms = [*((mount or {}).get("transforms") or ()), *((calibration or {}).get("transforms") or ())]
    if transforms:
        rig["transforms"] = copy.deepcopy(transforms)
    if vehicle is not None and "vehicle_bbox" in vehicle:
        rig["vehicle_bbox"] = copy.deepcopy(vehicle["vehicle_bbox"])
    rig["sensors"] = sensors
    return rig


def render_rig_yaml(
    revision: dict, calibration: Optional[dict] = None, mount: Optional[dict] = None, vehicle: Optional[dict] = None
) -> str:
    """rig.yaml as JSON text, which YAML reads as the same mapping (recording_rig.parse), so that no YAML library is
    needed here."""
    return json.dumps(render_rig(revision, calibration, mount, vehicle), indent=2, sort_keys=True) + "\n"


_RIG_MOD: list = []


def _rig_reader():
    """containers/recording/recording_rig.py (standard library at import), the recording job's rig reader."""
    if not _RIG_MOD:
        _RIG_MOD.append(
            _load(
                "_pai_recording_rig",
                os.path.join(HERE, "recording_rig.py"),
                os.path.join(HERE, "..", "containers", "recording", "recording_rig.py"),
            )
        )
    return _RIG_MOD[0]


def rig_errors(rig: dict) -> list:
    """The errors that the recording job's rig reader gives for a rendered rig (without the recording)."""
    reader = _rig_reader()
    ros = 1 if rig.get("ros_distro") in reader.ROS_DISTROS[1] else 2
    return reader.normalize(json.loads(json.dumps(rig)), ros)[1]


# --- reads and writes -----------------------------------------------------------------------------------------------
def read(store, key: str) -> Optional[tuple]:
    """(record, etag) at key, or None. BadRecord when it is not a JSON object of at most RECORD_MAX_BYTES."""
    got = store.get(key, limit=RECORD_MAX_BYTES)
    return None if got is None else (RC._loads(got[0], key, RECORD_MAX_BYTES), got[1])


def create(store, kind: str, rec: dict) -> None:
    """rec at its key, written once (If-None-Match). Equal content there counts as done; other content raises
    Refused."""
    key = record_key(kind, rec)
    if not RC._create(store, key, rec):
        raise Refused(f"{key}: holds other content, and a record is written once")


def _without_end(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k != "end"}


def close_mount(store, rec: dict) -> None:
    """Close an open mount once: rec is the mount with its end. It reads the record, checks that it is open and equal
    apart from the end, and writes rec with If-Match on what it read. A mount closed with this end counts as done."""
    key = record_key("mounts", rec)
    got = read(store, key)
    if got is not None and got[0] == rec:
        return
    if got is None or "end" in got[0] or _without_end(got[0]) != _without_end(rec) or "end" not in rec:
        raise Refused(f"{key}: not an open mount that this record closes (a mount closes once, with its end only)")
    try:
        RC._put(store, key, rec, if_match=got[1])
    except (RC.PreconditionFailed, RC.Conflict):
        raise Refused(f"{key}: changed since it was read: run the import again") from None


def open_mounts(store, rig_id: str) -> list:
    """The IDs of the open mounts (no end) of a rig: the records catalog/mounts/<rig_id>-m<NNN>.json."""
    rx = re.compile(re.escape(f"catalog/mounts/{rig_id}-m") + r"[0-9]{3}\.json")
    out = []
    for key in store.keys(f"catalog/mounts/{rig_id}-m"):
        got = read(store, key) if rx.fullmatch(key) else None
        if got is not None and got[0].get("rig_id") == rig_id and "end" not in got[0]:
            out.append(record_id(key))
    return sorted(out)


def _valid_at(rec: dict, t: float) -> bool:
    end = RC.parse_time(rec["end"]) if "end" in rec else None
    return RC.parse_time(rec["start"]) <= t and (end is None or t < end)


def mounts_at(store, vehicle_id: str, t: float) -> list:
    """The mounts on the vehicle that hold at t (seconds after the epoch): start <= t < end, or no end. A record that
    breaks the rules is skipped."""
    out = []
    keys = store.keys("catalog/mounts/", MOUNTS_MAX + 1)
    if len(keys) > MOUNTS_MAX:  # a cut listing would silently ignore mounts
        raise Refused(
            f"catalog/mounts/ holds more than {MOUNTS_MAX} records: the mounts of {vehicle_id} cannot be proven"
        )
    for key in keys:
        got = read(store, key) if key.endswith(".json") else None
        rec = got[0] if got else None
        if (
            rec
            and not validate("mounts", rec)
            and record_key("mounts", rec) == key
            and rec["vehicle_id"] == vehicle_id
            and _valid_at(rec, t)
        ):
            out.append(rec)
    return sorted(out, key=lambda r: r["mount_id"])


def calibration_at(store, rig_id: str, rig_rev: int, t: float) -> Optional[dict]:
    """The calibration of the rig revision that holds at t: the newest valid_from at or before t, or None. Refused when
    two share that valid_from (the upload then needs --calibration)."""
    found = []
    for key in store.keys(f"catalog/calibrations/{rig_id}-cal"):
        got = read(store, key) if key.endswith(".json") else None
        rec = got[0] if got else None
        if (
            rec
            and not validate("calibrations", rec)
            and record_key("calibrations", rec) == key
            and (rec["rig_id"], rec["rig_rev"]) == (rig_id, rig_rev)
            and RC.parse_time(rec["valid_from"]) <= t
        ):
            found.append(rec)
    if not found:
        return None
    newest = max(RC.parse_time(r["valid_from"]) for r in found)
    best = sorted(r["calibration_id"] for r in found if RC.parse_time(r["valid_from"]) == newest)
    if len(best) > 1:
        raise Refused(
            f"the calibrations {', '.join(best)} of {_rev_id(rig_id, rig_rev)} hold from the same time: "
            "name one with --calibration"
        )
    return next(r for r in found if r["calibration_id"] == best[0])


def plan(store, doc) -> tuple:
    """(steps, errors) of an import file: steps in the order of the writes (the mounts that close before the mounts
    that open), or errors, which mean that nothing may be written. It reads the catalogue only."""
    if not isinstance(doc, dict):
        return [], [f"the file holds no mapping of the record lists {', '.join(TYPES)}"]
    errors = [f"{_safe(k)}: not a record type ({', '.join(TYPES)})" for k in sorted(map(str, doc)) if k not in TYPES]
    steps, new = [], {}
    for kind in TYPES:
        items = doc.get(kind) or []
        if not isinstance(items, list):
            errors.append(f"{kind}: a list of records")
            continue
        for i, item in enumerate(items):
            errs = validate(kind, item)
            if errs:
                errors += [f"{kind}[{i}]: {e}" for e in errs]
                continue
            rec, key = canonical(item), record_key(kind, item)
            rid = record_id(key)
            if (kind, rid) in new:
                errors.append(f"{kind}/{rid}: twice in the file")
                continue
            new[(kind, rid)] = rec
            try:
                got = read(store, key)
            except RC.BadRecord as e:
                errors.append(f"{kind}/{rid}: the catalogue's record is unreadable ({e})")
                continue
            if got is None:
                action = "create"
            elif got[0] == rec:
                action = "there"
            elif (
                kind == "mounts" and "end" not in got[0] and "end" in rec and _without_end(got[0]) == _without_end(rec)
            ):
                action = "close"
            else:
                errors.append(
                    f"{kind}/{rid}: differs from the record in the catalogue, which is written once"
                    + (" (a mount closes once: the same record with its end)" if kind == "mounts" else "")
                )
                continue
            steps.append(Step(action, kind, rid, key, rec))

    def find(kind: str, rid: str) -> Optional[dict]:
        if (kind, rid) in new:
            return new[(kind, rid)]
        try:
            got = read(store, f"catalog/{kind}/{rid}.json")
        except RC.BadRecord:
            got = None
        return None if got is None else got[0]

    def check(s: Step, rig: tuple) -> None:
        try:
            rendered = render_rig(*rig)
        except ValueError as e:
            errors.append(f"{s.kind}/{s.id}: {e}")
            return
        errors.extend(f"{s.kind}/{s.id}: rig.yaml: {e}" for e in rig_errors(rendered))

    closing = {s.id for s in steps if s.action == "close"}
    for s in steps:
        if s.action == "there" or s.kind in ("sources", "vehicles"):
            continue
        r = s.record
        if s.kind == "licences":
            errors.extend(f"{s.kind}/{s.id}: {e}" for e in _licence_chain(store, r, new, find))
            continue
        revision = r if s.kind == "rig-revisions" else find("rig-revisions", _rev_id(r["rig_id"], r["rig_rev"]))
        if revision is None:
            errors.append(
                f"{s.kind}/{s.id}: names the rig revision {_rev_id(r['rig_id'], r['rig_rev'])}, which is "
                "neither in the file nor in the catalogue"
            )
            continue
        if s.kind == "rig-revisions":
            check(s, (revision,))
        elif s.kind == "calibrations":
            old = find("calibrations", r["supersedes"]) if "supersedes" in r else None
            if "supersedes" in r and (
                old is None or (old.get("rig_id"), old.get("rig_rev")) != (r["rig_id"], r["rig_rev"])
            ):
                errors.append(
                    f"{s.kind}/{s.id}: supersedes {_safe(r['supersedes'])}, which is no calibration of the "
                    "same rig revision in the file or the catalogue"
                )
            check(s, (revision, r))
        else:
            vehicle = find("vehicles", r["vehicle_id"])
            if vehicle is None:
                errors.append(
                    f"{s.kind}/{s.id}: names the vehicle {r['vehicle_id']}, which is neither in the file nor "
                    "in the catalogue"
                )
                continue
            check(s, (revision, None, r, vehicle))
            if s.action == "create" and "end" not in r:
                others = [m for m in open_mounts(store, r["rig_id"]) if m != s.id and m not in closing]
                others += [
                    t.id
                    for t in steps
                    if t is not s
                    and t.kind == "mounts"
                    and t.action == "create"
                    and "end" not in t.record
                    and t.record["rig_id"] == r["rig_id"]
                ]
                if others:
                    errors.append(
                        f"{s.kind}/{s.id}: the rig {r['rig_id']} has an open mount ({', '.join(others)}): "
                        "close it first, in the same file (the same mount with its end)"
                    )
    mounts = [s for s in steps if s.kind == "mounts"]
    order = (
        [s for s in steps if s.kind != "mounts"]
        + [s for s in mounts if s.action == "close"]
        + [s for s in mounts if s.action != "close"]
    )
    return order, errors


def _licence_chain(store, rec: dict, new: dict, find) -> list:
    """The errors of a new licence record against its source's other records (in the file and the catalogue): its
    source must be there, its number must be the highest, and it supersedes the record before it (none for the
    first). So the highest number of a source always applies."""
    src, n = rec["source"], licence_no(rec["source"], rec["licence_record"])
    if find("sources", src) is None:
        return [f"names the source {src}, which is neither in the file nor in the catalogue"]
    ids = {record_id(k) for k in store.keys(f"catalog/licences/{src}-l") if k.endswith(".json")}
    ids |= {rid for kind, rid in new if kind == "licences"}
    nos = sorted(x for x in (licence_no(src, i) for i in ids) if x is not None and x != n)
    later = [x for x in nos if x > n]
    if later:
        return [f"{src}-l{later[-1]:03d} is newer: a new licence record of a source has the next number"]
    before = f"{src}-l{nos[-1]:03d}" if nos else None
    if rec.get("supersedes") != before:
        return [
            f"supersedes must name {before}, the record before it"
            if before
            else "the first licence record of a source supersedes nothing"
        ]
    return []


def warnings(doc) -> list:
    """The VIN warnings of an import file's records (vin_warnings), as <type>[<n>]: <path>: …"""
    out = []
    for kind in TYPES:
        items = doc.get(kind) if isinstance(doc, dict) else None
        for i, item in enumerate(items if isinstance(items, list) else ()):
            out += [f"{kind}[{i}]: {w}" for w in vin_warnings(item)]
    return out


def apply(store, steps, done=None) -> None:
    """The writes of plan()'s steps, in their order; done(step) after each. It stops at the first that is refused
    (Refused) or fails (a CatalogError)."""
    for s in steps:
        if s.action == "create":
            create(store, s.kind, s.record)
        elif s.action == "close":
            close_mount(store, s.record)
        if done:
            done(s)


# --- the fence of the ingest jobs -----------------------------------------------------------------------------------
_ACTIVE: dict = {}


def fence(store, drive_id: str, now: Optional[float] = None) -> dict:
    """The drive's shared record when its status is active; Fenced otherwise (no record, erasing or erased, or a
    record of another key). A job runs it at its start and before the write that starts the next job. An active record
    is kept FENCE_TTL_S seconds (time.monotonic, or now)."""
    t = time.monotonic() if now is None else now
    cached = (getattr(store, "bucket", None), drive_id)
    hit = _ACTIVE.get(cached)
    if hit and 0 <= t - hit[0] < FENCE_TTL_S:
        return hit[1]
    key = L.drive_key(drive_id)
    got = read(store, key)
    if got is None:
        raise Fenced(f"{drive_id}: no drive record {key}: nothing is written")
    rec = got[0]
    if rec.get("drive_id") != drive_id or rec.get("status") not in L.DRIVE_STATUSES:
        raise Fenced(f"{key}: not a drive record of its key")
    if rec["status"] != "active":
        raise Fenced(f"{drive_id}: the drive is {rec['status']}: nothing is written")
    _ACTIVE[cached] = (t, rec)
    return rec


# --- the run records of the ingest jobs ------------------------------------------------------------------------------
# Job timeouts in minutes, as stacks/ingest_stack.py sets them. The split's is a setting: SPLIT_TIMEOUT_MIN, 240 by
# default, which the jobs of its shared queue (QC, the probe, the split) get.
JOB_LIMIT_MIN = {"qc": 15, "probe": 30, "extract": 360, "split": 240}
JOB_ATTEMPTS = {"qc": 2, "probe": 2, "extract": 1, "split": 2}  # a retry after a Spot reclaim gets the full limit again
QUEUE_WAVES = 3  # the rounds of the longest job of its queue that a job can wait for
JOB_LAUNCHER = "stacks/ingest_stack.py"


def job_wait_min(stage: str, env) -> int:
    """The minutes from the event of an ingest job to the deadline_at of its register record: each attempt at its
    limit, and the time in the queue. Past it, the run reads as lost."""
    split = int(env.get("SPLIT_TIMEOUT_MIN") or JOB_LIMIT_MIN["split"])
    limit = split if stage == "split" else JOB_LIMIT_MIN[stage]
    longest = limit if stage == "extract" else split  # the recording job has its own queue
    return limit * JOB_ATTEMPTS[stage] + longest * QUEUE_WAVES


class Job(NamedTuple):
    stage: str
    run_id: str
    attempt: int


def event_run_id(env) -> str:
    """The run ID of a job that its EventBridge rule started: layout.derive_run_id of the event's $.time and $.id
    (PAI_EVENT_TIME, PAI_EVENT_ID), so a Batch retry of the same event keeps it. ValueError without them."""
    t = RC.parse_time(env.get("PAI_EVENT_TIME"))
    if t is None or not env.get("PAI_EVENT_ID"):
        raise ValueError("no PAI_EVENT_TIME and PAI_EVENT_ID: the job's EventBridge rule passes them")
    return L.derive_run_id(int(round(t * 1000)), env["PAI_EVENT_ID"])


def job_start(store, stage: str, key: str, env=None) -> Job:
    """The records of an ingest job on one restricted object (key), after its fence and before its work: the register
    and status records of the run ID of its event (If-None-Match; a retry of the same event finds its own and goes on)
    and this attempt's claim (a Batch retry claims through batch_claim_ok). store: the catalogue. Raises ValueError
    (no event), Refused (another job of the same event holds the run, or the run ended) or a CatalogError: the job then
    stops with nothing written, as every start without its records."""
    env = os.environ if env is None else env
    rid = event_run_id(env)
    RC.allocate(
        store,
        stage=stage,
        job=stage,
        region=store.region,
        launcher=JOB_LAUNCHER,
        command=f"{stage}-auto",
        backend="batch",
        wait_min=job_wait_min(stage, env),
        max_skew_s=0,
        params={"INGEST_KEY": key},
        run_id=rid,
    )
    rec, _ = RC.claim(store, stage, rid, compute=RC.compute_ids(env, RC.Imds({"AWS_EC2_METADATA_DISABLED": "true"})))
    return Job(stage, rid, rec["attempt"])


def job_end(
    store, job: Job, *, succeeded: bool, passed: Optional[bool], run_store=None, run_json: Optional[dict] = None
) -> None:
    """The final status of the job's attempt: succeeded when the job wrote its verdict (passed: pass or fail; None
    without one). conclude() for a job without a run folder, else finish() with run.json (run_store: the restricted
    bucket) into runs/stage=<stage>/…/run.json, whose status agrees."""
    verdict = None if passed is None else "pass" if passed else "fail"
    if run_json is None:
        RC.conclude(store, job.stage, job.run_id, attempt=job.attempt, succeeded=succeeded, verdict=verdict)
    else:
        RC.finish(store, run_store, job.stage, job.run_id, attempt=job.attempt, run_json=run_json, verdict=verdict)


def main(argv=None) -> int:
    """python3 -I drive_catalog.py terms --bucket <data lake> --region <its region>: the licence terms of pai preflight
    (bin/preflight.sh), one line each: PASS, WARN or SKIP, a tab, the text. Reads only; a catalogue that cannot be read
    is one WARN line."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__.split(":", 1)[0])
    ap.add_argument("cmd", choices=["terms"])
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--region", required=True)
    a = ap.parse_args(argv)
    try:
        lines = licence_terms(Store(a.bucket, a.region))
    except RC.CatalogError as e:
        print(f"WARN\tthe licence terms were not read: {str(e)[:200]}")
        return 0
    for level, text in lines:
        print(f"{level}\t{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
