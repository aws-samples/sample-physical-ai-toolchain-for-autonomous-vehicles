"""The S3 layout in one place: buckets, keys, IDs and lifecycle values (ADR-008).

Standard library and Python 3.8 syntax only: runners, Lambdas and bin/ load it by path.
"""

from __future__ import annotations

import re
from typing import Callable, NamedTuple, Optional


class Days(NamedTuple):
    """One lifecycle value: its default (None: kept, no rule) and the range that a cdk.json override must be in."""

    default: Optional[int]
    low: int
    high: int


# Keyed by the cdk.json context key that overrides it. The stacks write no literal number of days (a test checks). The
# archive ranges are the Intelligent-Tiering limits, and the journal range starts at the S3 Metadata minimum.
LIFECYCLE_DEFAULTS: dict = {
    "restrictedNoncurrentDays": Days(30, 1, 365),
    "rawRetentionDays": Days(None, 1, 3650),
    "datalakeNoncurrentDays": Days(90, 1, 365),
    "artifactsNoncurrentDays": Days(90, 1, 365),
    "artifactsClipsDays": Days(90, 1, 365),
    "artifactsCacheNoncurrentDays": Days(90, 1, 365),
    "artifactsCheckpointNoncurrentDays": Days(1, 1, 90),
    "abortMultipartDays": Days(7, 1, 30),
    "inventoryDays": Days(30, 1, 365),
    "accessLogDays": Days(90, 1, 3650),
    "archiveAccessDays": Days(365, 90, 730),
    "deepArchiveAccessDays": Days(730, 180, 730),
    "metadataJournalDays": Days(90, 7, 3650),
    "athenaResultsDays": Days(30, 1, 365),
}


def lifecycle_days(get: Callable[[str], object]) -> dict:
    """The lifecycle values with the overrides of get(key) (node.try_get_context). A bad override stops the synth."""
    out = {}
    for key, row in LIFECYCLE_DEFAULTS.items():
        v = get(key)
        if v is None or v == "":
            out[key] = row.default
            continue
        if isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, str) and re.fullmatch(r"[0-9]+", v))):
            raise ValueError(f"-c {key}={v!r}: expected a whole number of days")
        n = int(v)
        if not row.low <= n <= row.high:
            raise ValueError(f"-c {key}={n}: expected {row.low} to {row.high} days")
        out[key] = n
    if out["deepArchiveAccessDays"] <= out["archiveAccessDays"]:
        raise ValueError("-c deepArchiveAccessDays must be more than archiveAccessDays")
    return out


# Prefixes where an object can carry pai-pii=unredacted. Each gets a rawRetentionDays rule on that tag, so no
# unredacted copy outlives the raw data by more than its own age (a test checks that each has a rule).
PII_PREFIXES: dict = {
    "datalake": ("anonymised/", "clips/", "runs/"),
    "artifacts": ("runs/", "checkpoints/", "datasets/", "clips/", "ncore/", "maps/"),
}

# The restricted payload prefixes. Each gets its own archive configuration (a filter takes one prefix) and its own
# rawRetentionDays rule. Nothing else archives.
ARCHIVE_PREFIXES: tuple = ("raw/", "extracted/", "ncore/")

# Small, often rewritten records and caches: no day-0 Intelligent-Tiering transition
STANDARD_PREFIXES: tuple = ("catalog/", "state/", "code/", "_layout/", "cache/")

# The restricted bucket's payload read deny is an allow-list: its NotResource is these patterns, and every other
# key is payload. An IAM `*` matches `/`, so these file names are reserved at any depth in the payload tiers. A
# readable file stays under 128 KB, so Intelligent-Tiering never archives it.
RESTRICTED_READABLE: tuple = (
    "raw/*/upload.json",
    "raw/*/rig.yaml",
    "validated/*.qc.json",
    "quarantine/*.qc.json",
    "extracted/*/verdict.json",
    "extracted/*/rig.json",
    "extracted/*/calibration.json",
    "ncore/*/checks/checks.json",
    "runs/*/run.json",
    "runs/*.log",
    "runs/*/resume/state.json",
    "inventory/*",
    "_layout/*",
)
READABLE_MAX_BYTES = 128 * 1024

# With -c anonymise, a second deny keeps every role but the anonymise role (and -c rawReaders) off the unblurred
# videos. The frame tables beside them stay for the ncore role, whose HeadObject needs GetObject.
RESTRICTED_CAMERAS = "extracted/*/cameras/*.mp4"

# Only the ingest extract role reads the private drive records (GPS, pseudonyms, original file names).
RESTRICTED_PRIVATE = "private/drives/*"

# The imports start here because the lifecycle block above stays first in the file.
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import secrets  # noqa: E402
import string  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from functools import lru_cache  # noqa: E402

# -c restrictedBucket, dataLakeBucket or artifactsBucket brings a deployment's own bucket
BUCKETS = ("restricted", "datalake", "artifacts")

# Highest class first. A missing or unknown class counts as unredacted. A tag-conditioned read allows only
# PII_READABLE, so it never reads an untagged object. RUN_META (x-amz-meta-pai-run) names the run that wrote the object.
PII_TAG = "pai-pii"
PII_CLASSES = ("unredacted", "redacted", "none")
PII_READABLE = ("redacted", "none")
RUN_META = "pai-run"

# Stages whose output has a lower class than their input. The anonymise job blurs faces and plates, but not for a
# private_places source: a place can identify a person without a face. qc and probe write numbers, no pixels. Every
# other stage writes the class of its input.
PII_OUT = {"anonymise": "redacted", "qc": "none", "probe": "none"}


def pii_after(stage: str, in_class: str, private_places: bool = False) -> str:
    """The lowest class that a stage's output can have: PII_OUT[stage] if lower than in_class, else in_class."""
    out = PII_OUT.get(stage)
    if out is None or (private_places and stage == "anonymise"):
        return in_class
    return out if PII_CLASSES.index(out) > PII_CLASSES.index(in_class) else in_class


# The artifacts run folders of the runners that stacks/sfn_runner/stages.py does not list
OTHER_ARTIFACTS_STAGES = (
    "alpamayo1",
    "alpamayo15",
    "alpamayo2super",
    "alpamayo2edge",
    "alpamayo2edgesft",
    "alpasim-batch",
    "flywheel-mine",
    "flywheel-review",
    "flywheel-generate",
    "flywheel-cycle",
    "flywheel-candidate",
    "flywheel-gate",
    "flywheel-label-sample",
    "flywheel-agreement",
    "improve",
    "scenario",
)
# No stage is in two buckets, so a stage names its bucket. The artifacts entry is runs_dir() over stages.py STAGES,
# then OTHER_ARTIFACTS_STAGES (a test keeps them equal): transfer-mv runs as transfer, every cosmos3 job as cosmos3.
RUN_DIRS: dict = {
    "restricted": ("extract", "anonymise", "ncore", "ncore-export"),
    "datalake": ("caption", "search", "search-query", "search-eval", "dataset-import"),
    "artifacts": (
        "transfer",
        "nurec",
        "nurec-render",
        "nurec-serve",
        "alpasim",
        "alpagym",
        "alpasim-env",
        "curate",
        "autolabel",
        "annotation",
        "autolabel-train",
        "cosmos3",
        "alpamayo-export",
        "rollout-judge",
    )
    + OTHER_ARTIFACTS_STAGES,
}
# Per-object jobs with a run ID and a status record but no run folder: the status record points at their output.
STATUS_ONLY_STAGES = ("qc", "probe", "split")
# Every stage of catalog/status/ (the partition projection of the Athena status table)
STATUS_STAGES = tuple(s for b in BUCKETS for s in RUN_DIRS[b]) + STATUS_ONLY_STAGES
# Another repository's tool: runs/stage=ext<N>-<name>/ in artifacts. N is the reference stage (1-8) that its runs
# join, so the name alone places them and no list here names them. The name fits the 32 characters of a stage value,
# so every key of it is built (docs/design/external-stages.md D1, D2).
EXT_STAGE_RE = re.compile("ext([1-8])-([a-z][a-z0-9-]{0,26})")


def ext_stage(stage) -> Optional[int]:
    """The reference stage (1-8) of an external stage (EXT_STAGE_RE), else None."""
    m = EXT_STAGE_RE.fullmatch(stage) if isinstance(stage, str) else None
    return int(m.group(1)) if m else None


def run_dir_ok(bucket, stage) -> bool:
    """True if runs/stage=<stage>/ is a run folder family of the bucket."""
    return stage in RUN_DIRS.get(bucket, ()) or (bucket == "artifacts" and ext_stage(stage) is not None)


def status_stage_ok(stage) -> bool:
    """True if catalog/status/stage=<stage>/ can hold a stage's status records. The Athena status table projects
    STATUS_STAGES only (D5)."""
    return stage in STATUS_STAGES or ext_stage(stage) is not None


# The Flywheel exports (bin/flywheel.py export), one dataset kind per role
FLYWHEEL_EXPORTS = {
    "selector": "selector-pairs",
    "generator": "generator-prefs",
    "verifier": "verifier-labels",
    "policy": "policy-failures",
}
DATASET_KINDS = ("train", "split", "labels", "samples", *FLYWHEEL_EXPORTS.values())
# In the data lake next to the search index, so not a kind of the artifacts datasets/
EVAL_SET_KIND = "retrieval-eval"
# A calibration record is measured on the road (online) or on a target in a workshop (offline)
CALIBRATION_KINDS = ("online", "offline")
# Readers work out "lost" (not final, deadline passed, no run.json). No writer writes it.
STATUSES = ("allocated", "running", "interrupted", "succeeded", "failed", "cancelled")
FINAL_STATUSES = ("succeeded", "failed", "cancelled")
# A writer refuses every other change, and a final status has none. running -> running is a reclaim after an attempt
# that stopped without its trap. cancelled comes from the operator or an erasure, after the real backend stopped.
TRANSITIONS: dict = {
    "allocated": ("running", "cancelled"),
    "running": ("running", "interrupted", "succeeded", "failed", "cancelled"),
    "interrupted": ("running", "cancelled"),
}
VERDICTS = ("pass", "fail", "unknown")
DRIVE_STATUSES = ("active", "erasing", "erased")
ERASURE_STATUSES = ("in_progress", "done")
METADATA_POLICIES = ("precise", "date-only", "month-only")
DRIVE_ID_FORMATS = ("readable", "opaque")
# The readable records of one extraction run, next to its payload
EXTRACTED_RECORDS = ("verdict.json", "rig.json", "calibration.json")

# S3 refuses longer keys. Every template keeps its fixed part short, so a run or a payload has room for its own paths.
KEY_MAX_BYTES = 1024
# CLIP_SECONDS of containers/curation/split.py. It is part of the clip key and ID, so a clip of another window length
# never reuses an ID.
WINDOW_SECONDS = 4
# The format version of layout.json: a reader refuses a version it does not know
SCHEMA_VERSION = 1


class Tier(NamedTuple):
    """One top folder of a bucket: its FIND_RULES key and its line of _layout/README.txt."""

    find: str
    note: str


# Every object made from a drive is findable from the drive ID. Each top folder follows one rule.
FIND_RULES: dict = {
    "drive": "the key holds the drive ID (DRIVE_PREFIXES)",
    "catalog": "the drive record by key (DRIVE_PREFIXES); run records through the register's inputs; tombstones by "
    "erasure, clip or source ID",
    "run": "the key holds run_id=<id>; the run's register record lists the drive, and its parents lead further",
    "manifest": "a manifest row lists the drive (drive_ids)",
    "listed": "pai data find lists the store with its expiry, its source or as a manual step",
    "none": "holds no drive data",
}

TIERS: dict = {
    "restricted": {
        "raw": Tier("drive", "uploads as recorded (payload); upload.json and rig.yaml are readable"),
        "validated": Tier("drive", "QC verdicts (<file>.qc.json) of files that passed; they start anonymise or split"),
        "quarantine": Tier("drive", "QC verdicts of files that failed"),
        "extracted": Tier(
            "drive",
            "extractions per run: cameras, lidars, signals (payload); "
            + ", ".join(EXTRACTED_RECORDS)
            + " are readable",
        ),
        "ncore": Tier("drive", "NCore sequences per run (payload); checks/checks.json is readable"),
        "runs": Tier("run", "run folders of " + ", ".join(RUN_DIRS["restricted"]) + ": logs and run.json"),
        "private": Tier("drive", "private drive records (time base, recording ID, pseudonyms, GPS): extract role only"),
        "inventory": Tier("listed", "the weekly S3 Inventory with the access tier; it expires after inventoryDays"),
        "_layout": Tier("none", "this file and layout.json"),
    },
    "datalake": {
        "anonymised": Tier("drive", "anonymised videos and their .anon.json records"),
        "clips": Tier("drive", "clips: one time window of a drive on every camera; clips.json lists them"),
        "runs": Tier("run", "run folders of " + ", ".join(RUN_DIRS["datalake"])),
        "catalog": Tier(
            "catalog",
            "the one catalogue of every bucket and Region: run register and status, pipelines, "
            "drives, sources, licences, vehicles, rig revisions, calibrations, mounts, erasures",
        ),
        "code": Tier("none", "the code bundles that CDK deploys"),
        "models": Tier("none", "third-party model files by pinned revision (the word lists of the data-lake fill)"),
        "cache-fill": Tier("none", "the fill markers <key>@<revision> of the data-lake fill (its role only)"),
        "lineage": Tier("listed", "lineage files; rebuilt after an erasure"),
        "athena-results": Tier("listed", "Athena query results"),
        "datasets": Tier(
            "manifest",
            "retrieval eval sets: the operator's judgments of search hits, versioned (clip keys only, no pixels)",
        ),
        "_layout": Tier("none", "this file and layout.json"),
    },
    "artifacts": {
        "runs": Tier("run", "run folders of the GPU stages (S3 Files /mnt/runs, read-only)"),
        "checkpoints": Tier("run", "training checkpoints per run and step"),
        "clips": Tier("drive", "copies of the data lake's clips, same keys; they expire after artifactsClipsDays"),
        "ncore": Tier(
            "drive",
            "ncore-export copies of NCore sequences, same keys (unredacted), the sequences of dataset imports, the "
            "sample sets that data samples made from them (samples/<name>/), and under datasets/<folder>/samples/<name>/ "
            "the sets made from a sequence folder of the artifacts bucket's datasets/ (found by a run ID in their key)",
        ),
        "maps": Tier("drive", "maps per drive and run"),
        "datasets": Tier(
            "manifest",
            "versioned train shards, splits, label sets and sample sets; the compiled scenarios (scenarios/)",
        ),
        "models": Tier("run", "promoted model exports per run"),
        "code": Tier("none", "scripts, config and the desktop bundle that CDK deploys"),
        "state": Tier(
            "listed",
            "operational state (orchestration, HyperPod, reuse index): IDs only; an "
            "erasure deletes the reuse entries that name a derived run",
        ),
        "desktop": Tier("listed", "desktop workspaces and logs (manual steps of an erasure)"),
        "cache": Tier("listed", "the S3 Files cache; cache/hf/ holds the PhysicalAI-AV clips"),
        "cache-fill": Tier("none", "the fill markers <key>@<revision> of the cache fill (its role only)"),
        "mlflow": Tier("listed", "the MLflow artifact store; MLflow runs are named by run ID"),
        "registry": Tier(
            "none",
            "the Flywheel registry: one record per component version (states and evidence run "
            "IDs, written by the operator)",
        ),
        "_layout": Tier("none", "this file and layout.json"),
    },
}

# Crockford base32 in lower case (no i, l, o or u), like every other key value
_C32 = "0-9a-hjkmnp-tv-z"
_CROCKFORD = "0123456789abcdefghjkmnpqrstvwxyz"  # pragma: allowlist secret  the Crockford base32 alphabet
# A ULID: 48 bits of ms and 80 random bits in 26 characters (130 bits), so its first character is 0-7
_ULID = "[0-7][" + _C32 + "]{25}"
_SOURCE = "[a-z0-9][a-z0-9-]{1,31}"
_DRIVE = "[a-z0-9][a-z0-9-]{2,62}"
_UUID = "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_NAME = "[a-z0-9][a-z0-9_.-]{0,63}"
_RIG = "[a-z0-9][a-z0-9-]{1,31}"
# A component of the Flywheel registry (scripts/flywheel/spec.py: the operator's Spec names them)
_COMPONENT = "[a-z][a-z0-9-]{0,31}"

RUN_ID_RE = re.compile("^" + _ULID + "$")
DRIVE_ID_RE = re.compile("^" + _DRIVE + "$")
OPAQUE_DRIVE_ID_RE = re.compile("^d[" + _C32 + "]{10}$")
READABLE_DRIVE_ID_RE = re.compile(
    r"^(?P<vehicle>[a-z0-9][a-z0-9-]*?)-(?P<date>[0-9]{8})-(?P<time>[0-9]{6})"
    r"(?:-(?P<variant>[a-z0-9][a-z0-9-]*))?$"
)
CLIP_ID_RE = re.compile("^(?P<drive_id>" + _DRIVE + ")-(?P<window>[1-9][0-9]{0,3})s-(?P<clip>[0-9]{6})$")
SOURCE_RE = re.compile("^" + _SOURCE + "$")
# A PhysicalAI-AV clip: NVIDIA's clip UUID (that source has no drives)
UUID_RE = re.compile("^" + _UUID + "$")

_EPOCH = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
# The last millisecond with a four-digit year, so that dt=YYYY-MM-DD always has its form. It is below 2**48.
_MAX_MS = (datetime.datetime.max.replace(tzinfo=datetime.timezone.utc) - _EPOCH) // datetime.timedelta(milliseconds=1)
_SLUG = re.compile("[a-z0-9][a-z0-9-]*")
_REINGEST = re.compile("-r[1-9][0-9]*$")
_VIN = re.compile("[A-HJ-NPR-Z0-9]{17}", re.I)


def _whole(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool)


def _num(n, width: int, what: str) -> str:
    if not _whole(n) or not 0 <= n < 10**width:
        raise ValueError(f"{what}={n!r}: expected a whole number of at most {width} digits")
    return str(n).zfill(width)


def _b32(n: int, width: int) -> str:
    return "".join(_CROCKFORD[(n >> 5 * i) & 31] for i in reversed(range(width)))


def _ulid(ms, rnd) -> str:
    if not _whole(ms) or not 0 <= ms <= _MAX_MS:
        raise ValueError(f"run ID time {ms!r}: expected 0 to {_MAX_MS} milliseconds after the epoch")
    if not _whole(rnd) or not 0 <= rnd < 1 << 80:
        raise ValueError("run ID random part: expected a whole number of 80 bits")
    return _b32(ms << 80 | rnd, 26)


def new_run_id(ms=None, rnd=None) -> str:
    """A new lower-case ULID. The starter of a run allocates it once, and every attempt of the run uses it."""
    return _ulid(time.time_ns() // 1_000_000 if ms is None else ms, secrets.randbits(80) if rnd is None else rnd)


def derive_run_id(ms, seed) -> str:
    """The run ID of a starter that gets no ID (an event, an execution). The same ms and seed give the same ID."""
    if isinstance(seed, str):
        seed = seed.encode("utf-8")
    if not isinstance(seed, (bytes, bytearray)) or not seed:
        raise ValueError("derive_run_id: expected a seed (str or bytes)")
    return _ulid(ms, int.from_bytes(hashlib.sha256(seed).digest()[:10], "big"))


def run_id_ms(run_id) -> int:
    """The time of a run ID in ms after the epoch. Refuses all but a lower-case ULID."""
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"run ID {run_id!r}: expected a lower-case ULID of 26 characters")
    ms = 0
    for c in run_id[:10]:
        ms = ms << 5 | _CROCKFORD.index(c)
    if ms > _MAX_MS:
        raise ValueError(f"run ID {run_id!r}: its time is after the year 9999")
    return ms


def run_dt(run_id) -> str:
    """The UTC date of the run ID's own time, so a key's dt never disagrees with its ID."""
    d = _EPOCH + datetime.timedelta(milliseconds=run_id_ms(run_id))
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"


def run_id_of(text):
    """A typed run ID in lower case, other text as it is. ASCII only: str.lower() turns the Kelvin sign into k."""
    if isinstance(text, str) and text.isascii() and RUN_ID_RE.fullmatch(text.lower()):
        return text.lower()
    return text


def vin_like(text) -> bool:
    """True if a token of text has the form of a VIN. A VIN identifies a person's vehicle, so no key, drive ID or
    vehicle ID holds one."""
    return isinstance(text, str) and any(_VIN.fullmatch(t) for t in re.split("[^A-Za-z0-9]+", text))


def readable_drive_id(vehicle, start, variant=None) -> str:
    """<vehicle>-<YYYYMMDD>-<HHMMSS>[-<variant>] from the UTC start (an aware datetime or epoch seconds). Only for a
    source whose policy confirms that vehicle plus time identifies no person."""
    if isinstance(start, datetime.datetime):
        if start.utcoffset() is None:
            raise ValueError("start: expected a datetime with a time zone")
        d = start.astimezone(datetime.timezone.utc)
    elif isinstance(start, (int, float)) and not isinstance(start, bool):
        d = _EPOCH + datetime.timedelta(seconds=start)
    else:
        raise ValueError(f"start={start!r}: expected a datetime or seconds after the epoch")
    if not isinstance(vehicle, str) or not _SLUG.fullmatch(vehicle) or vin_like(vehicle):
        raise ValueError(f"vehicle={vehicle!r}: expected a lower-case slug, not a VIN")
    if variant is not None and (
        not isinstance(variant, str) or not _SLUG.fullmatch(variant) or _REINGEST.fullmatch("-" + variant)
    ):
        raise ValueError(f"variant={variant!r}: expected a lower-case slug other than r<N>")
    out = f"{vehicle}-{d.year:04d}{d.month:02d}{d.day:02d}-{d.hour:02d}{d.minute:02d}{d.second:02d}" + (
        f"-{variant}" if variant else ""
    )
    if not DRIVE_ID_RE.fullmatch(out):
        raise ValueError(f"drive ID {out!r}: longer than 63 characters")
    return out


def opaque_drive_id(rnd=None) -> str:
    """d and 10 Crockford characters of 50 random bits, no time. The drive registry's conditional create catches a
    clash."""
    rnd = secrets.randbits(50) if rnd is None else rnd
    if not _whole(rnd) or not 0 <= rnd < 1 << 50:
        raise ValueError("opaque drive ID: expected a whole number of 50 bits")
    return "d" + _b32(rnd, 10)


def reingest_drive_id(erased, taken=(), rnd=None) -> str:
    """The drive ID of a drive ingested again after the erasure of `erased`, which stays reserved for good. taken: the
    drive IDs in use."""
    _check("drive_id", erased)
    taken = set(taken) | {erased}
    if READABLE_DRIVE_ID_RE.fullmatch(erased):
        base, n = _REINGEST.sub("", erased), 1
        while f"{base}-r{n}" in taken:
            n += 1
        out = f"{base}-r{n}"
        if not DRIVE_ID_RE.fullmatch(out):
            raise ValueError(f"drive ID {out!r}: longer than 63 characters")
        return out
    for _ in range(64):
        out = opaque_drive_id(rnd)
        if out not in taken:
            return out
        if rnd is not None:
            break
    raise ValueError("no free opaque drive ID")


def _window(seconds) -> str:
    if not _whole(seconds) or not 1 <= seconds <= 9999:
        raise ValueError(f"window={seconds!r}: expected 1 to 9999 seconds")
    return f"{seconds}s"


def clip_id(drive_id, n, window=WINDOW_SECONDS) -> str:
    """<drive_id>-<window>s-<NNNNNN>: clip n of a drive is the window [n*window, (n+1)*window) on every camera."""
    _check("drive_id", drive_id)
    return f"{drive_id}-{_window(window)}-{_num(n, 6, 'clip')}"


def parse_clip_id(value) -> tuple:
    """(drive_id, n, window) of a clip ID. Raises ValueError if it is not one."""
    m = CLIP_ID_RE.fullmatch(value) if isinstance(value, str) else None
    if not m:
        raise ValueError(f"clip ID {value!r}: expected <drive_id>-<window>s-<NNNNNN>")
    _check("drive_id", m["drive_id"])
    return m["drive_id"], int(m["clip"]), int(m["window"])


# Each key value: lower case, never '/', '=', '%', '+' or whitespace. "file" and "path" are paths: the rule of path is
# the template's tail.
_FIELDS: dict = {
    "source": _SOURCE,
    "drive_id": _DRIVE,
    "run_id": _ULID,
    "pipeline_id": _ULID,
    "dt": "[0-9]{4}-[0-9]{2}-[0-9]{2}",
    "stage": "[a-z0-9][a-z0-9-]{0,31}",
    "window": "[1-9][0-9]{0,3}s",
    "clip": "[0-9]{6}",
    "camera": "[a-z0-9][a-z0-9_-]{0,63}",
    "step": "[0-9]{10}",
    "kind": "(?:" + "|".join(DATASET_KINDS) + ")",
    "dataset": _NAME,
    "version": "v[0-9]{3}",
    "family": _NAME,
    "model": _NAME,
    "rev": _NAME,
    "name": _NAME,
    "sha256": "[0-9a-f]{64}",
    # a short content key (a compiled scenario folder)
    "sha12": "[0-9a-f]{12}",
    "component": _COMPONENT,
    # A component's version: the sha256 of the canonical JSON of its resolved values (scripts/flywheel/spec.py)
    "version_key": "[0-9a-f]{64}",
    "vehicle_id": "[a-z0-9][a-z0-9-]{1,62}",
    "rig_id": _RIG,
    "rig_rev": "[0-9]{2}",
    "calibration_id": _RIG + "-cal[0-9]{3}",
    "mount_id": _RIG + "-m[0-9]{3}",
    "licence_record": _SOURCE + "-l[0-9]{3}",
    "erasure_id": "(?:drive-" + _DRIVE + "|clip-" + _UUID + "|source-" + _SOURCE + ")",
    "record": "(?:" + "|".join(re.escape(r) for r in EXTRACTED_RECORDS) + ")",
}
_FIELD_RES = {k: re.compile(v) for k, v in _FIELDS.items()}
# A segment of a data path: S3 Files maps at most 255 bytes per component, and never '.' or '..'
_SEGMENT = re.compile("[0-9A-Za-z_.=-]{1,255}")
_CTRL = re.compile("[\x00-\x1f\x7f]")


class Template(NamedTuple):
    """One key template. {path} at the end of key is the rest of the key, and tail is its rule (_tail_ok)."""

    buckets: tuple
    key: str
    tail: str = ""

    @property
    def tier(self) -> str:
        return self.key.split("/", 1)[0]

    @property
    def fields(self) -> tuple:
        return tuple(f for _, f, _, _ in string.Formatter().parse(self.key) if f)


_R, _L, _A = ("restricted",), ("datalake",), ("artifacts",)
_DRV = "source={source}/drive_id={drive_id}/"
_RUN = "stage={stage}/dt={dt}/run_id={run_id}/"
_WIN = "clips/" + _DRV + "window={window}/"

# Every key of the layout
TEMPLATES: dict = {
    # restricted: everything before anonymisation
    "raw": Template(_R, "raw/" + _DRV + "{path}", "payload"),
    "upload": Template(_R, "raw/" + _DRV + "upload.json"),
    "rig_yaml": Template(_R, "raw/" + _DRV + "rig.yaml"),
    # A source's staged origin, in the provider's own layout and file names (origin_path_ok)
    "origin": Template(_R, "raw/source={source}/origin/{path}", "origin"),
    "validated": Template(_R, "validated/" + _DRV + "{file}.qc.json"),
    "quarantine": Template(_R, "quarantine/" + _DRV + "{file}.qc.json"),
    "extracted": Template(_R, "extracted/" + _DRV + "run_id={run_id}/{path}", "payload"),
    "extracted_record": Template(_R, "extracted/" + _DRV + "run_id={run_id}/{record}"),
    "ncore": Template(_R + _A, "ncore/" + _DRV + "run_id={run_id}/{path}", "payload"),
    "ncore_checks": Template(_R + _A, "ncore/" + _DRV + "run_id={run_id}/checks/checks.json"),
    # Sample sets made from a datasets/ sequence folder: no drive
    "ncore_datasets": Template(_A, "ncore/datasets/{path}", "data"),
    "private_drive": Template(_R, "private/drives/{drive_id}.json"),
    "inventory": Template(_R, "inventory/{path}", "any"),
    # every bucket
    "run": Template(BUCKETS, "runs/" + _RUN + "{path}", "data"),
    "layout": Template(BUCKETS, "_layout/{path}", "any"),
    # data lake: anonymised data, clips and the one catalogue
    "anonymised": Template(_L, "anonymised/" + _DRV + "{path}", "data"),
    "clips": Template(_L + _A, _WIN),
    "clips_index": Template(_L + _A, _WIN + "clips.json"),
    "clip_done": Template(_L + _A, _WIN + "done/{camera}.json"),
    "clip": Template(_L + _A, _WIN + "clip={clip}/{path}", "data"),
    "register": Template(_L, "catalog/runs/dt={dt}/{run_id}.json"),
    "status": Template(_L, "catalog/status/stage={stage}/dt={dt}/{run_id}.json"),
    "pipeline": Template(_L, "catalog/pipelines/dt={dt}/{pipeline_id}.json"),
    "drive": Template(_L, "catalog/drives/{drive_id}.json"),
    "source": Template(_L, "catalog/sources/{source}.json"),
    "licence": Template(_L, "catalog/licences/{licence_record}.json"),
    "vehicle": Template(_L, "catalog/vehicles/{vehicle_id}.json"),
    "rig_revision": Template(_L, "catalog/rig-revisions/{rig_id}-r{rig_rev}.json"),
    "calibration": Template(_L, "catalog/calibrations/{calibration_id}.json"),
    "mount": Template(_L, "catalog/mounts/{mount_id}.json"),
    "erasure": Template(_L, "catalog/erasures/{erasure_id}.json"),
    "model_rev": Template(_L, "models/family={family}/model={model}/rev={rev}/{path}", "data"),
    # The cache fill writes it after the content (scripts/cache_fill.sh)
    "fill_marker": Template(_L + _A, "cache-fill/markers/{name}@{rev}"),
    "code": Template(_L + _A, "code/{path}", "any"),
    "lineage": Template(_L, "lineage/{path}", "any"),
    "athena_results": Template(_L, "athena-results/{path}", "any"),
    # artifacts: the compute zone of one GPU Region
    "checkpoints": Template(_A, "checkpoints/" + _RUN),
    "checkpoint": Template(_A, "checkpoints/" + _RUN + "step={step}/{path}", "data"),
    "maps": Template(_A, "maps/" + _DRV + "run_id={run_id}/{path}", "data"),
    # A dataset import's map of a drive (docs/design/datasets.md D11)
    "map_xodr": Template(_A, "maps/" + _DRV + "run_id={run_id}/map.xodr"),
    "map_check": Template(_A, "maps/" + _DRV + "run_id={run_id}/map_check.json"),
    "dataset": Template(_A, "datasets/{kind}/dataset={dataset}/version={version}/{path}", "data"),
    "eval_set": Template(_L, "datasets/" + EVAL_SET_KIND + "/dataset={dataset}/version={version}/{path}", "data"),
    # A compiled folder of the scenario builder, named by its content (docs/scenario-builder.md)
    "scenario": Template(_A, "datasets/scenarios/{name}/{sha12}/{path}", "data"),
    "model_run": Template(_A, "models/family={family}/model={model}/run_id={run_id}/{path}", "data"),
    "reuse": Template(_A, "state/reuse/stage={stage}/name={name}/{sha256}.json"),
    "state": Template(_A, "state/{path}", "any"),
    "desktop": Template(_A, "desktop/{path}", "any"),
    "cache": Template(_A, "cache/{path}", "any"),
    "mlflow": Template(_A, "mlflow/{path}", "any"),
    # The Flywheel registry: the operator's credentials write it (docs/design/s3-layout.md)
    "registry": Template(_A, "registry/component={component}/version={version_key}/record.json"),
}
# A regex without anchors: the one form of a SCENE_MAP under maps/ (stages.py, own_scene.sh own_scene_map_uri_ok)
MAP_XODR_KEY = "maps/source=" + _SOURCE + "/drive_id=" + _DRIVE + "/run_id=" + _ULID + "/map\\.xodr"
MAP_NATIVE = "native/"

# Where a drive's data sits: pai data find lists these with every version and delete marker. Other tiers: TIERS.
DRIVE_PREFIXES: dict = {
    "restricted": tuple(t + "/" + _DRV for t in ("raw", "validated", "quarantine", "extracted", "ncore"))
    + ("private/drives/{drive_id}.json",),
    "datalake": ("anonymised/" + _DRV, "clips/" + _DRV, "catalog/drives/{drive_id}.json"),
    "artifacts": ("clips/" + _DRV, "ncore/" + _DRV, "maps/" + _DRV),
}
# The drive-keyed tiers with one folder per run below the drive
_RUN_ID_TIERS = ("extracted", "ncore", "maps")

# The payload names that the read allow-list makes readable: the end of each RESTRICTED_READABLE pattern in a payload
# tier, reserved at any depth
RESERVED_NAMES = tuple(
    sorted({p.rsplit("*/", 1)[1] for p in RESTRICTED_READABLE if p.split("/", 1)[0] + "/" in ARCHIVE_PREFIXES})
)
_RESERVED_ENDS = tuple("/" + n for n in RESERVED_NAMES)


def _segments_ok(path: str, segment_ok) -> bool:
    """'' (the folder itself), or segments that segment_ok accepts, with an optional '/' at the end."""
    if path == "":
        return True
    segs = (path[:-1] if path.endswith("/") else path).split("/")
    return all(s not in ("", ".", "..") and segment_ok(s) for s in segs)


def _data_path_ok(path: str) -> bool:
    return _segments_ok(path, _SEGMENT.fullmatch)


def _any_path_ok(path: str) -> bool:
    return not _CTRL.search(path) and _segments_ok(path, lambda s: len(s.encode("utf-8")) <= 255)


def payload_name_ok(path) -> bool:
    """True if path can name a payload file: plain segments and no RESERVED_NAMES at any depth. A reserved name would
    match the read allow-list."""
    return (
        isinstance(path, str)
        and path != ""
        and not path.endswith("/")
        and _data_path_ok(path)
        and not ("/" + path).endswith(_RESERVED_ENDS)
    )


def origin_path_ok(path) -> bool:
    """True if path can name a file or folder of a staged origin: the provider's own names, but none that the read
    allow-list makes readable."""
    return (
        isinstance(path, str)
        and "\\" not in path
        and _any_path_ok(path)
        and not (path and not path.endswith("/") and restricted_readable("raw/source=s/origin/" + path))
    )


def _tail_ok(tail: str, path: str) -> bool:
    if tail == "any":
        return _any_path_ok(path)
    if tail == "origin":
        return origin_path_ok(path)
    if tail == "payload" and path and not path.endswith("/"):
        return payload_name_ok(path)
    return _data_path_ok(path)


def _check(field: str, value, tail: str = "") -> None:
    if not isinstance(value, str):
        raise ValueError(f"{field}={value!r}: expected a string")
    if field == "path":
        ok = _tail_ok(tail, value)
    elif field == "file":
        ok = value != "" and not value.endswith("/") and _data_path_ok(value)
    else:
        ok = _FIELD_RES[field].fullmatch(value) is not None
    if not ok:
        rule = _FIELDS.get(field) or f"of a {tail or 'data'} path (segments of {_SEGMENT.pattern})"
        raise ValueError(f"{field}={value!r}: breaks the rule {rule} (stacks/layout.py)")
    if field in ("run_id", "pipeline_id"):
        run_id_ms(value)
    if field in ("drive_id", "vehicle_id") and vin_like(value):
        raise ValueError(f"{field}={value!r}: holds a VIN; use a pseudonym")


def stage_bucket(stage) -> Optional[str]:
    """The bucket of a stage's run folders, or None for a status-only or unknown stage."""
    return next((b for b in BUCKETS if run_dir_ok(b, stage)), None)


def transition_ok(old, new) -> bool:
    return isinstance(old, str) and new in TRANSITIONS.get(old, ())


# Every role can read the restricted runs/, so a restricted run folder holds only run records and logs: its outputs
# go to the payload tiers.
_BOOT_LOG = re.compile("boot-[0-9]{1,4}\\.log")


def _restricted_run_file_ok(stage: str, path: str) -> bool:
    return path in ("", "run.json", stage + ".log", "resume/state.json") or _BOOT_LOG.fullmatch(path) is not None


def key_for(name: str, bucket: Optional[str] = None, /, **fields) -> str:
    """The key of template `name`, each value checked by its rule. bucket: also check that the template and the stage
    belong to it. name and bucket are positional because "name" is also a key value."""
    t = TEMPLATES.get(name)
    if t is None:
        raise ValueError(f"no key template {name!r}")
    if bucket is not None and bucket not in t.buckets:
        raise ValueError(f"{name}: not a key of the {bucket} bucket")
    want = t.fields
    if "dt" in want:
        dt = run_dt(fields.get("run_id", fields.get("pipeline_id")))
        if fields.setdefault("dt", dt) != dt:
            raise ValueError(f"dt={fields['dt']!r}: the date of the ID is {dt}")
    if set(fields) != set(want):
        raise ValueError(f"{name}: expected the values {', '.join(want)}")
    for f in want:
        _check(f, fields[f], t.tail)
    if "stage" in want:
        stage, home = fields["stage"], stage_bucket(fields["stage"])
        if not (status_stage_ok(stage) if name == "status" else home in t.buckets and bucket in (None, home)):
            raise ValueError(f"stage={stage!r}: not a stage of {name} keys" + (f" in {bucket}" if bucket else ""))
        if name == "run" and home == "restricted" and not _restricted_run_file_ok(stage, fields["path"]):
            raise ValueError(
                f"path={fields['path']!r}: a restricted run folder holds only run.json, {stage}.log, "
                "boot-<attempt>.log and resume/state.json (it is readable)"
            )
    key = t.key.format(**fields)
    if len(key.encode("utf-8")) >= KEY_MAX_BYTES:
        raise ValueError(f"{name}: the key is {KEY_MAX_BYTES} bytes or longer")
    return key


@lru_cache(maxsize=None)
def _parsers() -> dict:
    """tier -> [(name, template, regex)], exact templates first, so a tail never takes a record's key."""
    out: dict = {}
    for name, t in TEMPLATES.items():
        rx = "".join(
            re.escape(lit) + ("" if not f else "(?P<%s>%s)" % (f, ".*" if f in ("path", "file") else _FIELDS[f]))
            for lit, f, _, _ in string.Formatter().parse(t.key)
        )
        out.setdefault(t.tier, []).append((name, t, re.compile(rx, re.S)))
    for v in out.values():
        v.sort(key=lambda x: "path" in x[1].fields)
    return out


_OUTPUT_CLIP = re.compile("outputs/clip_id=([^/]+)/")


def parse_key(bucket: str, key) -> Optional[dict]:
    """The template, tier and values of a key of the bucket, or None outside the layout. Readers trust keys over
    records, so only a key that key_for() builds again is inside."""
    if bucket not in BUCKETS:
        raise ValueError(f"bucket {bucket!r}: expected one of {', '.join(BUCKETS)}")
    if not isinstance(key, str):
        return None
    tier = key.split("/", 1)[0]
    for name, t, rx in _parsers().get(tier, ()):
        m = rx.fullmatch(key) if bucket in t.buckets else None
        if not m:
            continue
        values = m.groupdict()
        try:
            if key_for(name, bucket, **values) != key:
                continue
        except ValueError:
            continue
        out = {"template": name, "tier": tier, **values}
        if "clip" in values:
            out["clip_id"] = f"{values['drive_id']}-{values['window']}-{values['clip']}"
        elif name == "run":
            c = _OUTPUT_CLIP.match(values["path"])
            if c and (CLIP_ID_RE.fullmatch(c[1]) or UUID_RE.fullmatch(c[1])):
                out["clip_id"] = c[1]
        return out
    return None


def iam_match(pattern: str, key: str) -> bool:
    """True if an IAM resource pattern (relative to the bucket) matches key. * matches '/' too."""
    rx = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern)
    return re.fullmatch(rx, key, re.S) is not None


def restricted_readable(key: str) -> bool:
    """True if the payload read deny lets a role read the key. Its writers keep it under READABLE_MAX_BYTES."""
    return any(iam_match(p, key) for p in RESTRICTED_READABLE)


def run_prefix(stage, run_id, bucket=None) -> str:
    """runs/stage=<stage>/dt=<dt>/run_id=<run_id>/ in the bucket of the stage (stage_bucket)."""
    return key_for("run", bucket, stage=stage, run_id=run_id, path="")


# A stage of RUN_DIRS or an external stage, in a key and in a reference
STAGE_RE = re.compile("[a-z0-9][a-z0-9-]{0,40}")
_RUN_FOLDER_RE = re.compile(
    "".join(
        re.escape(lit) + ("(?P<%s>[^/]*)" % f if f else "") for lit, f, _, _ in string.Formatter().parse("runs/" + _RUN)
    )
)


def _stage_ok(stage) -> bool:
    return isinstance(stage, str) and STAGE_RE.fullmatch(stage) is not None


def run_folders(stage, run_id, bucket) -> tuple:
    """The folder of a run in the bucket, as a tuple of one key."""
    if bucket not in BUCKETS:
        raise ValueError(f"bucket {bucket!r}: expected one of {', '.join(BUCKETS)}")
    if not _stage_ok(stage) or not run_dir_ok(bucket, stage):
        raise ValueError(f"{stage!r}: not a run stage of the {bucket} bucket")
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"{str(run_id)[:80]!r}: not a run ID (a lower-case ULID)")
    return (run_prefix(stage, run_id, bucket),)


def find_run_folder(stage, run_id, bucket, exists) -> Optional[str]:
    return next((p for p in run_folders(stage, run_id, bucket) if exists(p)), None)


def parse_run_folder(bucket, key) -> Optional[dict]:
    """The run folder at the start of a key, or None. The path is not checked: the runners name their own files."""
    if bucket not in BUCKETS:
        raise ValueError(f"bucket {bucket!r}: expected one of {', '.join(BUCKETS)}")
    if not isinstance(key, str):
        return None
    m = _RUN_FOLDER_RE.match(key)
    got = parse_key(bucket, m.group(0)) if m else None
    if not got or got["template"] != "run":
        return None
    return {"stage": got["stage"], "run_id": got["run_id"], "prefix": m.group(0), "path": key[m.end() :]}


def parse_run_ref(text, stage=None) -> tuple:
    """(stage, run_id) of <run_id>, <stage>/<run_id>, a run folder key or its s3:// URI. stage: the stage that the
    reference must name, which a bare run ID gets."""
    if not isinstance(text, str) or not text or _CTRL.search(text):
        raise ValueError(f"{str(text)[:80]!r}: not a run reference")
    if stage is not None and not _stage_ok(stage):
        raise ValueError(f"stage {stage!r}: not a run folder stage")
    key = text
    if text.startswith("s3://"):
        name, _, key = text[len("s3://") :].partition("/")
        if not name or not key.startswith("runs/"):
            raise ValueError(f"{text[:80]!r}: expected s3://<bucket>/runs/…")
    if key.startswith("runs/"):
        folder = key if key.endswith("/") else key + "/"
        got = next((p for p in (parse_run_folder(b, folder) for b in BUCKETS) if p), None)
        if not got or got["path"]:
            raise ValueError(f"{text[:80]!r}: not a run folder")
        named, run_id = got["stage"], got["run_id"]
    else:
        parts = key.split("/")
        if len(parts) == 3 and parts[2] == "":  # <stage>/<run_id>/
            del parts[2]
        if len(parts) > 2 or (len(parts) == 2 and not _stage_ok(parts[0])):
            raise ValueError(f"{text[:80]!r}: expected <run_id>, <stage>/<run_id> or a run folder")
        named, run_id = (parts[0], parts[1]) if len(parts) == 2 else (None, parts[0])
    run_id = run_id_of(run_id)
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"{text[:80]!r}: {run_id[:80]!r} is not a run ID (a ULID)")
    if stage is not None and named not in (None, stage):
        raise ValueError(f"{text[:80]!r}: a run of {named}, not of {stage}")
    return (stage if named is None else named), run_id


def register_key(run_id) -> str:
    """The run's register record in the data lake: identity and inputs, write-once."""
    return key_for("register", run_id=run_id)


def status_key(stage, run_id) -> str:
    """The run's status record in the data lake, for a run of any bucket or Region."""
    return key_for("status", stage=stage, run_id=run_id)


def pipeline_key(pipeline_id) -> str:
    return key_for("pipeline", pipeline_id=pipeline_id)


def drive_key(drive_id) -> str:
    return key_for("drive", drive_id=drive_id)


def source_key(source) -> str:
    return key_for("source", source=source)


def licence_key(source, n) -> str:
    """catalog/licences/<source>-l<NNN>.json: licence record n of a source (written once; the highest n applies)."""
    return key_for("licence", licence_record=f"{source}-l{_num(n, 3, 'licence')}")


def vehicle_key(vehicle_id) -> str:
    return key_for("vehicle", vehicle_id=vehicle_id)


def rig_revision_key(rig_id, n) -> str:
    """catalog/rig-revisions/<rig_id>-r<NN>.json: hardware revision n of a rig."""
    return key_for("rig_revision", rig_id=rig_id, rig_rev=_num(n, 2, "rig_rev"))


def calibration_key(rig_id, n) -> str:
    """catalog/calibrations/<rig_id>-cal<NNN>.json"""
    return key_for("calibration", calibration_id=f"{rig_id}-cal{_num(n, 3, 'calibration')}")


def mount_key(rig_id, n) -> str:
    """catalog/mounts/<rig_id>-m<NNN>.json: one rig revision on one vehicle."""
    return key_for("mount", mount_id=f"{rig_id}-m{_num(n, 3, 'mount')}")


def erasure_key(erasure_id) -> str:
    """The tombstone of an erasure. Its ID comes from the scope, so a resumed erasure finds it directly."""
    return key_for("erasure", erasure_id=erasure_id)


def drive_tombstone_key(drive_id) -> str:
    return erasure_key(f"drive-{drive_id}")


def clip_tombstone_key(uuid) -> str:
    """The permanent fence of an erased PhysicalAI-AV clip (it has no drive record)."""
    return erasure_key(f"clip-{uuid}")


def source_tombstone_key(source) -> str:
    """The permanent fence of an erased source."""
    return erasure_key(f"source-{source}")


def private_drive_key(drive_id) -> str:
    """The private drive record in the restricted bucket: only the ingest extract role reads it."""
    return key_for("private_drive", drive_id=drive_id)


def drive_prefix(tier, source, drive_id, run_id=None) -> str:
    """<tier>/source=<src>/drive_id=<id>/[run_id=<id>/] of a drive-keyed folder tier."""
    if tier not in {p.split("/", 1)[0] for v in DRIVE_PREFIXES.values() for p in v if p.endswith("/")}:
        raise ValueError(f"{tier!r}: not a drive-keyed folder tier")
    _check("source", source)
    _check("drive_id", drive_id)
    out = f"{tier}/source={source}/drive_id={drive_id}/"
    if run_id is None:
        return out
    if tier not in _RUN_ID_TIERS:
        raise ValueError(f"{tier}/ has no run_id folder")
    _check("run_id", run_id)
    return f"{out}run_id={run_id}/"


def payload_key(tier, source, drive_id, path, run_id=None) -> str:
    """A payload file in raw/ (no run_id), extracted/ or ncore/. Refuses a reserved name."""
    if tier not in ("raw", "extracted", "ncore") or tier == "raw" and run_id is not None:
        raise ValueError(f"{tier!r}: expected raw (no run_id), extracted or ncore")
    if not payload_name_ok(path):
        raise ValueError(f"payload {path!r}: not a payload file name (a reserved name or a bad segment)")
    ids = {} if tier == "raw" else {"run_id": run_id}
    return key_for(tier, source=source, drive_id=drive_id, path=path, **ids)


def upload_key(source, drive_id) -> str:
    """raw/…/upload.json: the upload's files, sizes, sha256 and t_ns (readable)."""
    return key_for("upload", source=source, drive_id=drive_id)


def origin_key(source, path) -> str:
    """raw/source=<src>/origin/<path>: a staged origin file (payload), or with path '' its prefix."""
    return key_for("origin", source=source, path=path)


def rig_yaml_key(source, drive_id) -> str:
    """raw/…/rig.yaml: the recording job's input, written last (readable)."""
    return key_for("rig_yaml", source=source, drive_id=drive_id)


def qc_key(passed, source, drive_id, file) -> str:
    """validated/ or quarantine/ …/<file>.qc.json of one raw file (readable). Only a bool: a validated/ key starts
    GPU jobs."""
    if not isinstance(passed, bool):
        raise ValueError(f"passed={passed!r}: expected True or False")
    return key_for("validated" if passed else "quarantine", source=source, drive_id=drive_id, file=file)


def extracted_record_key(source, drive_id, run_id, name) -> str:
    """extracted/…/run_id=<id>/<name>, name in EXTRACTED_RECORDS (readable)."""
    return key_for("extracted_record", source=source, drive_id=drive_id, run_id=run_id, record=name)


def ncore_checks_key(source, drive_id, run_id) -> str:
    """ncore/…/run_id=<id>/checks/checks.json (readable; the projection images beside it are payload)."""
    return key_for("ncore_checks", source=source, drive_id=drive_id, run_id=run_id)


# As NAME of scripts/alpamayo2edge/samples.py
SAMPLE_SET_NAME_RE = re.compile("^[A-Za-z0-9_-]{1,64}$")


def ncore_samples_prefix(source, drive_id, run_id, name) -> str:
    """ncore/…/run_id=<id>/samples/<name>/ of the artifacts bucket: a sample set made from the NCore run."""
    if not isinstance(name, str) or not SAMPLE_SET_NAME_RE.fullmatch(name):
        raise ValueError(f"name={str(name)[:80]!r}: a sample set's name is 1-64 of [A-Za-z0-9_-]")
    return key_for("ncore", "artifacts", source=source, drive_id=drive_id, run_id=run_id, path=f"samples/{name}/")


# The sequence/ of an NCore run that data samples reads (as stages.py NCORE_INPUT_PREFIXES)
_SEQUENCE_NCORE = re.compile(
    "ncore/source=(?P<source>" + _SOURCE + ")/drive_id=(?P<drive_id>" + _DRIVE + ")/run_id=(?P<run_id>" + _ULID + ")/"
    "sequence/"
)


# As SOURCE_SEQUENCE of scripts/alpamayo2edge/samples.py
SEQUENCE_DEPTH = 32


def sequence_folder(key) -> Optional[dict]:
    """{source, drive_id, run_id} of ncore/…/run_id=<id>/sequence/, {"folder": key} of a datasets/ folder, else
    None. A folder holds no samples, recipe or labelling segment: the staged outputs use those."""
    if not isinstance(key, str) or len(key.encode("utf-8")) >= KEY_MAX_BYTES // 2:
        return None
    m = _SEQUENCE_NCORE.fullmatch(key)
    if m:
        try:
            if key_for("ncore", "artifacts", path="sequence/", **m.groupdict()) == key:
                return m.groupdict()
        except ValueError:
            return None
        return None
    rest = key[len("datasets/") :] if key.startswith("datasets/") else ""
    segs = rest[:-1].split("/") if rest.endswith("/") else []
    ok = (
        rest != "/"
        and _data_path_ok(rest)
        and 1 <= len(segs) <= SEQUENCE_DEPTH
        and not {"samples", "recipe", "labelling"} & set(segs)
    )
    return {"folder": key} if ok else None


def sequence_samples_prefix(key, name) -> str:
    """Where data samples stages a set of the sequence folder key: under ncore/*, its role's one write prefix."""
    got = sequence_folder(key)
    if got is None:
        raise ValueError(f"{str(key)[:120]!r}: not ncore/…/run_id=<id>/sequence/ or a folder of datasets/")
    if "folder" not in got:
        return ncore_samples_prefix(got["source"], got["drive_id"], got["run_id"], name)
    if not isinstance(name, str) or not SAMPLE_SET_NAME_RE.fullmatch(name):
        raise ValueError(f"name={str(name)[:80]!r}: a sample set's name is 1-64 of [A-Za-z0-9_-]")
    return key_for("ncore_datasets", "artifacts", path=key[len("datasets/") :] + f"samples/{name}/")


def sequence_recipe_prefix(key, name) -> str:
    """sequence_samples_prefix() with recipe/<name>/: the Alpamayo 2 Edge SFT recipe (data samples --format recipe)."""
    return sequence_samples_prefix(key, name)[: -len(f"samples/{name}/")] + f"recipe/{name}/"


def sequence_labelling_prefix(key, name) -> str:
    """sequence_samples_prefix() with labelling/<name>/: the labelling package (pai labels export)."""
    return sequence_samples_prefix(key, name)[: -len(f"samples/{name}/")] + f"labelling/{name}/"


def map_native_key(source, drive_id, run_id, name) -> str:
    """maps/…/run_id=<id>/native/<name>: a source's own map file of an imported drive."""
    return key_for("maps", source=source, drive_id=drive_id, run_id=run_id, path=MAP_NATIVE + name)


def map_xodr_key(source, drive_id, run_id) -> str:
    """maps/…/run_id=<id>/map.xodr: an imported drive's map in its scene frame (a SCENE_MAP)."""
    return key_for("map_xodr", source=source, drive_id=drive_id, run_id=run_id)


def map_check_key(source, drive_id, run_id) -> str:
    """maps/…/run_id=<id>/map_check.json: the map check's output of that map.xodr."""
    return key_for("map_check", source=source, drive_id=drive_id, run_id=run_id)


def clips_prefix(source, drive_id, window=WINDOW_SECONDS) -> str:
    return key_for("clips", source=source, drive_id=drive_id, window=_window(window))


def clips_index_key(source, drive_id, window=WINDOW_SECONDS) -> str:
    """clips.json: the drive's clip index, created once when every expected camera is done."""
    return key_for("clips_index", source=source, drive_id=drive_id, window=_window(window))


def clip_done_key(source, drive_id, camera, window=WINDOW_SECONDS) -> str:
    """done/<camera>.json: the completion record of one camera's split."""
    return key_for("clip_done", source=source, drive_id=drive_id, window=_window(window), camera=camera)


def clip_dir(source, drive_id, n, window=WINDOW_SECONDS) -> str:
    """clip=<NNNNNN>/: clip n, one <camera>.mp4 and its sidecars per camera."""
    return key_for("clip", source=source, drive_id=drive_id, window=_window(window), clip=_num(n, 6, "clip"), path="")


# One camera's files in a clip folder. Longest first, so that <camera>.captions.json is never <camera>.json.
CLIP_FILES = ("captions.json", "tags.json", "json", "mp4")


def clip_file(source, drive_id, n, camera, kind="mp4", window=WINDOW_SECONDS) -> str:
    """clip=<NNNNNN>/<camera>.<kind>: one camera's video or sidecar of clip n (kind: CLIP_FILES)."""
    if kind not in CLIP_FILES:
        raise ValueError(f"kind={kind!r}: expected one of {', '.join(CLIP_FILES)}")
    _check("camera", camera)
    return clip_dir(source, drive_id, n, window) + f"{camera}.{kind}"


def parse_clip_file(bucket: str, key) -> Optional[dict]:
    """parse_key() of clip=<NNNNNN>/<camera>.<kind>, with its camera and kind, or None."""
    p = parse_key(bucket, key)
    name = p.get("path", "") if p and p["template"] == "clip" else ""
    kind = next((k for k in CLIP_FILES if name.endswith("." + k)), None)
    camera = name[: -len(kind) - 1] if kind else ""
    if "/" in name or not _FIELD_RES["camera"].fullmatch(camera):
        return None
    return {**p, "camera": camera, "kind": kind}


# The text check of captions and tags (scripts/cosmos3/text_guard.py). A caption that did not pass is withheld (null).
# From CAPTION_SCHEMA on, each caption entry and each caption-job tags entry holds its verdict (text_guardrail).
TEXT_VERDICTS = ("pass", "blocked", "error")
TEXT_WITHHELD = "text-guardrail"
CAPTION_SCHEMA = 2


def _passed(entry: dict) -> bool:
    g = entry.get("text_guardrail")
    return isinstance(g, dict) and g.get("verdict") == TEXT_VERDICTS[0]


def caption_text(doc, name) -> Optional[str]:
    """The caption of clip name in a captions document, or None: the one rule of every caption reader."""
    if not isinstance(doc, dict) or not isinstance(doc.get("clips"), list):
        return None
    entry = next((c for c in doc["clips"] if isinstance(c, dict) and c.get("name") == name), None)
    if entry is None or "withheld" in entry:
        return None
    text = entry.get("caption")
    if not isinstance(text, str) or not text.strip():
        return None
    return text if _passed(entry) else None


def tags_count(entry, caption_counts) -> bool:
    """Whether a clip's tags entry counts: only beside a caption that counts, and with its own text_guardrail pass if
    it has one."""
    return bool(caption_counts) and isinstance(entry, dict) and ("text_guardrail" not in entry or _passed(entry))


def checkpoint_prefix(stage, run_id, step=None) -> str:
    """checkpoints/stage=/dt=/run_id=/ of a run, and step=<NNNNNNNNNN>/ below it."""
    if step is None:
        return key_for("checkpoints", stage=stage, run_id=run_id)
    return key_for("checkpoint", stage=stage, run_id=run_id, step=_num(step, 10, "step"), path="")


def dataset_prefix(kind, name, version) -> str:
    """datasets/<kind>/dataset=<name>/version=v<NNN>/ (kind in DATASET_KINDS)."""
    return key_for("dataset", kind=kind, dataset=name, version="v" + _num(version, 3, "version"), path="")


def scenario_prefix(name, sha12) -> str:
    """datasets/scenarios/<name>/<sha12>/: a compiled scenario folder, named by the sha256 of its scenario.json."""
    return key_for("scenario", name=name, sha12=sha12, path="")


def eval_set_prefix(name, version) -> str:
    """One version of a retrieval eval set, in the data lake."""
    return key_for("eval_set", dataset=name, version="v" + _num(version, 3, "version"), path="")


def registry_key(component, version_key) -> str:
    return key_for("registry", component=component, version_key=version_key)


def registry_prefix(component=None) -> str:
    """registry/, or registry/component=<c>/ (the versions of one component), for a listing."""
    if component is None:
        return TEMPLATES["registry"].tier + "/"
    _check("component", component)
    return TEMPLATES["registry"].key.split("version=", 1)[0].format(component=component)


def model_run_prefix(family, model, run_id) -> str:
    """models/family=/model=/run_id=/ in the artifacts bucket: a promoted export of a run."""
    return key_for("model_run", family=family, model=model, run_id=run_id, path="")


def model_rev_prefix(family, model, rev) -> str:
    """models/family=/model=/rev=/ in the data lake: third-party model files by pinned revision."""
    return key_for("model_rev", family=family, model=model, rev=rev, path="")


def fill_marker_key(name, rev, bucket=None) -> str:
    """cache-fill/markers/<name>@<rev> of a pins/cache.json model."""
    return key_for("fill_marker", bucket, name=name, rev=rev)


@lru_cache(maxsize=None)
def _constants():
    """stacks/constants.py, loaded by path when a bucket name is needed: the rest of this file loads alone."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_pai_constants", os.path.join(os.path.dirname(os.path.abspath(__file__)), "constants.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bucket_name(purpose, account, region) -> str:
    """The default name of a data bucket (BUCKET_NAME of stacks/constants.py)."""
    if purpose not in BUCKETS:
        raise ValueError(f"bucket {purpose!r}: expected one of {', '.join(BUCKETS)}")
    return _constants().BUCKET_NAME.format(purpose=purpose, account=account, region=region)


def layout_json() -> dict:
    """_layout/layout.json, the same in every bucket, for people, agents and bash."""
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "stacks/layout.py",
        "bucket_name": _constants().BUCKET_NAME,
        "buckets": {
            b: {
                "tiers": {t: x._asdict() for t, x in TIERS[b].items()},
                "run_dirs": list(RUN_DIRS[b]),
                "drive_prefixes": list(DRIVE_PREFIXES[b]),
            }
            for b in BUCKETS
        },
        "status_stages": list(STATUS_STAGES),
        "find_rules": dict(FIND_RULES),
        "templates": {
            n: {"buckets": list(t.buckets), "key": t.key, **({"tail": t.tail} if t.tail else {})}
            for n, t in TEMPLATES.items()
        },
        "values": {k: f"^{v}$" for k, v in _FIELDS.items()},
        "paths": {"segment": f"^{_SEGMENT.pattern}$", "reserved_names": list(RESERVED_NAMES)},
        "key_max_bytes": KEY_MAX_BYTES,
        "ids": {
            "run_id": RUN_ID_RE.pattern,
            "drive_id": DRIVE_ID_RE.pattern,
            "opaque_drive_id": OPAQUE_DRIVE_ID_RE.pattern,
            "readable_drive_id": READABLE_DRIVE_ID_RE.pattern,
            "clip_id": CLIP_ID_RE.pattern,
            "source": SOURCE_RE.pattern,
            "uuid": UUID_RE.pattern,
        },
        "window_seconds": WINDOW_SECONDS,
        "pii": {
            "tag": PII_TAG,
            "classes": list(PII_CLASSES),
            "missing": PII_CLASSES[0],
            "readable": list(PII_READABLE),
            "run_meta": RUN_META,
            "prefixes": {b: list(p) for b, p in PII_PREFIXES.items()},
        },
        "restricted": {
            "readable": list(RESTRICTED_READABLE),
            "readable_max_bytes": READABLE_MAX_BYTES,
            "cameras": RESTRICTED_CAMERAS,
            "private": RESTRICTED_PRIVATE,
        },
        "lifecycle_defaults": {k: d._asdict() for k, d in LIFECYCLE_DEFAULTS.items()},
        "archive_prefixes": list(ARCHIVE_PREFIXES),
        "standard_prefixes": list(STANDARD_PREFIXES),
        "enums": {
            "dataset_kinds": list(DATASET_KINDS),
            "calibration_kinds": list(CALIBRATION_KINDS),
            "statuses": list(STATUSES),
            "final_statuses": list(FINAL_STATUSES),
            "verdicts": list(VERDICTS),
            "drive_statuses": list(DRIVE_STATUSES),
            "erasure_statuses": list(ERASURE_STATUSES),
            "metadata_policies": list(METADATA_POLICIES),
            "drive_id_formats": list(DRIVE_ID_FORMATS),
            "extracted_records": list(EXTRACTED_RECORDS),
        },
        "transitions": {k: list(v) for k, v in TRANSITIONS.items()},
    }


def env() -> dict:
    """The values of layout.env (LAYOUT_<NAME>)."""
    doc = layout_json()
    out = {
        "SCHEMA_VERSION": doc["schema_version"],
        "BUCKET_NAME": doc["bucket_name"],
        "BUCKETS": list(BUCKETS),
        "STATUS_STAGES": doc["status_stages"],
        "WINDOW_SECONDS": doc["window_seconds"],
        "KEY_MAX_BYTES": doc["key_max_bytes"],
    }
    out.update({"T_" + n: t["key"] for n, t in doc["templates"].items()})
    out.update({"RUN_DIRS_" + b: x["run_dirs"] for b, x in doc["buckets"].items()})
    out.update({"ID_" + n: p for n, p in doc["ids"].items()})
    out.update({"PII_" + k: v for k, v in doc["pii"].items() if k != "prefixes"})
    out.update({"ENUM_" + k: v for k, v in doc["enums"].items()})
    return {"LAYOUT_" + k.upper(): " ".join(v) if isinstance(v, list) else str(v) for k, v in out.items()}


def env_file() -> str:
    """layout.env in single quotes. The last line LAYOUT__END=1 shows a reader that it read the whole file."""
    lines = ["# Generated file (stacks/layout.py). Do not edit it."]
    for k, v in env().items():
        if not re.fullmatch("LAYOUT_[A-Z0-9_]+", k) or "'" in v or "\n" in v:
            raise ValueError(f"{k}: not a value that layout.env can hold")
        lines.append(f"{k}='{v}'")
    return "\n".join(lines + ["LAYOUT__END=1"]) + "\n"


_BUCKET_NOTES = {
    "restricted": "Everything before anonymisation; every object is unredacted. A bucket-policy deny refuses payload "
    "reads to every role except the ingest jobs: only the readable keys below can be read.",
    "datalake": "Anonymised data, clips and the one catalogue of every bucket and Region. Every object has the "
    "pai-pii tag.",
    "artifacts": "The compute zone of one GPU Region: run outputs, copies, datasets, checkpoints, models, code and "
    "caches.",
}


def readme_text(bucket: str) -> str:
    """_layout/README.txt of one bucket: what each top folder holds."""
    if bucket not in BUCKETS:
        raise ValueError(f"bucket {bucket!r}: expected one of {', '.join(BUCKETS)}")
    width = max(len(t) for t in TIERS[bucket]) + 2
    lines = [
        f"The {bucket} bucket of pai-auto, the Physical AI Toolchain for Autonomous Vehicles on AWS.",
        "",
        _BUCKET_NOTES[bucket],
        "",
        "Top folders:",
    ]
    lines += [f"  {t + '/':<{width}} {x.note}" for t, x in TIERS[bucket].items()]
    lines += [
        "",
        "Keys:",
        "  - A data folder names its value: source=, drive_id=, window=, clip=, stage=, dt=, run_id= and others.",
        "  - A run ID is a ULID in lower case. dt=YYYY-MM-DD is the UTC date of the run ID's own time.",
        f"  - The records of a run are in the data lake bucket: {TEMPLATES['register'].key} (the inputs) and "
        f"{TEMPLATES['status'].key} (the status).",
        f"  - Every object has the tag {PII_TAG} ({', '.join(PII_CLASSES)}). An object without it counts as "
        f"{PII_CLASSES[0]}.",
    ]
    if bucket == "restricted":
        lines += ["", "Readable keys (an IAM * matches any characters, '/' included):"]
        lines += [f"  {p}" for p in RESTRICTED_READABLE]
    lines += [
        "",
        "Every template, value rule and enum: _layout/layout.json (from stacks/layout.py; the design is "
        "docs/design/s3-layout.md).",
    ]
    return "\n".join(lines).replace("{", "<").replace("}", ">") + "\n"


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["layout.json"]:
        sys.stdout.write(json.dumps(layout_json(), indent=2) + "\n")
    elif args == ["layout.env"]:
        sys.stdout.write(env_file())
    elif len(args) == 2 and args[0] == "README.txt" and args[1] in BUCKETS:
        sys.stdout.write(readme_text(args[1]))
    elif len(args) == 4 and args[0] == "run-folders":
        # For bash: the folder of run_folders(), one line. The run can be any reference that parse_run_ref() reads,
        # so that a runner passes RESUME_FROM or NUREC_RUN as it came.
        try:
            ref_stage, ref_id = parse_run_ref(args[3], args[2])
            sys.stdout.write("".join(p + "\n" for p in run_folders(ref_stage, ref_id, args[1])))
        except ValueError as e:
            sys.exit(f"run-folders: {e}")
    else:
        sys.exit(
            f"usage: python3 stacks/layout.py layout.json | layout.env | README.txt {{{'|'.join(BUCKETS)}}} | "
            f"run-folders <{'|'.join(BUCKETS)}> <stage> <run>"
        )
