"""What read commands and the UI may open: bucket prefixes, ID formats, object kinds and size caps.
The restricted bucket's payload read deny lets roles read only the keys of stacks/layout.py restricted_readable, so a
read opens only those. Its folders can be listed: a list shows key names only."""

from __future__ import annotations

import os
import re

from pipeline_cli.core import repo
from pipeline_cli.core.errors import BadKey, KeyRefused

BUCKETS = {
    "gpu": ("artifacts", "bucket"),
    "lake": ("datalake", "bucket"),  # contract component, key
    "restricted": ("datalake", "restricted-bucket"),
}
CATALOG_RECORDS = tuple(
    f"catalog/{t}/" for t in ("sources", "licences", "vehicles", "rig-revisions", "calibrations", "mounts", "drives")
)
ALLOWED_PREFIXES = {
    "gpu": ("runs/", "datasets/", "clips/", "ncore/", "registry/"),
    "lake": (
        "raw/",
        "validated/",
        "quarantine/",
        "anonymised/",
        "clips/",
        "extracted/",
        "runs/",
        "lineage/brief/",
        "catalog/runs/",
        "catalog/pipelines/",
        "catalog/status/",
        *CATALOG_RECORDS,
        # The data-lake fill's markers and word-list tars, the only objects of that tier (cache-fill D3, D4)
        "cache-fill/markers/",
        "models/family=",
    ),
    "restricted": ("raw/", "validated/", "quarantine/", "extracted/", "ncore/", "runs/", "inventory/", "_layout/"),
}
# Input videos outside a run's folder that its page plays. None of the restricted bucket: an original never plays.
# Each key passes check_key too
INPUT_VIDEO_PREFIXES = {"gpu": ("clips/", "runs/stage=scenario/"), "lake": ("clips/",), "restricted": ()}
# The desktop's workspace backups are personal state. Its reviewed label sets stay visible
HIDDEN_PREFIXES = {"gpu": ("runs/desktop/",), "lake": (), "restricted": ()}
SHOWN_UNDER_HIDDEN = {"gpu": ("runs/desktop/labels/",), "lake": (), "restricted": ()}

# Use fullmatch: `$` of a match() lets a trailing newline through. The run folder rules come from stacks/layout.py
_layout = repo.layout()
RUN_ID = _layout.RUN_ID_RE
DIR = _layout.STAGE_RE
DRIVE = re.compile(r"[A-Za-z0-9._-]{1,128}")  # raw/<drive>/ of the data lake
JOB_ID = re.compile(r"[A-Za-z0-9-]{1,64}(?::[0-9]{1,5})?")  # a Batch job ID, or an array child's <id>:<index>
EXEC_ARN = re.compile(r"arn:aws[a-z-]*:states:[a-z0-9-]+:\d{12}:execution:[A-Za-z0-9_-]{1,80}:[A-Za-z0-9_-]{1,80}")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")

# Any other kind is listed only (no download route)
VIDEO = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm"}
IMAGE = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}
TEXT = {
    ".log",
    ".txt",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".yaml",
    ".yml",
    ".md",
    ".xml",
    ".xodr",
    ".xosc",
    ".py",
    ".sh",
    ".toml",
    ".cfg",
    ".ini",
    ".out",
    ".err",
    ".sha256",
    ".sha256sums",
}
# Text without a text extension: alpamayo-export's onnx/SHA256SUMS, and the NOTICE and LICENSE.<licence> that go with a
# model made from Alpamayo weights (scripts/lineage/model_licence.py)
TEXT_NAMES = {"SHA256SUMS", "NOTICE"}
TEXT_PREFIX = "LICENSE."
HTML = {".html", ".htm"}

TEXT_MAX = 1 << 20  # bytes of a text read (one Range request)
HTML_MAX = 5 << 20  # bytes of an HTML object the UI serves (sandboxed)
MAX_LIST = 2000  # objects of one listing
# When a run folder's listing stops at MAX_LIST (a render's raw frames): the objects of each folder it did not reach,
# and how many such folders (lib/runs.py run_files)
SUB_LIST = 100
SUB_FOLDERS = 20
EXEC_PAGE = 100  # executions per state machine (one ListExecutions page)


def hidden(where: str, key: str) -> bool:
    return key.startswith(HIDDEN_PREFIXES[where]) and not key.startswith(SHOWN_UNDER_HIDDEN[where])


def check_key(where: str, key: str) -> None:
    """BadKey for a malformed alias or key, KeyRefused unless a read may open it."""
    if where not in BUCKETS:
        raise BadKey("the bucket is gpu, lake or restricted")
    if not key or len(key) > 1024 or _CTRL.search(key):
        raise BadKey(f"bad key {key[:80]!r}")
    if not key.startswith(ALLOWED_PREFIXES[where]):
        raise KeyRefused(f"{where}: only {', '.join(ALLOWED_PREFIXES[where])}")
    if where == "restricted" and not key.endswith("/") and not _layout.restricted_readable(key):
        raise KeyRefused(f"{key[:80]}: a payload of the restricted bucket (only the ingest jobs read it)")
    if hidden(where, key):
        raise KeyRefused(f"{key[:80]}: this prefix is not shown (docs/pipeline-ui.md)")


def parse_ref(ref: str) -> tuple[str, str]:
    """STAGE/RUN_ID, a run folder key or its s3:// URI → (dir, run_id), else BadKey.
    An upper-case ULID gives the lower-case ID of the keys."""
    try:
        d, run_id = _layout.parse_run_ref(ref.strip("/") if isinstance(ref, str) else ref)
    except ValueError:
        d = None
    if d is None:
        raise BadKey(f"{str(ref)[:80]!r} is not STAGE/RUN_ID, a run folder or its s3:// URI")
    return d, run_id


def started(line: str, seen: dict[str, str]) -> None:
    """Record the `started: <ARN>`, `RUN_ID=` and `RUN_URI=` lines of bin/pipeline-run.sh and bin/run-gpu.sh. The
    first of each counts: the runner log can print the same shapes, and they must not change the run that decides the
    echo. A RUN_URI= after a RUN_ID= counts only for that run: a batch without its own folder echoes its launches'
    lines (flywheel-ops D9)."""
    if line.startswith("started: ") and EXEC_ARN.fullmatch(arn := line[len("started: ") :].strip()):
        seen.setdefault("arn", arn)
    elif line.startswith("RUN_ID="):
        seen.setdefault("run_id", line[len("RUN_ID=") :].strip())
    elif line.startswith("RUN_URI=") and "run_uri" not in seen:
        uri = line[len("RUN_URI=") :].strip()
        if "run_id" not in seen or _run_of(uri) == seen["run_id"]:
            seen["run_uri"] = uri


def _run_of(uri: str) -> str | None:
    try:
        return parse_ref(uri)[1]
    except BadKey:
        return None


def started_ref(seen: dict[str, str]) -> str | None:
    """The REF of `runs watch`: <dir>/<run-id> of RUN_URI=, else the execution's name."""
    try:
        return "/".join(parse_ref(seen.get("run_uri") or ""))
    except BadKey:
        return seen["arn"].rsplit(":", 1)[-1] if seen.get("arn") else None


def kind_of(key: str) -> str:
    """How the UI shows an object, and which route may stream it."""
    name = key.rsplit("/", 1)[-1]
    if name in TEXT_NAMES or name.startswith(TEXT_PREFIX):
        return "text"
    ext = os.path.splitext(key.lower())[1]
    if ext in VIDEO:
        return "video"
    if ext in IMAGE:
        return "image"
    if ext in HTML:
        return "html"
    if ext in TEXT:
        return "text"
    return "other"
