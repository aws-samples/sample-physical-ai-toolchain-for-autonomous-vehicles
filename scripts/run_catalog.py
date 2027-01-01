#!/usr/bin/env python3
"""run_catalog.py: run IDs, the run register and the run status records of the one catalogue (catalog/ in the data
lake bucket of the home Region; docs/design/s3-layout.md).

The operator, the CLI's readers, the runner Lambda and the GPU hosts share these rules. Standard library and Python 3.8
syntax only (boto3 only in Boto3Store and host_store()). Every deploy puts layout.py and stages.py next to this file.
The runner commands (claim, interrupt, finish) need no stages.py.

Exit codes: 0 = done, 1 = refused (allocate: also no record), 2 = usage error, 3 = no client, no catalogue or an S3
refusal (clock: WARN. finish: no run.json, the runner may copy it the old way), 4 = interrupt found no stop from
outside.
"""

from __future__ import annotations

import argparse
import datetime
import email.utils
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import NamedTuple, Optional

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, *paths):
    """The module of the first file that exists, by path: no package and no change of sys.path."""
    for p in paths:
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"{name}: none of {', '.join(paths)}")


L = _load("_pai_layout", os.path.join(HERE, "layout.py"), os.path.join(HERE, "..", "stacks", "layout.py"))


@lru_cache(maxsize=None)
def stages():
    """stacks/sfn_runner/stages.py, for the commands and the operator's scripts: the library gets its values as
    parameters."""
    return _load(
        "_pai_stages", os.path.join(HERE, "stages.py"), os.path.join(HERE, "..", "stacks", "sfn_runner", "stages.py")
    )


# A reader refuses a record version that it does not know
SCHEMA_VERSION = 1
# runtime: a Lambda runtime (search). batch: a Batch job of an EventBridge rule. hyperpod: a SLURM job submitted by
# hand. local: a launcher on the operator's computer writes the run (bin/search_save.py).
BACKENDS = ("ec2", "sfn-ec2", "sfn-batch", "sfn-hyperpod", "sfn-lambda", "runtime", "batch", "hyperpod", "local")
# A 412 on a new random ID: the register holds it, so try another ID
COLLISION_TRIES = 3
RECORD_MAX_BYTES = 256 * 1024
# run.json lists up to 1000 objects per output (MAX_OBJECTS of scripts/lineage/run_manifest.py), so its limit is
# larger than a record's
RUN_JSON_MAX_BYTES = 16 * 1024 * 1024
# Run records hold IDs and status, no drive data
RECORD_PII = "none"
PHYSICALAI_AV = "physicalai-av"
COMPUTE_KEYS = ("instance_id", "instance_type", "batch_job_id", "batch_attempt", "sfn_execution", "slurm_job_id")
EC2_STOPPED = ("terminated",)
# A reclaimed Spot instance that is shutting-down can still write. The launch templates terminate on a shutdown, so
# claim_waiting polls until terminated, up to CLAIM_WAIT_S (a slow GPU shutdown) inside the new billing guard.
EC2_STOPPING = "shutting-down"
CLAIM_WAIT_S = 600
CLAIM_POLL_S = 20
BATCH_FINAL = ("SUCCEEDED", "FAILED")
SFN_FINAL = ("SUCCEEDED", "FAILED", "TIMED_OUT", "ABORTED")
SLURM_FINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "PREEMPTED", "OUT_OF_MEMORY", "BOOT_FAIL")
# scripts/hyperpod/sfn_inbox.sh writes {run_id, slurm_job_id, state, updated_at} of each job that it submits, in the
# artifacts bucket of the cluster's Region
HYPERPOD_JOBS = "state/hyperpod/jobs/"
# Bash's exit code after SIGTERM: Batch stops a container with it on a Spot reclaim, SLURM a job on a preemption
SIGTERM_EXIT = 143
# Statuses that only readers work out: lost (not final, deadline_at passed, no run.json) and unknown (a register
# record with neither a status record nor run.json)
VIEW_STATUSES = L.STATUSES + ("lost", "unknown")

# Launch variables -> how the register reads them (the inputs of a run):
#   av-clips  PhysicalAI-AV clip IDs        scenes  NVIDIA scene IDs (PhysicalAI-AV)    rev  the PhysicalAI-AV revision
#   keys      S3 URIs or keys of clips, datasets and run outputs (layout keys)
#   drive     a drive ID or a split's label run:<stage>  a run of that stage            run  a run of the run's stage
# A run reference (a run ID, or <stage>/<run-id>) makes that run a parent. ALPAMAYO_SAMPLES and ALPAMAYO_RECIPE are
# keys, so the register records their datasets and drives for pai data erase. A test checks that the map covers
# stages.LOOKUP and every run reference of stages.FORMATS.
INPUT_KEYS = {
    "CLIP_ID": "av-clips",
    "CLIP_IDS": "av-clips",
    "TRAIN_CLIPS": "av-clips",
    "EVAL_CLIPS": "av-clips",
    "SCENE_IDS": "scenes",
    "HF_DATASET_REV": "rev",
    "CLIPS": "keys",
    "CLIP_S3": "keys",
    "CLIPS_PREFIX": "keys",
    "CLIPS_INDEX": "keys",
    "DATASET_S3": "keys",
    "NCORE_S3": "keys",
    "SCENE_USDZ": "keys",
    "LABELS_S3": "keys",
    "QUERY_CLIP": "keys",
    "INGEST_KEY": "keys",
    "ALPAMAYO_SAMPLES": "keys",
    "ALPAMAYO_RECIPE": "keys",
    "DRIVE": "drive",
    "NUREC_RUN": "run:nurec",
    "ALPAGYM_RUN": "run:alpagym",
    "AUTOLABEL_RUN": "run:autolabel",
    "WSM_RUN": "run:cosmos3",
    "TRANSFER_AUTO_RUN": "run:cosmos3",
    "SCENARIO_RUN": "run:scenario",
    "NUREC_RUNS": "run:nurec",
    "INIT_ALPAGYM_RUN": "run:alpagym",
    "HARNESS": "run:flywheel-candidate",
    "RESUME_FROM": "run",
    "ALPAMAYO_CHECKPOINT_RUN": "run:alpamayo2edgesft",
    "A2E_CHECKPOINT_RUN": "run:alpamayo2edgesft",
    "CYCLE_RUNS": "run",
    "SOURCE_RUN": "run",
}
# Stages whose runs hold only records, no data (a harness candidate holds pin values): as a parent, no PII change
RECORD_ONLY_PARENTS = ("flywheel-candidate",)

_JOB = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_REGION = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]")  # REGION_RE of pipeline_cli/core/env.py
_LAUNCHER = re.compile(r"[A-Za-z0-9._/-]{1,64}")
_COMMAND = re.compile(r"[a-z0-9][a-z0-9 ._-]{0,63}")
# A cost tag's value rule (VALUE_RE of stacks/cost_tags.py; a test compares them)
LABEL_RE = re.compile(r"[A-Za-z0-9._:/+@=-]{1,128}")
_PARAM_KEY = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_PARAM_MAX = 2048  # MAX_VALUE_LEN of stages.py
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
# A word of DRIVE: a catalogue drive ID, or the drive label of a scene split's row, no '.' first. A label with ':'
# (scripts/alpasim_library.py DRIVE_RE) is no drive ID here. pii_of keeps every DRIVE unredacted.
_DRIVE_WORD = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")
# run_ref writes a ULID only, but an older stored record can name another run word, and the erasure refuses a status
# record that fails the rules.
_PARENT = re.compile(r"[a-z0-9][a-z0-9-]{0,31}/[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")
_SCENE = re.compile(r"[A-Za-z0-9_.-]{1,128}")
# A git commit: the code of the allocator, and the PhysicalAI-AV revision (FORMATS["HF_DATASET_REV"]: never a branch)
_COMMIT = re.compile(r"[0-9a-f]{40}")
# A run's dataset: physicalai-av@<commit>, a layout version <kind>/<name>@v<NNN>, an NCore folder as ncore/<seq>@<run>,
# or the path of another folder under datasets/ (its segments: _KEY_SEG of stages.py)
_DATASET_SEG = r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}"
_DATASET_DEPTH = 16
_DATASET = re.compile(rf"{_DATASET_SEG}(?:/{_DATASET_SEG}){{0,{_DATASET_DEPTH - 1}}}(?:@{_DATASET_SEG})?")
_SEGMENT_RE = re.compile(_DATASET_SEG)
_DRIVE_KEY = re.compile(r"[a-z][a-z-]*/source=([^/]+)/drive_id=([^/]+)(?:/|$)")
_RUN_TEMPLATES = ("run", "checkpoints", "checkpoint")
# A value that names stored data: an S3 URI, or a key under a top folder of a bucket
_DATA_VALUE = re.compile(
    r"s3://|(?:^|[\s,])(?:" + "|".join(sorted({re.escape(t) for b in L.TIERS for t in L.TIERS[b]})) + r")/"
)
_ISO = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?(?:Z|\+00:00)")
_EPOCH = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
_MAX_WAIT_MIN = 14 * 24 * 60


# --- errors --------------------------------------------------------------------------------------------------------
class CatalogError(Exception):
    """A catalogue read or write that did not happen."""


class PreconditionFailed(CatalogError):
    """412: the key exists (If-None-Match) or holds another ETag (If-Match)."""


class Conflict(CatalogError):
    """409: a conditional write on the same key at the same time."""


class AccessDenied(CatalogError):
    """403: the credentials may not do it (no PutObject, no GenerateDataKey on the key, …)."""


class NoBucket(CatalogError):
    """The data lake bucket does not exist."""


class Unavailable(CatalogError):
    """No answer: no boto3, no AWS CLI with conditional writes, no credentials, no network, no Date header."""


class Refused(CatalogError):
    """The rules refuse it: an allocation stops here (no retry makes it pass)."""


class ClockSkew(Refused):
    """This computer's clock is off S3's time by more than the limit."""


class BadRecord(Refused):
    """A record that breaks the rules, or that disagrees with its key."""


class LostClaim(CatalogError):
    """The status record names another attempt, or changed since this attempt read it: the attempt ends."""


class Unfinished(CatalogError):
    """finish() wrote run.json, but not the final status: readers take run.json as final, and repair() completes it."""


_CODES = {
    "PreconditionFailed": PreconditionFailed,
    "412": PreconditionFailed,
    "ConditionalRequestConflict": Conflict,
    "409": Conflict,
    "AccessDenied": AccessDenied,
    "403": AccessDenied,
    "Forbidden": AccessDenied,
    "AllAccessDisabled": AccessDenied,
    "NoSuchBucket": NoBucket,
}
_MISSING = ("NoSuchKey", "404", "NotFound")


def _error(code: str, text: str) -> CatalogError:
    return _CODES.get(code, CatalogError)(f"{code}: {text}" if code else text)


# --- time ----------------------------------------------------------------------------------------------------------
def iso(ms: int) -> str:
    """ISO 8601 UTC with milliseconds: 'YYYY-MM-DDTHH:MM:SS.mmmZ'."""
    d = _EPOCH + datetime.timedelta(milliseconds=ms)
    return d.strftime("%Y-%m-%dT%H:%M:%S.") + f"{d.microsecond // 1000:03d}Z"


def parse_time(text) -> Optional[float]:
    """Seconds after the epoch of an ISO 8601 UTC time ('Z' or '+00:00'), or None."""
    m = _ISO.fullmatch(text) if isinstance(text, str) else None
    if not m:
        return None
    try:
        d = datetime.datetime(
            *(int(x) for x in m.groups()[:6]), int((m.group(7) or "0").ljust(6, "0")), tzinfo=datetime.timezone.utc
        )
    except ValueError:
        return None
    return (d - _EPOCH).total_seconds()


def aws_time(value) -> Optional[float]:
    """Seconds after the epoch of an AWS CLI time (a number, or ISO 8601 with an offset), else None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        d = datetime.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return d.timestamp() if d.tzinfo else None


def _stamp(now=None) -> str:
    return iso(int(round((time.time() if now is None else now) * 1000)))


def _whole(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool)


# --- stores --------------------------------------------------------------------------------------------------------
def _http_date(value) -> float:
    try:
        return email.utils.parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError, AttributeError):
        raise Unavailable(f"the S3 answer has no usable Date header ({value!r})") from None


class Boto3Store:
    """One bucket through boto3 (the CLI's Python, the runner Lambda), with boto3's own credentials."""

    def __init__(self, bucket: str, region: str, client=None):
        self.bucket, self.region, self._c = bucket, region, client

    def _client(self):
        if self._c is None:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as e:
                raise Unavailable("boto3 is not installed: run with the CLI's Python (PYTHON)") from e
            self._c = boto3.session.Session(region_name=self.region).client(
                "s3", region_name=self.region, config=Config(retries={"mode": "standard", "max_attempts": 3})
            )
        return self._c

    def _call(self, op: str, missing_ok: bool = False, **kw):
        """(answer, None), or (None, headers) of an error answer when missing_ok and the key is not there."""
        client = self._client()
        try:
            return getattr(client, op)(**kw), None
        except Exception as e:
            resp = getattr(e, "response", None)
            if not isinstance(resp, dict):  # no answer: credentials, the network
                raise Unavailable(f"{op}: {e}") from e
            err = resp.get("Error") or {}
            meta = resp.get("ResponseMetadata") or {}
            code = str(err.get("Code") or meta.get("HTTPStatusCode") or "")
            if missing_ok and code in _MISSING:
                return None, meta.get("HTTPHeaders") or {}
            raise _error(code, str(err.get("Message") or e)) from e

    def get(self, key: str, limit: int = RECORD_MAX_BYTES):
        """(body, etag), or None when the key is not there. It reads at most limit + 1 bytes."""
        r, _ = self._call("get_object", missing_ok=True, Bucket=self.bucket, Key=key)
        return None if r is None else (r["Body"].read(limit + 1), r.get("ETag"))

    def put(
        self,
        key: str,
        body: bytes,
        *,
        if_none_match: bool = False,
        if_match: Optional[str] = None,
        tags: Optional[dict] = None,
        meta: Optional[dict] = None,
    ) -> Optional[str]:
        kw = {"Bucket": self.bucket, "Key": key, "Body": body, "ContentType": "application/json"}
        if if_none_match:
            kw["IfNoneMatch"] = "*"
        if if_match is not None:
            kw["IfMatch"] = if_match
        if tags:
            kw["Tagging"] = urllib.parse.urlencode(tags)
        if meta:
            kw["Metadata"] = dict(meta)
        r, _ = self._call("put_object", **kw)
        return r.get("ETag")

    def exists(self, prefix: str) -> bool:
        """True if an object is under prefix (the probe of layout.find_run_folder()). A failed LIST raises."""
        r, _ = self._call("list_objects_v2", Bucket=self.bucket, Prefix=prefix, MaxKeys=1)
        return bool(r.get("KeyCount") or r.get("Contents"))

    def versions(self, prefix: str):
        """(key, version ID) of every object version under prefix, without delete markers."""
        token = {}
        while True:
            r, _ = self._call("list_object_versions", Bucket=self.bucket, Prefix=prefix, **token)
            for v in r.get("Versions") or ():
                yield v["Key"], v["VersionId"]
            if not r.get("IsTruncated"):
                return
            token = {"KeyMarker": r.get("NextKeyMarker"), "VersionIdMarker": r.get("NextVersionIdMarker")}
            token = {k: v for k, v in token.items() if v}

    def tag_version(self, key: str, version_id: str, tags: dict) -> None:
        """The whole tag set of one version (PutObjectVersionTagging replaces it)."""
        self._call(
            "put_object_tagging",
            Bucket=self.bucket,
            Key=key,
            VersionId=version_id,
            Tagging={"TagSet": [{"Key": k, "Value": v} for k, v in tags.items()]},
        )

    def server_time(self) -> float:
        """The Date header of a HeadBucket answer; a 403 or a 404 answer has it too."""
        client = self._client()
        try:
            headers = (client.head_bucket(Bucket=self.bucket).get("ResponseMetadata") or {}).get("HTTPHeaders") or {}
        except Exception as e:
            resp = getattr(e, "response", None)
            if not isinstance(resp, dict):
                raise Unavailable(f"head_bucket: {e}") from e
            headers = (resp.get("ResponseMetadata") or {}).get("HTTPHeaders") or {}
        return _http_date(headers.get("date"))


_CLI_ERROR = re.compile(r"An error occurred \(([^)]+)\)")


class AwsCliStore:
    """One bucket through the AWS CLI s3api (the GPU hosts). An AWS CLI v1 refuses --if-match as an unknown option:
    Unavailable, never an unconditional write."""

    def __init__(self, bucket: str, region: str, run=subprocess.run, aws: str = "aws"):
        self.bucket, self.region, self._run, self._aws = bucket, region, run, aws

    def _call(self, args: list, missing_ok: bool = False):
        argv = [self._aws, "--region", self.region, "--output", "json", "s3api", *args]
        try:
            p = self._run(argv, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise Unavailable(f"aws s3api {args[0]}: {e}") from e
        if p.returncode == 0:
            try:
                return json.loads(p.stdout or "{}")
            except ValueError as e:
                raise Unavailable(f"aws s3api {args[0]}: not a JSON answer") from e
        err = (p.stderr or "").strip()
        if "Unknown options" in err:
            raise Unavailable(
                "this AWS CLI has no --if-match / --if-none-match: an AWS CLI v2 with conditional writes is needed"
            )
        m = _CLI_ERROR.search(err)
        code = m.group(1) if m else ""
        if missing_ok and code in _MISSING:
            return None
        raise _error(code, err.splitlines()[-1] if err else f"exit {p.returncode}")

    def get(self, key: str, limit: int = RECORD_MAX_BYTES):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "body")
            meta = self._call(["get-object", "--bucket", self.bucket, "--key", key, out], missing_ok=True)
            if meta is None:
                return None
            with open(out, "rb") as f:
                return f.read(limit + 1), meta.get("ETag")

    def put(
        self,
        key: str,
        body: bytes,
        *,
        if_none_match: bool = False,
        if_match: Optional[str] = None,
        tags: Optional[dict] = None,
        meta: Optional[dict] = None,
    ) -> Optional[str]:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "body")
            with open(path, "wb") as f:
                f.write(body)
            args = [
                "put-object",
                "--bucket",
                self.bucket,
                "--key",
                key,
                "--body",
                path,
                "--content-type",
                "application/json",
            ]
            if if_none_match:
                args += ["--if-none-match", "*"]
            if if_match is not None:
                args += ["--if-match", if_match]
            if tags:
                args += ["--tagging", urllib.parse.urlencode(tags)]
            if meta:
                args += ["--metadata", ",".join(f"{k}={v}" for k, v in sorted(meta.items()))]
            return self._call(args).get("ETag")

    def exists(self, prefix: str) -> bool:
        """Boto3Store.exists() through the list-objects-v2 call of pai_find_run (scripts/run_paths.sh), but a failed
        LIST raises."""
        out = self._call(
            ["list-objects-v2", "--bucket", self.bucket, "--prefix", prefix, "--max-items", "1", "--page-size", "1"]
        )
        return bool(out.get("Contents"))

    def versions(self, prefix: str):
        """Boto3Store.versions() through s3api list-object-versions (the CLI pages by itself)."""
        out = self._call(["list-object-versions", "--bucket", self.bucket, "--prefix", prefix]) or {}
        for v in out.get("Versions") or ():
            yield v["Key"], v["VersionId"]

    def tag_version(self, key: str, version_id: str, tags: dict) -> None:
        tagging = {"TagSet": [{"Key": k, "Value": v} for k, v in tags.items()]}
        self._call(
            [
                "put-object-tagging",
                "--bucket",
                self.bucket,
                "--key",
                key,
                "--version-id",
                version_id,
                "--tagging",
                json.dumps(tagging),
            ]
        )

    def server_time(self) -> float:
        raise Unavailable("the AWS CLI shows no Date header: allocators check the clock through Boto3Store")


# The first AWS CLI v2 release with --if-match on put-object (--if-none-match came in 2.17.34)
AWS_CLI_V2_MIN = (2, 22, 5)
_CLI_VERSION = re.compile(r"\baws-cli/([0-9]+)\.([0-9]+)\.([0-9]+)")


def boto3_if_match() -> bool:
    """True when boto3 imports and its S3 model has IfMatch on PutObject (botocore's model files, no request)."""
    try:
        import boto3  # noqa: F401 (Boto3Store imports it)
        import botocore.session

        shape = botocore.session.get_session().get_service_model("s3").operation_model("PutObject").input_shape
    except Exception:
        return False
    return "IfMatch" in shape.members


def aws_cli_version(aws: str, run=subprocess.run) -> Optional[tuple]:
    """(major, minor, patch) of `<aws> --version`, or None when it does not run."""
    try:
        p = run([aws, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = _CLI_VERSION.search(f"{p.stdout or ''} {p.stderr or ''}")
    return tuple(int(x) for x in m.groups()) if p.returncode == 0 and m else None


def _cli_v2(aws: str, run) -> bool:
    version = aws_cli_version(aws, run)
    return bool(version) and version[0] == 2 and version >= AWS_CLI_V2_MIN


# In this order: the aws of PATH, then the AWS CLI v2 that some DLAMIs keep next to a v1 aws
HOST_CLIS = ("aws", "aws2", "/usr/local/bin/aws2")


def host_store(bucket: str, region: str, run=subprocess.run, env=None):
    """The store of a GPU host or a job: the AWS CLI v2 of $PAI_AWS_V2 (scripts/batch_shim.sh installs it in the Batch
    container), else boto3 with IfMatch on PutObject, else a v2 CLI of HOST_CLIS. With only an AWS CLI v1 (no
    --if-match), it raises Unavailable."""
    env = os.environ if env is None else env
    named = env.get("PAI_AWS_V2")
    if named and _cli_v2(named, run):
        return AwsCliStore(bucket, region, run=run, aws=named)
    if boto3_if_match():
        return Boto3Store(bucket, region)
    tried = [named] if named else []
    for aws in HOST_CLIS:
        if aws in tried:
            continue
        tried.append(aws)
        if _cli_v2(aws, run):
            return AwsCliStore(bucket, region, run=run, aws=aws)
    need = ".".join(map(str, AWS_CLI_V2_MIN))
    raise Unavailable(
        f"no client with conditional writes: boto3 without IfMatch on PutObject, and no AWS CLI v2 "
        f"{need} or newer ({', '.join(tried)})"
    )


# --- inputs and the PII class ----------------------------------------------------------------------------------------
def run_ref(value: str, stage: str) -> Optional[str]:
    """<stage>/<run_id> in lower case of a run ID of `stage` or of a <stage>/<run_id>, else None."""
    s, _, rid = value.rpartition("/")
    s = s or stage
    if not _JOB.fullmatch(s) or not L.RUN_ID_RE.fullmatch(rid.lower()):
        return None
    return f"{s}/{rid.lower()}"


def _folder_dataset(key: str) -> Optional[str]:
    """The dataset of a key under datasets/ that is no layout version: ncore/<seq>@<run>, else the folder path. It
    stops at the first segment that _DATASET_SEG refuses: a strange key gives a shorter path, never a bad record."""
    segs = key.split("/")[1:]
    if not key.endswith("/") and "." in segs[-1]:
        segs = segs[:-1]
    path = []
    for s in segs[:_DATASET_DEPTH]:
        if not _SEGMENT_RE.fullmatch(s):
            break
        path.append(s)
    if path[:1] == ["ncore"] and len(path) >= 3:
        return f"ncore/{path[1]}@{path[2]}"
    return "/".join(path) or None


def key_inputs(value: str) -> Optional[dict]:
    """The inputs that one S3 URI or key names, or None."""
    if value.startswith("s3://"):
        parts = value.split("/", 3)
        key = parts[3] if len(parts) == 4 else ""
    else:
        key = value
    out = {"sources": [], "drive_ids": [], "clip_ids": [], "parents": [], "datasets": []}
    m = _DRIVE_KEY.match(key)
    if m and L.SOURCE_RE.fullmatch(m.group(1)) and L.DRIVE_ID_RE.fullmatch(m.group(2)):
        out["sources"].append(m.group(1))
        out["drive_ids"].append(m.group(2))
    parsed = next((p for p in (L.parse_key(b, key) for b in L.BUCKETS) if p), None)
    if parsed:
        if parsed.get("clip_id"):
            out["clip_ids"].append(parsed["clip_id"])
        if parsed["template"] in _RUN_TEMPLATES:
            out["parents"].append(f"{parsed['stage']}/{parsed['run_id']}")
        if parsed["template"] == "dataset":
            out["datasets"].append(f"{parsed['kind']}/{parsed['dataset']}@{parsed['version']}")
    elif not m and key.startswith("datasets/"):
        folder = _folder_dataset(key)
        if folder:
            out["datasets"].append(folder)
    # A key of no layout template names nothing, but pii_of() still sees it as stored data: the class stays unredacted
    return out if any(out.values()) else None


def _one_dataset(refs: set) -> Optional[str]:
    """The only dataset, or the folder path that several share (a reader finds the run under it too), else None."""
    if len(refs) <= 1:
        return next(iter(refs), None)
    paths = [r.split("@", 1)[0].split("/") for r in refs]
    common = []
    for segs in zip(*paths):
        if len(set(segs)) > 1:
            break
        common.append(segs[0])
    return "/".join(common) or None


def inputs_of(params: dict, stage: str) -> dict:
    """The register's inputs from the launch variables of INPUT_KEYS. A value that these rules do not read adds
    nothing, but pii_of() still sees it."""
    got = {
        "sources": set(),
        "drive_ids": set(),
        "clip_ids": set(),
        "scene_ids": set(),
        "parents": set(),
        "datasets": set(),
    }
    av_clips, rev = False, None
    for k in sorted(params):
        kind, v = INPUT_KEYS.get(k), params[k]
        if kind is None or not isinstance(v, str):
            continue
        words = [w for w in re.split(r"[\s,]+", v) if w]
        if kind == "av-clips":
            ids = {w.lower() for w in words if L.UUID_RE.fullmatch(w.lower())}
            got["clip_ids"] |= ids
            av_clips |= bool(ids)
        elif kind == "scenes":
            got["scene_ids"] |= {w for w in words if _SCENE.fullmatch(w)}
        elif kind == "rev":
            rev = v if _COMMIT.fullmatch(v) else rev
        elif kind == "drive":
            got["drive_ids"] |= {w for w in words if _DRIVE_WORD.fullmatch(w)}
        elif kind == "keys":
            for w in words:
                for field, values in (key_inputs(w) or {}).items():
                    got[field] |= set(values)
        else:  # run:<stage>, or run (the run's own stage)
            own = kind.partition(":")[2] or stage
            got["parents"] |= {r for r in (run_ref(w, own) for w in words) if r}
    if av_clips or got["scene_ids"]:
        got["sources"].add(PHYSICALAI_AV)
    # The operator's dataset comes first: only the record names it, while sources and clip_ids already find
    # PhysicalAI-AV
    own = _one_dataset(got.pop("datasets"))
    out = {k: sorted(v) for k, v in got.items()}
    out["dataset"] = own or ((PHYSICALAI_AV + (f"@{rev}" if rev else "")) if av_clips else None)
    return out


def pii_of(inputs: dict, params: dict) -> str:
    """redacted only when every input is PhysicalAI-AV (NVIDIA states reasonable efforts to anonymize it): clip or
    scene IDs, and no drive, no parent run (but RECORD_ONLY_PARENTS) and no other stored data. Anything else is
    unredacted (fail closed), also a run or drive word that is not read: its data is unknown."""
    parents = [p for p in inputs["parents"] if p.partition("/")[0] not in RECORD_ONLY_PARENTS]
    if inputs["sources"] != [PHYSICALAI_AV] or inputs["drive_ids"] or parents:
        return "unredacted"
    runs = [v for k, v in params.items() if INPUT_KEYS.get(k, "").partition(":")[0] == "run"]
    if any(run_ref(w, "run") is None for v in runs if isinstance(v, str) for w in re.split(r"[\s,]+", v) if w):
        return "unredacted"
    if any(INPUT_KEYS.get(k) == "drive" and isinstance(v, str) and v.strip() for k, v in params.items()):
        return "unredacted"
    if any(isinstance(v, str) and _DATA_VALUE.search(v) for v in params.values()):
        return "unredacted"
    return "redacted"


def launch_params(values: dict) -> dict:
    """The launch variables that the register reads: INPUT_KEYS and other values that name stored data, white space
    collapsed. Other values (a prompt, a number) stay out, so their text cannot refuse a start."""
    out = {}
    for k, v in values.items():
        v = " ".join(str(v).split())
        if v and (k in INPUT_KEYS or _DATA_VALUE.search(v)):
            out[k] = v
    return out


# --- records -------------------------------------------------------------------------------------------------------
def _str(rx):
    return lambda v: isinstance(v, str) and rx.fullmatch(v) is not None


def _opt(ok):
    return lambda v: v is None or ok(v)


def _strs(ok):
    return lambda v: isinstance(v, list) and all(isinstance(x, str) and ok(x) for x in v)


def _clip_ok(v) -> bool:
    return bool(L.UUID_RE.fullmatch(v) or L.CLIP_ID_RE.fullmatch(v))


def _allocator_ok(v) -> bool:
    return (
        isinstance(v, dict)
        and set(v) == {"launcher", "command", "backend", "code_sha", "dirty"}
        and _str(_LAUNCHER)(v["launcher"])
        and _str(_COMMAND)(v["command"])
        and v["backend"] in BACKENDS
        and _opt(_str(_COMMIT))(v["code_sha"])
        and v["dirty"] in (None, True, False)
    )


def _iteration_ok(v) -> bool:
    return v is None or (_whole(v) and v >= 0)


def _pipeline_ok(v) -> bool:
    return v is None or (
        isinstance(v, dict)
        and set(v) == {"pipeline_id", "step", "iteration"}
        and _str(L.RUN_ID_RE)(v["pipeline_id"])
        and _str(_JOB)(v["step"])
        and _iteration_ok(v["iteration"])
    )


_SHARED_RULES = {
    "job": _str(_JOB),
    "region": _str(_REGION),
    "pii": lambda v: v in L.PII_CLASSES,
    # The class of the run's outputs: lower than pii only for a stage of layout.PII_OUT
    "pii_out": lambda v: v in L.PII_CLASSES,
    "sources": _strs(L.SOURCE_RE.fullmatch),
    "drive_ids": _strs(_DRIVE_WORD.fullmatch),
    "clip_ids": _strs(_clip_ok),
    "scene_ids": _strs(_SCENE.fullmatch),
    "parents": _strs(_PARENT.fullmatch),
    "dataset": _opt(_str(_DATASET)),
    "label": _opt(_str(LABEL_RE)),
    "deadline_at": lambda v: parse_time(v) is not None,
    "pipeline": _pipeline_ok,
}
_REGISTER_RULES = {**_SHARED_RULES, "allocated_at": lambda v: parse_time(v) is not None, "allocator": _allocator_ok}
_STATUS_RULES = {
    **_SHARED_RULES,
    "status": lambda v: v in L.STATUSES,
    "attempt": lambda v: _whole(v) and v >= 0,
    "attempts": lambda v: isinstance(v, list) and all(isinstance(a, dict) for a in v),
    "backend": lambda v: v in BACKENDS,
    "verdict": lambda v: v is None or v in L.VERDICTS,
    "models": lambda v: isinstance(v, list) and all(isinstance(x, (str, dict)) for x in v),
    "code_sha": _opt(_str(_COMMIT)),
    "reason": _opt(lambda v: isinstance(v, str) and len(v) <= 512),
    **{k: _opt(lambda v: isinstance(v, str) and 0 < len(v) <= 2048) for k in COMPUTE_KEYS if k != "batch_attempt"},
    "batch_attempt": _opt(lambda v: _whole(v) and v >= 1),
    **{k: _opt(lambda v: parse_time(v) is not None) for k in ("started_at", "attempt_started_at", "ended_at")},
    "updated_at": lambda v: parse_time(v) is not None,
    "tagged": _opt(lambda v: isinstance(v, bool)),
}


def _identity_errors(rec: dict, key: Optional[str], template: str) -> list:
    """The ID, dt, stage and bucket of a record, and its key: readers trust keys over records."""
    errs = []
    if rec.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version {rec.get('schema_version')!r}: expected {SCHEMA_VERSION}")
    rid, stage = rec.get("run_id"), rec.get("stage")
    try:
        dt = L.run_dt(rid)
    except ValueError:
        return errs + [f"run_id {rid!r}: not a lower-case ULID"]
    if rec.get("dt") != dt:
        errs.append(f"dt {rec.get('dt')!r}: the date of the run ID is {dt}")
    if not L.status_stage_ok(stage):
        errs.append(f"stage {stage!r}: not a stage of stacks/layout.py")
    elif rec.get("bucket") != L.stage_bucket(stage):
        errs.append(f"bucket {rec.get('bucket')!r}: the runs of {stage} are in {L.stage_bucket(stage)}")
    if key is not None:
        p = L.parse_key("datalake", key)
        if not p or p["template"] != template:
            errs.append(f"{key}: not a {template} key")
        elif p["run_id"] != rid or p.get("stage", stage) != stage:
            errs.append(f"{key}: the record names {stage}/{rid}, which is not its key")
    return errs


def _rule_errors(rec: dict, rules: dict) -> list:
    return [
        f"{k} {rec.get(k)!r}: breaks its rule (scripts/run_catalog.py)" for k, ok in rules.items() if not ok(rec.get(k))
    ]


def register_errors(rec, key: Optional[str] = None, fields=None) -> list:
    """Why a register record breaks the rules or disagrees with its key; empty if valid. fields: only these rules
    (and the identity)."""
    if not isinstance(rec, dict):
        return ["not a JSON object"]
    return _identity_errors(rec, key, "register") + _rule_errors(
        rec, {k: ok for k, ok in _REGISTER_RULES.items() if fields is None or k in fields}
    )


def status_errors(rec, key: Optional[str] = None) -> list:
    """Why a status record breaks the rules or disagrees with its key; empty if valid."""
    if not isinstance(rec, dict):
        return ["not a JSON object"]
    return _identity_errors(rec, key, "status") + _rule_errors(rec, _STATUS_RULES)


def _params_ok(params: dict) -> None:
    for k, v in params.items():
        if not (isinstance(k, str) and _PARAM_KEY.fullmatch(k)):
            raise ValueError(f"launch variable {k!r}: expected an upper-case name")
        if not isinstance(v, str) or len(v) > _PARAM_MAX or _CTRL.search(v):
            raise ValueError(f"{k}: expected text of at most {_PARAM_MAX} characters without control characters")


def register_record(
    run_id: str,
    *,
    stage: str,
    job: str,
    region: str,
    launcher: str,
    command: str,
    backend: str,
    wait_min: int,
    params: Optional[dict] = None,
    label: Optional[str] = None,
    code_sha: Optional[str] = None,
    dirty: Optional[bool] = None,
    pipeline: Optional[dict] = None,
    allocated_at: Optional[str] = None,
    pii_out: Optional[str] = None,
) -> dict:
    """The register record of a run. Its content depends only on its arguments, so a retried write finds equal
    content. pii_out: the outputs' class, lower than pii only as layout.pii_after allows. Raises BadRecord or
    ValueError for a value that breaks a rule."""
    params = dict(params or {})
    _params_ok(params)
    if not (_whole(wait_min) and 1 <= wait_min <= _MAX_WAIT_MIN):
        raise ValueError(f"wait_min={wait_min!r}: expected 1 to {_MAX_WAIT_MIN} minutes")
    ms = L.run_id_ms(run_id)
    inputs = inputs_of(params, stage)
    pii = pii_of(inputs, params)
    pii_out = pii if pii_out is None else pii_out
    lowest = L.pii_after(stage, pii)  # a private_places source stays at pii: the caller passes that itself
    if pii_out not in L.PII_CLASSES or not (
        L.PII_CLASSES.index(pii) <= L.PII_CLASSES.index(pii_out) <= L.PII_CLASSES.index(lowest)
    ):
        raise ValueError(f"pii_out={pii_out!r}: stage {stage} writes {pii} to {lowest} at the lowest")
    rec = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "stage": stage,
        "job": job,
        "bucket": L.stage_bucket(stage),
        "region": region,
        "dt": L.run_dt(run_id),
        "allocated_at": iso(ms) if allocated_at is None else allocated_at,
        "allocator": {
            "launcher": launcher,
            "command": command,
            "backend": backend,
            "code_sha": code_sha,
            "dirty": dirty,
        },
        **inputs,
        "pii": pii,
        "pii_out": pii_out,
        "label": label,
        "deadline_at": iso(ms + wait_min * 60_000),
        "pipeline": pipeline,
    }
    errs = register_errors(rec, register_key(run_id))
    if errs:
        raise BadRecord("register record: " + "; ".join(errs))
    return rec


def register_key(run_id: str) -> str:
    """catalog/runs/dt=<dt>/<run_id>.json through key_for: the scan of tests/test_repo_hygiene.py reads a call
    .register_<name>( in a boto3 file as an SDK write."""
    return L.key_for("register", run_id=run_id)


def read_register(store, run_id: str) -> Optional[dict]:
    """A run's register record, or None. Raises BadRecord for a bad one."""
    key = register_key(run_id)
    got = store.get(key)
    if got is None:
        return None
    rec = _loads(got[0], key)
    errs = register_errors(rec, key)
    if errs:
        raise BadRecord(f"{key}: " + "; ".join(errs))
    return rec


def _dumps(rec: dict) -> bytes:
    """One line of JSON and a newline: Athena's JSON SerDe reads one record per line. A retried write compares
    parsed content (_create), not bytes."""
    body = (json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
    if len(body) > RECORD_MAX_BYTES:
        raise BadRecord(f"a record of more than {RECORD_MAX_BYTES} bytes")
    return body


def _loads(body, what: str, limit: int = RECORD_MAX_BYTES) -> dict:
    if len(body) > limit:
        raise BadRecord(f"{what}: more than {limit} bytes")
    try:
        rec = json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)
    except ValueError as e:
        raise BadRecord(f"{what}: not JSON ({e})") from e
    if not isinstance(rec, dict):
        raise BadRecord(f"{what}: not a JSON object")
    return rec


def _put(store, key: str, rec: dict, **cond) -> Optional[str]:
    """A record write with the pai-pii tag and the run in x-amz-meta-pai-run (a pipeline record names no one run)."""
    meta = {L.RUN_META: rec["run_id"]} if "run_id" in rec else None
    return store.put(key, _dumps(rec), tags={L.PII_TAG: RECORD_PII}, meta=meta, **cond)


def _create(store, key: str, rec: dict, ignore: tuple = ()) -> bool:
    """rec at key with If-None-Match. True if written or if the key holds equal content but for the fields in ignore
    (an earlier try); False if it holds anything else."""
    try:
        _put(store, key, rec, if_none_match=True)
        return True
    except (PreconditionFailed, Conflict):
        got = store.get(key)
        try:
            old = None if got is None else _loads(got[0], key)
        except BadRecord:
            return False

        def kept(r):
            return {k: v for k, v in r.items() if k not in ignore}

        return old is not None and kept(old) == kept(rec)


# --- allocation ----------------------------------------------------------------------------------------------------
class Allocation(NamedTuple):
    run_id: str
    key: str  # the register record's key
    registered: bool  # False: the run starts without a record (warning)
    warning: Optional[str] = None


def check_clock(store, max_skew_s: float, clock=time.time) -> float:
    """This computer's clock minus the time of S3 (s). Raises ClockSkew beyond max_skew_s: a run ID holds its start
    time, and that time fixes the run's dt for good."""
    skew = clock() - store.server_time()
    if abs(skew) > max_skew_s:
        raise ClockSkew(
            f"this computer's clock is {skew:+.0f} s off the time of S3 (the limit is {max_skew_s} s): set "
            "the clock (NTP), then start again"
        )
    return skew


def allocate(
    store,
    *,
    stage: str,
    job: str,
    region: str,
    launcher: str,
    command: str,
    backend: str,
    wait_min: int,
    max_skew_s: float,
    label: Optional[str] = None,
    params: Optional[dict] = None,
    code_sha: Optional[str] = None,
    dirty: Optional[bool] = None,
    pipeline: Optional[dict] = None,
    required: bool = True,
    run_id: Optional[str] = None,
    clock=time.time,
    new_id=None,
    clock_checked: bool = False,
    pii_out: Optional[str] = None,
) -> Allocation:
    """Allocates a run ID once: the clock check, the register record with If-None-Match, then its status record.
    run_id: the starter's own ID. A record under it that differs in allocated_at only counts as done (a Batch retry),
    any other refuses, and the ID never changes. It gets no clock check: its time is the starter's, and AwsCliStore
    has no time of S3. A launcher that made the ID with new checks the clock itself (the clock command).
    With required (the default), any failed check or write raises Refused; else a warning and no record."""
    new_id = new_id or L.new_run_id
    values = dict(
        stage=stage,
        job=job,
        region=region,
        launcher=launcher,
        command=command,
        backend=backend,
        wait_min=wait_min,
        params=params,
        label=label,
        code_sha=code_sha,
        dirty=dirty,
        pipeline=pipeline,
        pii_out=pii_out,
    )
    rid = new_id() if run_id is None else run_id
    register_record(rid, **values)  # a bad value stops here, before any request
    try:
        if not clock_checked and run_id is None:
            check_clock(store, max_skew_s, clock)
        if run_id is not None:
            key = register_key(rid)
            reg = register_record(rid, **values, allocated_at=_stamp(clock()))
            if _create(store, key, reg, ignore=("allocated_at",)):
                return _with_status(store, Allocation(rid, key, True), reg, required)
            raise Refused(f"{key} holds another run: a given run ID is never replaced")
        for n in range(COLLISION_TRIES):
            rid = new_id() if n else rid
            key = register_key(rid)
            reg = register_record(rid, **values)
            if _create(store, key, reg):
                return _with_status(store, Allocation(rid, key, True), reg, required)
    except Refused:
        raise
    except CatalogError as e:
        if required:
            raise Refused(f"no register record for the run ({e}), and the register is required") from e
        return Allocation(rid, register_key(rid), False, f"the run starts without a register record: {e}")
    raise Refused(f"the run IDs of {COLLISION_TRIES} tries were taken in the register (catalog/runs/): start again")


def _with_status(store, got: Allocation, register: dict, required: bool) -> Allocation:
    """The allocated status record after the register record. A valid one already there counts as done (a retried
    allocation, or a retried job that claimed it). A refused write warns, or raises Refused when required."""
    try:
        try:
            create_status(store, register)
        except Refused:
            read_status(store, register["stage"], register["run_id"])
    except Refused:
        raise
    except CatalogError as e:
        if required:
            raise Refused(f"no status record for the run ({e}), and the register is required") from e
        return got._replace(warning=f"the run starts without a status record: {e}")
    return got


# --- status records and attempt fencing ------------------------------------------------------------------------------
_STATUS_COPY = (
    "run_id",
    "stage",
    "job",
    "bucket",
    "region",
    "dt",
    "sources",
    "drive_ids",
    "clip_ids",
    "scene_ids",
    "dataset",
    "parents",
    "pii",
    "label",
    "deadline_at",
    "pipeline",
)


def status_new(register: dict) -> dict:
    """The allocated status record, with a copy of the inputs and the class (one GET answers a listing)."""
    rec = {k: register[k] for k in _STATUS_COPY}
    rec["pii_out"] = register["pii_out"]
    rec["tagged"] = False
    rec.update(
        {
            "schema_version": SCHEMA_VERSION,
            "status": "allocated",
            "attempt": 0,
            "attempts": [],
            "backend": register["allocator"]["backend"],
            "code_sha": register["allocator"]["code_sha"],
            "started_at": None,
            "attempt_started_at": None,
            "ended_at": None,
            "verdict": None,
            "models": [],
            "reason": None,
            "updated_at": register["allocated_at"],
        }
    )
    rec.update(dict.fromkeys(COMPUTE_KEYS))
    return rec


def create_status(store, register: dict) -> dict:
    """status_new() with If-None-Match. Equal content already there counts as done, so a retried allocation
    resumes."""
    rec = status_new(register)
    key = L.status_key(rec["stage"], rec["run_id"])
    if not _create(store, key, rec):
        raise Refused(f"{key} holds another status record")
    return rec


def read_status(store, stage: str, run_id: str) -> tuple:
    """(record, etag) of a run's status record. Raises Refused without one, BadRecord for a bad one."""
    key = L.status_key(stage, run_id)
    got = store.get(key)
    if got is None:
        raise Refused(f"no status record {key}")
    rec = _loads(got[0], key)
    errs = status_errors(rec, key)
    if errs:
        raise BadRecord(f"{key}: " + "; ".join(errs))
    return rec, got[1]


def _write_status(store, rec: dict, etag: str) -> Optional[str]:
    """Every status write uses If-Match on the ETag that the writer read: a 412 or a 409 ends the attempt."""
    key = L.status_key(rec["stage"], rec["run_id"])
    errs = status_errors(rec, key)
    if errs:
        raise BadRecord(f"{key}: " + "; ".join(errs))
    try:
        return _put(store, key, rec, if_match=etag)
    except (PreconditionFailed, Conflict) as e:
        raise LostClaim(f"{key} changed after this attempt read it ({e}): the attempt no longer holds the run") from e


def _fence(rec: dict, attempt: Optional[int]) -> None:
    if attempt is not None and rec["attempt"] != attempt:
        raise LostClaim(
            f"{rec['stage']}/{rec['run_id']}: the status record names attempt {rec['attempt']}, not "
            f"{attempt}: this attempt no longer holds the run"
        )


def _entry(rec: dict, outcome: str, t: str, exit_code=None, reason=None) -> dict:
    """The attempts[] entry of the attempt that the record names. ended_at of a lost attempt: when the next claim found
    its compute stopped."""
    e = {
        "attempt": rec["attempt"],
        "outcome": outcome,
        "started_at": rec["attempt_started_at"],
        "ended_at": t,
        "exit_code": exit_code,
        "reason": reason,
    }
    e.update({k: rec[k] for k in COMPUTE_KEYS if rec.get(k) is not None})
    return e


def batch_claim_ok(record: dict, compute: dict) -> bool:
    """A claim through Batch's own retry: the same job, with a later AWS_BATCH_JOB_ATTEMPT. Batch starts a retry only
    after the earlier container stopped, so its order is the "stopped" check. The number can skip: a Spot reclaim during
    the start ends an attempt before its claim."""
    job, n, last = compute.get("batch_job_id"), compute.get("batch_attempt"), record.get("batch_attempt")
    return bool(job) and job == record.get("batch_job_id") and _whole(n) and _whole(last) and n > last


def stopped_check(*, ec2_state=None, batch_status=None, sfn_status=None, slurm_state=None):
    """previous_stopped for claim(): has the record's compute stopped? The reads are injected: ec2_state(instance_id)
    -> the state, or None when EC2 no longer knows it; batch_status(job_id), sfn_status(arn) -> the status;
    slurm_state(run_id, slurm_job_id) -> the HyperPod job record's state, else None. A failed read raises; a compute
    without its read never counts as stopped."""

    def check(rec: dict) -> bool:
        if rec.get("instance_id"):
            return ec2_state is not None and ec2_state(rec["instance_id"]) in (None,) + EC2_STOPPED
        if rec.get("slurm_job_id"):
            return slurm_state is not None and slurm_state(rec["run_id"], rec["slurm_job_id"]) in SLURM_FINAL
        if rec.get("batch_job_id"):
            return batch_status is not None and batch_status(rec["batch_job_id"]) in BATCH_FINAL
        if rec.get("sfn_execution"):
            return sfn_status is not None and sfn_status(rec["sfn_execution"]) in SFN_FINAL
        return False

    return check


def claim(store, stage: str, run_id: str, *, compute: dict, previous_stopped=None, now=None) -> tuple:
    """The next attempt takes the run in one If-Match write, so only one claim per ETag wins. A reclaim from running
    needs proof that the previous attempt stopped (batch_claim_ok() or previous_stopped); that attempt goes into
    attempts[] as lost. Raises Refused, or LostClaim when another claim won."""
    unknown = sorted(set(compute) - set(COMPUTE_KEYS))
    if unknown:
        raise ValueError(f"compute: unknown keys {', '.join(unknown)}")
    t = _stamp(now)
    rec, etag = read_status(store, stage, run_id)
    old = rec["status"]
    if not L.transition_ok(old, "running"):
        raise Refused(f"{stage}/{run_id} is {old}: no attempt can claim it")
    attempts = list(rec["attempts"])
    if old == "running":
        if not (batch_claim_ok(rec, compute) or (previous_stopped is not None and previous_stopped(rec))):
            raise Refused(
                f"{stage}/{run_id}: attempt {rec['attempt']} holds the run and has not stopped: wait, or "
                "stop its compute"
            )
        attempts.append(_entry(rec, "lost", t))
    new = dict(
        rec,
        status="running",
        attempt=rec["attempt"] + 1,
        attempts=attempts,
        attempt_started_at=t,
        started_at=rec["started_at"] or t,
        ended_at=None,
        reason=None,
        updated_at=t,
    )
    new.update({k: compute.get(k) for k in COMPUTE_KEYS})
    return new, _write_status(store, new, etag)


def claim_waiting(
    store,
    stage: str,
    run_id: str,
    *,
    compute: dict,
    ec2_state,
    batch_status=None,
    slurm_state=None,
    wait_s: float,
    poll_s: float,
    clock=time.monotonic,
    sleep=time.sleep,
) -> tuple:
    """claim() again every poll_s while EC2 shows the previous instance shutting-down, up to wait_s. Any other
    refusal, Unavailable or LostClaim ends it at once."""
    t0 = clock()
    while True:
        seen = {}

        def ec2(iid, seen=seen):
            seen[iid] = ec2_state(iid)
            return seen[iid]

        check = stopped_check(ec2_state=ec2, batch_status=batch_status, slurm_state=slurm_state)
        try:
            return claim(store, stage, run_id, compute=compute, previous_stopped=check)
        except Refused as e:
            iid = next((i for i, s in seen.items() if s == EC2_STOPPING), None)
            waited = clock() - t0
            if iid is None:
                raise
            if waited + poll_s > wait_s:
                raise Refused(f"{e} (EC2 still shows {iid} {EC2_STOPPING} after {int(waited)} s)") from e
        print(
            f"[run-catalog] {stage}/{run_id}: the previous attempt's instance {iid} is {EC2_STOPPING}: claim again in "
            f"{int(poll_s)} s (up to {int(wait_s)} s)",
            file=sys.stderr,
        )
        sleep(poll_s)


def transition(
    store,
    stage: str,
    run_id: str,
    new: str,
    *,
    attempt: Optional[int] = None,
    exit_code=None,
    reason: Optional[str] = None,
    only_from: Optional[str] = None,
    now=None,
) -> tuple:
    """interrupted (the claiming attempt's trap, with its attempts[] entry) or cancelled (the operator or an erasure,
    after they stopped the backend), with If-Match. attempt: the writer's own, which the record must still name.
    only_from: the status that the record must still have (cancel_unstarted)."""
    if new not in ("interrupted", "cancelled"):
        raise ValueError(f"{new}: use claim() for running and finish() for succeeded or failed")
    t = _stamp(now)
    rec, etag = read_status(store, stage, run_id)
    _fence(rec, attempt)
    if only_from is not None and rec["status"] != only_from:
        raise Refused(f"{stage}/{run_id} is {rec['status']}, not {only_from}")
    if not L.transition_ok(rec["status"], new):
        raise Refused(f"{stage}/{run_id}: {rec['status']} -> {new} is not a transition of stacks/layout.py")
    upd = dict(rec, status=new, reason=reason, updated_at=t)
    if new == "interrupted":
        upd["attempts"] = rec["attempts"] + [_entry(rec, "interrupted", t, exit_code, reason)]
    else:
        upd["ended_at"] = t
    return upd, _write_status(store, upd, etag)


def cancel_unstarted(store, runs, *, reason: str, now=None) -> list:
    """allocated -> cancelled for the runs of a start that ended before any attempt claimed them (a later claim
    stops). Each run also gives the job and pipeline that its record must name, so a start closes its own runs only.
    If-Match: a claim in between wins. Returns the cancelled '<stage>/<run_id>'."""
    done = []
    for r in runs:
        try:
            rec, _ = read_status(store, r["stage"], r["run_id"])
            if rec["status"] != "allocated" or any(rec.get(k) != r[k] for k in ("job", "pipeline") if k in r):
                continue
            transition(store, r["stage"], r["run_id"], "cancelled", reason=reason[:512], only_from="allocated", now=now)
        except (Refused, LostClaim):
            continue
        done.append(f"{r['stage']}/{r['run_id']}")
    return done


def pipeline_runs(pipeline_id: str, steps) -> list:
    """The runs of a pipeline's steps (execution_children, or its record's steps) as cancel_unstarted takes them."""
    return [
        {
            "stage": s["stage"],
            "run_id": s["run_id"],
            "pipeline": {"pipeline_id": pipeline_id, "step": s["step"], "iteration": s["iteration"]},
        }
        for s in steps
    ]


def interrupt(store, stage: str, run_id: str, *, attempt: int, exit_code=None, reason=None, now=None) -> tuple:
    """The trap after a Spot reclaim or a retryable error: interrupted, and the attempt in attempts[]. No run.json."""
    return transition(store, stage, run_id, "interrupted", attempt=attempt, exit_code=exit_code, reason=reason, now=now)


def run_json_key(stage: str, run_id: str) -> str:
    return L.key_for("run", None, stage=stage, run_id=run_id, path="run.json")


def _final_of(run_json: dict) -> str:
    """The final status that run.json gives (its status: SUCCEEDED, else a failure)."""
    return "succeeded" if run_json.get("status") == "SUCCEEDED" else "failed"


def _final(store, rec: dict, etag: str, status: str, verdict, models, t: str, ended: str) -> tuple:
    # No verdict for PhysicalAI-AV inputs: the dataset terms keep its results out of shared records
    upd = dict(
        rec, status=status, ended_at=ended, updated_at=t, verdict=None if PHYSICALAI_AV in rec["sources"] else verdict
    )
    if models is not None:
        upd["models"] = list(models)
    return upd, _write_status(store, upd, etag)


def write_run_json(run_store, key: str, run_id: str, body: bytes) -> None:
    """run.json at key with If-None-Match, then read back byte for byte; the same bytes already there count as done.
    No pai-pii tag: run.json is an output, not a record. Raises Refused for another attempt's run.json, BadRecord when
    it does not read back."""
    if len(body) > RUN_JSON_MAX_BYTES:
        raise BadRecord(f"{key}: more than {RUN_JSON_MAX_BYTES} bytes")
    try:
        run_store.put(key, body, if_none_match=True, meta={L.RUN_META: run_id})
        written = True
    except (PreconditionFailed, Conflict):
        written = False
    got = run_store.get(key, limit=RUN_JSON_MAX_BYTES)
    if got is not None and got[0] == body:
        return
    if written:
        raise BadRecord(f"{key} does not read back as it was written")
    raise Refused(f"{key} holds another run.json: another attempt finished the run")


def _attempt_end(store, stage: str, run_id: str, attempt: int, status: str):
    rec, etag = read_status(store, stage, run_id)
    _fence(rec, attempt)
    if not L.transition_ok(rec["status"], status):
        raise Refused(f"{stage}/{run_id}: {rec['status']} -> {status} is not a transition of stacks/layout.py")
    return rec, etag


def finish(
    store,
    run_store,
    stage: str,
    run_id: str,
    *,
    attempt: int,
    run_json: dict,
    verdict: Optional[str] = None,
    models=None,
    now=None,
    key: Optional[str] = None,
    body: Optional[bytes] = None,
) -> tuple:
    """The end of the claiming attempt: write_run_json() into the stage's bucket, then the final status with If-Match.
    body: the runner's bytes (default: run_json as JSON). Raises Unfinished when run.json is written and the status
    is not: readers take run.json as final, and repair() completes it."""
    if not isinstance(run_json, dict) or run_json.get("run_id") != run_id:
        raise ValueError(f"run.json: expected the run_id {run_id}")
    if verdict is not None and verdict not in L.VERDICTS:
        raise ValueError(f"verdict={verdict!r}: expected one of {', '.join(L.VERDICTS)}")
    body = (json.dumps(run_json, indent=1, sort_keys=True) + "\n").encode("utf-8") if body is None else body
    if json.loads(body.decode("utf-8")) != run_json:
        raise ValueError("run.json: body and run_json differ")
    status, t = _final_of(run_json), _stamp(now)
    rec, etag = _attempt_end(store, stage, run_id, attempt, status)
    key = key or run_json_key(stage, run_id)
    write_run_json(run_store, key, run_id, body)
    try:
        return _final(store, rec, etag, status, verdict, models, t, t)
    except CatalogError as e:
        raise Unfinished(f"{key} is written, the status is not final ({e}): readers take run.json as final") from e


TAG_WORKERS = 16
TAG_SECONDS = 600  # the end of a run does not wait longer than this for its tags


def tag_run(
    run_store, prefixes, cls: str, *, workers: int = TAG_WORKERS, seconds: float = TAG_SECONDS, clock=time.monotonic
) -> tuple:
    """Tags every version under prefixes with pai-pii=cls (the whole tag set: run data has no other tag), so that a
    plain aws s3 cp carries its class too. Returns (tagged, complete): False when a call failed or the time ran out,
    and the run stays untagged for repair. S3 errors of single versions never raise."""
    if cls not in L.PII_CLASSES:
        raise ValueError(f"pii class {cls!r}: expected one of {', '.join(L.PII_CLASSES)}")
    from concurrent.futures import ThreadPoolExecutor

    stop = clock() + seconds
    tags = {L.PII_TAG: cls}
    state = {"done": 0, "ok": True}
    lock = threading.Lock()

    def one(item):
        try:
            if clock() > stop:
                raise Unavailable("time is up")
            run_store.tag_version(item[0], item[1], tags)
            with lock:
                state["done"] += 1
        except CatalogError:
            state["ok"] = False

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for prefix in prefixes:
            try:
                for item in run_store.versions(prefix):
                    if clock() > stop:
                        state["ok"] = False
                        break
                    pool.submit(one, item)
            except CatalogError:
                state["ok"] = False
    return state["done"], state["ok"]


def mark_tagged(store, stage: str, run_id: str, now=None) -> None:
    """tagged=true on a final status record, one If-Match write. A record that moved raises LostClaim."""
    rec, etag = read_status(store, stage, run_id)
    if rec["status"] not in L.FINAL_STATUSES or rec.get("tagged") is True:
        return
    _write_status(store, dict(rec, tagged=True, updated_at=_stamp(now)), etag)


def conclude(
    store, stage: str, run_id: str, *, attempt: int, succeeded: bool, verdict: Optional[str] = None, now=None
) -> tuple:
    """The end of the claiming attempt of a runner without run.json (the search runners): result.json, written first,
    is the evidence. succeeded: exit 0 and the evidence is there. One If-Match write."""
    status, t = ("succeeded" if succeeded else "failed"), _stamp(now)
    rec, etag = _attempt_end(store, stage, run_id, attempt, status)
    return _final(store, rec, etag, status, verdict, None, t, t)


def repair(store, run_store, stage: str, run_id: str, now=None) -> Optional[dict]:
    """Completes the status from run.json after a crash between the two writes of finish(). Returns the record, or
    None when there is nothing to repair."""
    rec, etag = read_status(store, stage, run_id)
    if rec["status"] in L.FINAL_STATUSES:
        return None
    key = run_json_key(stage, run_id)
    got = run_store.get(key, limit=RUN_JSON_MAX_BYTES)
    if got is None:
        return None
    rj = _loads(got[0], key, RUN_JSON_MAX_BYTES)
    if rj.get("run_id") != run_id:
        raise BadRecord(f"{key}: run_id {rj.get('run_id')!r} is not its key's")
    status, t = _final_of(rj), _stamp(now)
    if not L.transition_ok(rec["status"], status):
        raise Refused(f"{key} is there, but the status is {rec['status']}: no repair")
    ended = rj.get("finished") if parse_time(rj.get("finished")) is not None else t
    return _final(store, rec, etag, status, None, None, t, ended)[0]


def view(
    register: Optional[dict] = None, status: Optional[dict] = None, run_json: Optional[dict] = None, now=None
) -> dict:
    """What a reader shows for a run, and the record that says it ("basis"): a final status, else run.json as final,
    else lost after deadline_at, else the status. A register record alone is unknown, never lost: runs can have a
    register record and no status record."""
    rec = status if status is not None else register
    if rec is None:
        raise ValueError("view: expected a register or a status record")
    now = time.time() if now is None else now
    st = status.get("status") if status is not None else None
    if st in L.FINAL_STATUSES:
        shown, basis = st, "status"
    elif run_json is not None:
        shown, basis = _final_of(run_json), "run.json"
    elif status is not None:
        late = (parse_time(status.get("deadline_at")) or 0) < now
        shown, basis = ("lost" if late else st), "status"
    else:
        shown, basis = "unknown", "register"
    return {"run_id": rec["run_id"], "stage": rec["stage"], "status": shown, "basis": basis}


# --- pipeline records ----------------------------------------------------------------------------------------------
# The Step Functions machines pai-auto-<kind>, and the EC2 Transfer fan-out (bin/transfer-fanout.sh)
PIPELINE_KINDS = ("loop", "transfer", "improve-loop", "transfer-fanout", "alpasim-library")
_STEP_KEYS = {"step", "iteration", "stage", "run_id"}
_SUMMARY_KEYS = {"status", "ended_at", "runs"}


def _pipeline_allocator_ok(v) -> bool:
    return (
        isinstance(v, dict)
        and set(v) == {"launcher", "command", "code_sha", "dirty"}
        and _str(_LAUNCHER)(v["launcher"])
        and _str(_COMMAND)(v["command"])
        and _opt(_str(_COMMIT))(v["code_sha"])
        and v["dirty"] in (None, True, False)
    )


_PIPELINE_RULES = {
    "kind": lambda v: v in PIPELINE_KINDS,
    "region": _str(_REGION),
    "label": _opt(_str(LABEL_RE)),
    "allocated_at": lambda v: parse_time(v) is not None,
    "allocator": _pipeline_allocator_ok,
}


def _step_ok(s) -> bool:
    return (
        isinstance(s, dict)
        and set(s) == _STEP_KEYS
        and _str(_JOB)(s["step"])
        and _iteration_ok(s["iteration"])
        and L.stage_bucket(s["stage"]) is not None
        and _str(L.RUN_ID_RE)(s["run_id"])
    )


def _steps_errors(steps) -> list:
    """Each step is one run that the pipeline starts, once: (step, iteration) and run_id are unique."""
    if not (isinstance(steps, list) and steps and all(_step_ok(s) for s in steps)):
        return [f"steps: expected a list of steps {sorted(_STEP_KEYS)} (a stage of RUN_DIRS, a run ID that is a ULID)"]
    if len({(s["step"], s["iteration"]) for s in steps}) < len(steps) or len({s["run_id"] for s in steps}) < len(steps):
        return ["steps: a step and iteration, or a run ID, is in the plan twice"]
    return []


def _summary_errors(summary, steps) -> list:
    """None until the end; then the final status, ended_at and the status (view()) of every run of the steps."""
    if summary is None:
        return []
    ids = {s.get("run_id") for s in steps if isinstance(s, dict)} if isinstance(steps, list) else set()
    if (
        isinstance(summary, dict)
        and set(summary) == _SUMMARY_KEYS
        and summary["status"] in L.FINAL_STATUSES
        and parse_time(summary["ended_at"]) is not None
        and isinstance(summary["runs"], dict)
        and set(summary["runs"]) == ids
        and all(v in VIEW_STATUSES for v in summary["runs"].values())
    ):
        return []
    return [
        f"summary: expected status ({', '.join(L.FINAL_STATUSES)}), ended_at and runs (the status of each run "
        "of the steps)"
    ]


def pipeline_errors(rec, key: Optional[str] = None) -> list:
    """Why a pipeline record breaks the rules or disagrees with its key; empty if valid."""
    if not isinstance(rec, dict):
        return ["not a JSON object"]
    errs = []
    if rec.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version {rec.get('schema_version')!r}: expected {SCHEMA_VERSION}")
    pid = rec.get("pipeline_id")
    try:
        dt = L.run_dt(pid)
    except ValueError:
        return errs + [f"pipeline_id {pid!r}: not a lower-case ULID"]
    if rec.get("dt") != dt:
        errs.append(f"dt {rec.get('dt')!r}: the date of the pipeline ID is {dt}")
    if key is not None:
        p = L.parse_key("datalake", key)
        if not p or p["template"] != "pipeline":
            errs.append(f"{key}: not a pipeline key")
        elif p["pipeline_id"] != pid:
            errs.append(f"{key}: the record names pipeline {pid}, which is not its key")
    return (
        errs
        + _rule_errors(rec, _PIPELINE_RULES)
        + _steps_errors(rec.get("steps"))
        + _summary_errors(rec.get("summary"), rec.get("steps"))
    )


def pipeline_record(
    pipeline_id: str,
    *,
    kind: str,
    steps,
    launcher: str,
    command: str,
    region: str,
    label: Optional[str] = None,
    code_sha: Optional[str] = None,
    dirty: Optional[bool] = None,
) -> dict:
    """The plan of a pipeline: each step is one run that it starts (iteration: the Map item, None for a step that runs
    once). Its content depends only on its arguments, so a retried write finds equal content. Raises BadRecord or
    ValueError for a value that breaks a rule."""
    rec = {
        "schema_version": SCHEMA_VERSION,
        "pipeline_id": pipeline_id,
        "kind": kind,
        "region": region,
        "dt": L.run_dt(pipeline_id),
        "allocated_at": iso(L.run_id_ms(pipeline_id)),
        "allocator": {"launcher": launcher, "command": command, "code_sha": code_sha, "dirty": dirty},
        "label": label,
        "steps": [{"iteration": None, **s} for s in steps],
        "summary": None,
    }
    errs = pipeline_errors(rec, L.pipeline_key(pipeline_id))
    if errs:
        raise BadRecord("pipeline record: " + "; ".join(errs))
    return rec


def create_pipeline(store, rec: dict) -> dict:
    """pipeline_record() with If-None-Match, after the records of its runs and before the first start. Equal content
    already there counts as done, so a retried start resumes."""
    key = L.pipeline_key(rec.get("pipeline_id"))
    errs = pipeline_errors(rec, key) + (["summary: a new record has none"] if rec.get("summary") is not None else [])
    if errs:
        raise BadRecord(f"{key}: " + "; ".join(errs))
    if not _create(store, key, rec):
        raise Refused(f"{key} holds another pipeline record")
    return rec


def read_pipeline(store, pipeline_id: str) -> tuple:
    """(record, etag) of a pipeline record. Raises Refused without one, BadRecord for a bad one."""
    key = L.pipeline_key(pipeline_id)
    got = store.get(key)
    if got is None:
        raise Refused(f"no pipeline record {key}")
    rec = _loads(got[0], key)
    errs = pipeline_errors(rec, key)
    if errs:
        raise BadRecord(f"{key}: " + "; ".join(errs))
    return rec, got[1]


def add_summary(store, pipeline_id: str, *, status: str, runs: dict, ended_at: Optional[str] = None, now=None) -> tuple:
    """The end of a pipeline, once: the summary with If-Match. Records hold IDs and statuses only: the metrics stay in
    the run folders. The same summary already there counts as done (give the execution's ended_at, so that a retry
    matches); another one is refused."""
    summary = {"status": status, "ended_at": ended_at or _stamp(now), "runs": dict(runs)}
    key = L.pipeline_key(pipeline_id)
    rec, etag = read_pipeline(store, pipeline_id)
    if rec["summary"] is None:
        upd = dict(rec, summary=summary)
        errs = pipeline_errors(upd, key)
        if errs:
            raise BadRecord(f"{key}: " + "; ".join(errs))
        try:
            return upd, _put(store, key, upd, if_match=etag)
        except (PreconditionFailed, Conflict):  # another writer after the read: what did it write?
            rec, etag = read_pipeline(store, pipeline_id)
    if rec["summary"] == summary:
        return rec, etag
    raise Refused(
        f"{key} holds another summary: a pipeline is summarised once"
        if rec["summary"] is not None
        else f"{key} changed after it was read: summarise it again"
    )


# --- the runs of a Step Functions pipeline ---------------------------------------------------------------------------
# (the step's key in the input's run_ids, the stages.py job). transfer and alpasim-library also start one run per Map
# item. A record names a step with '-' for '_'. The improve verdict is a step only with criteria.
PIPELINE_STEPS = {
    "loop": (("nurec", "nurec"), ("alpasim", "alpasim")),
    "transfer": (("transfer", "transfer"),),
    "improve-loop": (
        ("nurec", "nurec"),
        ("alpasim_base", "alpasim"),
        ("alpagym", "alpagym"),
        ("alpasim_trained", "alpasim"),
        ("verdict", "improve"),
    ),
    "alpasim-library": (("batch", "alpasim-batch"), ("alpasim", "alpasim")),
}
# Jobs that no stage machine runs (the improve Lambda state, the library batch's Report): minutes of wait per attempt
# (stages.LIBRARY_REPORT_MIN)
LAMBDA_JOBS = {"improve": 15, "alpasim-batch": 60}
# SSM contract key -> (component, run folder family) of the data lake's GPU machines. A CLI start names the execution
# by its run ID, an S3 event's start has its own name. pipeline_cli/lib/sfn.py and scripts/run_stop.py read this table.
LAKE_MACHINES = {
    "caption-state-machine-arn": ("ingest", "caption"),
    "anonymise-state-machine-arn": ("ingest", "anonymise"),
    "embed-state-machine-arn": ("search", "search"),
}
# The end of an execution -> the pipeline record's final status
EXECUTION_FINAL = {"SUCCEEDED": "succeeded", "FAILED": "failed", "TIMED_OUT": "failed", "ABORTED": "cancelled"}
_EXECUTION_NAME = re.compile(
    "(" + "|".join(re.escape(k) for k in PIPELINE_STEPS) + ")-(" + L.RUN_ID_RE.pattern.strip("^$") + ")"
)


def execution_name(kind: str, pipeline_id: str) -> str:
    """The name of a pipeline execution that bin/pipeline-run.sh starts: <kind>-<pipeline ID> (at most 39 of the 80
    characters)."""
    return f"{kind}-{pipeline_id}"


def execution_seed(arn: str, step: str, index=None) -> str:
    """The seed of an ID that the runner Lambda derives for a start without IDs (layout.derive_run_id)."""
    return "\n".join((arn, step, "" if index is None else str(index)))


def stage_run_id(run_id, name: str, arn: str, start_ms: int, stage: str) -> str:
    """The run ID of a stage execution: the input's ULID, else, when run_id is none or the execution's own name (a
    console start), one derived from the execution and the stage. Raises ValueError for any other value."""
    if isinstance(run_id, str) and L.RUN_ID_RE.fullmatch(run_id):
        return run_id
    if run_id in (None, "", name):
        return L.derive_run_id(start_ms, execution_seed(arn, stage))
    raise ValueError(f"run_id {str(run_id)[:80]!r}: expected a lower-case ULID (or none: the execution's own)")


def _value(inp: dict, key: str) -> str:
    v = inp.get(key)
    return v if isinstance(v, str) else ""


def pipeline_children(kind: str, inp: dict) -> list:
    """The runs that one execution starts, in order. refs: a variable that holds an earlier child's run ID (by its
    key). An improve loop on a given nurec_run, scene_ids or nurec_runs starts no NuRec run."""
    if kind not in PIPELINE_STEPS or not isinstance(inp, dict):
        raise ValueError(f"pipeline {kind!r}: expected one of {', '.join(PIPELINE_STEPS)} and an input object")

    def child(key, job, backend, params, refs=None, iteration=None):
        return {
            "key": key,
            "step": job if iteration is not None else key.replace("_", "-"),
            "iteration": iteration,
            "job": job,
            "backend": "sfn-" + (backend or "ec2"),
            "params": {k: v for k, v in params.items() if v},
            "refs": refs or {},
        }

    if kind == "transfer":
        jobs = inp.get("jobs")
        if not isinstance(jobs, list) or not jobs or not all(isinstance(j, dict) for j in jobs):
            raise ValueError("transfer: expected a list of jobs")
        return [
            child(i, "transfer", "batch", {"CLIPS": _value(j, "clips"), "CLIP_ID": _value(j, "clip_id")}, iteration=i)
            for i, j in enumerate(jobs)
        ]
    if kind == "alpasim-library":
        launches = inp.get("launches")
        if not isinstance(launches, list) or not launches or not all(isinstance(x, dict) for x in launches):
            raise ValueError("alpasim-library: expected a list of launches")
        params = [x.get("params") if isinstance(x.get("params"), dict) else {} for x in launches]
        return [
            child("batch", "alpasim-batch", "batch", {}),
            *(
                child(i, "alpasim", "ec2", {k: v for k, v in p.items() if isinstance(v, str)}, iteration=i)
                for i, p in enumerate(params)
            ),
        ]
    scene = {"CLIP_ID": _value(inp, "clip_id"), "DATASET_S3": _value(inp, "dataset_s3")}
    if kind == "loop":
        return [
            child("nurec", "nurec", "batch", scene),
            child("alpasim", "alpasim", "batch", {}, {"NUREC_RUN": "nurec"}),
        ]
    given, smap = _value(inp, "nurec_run"), {"SCENE_MAP": _value(inp, "scene_map")}
    sim = gym = {"NUREC_RUN": given, **smap}  # child() drops the empty values
    # Scenes that exist already (stages.improve_scenes): NVIDIA scenes, or the operator's NuRec runs (AlpaSim on the
    # first)
    ids, runs = _value(inp, "scene_ids"), _value(inp, "nurec_runs")
    if ids or runs:
        given = "scenes"
        sim, gym = ({"SCENE_IDS": ids},) * 2 if ids else ({"NUREC_RUN": runs.split(",")[0]}, {"NUREC_RUNS": runs})
    init = {"INIT_ALPAGYM_RUN": _value(inp, "init_alpagym_run")}  # the starting weights: also the baseline's
    refs = {} if given else {"NUREC_RUN": "nurec"}
    out = [] if given else [child("nurec", "nurec", _value(inp, "nurec_backend"), scene)]
    out += [
        child("alpasim_base", "alpasim", "ec2", {**sim, "ALPAGYM_RUN": init["INIT_ALPAGYM_RUN"]}, refs),
        child("alpagym", "alpagym", _value(inp, "alpagym_backend"), {**gym, **init}, refs),
        child("alpasim_trained", "alpasim", "ec2", sim, {**refs, "ALPAGYM_RUN": "alpagym"}),
    ]
    # the verdict against the criteria (a Lambda state): its record names the scene and the trained weights
    return out + (
        [
            child(
                "verdict",
                "improve",
                "lambda",
                {k: v for k, v in sim.items() if k != "SCENE_MAP"},
                {**refs, "ALPAGYM_RUN": "alpagym"},
            )
        ]
        if _value(inp, "criteria")
        else []
    )


def run_ids_of(kind: str, inp: dict) -> Optional[dict]:
    """{key: run_id} that an execution input carries (a Map item's key: its index), or None for a console start.
    A partial set, a key of no child, a value that is not a ULID or one ID twice raises ValueError."""
    children = pipeline_children(kind, inp)
    if kind == "transfer":
        got = {i: j["run_id"] for i, j in enumerate(inp["jobs"]) if "run_id" in j}
    elif kind == "alpasim-library":  # the batch's in run_ids, each launch's in launches[i]
        got = {i: x["run_id"] for i, x in enumerate(inp["launches"]) if "run_id" in x}
        own = inp.get("run_ids")
        if own is not None and not (isinstance(own, dict) and set(own) <= {"batch"}):
            raise ValueError("run_ids: expected an object with the batch's run ID only")
        got.update(own or {})
    else:
        got = inp.get("run_ids")
        if got is not None and not isinstance(got, dict):
            raise ValueError("run_ids: expected an object")
    if not got:
        return None
    if (
        set(got) != {c["key"] for c in children}
        or not all(isinstance(v, str) and L.RUN_ID_RE.fullmatch(v) for v in got.values())
        or len(set(got.values())) < len(got)
    ):
        want = ", ".join(str(c["key"]) for c in children)
        raise ValueError(f"{kind}: the run IDs of the input must be one lower-case ULID for each of {want}")
    return got


def with_run_ids(kind: str, inp: dict, ids: dict, label: Optional[str] = None) -> dict:
    """The execution input with its run IDs (run_ids, jobs[i].run_id or launches[i].run_id of a Map) and the label."""
    out = dict(inp)
    if kind == "transfer":
        out["jobs"] = [dict(j, run_id=ids[i]) for i, j in enumerate(inp["jobs"])]
    elif kind == "alpasim-library":
        out["launches"] = [dict(x, run_id=ids[i]) for i, x in enumerate(inp["launches"])]
        out["run_ids"] = {"batch": ids["batch"]}
    else:
        out["run_ids"] = {c["key"]: ids[c["key"]] for c in pipeline_children(kind, inp)}
    if label:
        out["label"] = label
    return out


def derived_ids(kind: str, inp: dict, arn: str, start_ms: int) -> tuple:
    """(pipeline ID, {key: run ID}) of a start without IDs, derived from the execution, so every reader and every
    retry of the runner Lambda gets the same."""
    pid = L.derive_run_id(start_ms, execution_seed(arn, "pipeline"))
    return pid, {
        c["key"]: L.derive_run_id(start_ms, execution_seed(arn, c["step"], c["iteration"]))
        for c in pipeline_children(kind, inp)
    }


def execution_children(kind: str, name: str, arn: str, start_ms: Optional[int], inp: dict) -> tuple:
    """(pipeline ID, [{step, iteration, stage, run_id}]) of one execution, as its records name them: the input's IDs
    and the pipeline ID of the name <kind>-<pipeline ID>, else derived_ids (start_ms is needed then). Reads nothing."""
    ids = run_ids_of(kind, inp)
    m = _EXECUTION_NAME.fullmatch(name or "")
    if ids is not None and m and m.group(1) == kind:
        pid = m.group(2)
    else:
        if not isinstance(start_ms, int):
            raise ValueError(f"{name}: the IDs are derived from the execution's start, which is not known")
        pid, derived = derived_ids(kind, inp, arn, start_ms)
        ids = ids if ids is not None else derived
    return pid, [
        {"step": c["step"], "iteration": c["iteration"], "stage": c["job"], "run_id": ids[c["key"]]}
        for c in pipeline_children(kind, inp)
    ]


def run_wait_min(st, job: str, backend: str) -> int:
    """One run's wait before its deadline_at: max_wait_min for every attempt plus the HyperPod queue, up to the limit;
    LAMBDA_JOBS for a Lambda job."""
    if job in LAMBDA_JOBS:
        return LAMBDA_JOBS[job]
    per = st.max_wait_min(job)
    return min(per * (1 + st.SPOT_RELAUNCHES) + (st.HYPERPOD_QUEUE_MIN if "hyperpod" in backend else 0), _MAX_WAIT_MIN)


def allocate_pipeline(
    store,
    kind: str,
    inp: dict,
    *,
    pipeline_id: str,
    ids: dict,
    region: str,
    launcher: str,
    command: str,
    wait_of,
    max_skew_s: float,
    label: Optional[str] = None,
    code_sha: Optional[str] = None,
    dirty: Optional[bool] = None,
    required: bool = True,
    clock=time.time,
) -> list:
    """The records of a pipeline's start, in order: the clock check, each run's register and status records, then the
    pipeline record. Every write is idempotent, so a retried start resumes. A later step starts after the earlier ones
    end, so each deadline_at covers the whole pipeline. Raises Refused and ValueError; with required=False it returns
    the warnings and stops at the first write that S3 refuses."""
    children = pipeline_children(kind, inp)
    if set(ids) != {c["key"] for c in children}:
        raise ValueError(f"{kind}: expected one run ID for each child")
    wait = min(sum(wait_of(c["job"], c["backend"]) for c in children), _MAX_WAIT_MIN)
    runs, steps = [], []
    for c in children:  # each job of a pipeline is its own run folder family (stages.runs_dir)
        params = dict(c["params"], **{k: ids[ref] for k, ref in c["refs"].items()})
        runs.append(
            dict(
                stage=c["job"],
                job=c["job"],
                backend=c["backend"],
                run_id=ids[c["key"]],
                params=launch_params(params),
                pipeline={"pipeline_id": pipeline_id, "step": c["step"], "iteration": c["iteration"]},
            )
        )
        steps.append({"step": c["step"], "iteration": c["iteration"], "stage": c["job"], "run_id": ids[c["key"]]})
    rec = pipeline_record(
        pipeline_id,
        kind=kind,
        steps=steps,
        launcher=launcher,
        command=command,
        region=region,
        label=label,
        code_sha=code_sha,
        dirty=dirty,
    )  # a bad value stops here, before any request
    try:
        check_clock(store, max_skew_s, clock)
    except Refused:
        raise
    except CatalogError as e:
        if required:
            raise Refused(f"no records for the pipeline ({e}), and the register is required") from e
        return [f"the pipeline and its runs start without records: {e}"]
    for r in runs:
        got = allocate(
            store,
            region=region,
            launcher=launcher,
            command=command,
            wait_min=wait,
            max_skew_s=max_skew_s,
            label=label,
            code_sha=code_sha,
            dirty=dirty,
            required=required,
            clock=clock,
            clock_checked=True,
            **r,
        )
        if got.warning:
            return [f"{r['stage']}/{r['run_id']}: {got.warning}; the other runs and the pipeline start without records"]
    try:
        create_pipeline(store, rec)
    except Refused:
        raise
    except CatalogError as e:
        if required:
            raise Refused(f"no pipeline record ({e}), and the register is required") from e
        return [f"the pipeline starts without its pipeline record: {e}"]
    return []


def summary_runs(store, steps, run_jsons: dict) -> dict:
    """{run_id: status} of a summary: run.json's status, else the view() of the status record, else unknown."""
    out = {}
    for s in steps:
        rid = s["run_id"]
        if isinstance(run_jsons.get(rid), dict):
            out[rid] = _final_of(run_jsons[rid])
            continue
        try:
            out[rid] = view(status=read_status(store, s["stage"], rid)[0])["status"]
        except (CatalogError, ValueError):
            out[rid] = "unknown"
    return out


# --- the host of an attempt ------------------------------------------------------------------------------------------
class Imds:
    """IMDSv2 reads through urllib, so the token is on no command line. get() is None outside EC2, for a missing item
    and with AWS_EC2_METADATA_DISABLED=true (botocore's variables)."""

    def __init__(self, env=None, timeout: float = 1.0):
        env = os.environ if env is None else env
        self.off = str(env.get("AWS_EC2_METADATA_DISABLED", "")).lower() == "true"
        self.base = (env.get("AWS_EC2_METADATA_SERVICE_ENDPOINT") or "http://169.254.169.254/").rstrip("/") + "/latest"
        self.timeout, self.token = timeout, None
        # http: and https: only (botocore's rule), no proxy: any other URL type fails, and the first get() turns the
        # reads off
        self._opener = urllib.request.OpenerDirector()
        for h in (
            urllib.request.HTTPHandler(),
            urllib.request.HTTPSHandler(),
            urllib.request.UnknownHandler(),
            urllib.request.HTTPDefaultErrorHandler(),
            urllib.request.HTTPErrorProcessor(),
        ):
            self._opener.add_handler(h)

    def _open(self, req) -> str:
        with self._opener.open(req, timeout=self.timeout) as r:
            return r.read(4096).decode("utf-8", "replace").strip()

    def get(self, path: str) -> Optional[str]:
        if self.off:
            return None
        if self.token is None:
            try:
                self.token = self._open(
                    urllib.request.Request(
                        self.base + "/api/token", method="PUT", headers={"X-aws-ec2-metadata-token-ttl-seconds": "300"}
                    )
                )
            except (OSError, ValueError):  # no IMDS here: no later read waits for it again
                self.off = True
                return None
        try:
            return (
                self._open(
                    urllib.request.Request(
                        f"{self.base}/meta-data/{path}", headers={"X-aws-ec2-metadata-token": self.token}
                    )
                )
                or None
            )
        except (OSError, ValueError):  # a 404 (urllib's HTTPError is an OSError): no such item
            return None


def spot_notice(text: Optional[str]) -> Optional[dict]:
    """{action, time} of the Spot interruption notice in IMDS, or None: the rule of notice_from() in scripts/resume.py
    (a test compares them)."""
    try:
        d = json.loads(text) if text else None
    except ValueError:
        return None
    if isinstance(d, dict) and isinstance(d.get("action"), str) and isinstance(d.get("time"), str):
        return {"action": d["action"][:32], "time": d["time"][:32]}
    return None


def host_region(env=None, imds=None) -> Optional[str]:
    """This host's Region: AWS_REGION, AWS_DEFAULT_REGION, else IMDS."""
    env = os.environ if env is None else env
    region = env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or (imds or Imds(env)).get("placement/region")
    return region if region and _REGION.fullmatch(region) else None


def compute_ids(env=None, imds=None) -> dict:
    """The compute IDs of this attempt. The host of a Batch or SLURM job outlives the job, so its instance ID is never
    the attempt's compute."""
    env = os.environ if env is None else env
    imds = imds or Imds(env)
    out: dict = {}
    if env.get("AWS_BATCH_JOB_ID"):
        n = env.get("AWS_BATCH_JOB_ATTEMPT", "")
        out.update(batch_job_id=env["AWS_BATCH_JOB_ID"], batch_attempt=int(n) if n.isdigit() and int(n) >= 1 else None)
    elif env.get("SLURM_JOB_ID"):
        out["slurm_job_id"] = env["SLURM_JOB_ID"]
    else:
        out["instance_id"] = imds.get("instance-id")
    out["instance_type"] = imds.get("instance-type")
    return {k: v for k, v in out.items() if v is not None}


def stop_reason(exit_code: int, env=None, imds=None) -> Optional[str]:
    """Why a failed attempt was stopped from outside, or None: a Spot notice in IMDS, or the stop signal of Batch or
    SLURM. On EC2 a SIGTERM alone is no interruption: the billing guard's shutdown sends it too."""
    if exit_code == 0:
        return None
    env = os.environ if env is None else env
    notice = spot_notice((imds or Imds(env)).get("spot/instance-action"))
    if notice:
        return f"spot interruption notice: {notice['action']} at {notice['time']}"
    if exit_code == SIGTERM_EXIT and env.get("AWS_BATCH_JOB_ID"):
        return "Batch stopped the job (SIGTERM)"
    if exit_code == SIGTERM_EXIT and env.get("SLURM_JOB_ID"):
        return "SLURM stopped the job (SIGTERM)"
    return None


class HostReads:
    """The reads of the stopped proof on a host: EC2 and Batch through the host's AWS CLI (any version: they are
    reads), and the HyperPod job record in the run's bucket."""

    def __init__(self, region: str, run_bucket: Optional[str] = None, run=subprocess.run, aws: str = "aws", env=None):
        self.region, self.run_bucket, self._run, self._aws, self._env = region, run_bucket, run, aws, env

    def _call(self, args: list) -> dict:
        """The JSON answer; {"error": code} for an error answer."""
        try:
            p = self._run(
                [self._aws, "--region", self.region, "--output", "json", *args],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise Unavailable(f"aws {' '.join(args[:2])}: {e}") from e
        if p.returncode != 0:
            m = _CLI_ERROR.search(p.stderr or "")
            return {"error": m.group(1) if m else f"exit {p.returncode}"}
        try:
            out = json.loads(p.stdout or "{}")
        except ValueError as e:
            raise Unavailable(f"aws {' '.join(args[:2])}: not a JSON answer") from e
        return out if isinstance(out, dict) else {}

    def ec2_state(self, instance_id: str) -> Optional[str]:
        """The state name; None when EC2 no longer knows the instance (it ended long ago)."""
        out = self._call(["ec2", "describe-instances", "--instance-ids", instance_id])
        if out.get("error") == "InvalidInstanceID.NotFound":
            return None
        if "error" in out:
            raise Unavailable(f"ec2 describe-instances {instance_id}: {out['error']}")
        states = [
            (i.get("State") or {}).get("Name") for r in out.get("Reservations") or [] for i in r.get("Instances") or []
        ]
        return states[0] if states else None

    def batch_status(self, job_id: str) -> Optional[str]:
        out = self._call(["batch", "describe-jobs", "--jobs", job_id])
        if "error" in out:
            raise Unavailable(f"batch describe-jobs {job_id}: {out['error']}")
        jobs = out.get("jobs") or []
        return jobs[0].get("status") if jobs else None

    def slurm_state(self, run_id: str, slurm_job_id: str) -> Optional[str]:
        """The state of the HyperPod job record when it names that job, else None."""
        if not self.run_bucket:
            return None
        key = f"{HYPERPOD_JOBS}{run_id}.json"
        got = host_store(self.run_bucket, self.region, self._run, self._env).get(key)
        if got is None:
            return None
        rec = _loads(got[0], key)
        return rec.get("state") if str(rec.get("slurm_job_id")) == str(slurm_job_id) else None


# --- commands ------------------------------------------------------------------------------------------------------
def _code() -> tuple:
    """(git sha, dirty) of this file's checkout, as stacks/build_info.py reads them; (None, None) without git."""

    def git(*args):
        try:
            p = subprocess.run(["git", "-C", os.path.dirname(HERE), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    sha = git("rev-parse", "HEAD")
    if not (sha and _COMMIT.fullmatch(sha)):
        return None, None
    dirty = git("status", "--porcelain", "--untracked-files=no")
    return sha, (bool(dirty) if dirty is not None else None)


class _NoClient:
    """The store of a host without a client: every request raises Unavailable, so the run starts without a record (a
    warning) or refuses (--require-register)."""

    def __init__(self, err: Unavailable):
        self.err = err

    def server_time(self):
        raise self.err

    def get(self, key, **kw):
        raise self.err

    def put(self, key, body, **kw):
        raise self.err


def _warn(e) -> None:
    print(f"WARNING: {e}", file=sys.stderr)


def _s3_uri(uri) -> tuple:
    """(bucket, key) of s3://<bucket>/<key>."""
    ok = isinstance(uri, str) and uri.startswith("s3://")
    bucket, _, key = uri[len("s3://") :].partition("/") if ok else ("", "", "")
    if not bucket or not key:
        raise ValueError(f"{str(uri)[:120]!r}: expected s3://<bucket>/<key>")
    return bucket, key


def _run_json_at(uri: str, stage: str, run_id: str) -> tuple:
    """(bucket, key of run.json) in the run folder URI. A folder of another run refuses."""
    bucket, key = _s3_uri(uri)
    key = key if key.endswith("/") else key + "/"
    home = L.stage_bucket(stage)
    got = next((p for p in (L.parse_run_folder(b, key) for b in ((home,) if home else L.BUCKETS)) if p), None)
    if not got or got["path"] or (got["stage"], got["run_id"]) != (stage, run_id):
        raise ValueError(f"{uri}: not the run folder of {stage}/{run_id}")
    return bucket, got["prefix"] + "run.json"


def _ulid(run_id: str) -> str:
    if not L.RUN_ID_RE.fullmatch(run_id):
        raise Refused(f"run ID {run_id!r} is not a lower-case ULID: the run has no status record")
    return run_id


_CATALOG_ENV = re.compile(r"^(PAI_CATALOG_BUCKET|PAI_CATALOG_REGION)='([^'\n]*)'$", re.M)


def _catalog(args, env, imds) -> tuple:
    """(the catalogue's store, this host's Region): from --catalog-env, else --bucket in --lake-region (default: this
    host's, for the data lake's own runners)."""
    region = args.region or host_region(env, imds)
    bucket, lake_region = args.bucket, args.lake_region
    if args.catalog_env:
        try:
            with open(args.catalog_env, encoding="utf-8") as f:
                vals = dict(_CATALOG_ENV.findall(f.read()))
        except OSError as e:
            raise Unavailable(f"{args.catalog_env}: {e}") from e
        bucket, lake_region = vals.get("PAI_CATALOG_BUCKET"), vals.get("PAI_CATALOG_REGION")
    lake_region = lake_region or region
    if not (bucket and lake_region and region):
        raise Unavailable("no catalogue: give --catalog-env, or --bucket and a Region")
    return host_store(bucket, lake_region, env=env), region


def _claim_cmd(args, env, imds) -> int:
    rid = _ulid(args.run_id)
    store, region = _catalog(args, env, imds)
    compute = {} if args.compute == "none" else compute_ids(env, imds)
    reads = HostReads(region, args.run_bucket, aws=env.get("PAI_AWS_V2") or "aws", env=env)
    rec, _ = claim_waiting(
        store,
        args.stage,
        rid,
        compute=compute,
        ec2_state=reads.ec2_state,
        batch_status=reads.batch_status,
        slurm_state=reads.slurm_state,
        wait_s=CLAIM_WAIT_S,
        poll_s=CLAIM_POLL_S,
    )
    print(rec["attempt"])
    return 0


def _interrupt_cmd(args, env, imds) -> int:
    reason = stop_reason(args.exit_code, env, imds)
    if reason is None:
        return 4
    print(reason)
    if args.attempt is not None:
        try:
            store, _ = _catalog(args, env, imds)
            interrupt(
                store, args.stage, _ulid(args.run_id), attempt=args.attempt, exit_code=args.exit_code, reason=reason
            )
        except (CatalogError, ValueError) as e:
            _warn(f"the status record does not show the interruption: {e}")
    return 0


def _tag_end(args, env, imds, run_store, folder: str) -> None:
    """The last step of a runner's end: the run's pai-pii class on its folder, then tagged=true. Only in the artifacts
    bucket (the others hold no classed data). Only a WARNING, as the runner's exit code is its own: an untagged run
    stays tagged=false for the next repair or the retention report."""
    if L.stage_bucket(args.stage) != "artifacts":
        return
    try:
        store, _ = _catalog(args, env, imds)
        rid = _ulid(args.run_id)
        rec, _ = read_status(store, args.stage, rid)
        count, complete = tag_run(run_store, [folder], rec["pii_out"])
        if not complete:
            _warn(
                f"{args.stage}/{rid}: not every object of {folder} is tagged (a denied or failed call, or the "
                f"{TAG_SECONDS} s limit): tagged stays false"
            )
            return
        mark_tagged(store, args.stage, rid)
        print(f"[run-catalog] tagged {count} object version(s) under {folder}", file=sys.stderr)
    except (CatalogError, ValueError) as e:
        _warn(f"the run's objects are not tagged: {e}")


def _finish_cmd(args, env, imds) -> int:
    region = args.region or host_region(env, imds)
    if not region:
        raise Unavailable("no Region: give --region")
    if args.evidence:
        if args.attempt is None:
            return 0
        bucket, key = _s3_uri(args.evidence)
        found = host_store(bucket, region, env=env).get(key) is not None
        store, _ = _catalog(args, env, imds)
        conclude(
            store,
            args.stage,
            _ulid(args.run_id),
            attempt=args.attempt,
            succeeded=found and args.exit_code == 0,
            verdict=args.verdict,
        )
        _tag_end(args, env, imds, host_store(bucket, region, env=env), key.rpartition("/")[0] + "/")
        return 0
    if not (args.run_json and args.run_uri):
        raise ValueError("finish: give --run-json and --run-uri, or --evidence")
    if args.attempt is None and not L.RUN_ID_RE.fullmatch(args.run_id):
        return 3  # a run ID that is not a ULID (a test or a hand run) has no record: the runner copies run.json
    with open(args.run_json, "rb") as f:
        body = f.read(RUN_JSON_MAX_BYTES + 1)
    run_json = _loads(body, args.run_json, RUN_JSON_MAX_BYTES)
    bucket, key = _run_json_at(args.run_uri, args.stage, args.run_id)
    run_store = host_store(bucket, region, env=env)
    if args.attempt is None:  # no claim: run.json alone, once
        write_run_json(run_store, key, args.run_id, body)
        return 0
    store, _ = _catalog(args, env, imds)
    try:
        finish(
            store,
            run_store,
            args.stage,
            _ulid(args.run_id),
            attempt=args.attempt,
            run_json=run_json,
            verdict=args.verdict,
            key=key,
            body=body,
        )
    except Unfinished as e:
        _warn(e)
    _tag_end(args, env, imds, run_store, key[: -len("run.json")])
    return 0


_RUNNER_COMMANDS = {"claim": _claim_cmd, "interrupt": _interrupt_cmd, "finish": _finish_cmd}


def _runner(args) -> int:
    """A runner command, on its host: a WARNING and exit 1 (refused) or 3 (no client, no catalogue, an S3 refusal)."""
    env = os.environ
    try:
        return _RUNNER_COMMANDS[args.cmd](args, env, Imds(env))
    except (Refused, LostClaim, ValueError) as e:
        _warn(e)
        return 1
    except CatalogError as e:
        _warn(e)
        return 3


def _param(text: str) -> tuple:
    k, sep, v = text.partition("=")
    if not sep or not _PARAM_KEY.fullmatch(k):
        raise argparse.ArgumentTypeError(f"{text!r}: expected KEY=VALUE")
    return k, v


def _param_file(text: str) -> tuple:
    rid, sep, path = text.partition("=")
    if not sep or not L.RUN_ID_RE.fullmatch(rid) or not path:
        raise argparse.ArgumentTypeError(f"{text!r}: expected RUN_ID=FILE")
    return rid, path


def _step_arg(text: str) -> dict:
    parts = text.split(":")
    if len(parts) != 4 or not (parts[1] == "" or parts[1].isdigit()):
        raise argparse.ArgumentTypeError(f"{text!r}: expected STEP:ITERATION:STAGE:RUN_ID")
    return {"step": parts[0], "iteration": int(parts[1]) if parts[1] else None, "stage": parts[2], "run_id": parts[3]}


def _pipeline_cmd(args, st, limit: int) -> int:
    """pipeline: the pipeline ID, then one run ID for each step or Map job, then their records (allocate_pipeline)."""
    try:
        inp = json.loads(sys.stdin.read())
        if run_ids_of(args.kind, inp) is not None:
            raise ValueError("the input has run IDs already")
        pid = L.new_run_id()  # the pipeline's first, then its runs' (their order in time)
        ids = {c["key"]: L.new_run_id() for c in pipeline_children(args.kind, inp)}
        if not args.ids_only:
            if not (args.bucket and args.lake_region):
                raise ValueError("pipeline: give --bucket and --lake-region, or --ids-only")
            sha, dirty = _code()
            for w in allocate_pipeline(
                Boto3Store(args.bucket, args.lake_region),
                args.kind,
                inp,
                pipeline_id=pid,
                ids=ids,
                region=args.region,
                launcher=args.launcher,
                command=args.command,
                wait_of=lambda job, backend: run_wait_min(st, job, backend),
                max_skew_s=limit,
                label=args.label,
                code_sha=sha,
                dirty=dirty,
                required=args.require_register,
            ):
                _warn(w)
        elif args.label and not LABEL_RE.fullmatch(args.label):
            raise ValueError(f"label {args.label!r}: breaks its rule (a cost tag value)")
    except (CatalogError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(pid)
    print(json.dumps(with_run_ids(args.kind, inp, ids, args.label), separators=(",", ":")))
    return 0


def _children_cmd(args) -> int:
    """children: the pipeline ID, then '<step>\\t<iteration>\\t<stage>\\t<run_id>' for each run of the execution."""
    try:
        with open(args.describe, encoding="utf-8") as f:
            d = json.load(f)
        at = aws_time(d.get("startDate"))
        pid, runs = execution_children(
            args.kind,
            d.get("name"),
            d.get("executionArn"),
            None if at is None else int(round(at * 1000)),
            json.loads(d.get("input") or "{}"),
        )
    except (OSError, TypeError, ValueError, AttributeError) as e:
        print(f"ERROR: {args.describe}: not the describe-execution of a {args.kind} execution ({e})", file=sys.stderr)
        return 1
    print(pid)
    for r in runs:
        print(f"{r['step']}\t{'' if r['iteration'] is None else r['iteration']}\t{r['stage']}\t{r['run_id']}")
    return 0


def _summary_cmd(args) -> int:
    """pipeline-summary: (--create: the pipeline record first) the summary of the record, once."""
    status = EXECUTION_FINAL.get(args.status, args.status)
    try:
        run_jsons = {}
        for rid, path in args.run_json:
            with open(path, "rb") as f:
                run_jsons[rid] = _loads(f.read(RUN_JSON_MAX_BYTES + 1), path, RUN_JSON_MAX_BYTES)
        store = Boto3Store(args.bucket, args.lake_region)
        if args.create:
            sha, dirty = _code()
            if not (args.kind and args.region and args.launcher and args.command and args.step):
                raise ValueError("--create: give --kind, --region, --launcher, --command and every --step")
            create_pipeline(
                store,
                pipeline_record(
                    args.pipeline_id,
                    kind=args.kind,
                    steps=args.step,
                    launcher=args.launcher,
                    command=args.command,
                    region=args.region,
                    label=args.label,
                    code_sha=sha,
                    dirty=dirty,
                ),
            )
        rec, _ = read_pipeline(store, args.pipeline_id)
        rec, _ = add_summary(
            store,
            args.pipeline_id,
            status=status,
            runs=summary_runs(store, rec["steps"], run_jsons),
            ended_at=args.ended_at,
        )
    except (Refused, ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except CatalogError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    print(json.dumps(rec["summary"], indent=1, sort_keys=True))
    return 0


def _cancel_cmd(args) -> int:
    """cancel-unstarted: allocated -> cancelled for the runs of a start that stopped before them (cancel_unstarted),
    one '<stage>/<run_id> cancelled' line each."""
    try:
        store = Boto3Store(args.bucket, args.lake_region)
        runs = []
        for ref in args.run:
            stage, _, rid = ref.partition("/")
            runs.append({"stage": stage, "run_id": _ulid(rid), **({"job": args.job} if args.job else {})})
        if args.pipeline_id:
            rec, _ = read_pipeline(store, _ulid(args.pipeline_id))
            runs += pipeline_runs(rec["pipeline_id"], rec["steps"])
        for ref in cancel_unstarted(store, runs, reason=args.reason):
            print(f"{ref} cancelled (it never started)")
    except (Refused, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except CatalogError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    return 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_catalog.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("new", help="a run ID for a plan (no record, no AWS)")
    d = sub.add_parser("derive", help="the run ID of a starter that gets none (no record, no AWS)")
    d.add_argument("--time", required=True, help="the start's time, ISO 8601 UTC (an event's $.time)")
    d.add_argument("--seed", required=True, help="the text that names the start once (an event's $.id)")
    c = sub.add_parser("clock", help="this computer's clock against S3 (a read)")
    c.add_argument("--bucket", required=True, help="a bucket of this app (its S3 answer has the time)")
    c.add_argument("--region", required=True, help="its Region")
    c.add_argument("--max-skew-s", type=int, help="the limit (default: CLOCK_SKEW_S of stages.py)")
    a = sub.add_parser("allocate", help="the run ID of a run that starts, with its register record")
    a.add_argument("--bucket", required=True, help="the data lake bucket")
    a.add_argument("--lake-region", required=True, help="its Region (the home Region)")
    a.add_argument("--region", required=True, help="the Region where the run computes")
    a.add_argument("--job", required=True, help="the stages.py key (or the stage of a run outside stages.py)")
    a.add_argument("--stage", help="the run folder family (default: the runs dir of the job)")
    a.add_argument("--launcher", required=True, help="the launcher that starts the run (bin/…)")
    a.add_argument("--command", required=True, help="the CLI command of the start (launch nurec, …)")
    a.add_argument("--backend", required=True, choices=BACKENDS)
    a.add_argument("--run-id", help="the ID that the starter has (derive, or new before a launch): it never changes")
    a.add_argument("--wait-min", type=int, help="the completion wait of one attempt (default: max_wait_min of the job)")
    a.add_argument("--label", help="the run's label (--run-tag), a field of the record")
    a.add_argument(
        "--params-from-env",
        action="store_true",
        help="add the job's launch variables (stages.py env, INPUT_KEYS) that the environment sets",
    )
    a.add_argument(
        "--param",
        type=_param,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a launch variable that is set (repeat it for each; it replaces one from the environment)",
    )
    a.add_argument("--require-register", action="store_true", help="refuse to give an ID without a register record")
    a.add_argument(
        "--pii-out",
        choices=L.PII_CLASSES,
        help="the class of the run's outputs, lower than its inputs' (the anonymise job: redacted, or "
        "unredacted for a private_places source); default: the inputs' class",
    )
    a.add_argument("--max-skew-s", type=int, help="the clock limit (default: CLOCK_SKEW_S of stages.py)")
    a.add_argument("--pipeline-id", help="the pipeline that starts the run (bin/transfer-fanout.sh: PAI_PIPELINE_ID)")
    a.add_argument("--step", help="with --pipeline-id: the run's step (default: the job)")
    a.add_argument("--iteration", type=int, help="with --pipeline-id: the run's iteration (a fan-out's job index)")
    p = sub.add_parser("pipeline", help="the pipeline ID and the run IDs of a Step Functions pipeline that starts")
    p.add_argument("--kind", required=True, choices=sorted(PIPELINE_STEPS))
    p.add_argument("--bucket", help="the data lake bucket (the records); without it, give --ids-only")
    p.add_argument("--lake-region", help="its Region (the home Region)")
    p.add_argument("--ids-only", action="store_true", help="IDs without records: nothing is read or written")
    p.add_argument("--region", required=True, help="the Region where the runs compute")
    p.add_argument("--launcher", required=True, help="the launcher that starts the pipeline (bin/…)")
    p.add_argument("--command", required=True, help="the CLI command of the start (pipeline run, …)")
    p.add_argument("--label", help="the label of the pipeline and its runs (--run-tag)")
    p.add_argument("--require-register", action="store_true", help="refuse to give IDs without the records")
    p.add_argument("--max-skew-s", type=int, help="the clock limit (default: CLOCK_SKEW_S of stages.py)")
    c = sub.add_parser("children", help="the pipeline ID and the runs of one execution (describe-execution; no AWS)")
    c.add_argument("--kind", required=True, choices=sorted(PIPELINE_STEPS))
    c.add_argument("--describe", required=True, help="the JSON of aws stepfunctions describe-execution")
    s = sub.add_parser("pipeline-summary", help="the end of a pipeline: its summary in the pipeline record, once")
    s.add_argument("--bucket", required=True, help="the data lake bucket")
    s.add_argument("--lake-region", required=True, help="its Region (the home Region)")
    s.add_argument("--pipeline-id", required=True)
    s.add_argument(
        "--status",
        required=True,
        choices=sorted(set(EXECUTION_FINAL) | set(L.FINAL_STATUSES)),
        help="the end of the execution, or a final status",
    )
    s.add_argument("--ended-at", help="the end, ISO 8601 UTC (default: now; give the execution's, so a retry matches)")
    s.add_argument(
        "--run-json",
        type=_param_file,
        action="append",
        default=[],
        metavar="RUN_ID=FILE",
        help="a run's run.json, for its status (a run without one: its status record)",
    )
    s.add_argument(
        "--create",
        action="store_true",
        help="first the pipeline record of a pipeline without one (bin/transfer-fanout.sh)",
    )
    s.add_argument("--kind", choices=PIPELINE_KINDS, help="with --create")
    s.add_argument("--region", help="with --create: the Region where the runs computed")
    s.add_argument("--launcher", help="with --create")
    s.add_argument("--command", help="with --create")
    s.add_argument("--label", help="with --create")
    s.add_argument(
        "--step",
        type=_step_arg,
        action="append",
        default=[],
        metavar="STEP:ITERATION:STAGE:RUN_ID",
        help="with --create: one run of the plan, in order (ITERATION may be empty)",
    )
    u = sub.add_parser(
        "cancel-unstarted", help="allocated -> cancelled for the runs of a start that stopped before them"
    )
    u.add_argument("--bucket", required=True, help="the data lake bucket")
    u.add_argument("--lake-region", required=True, help="its Region (the home Region)")
    u.add_argument("--reason", required=True, help="why they never start (the status record's reason)")
    u.add_argument("--run", action="append", default=[], metavar="STAGE/RUN_ID", help="a run of the start (repeat it)")
    u.add_argument("--job", help="with --run: the stages.py key that its record names")
    u.add_argument("--pipeline-id", help="every step of this pipeline record")

    def runner(name: str, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text)
        p.add_argument("--stage", required=True, help="the run folder family (stages.runs_dir of the job)")
        p.add_argument("--run-id", required=True)
        p.add_argument("--catalog-env", help="code/scripts/catalog.env: the catalogue's bucket and Region")
        p.add_argument("--bucket", help="without --catalog-env: the catalogue's bucket (the data lake)")
        p.add_argument("--lake-region", help="its Region (default: this host's)")
        p.add_argument("--region", help="this host's Region (default: AWS_REGION, AWS_DEFAULT_REGION, IMDS)")
        return p

    c = runner("claim", "the start of an attempt on its host: it claims the run's status record")
    c.add_argument("--run-bucket", help="the bucket of the run folder (its HyperPod job record)")
    c.add_argument(
        "--compute",
        choices=("auto", "none"),
        default="auto",
        help="none: no compute IDs (the runtime search of bin/search.sh)",
    )
    i = runner("interrupt", "the trap: interrupted after a stop from outside, and no run.json (exit 4: none)")
    f = runner("finish", "the end of the attempt: run.json once, then the final status")
    for p in (i, f):
        p.add_argument("--attempt", type=int, help="the attempt that claim printed (none: the claim failed)")
        p.add_argument("--exit-code", type=int, required=True, help="the runner's exit code")
    f.add_argument("--run-json", help="the run.json that scripts/lineage/run_manifest.py wrote")
    f.add_argument("--run-uri", help="s3://<bucket>/<run folder>/")
    f.add_argument("--evidence", help="s3://<bucket>/<key> of the result.json of a runner without run.json")
    f.add_argument("--verdict", choices=L.VERDICTS)
    return ap


def main(argv=None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    if args.cmd == "new":
        print(L.new_run_id())
        return 0
    if args.cmd == "derive":
        at = parse_time(args.time)
        if at is None or not args.seed:
            ap.error("derive: --time must be ISO 8601 UTC (YYYY-MM-DDTHH:MM:SS[.fff]Z) and --seed text")
        print(L.derive_run_id(int(round(at * 1000)), args.seed))
        return 0
    if args.cmd in _RUNNER_COMMANDS:  # on a host, which may have no stages.py (pipeline/search/)
        return _runner(args)
    if args.cmd == "children":
        return _children_cmd(args)
    if args.cmd == "pipeline-summary":
        return _summary_cmd(args)
    if args.cmd == "cancel-unstarted":
        return _cancel_cmd(args)
    st = stages()
    limit = st.CLOCK_SKEW_S if args.max_skew_s is None else args.max_skew_s
    if args.cmd == "pipeline":
        return _pipeline_cmd(args, st, limit)
    if args.cmd == "clock":
        try:
            skew = check_clock(Boto3Store(args.bucket, args.region), limit)
        except ClockSkew as e:
            print(f"FAIL\t{e}")
            return 1
        except CatalogError as e:
            print(f"WARN\tthe clock was not checked: cannot read the time of S3 ({e})")
            return 3
        print(f"PASS\tthis computer's clock is {skew:+.1f} s off the time of S3 (the limit is {limit} s)")
        return 0
    job = args.job
    known = job in st.STAGES
    stage = args.stage or (st.runs_dir(job) if known else job)
    if known and stage != st.runs_dir(job):
        ap.error(f"--stage {stage}: the runs of {job} are in runs/{st.runs_dir(job)}/")
    per = args.wait_min if args.wait_min is not None else (st.max_wait_min(job) if known else None)
    if per is None:
        ap.error(f"--wait-min: {job} is not a stage of stages.py, so give its completion wait")
    # Every attempt (a Spot relaunch, a Batch retry) and the HyperPod queue fit before deadline_at, up to its limit
    wait = per * (1 + st.SPOT_RELAUNCHES) + (st.HYPERPOD_QUEUE_MIN if "hyperpod" in args.backend else 0)
    wait = min(wait, _MAX_WAIT_MIN)
    pipeline = None
    if args.pipeline_id is not None:  # a run of a pipeline that has no execution (the Transfer fan-out)
        pipeline = {"pipeline_id": args.pipeline_id, "step": args.step or job, "iteration": args.iteration}
    names = set(INPUT_KEYS) | set(st.STAGES[job]["env"] if known else ())
    params = {k: os.environ[k] for k in sorted(names) if args.params_from_env and os.environ.get(k)}
    params = launch_params({**params, **dict(args.param)})
    sha, dirty = _code()
    store = Boto3Store(args.bucket, args.lake_region)
    if args.run_id is not None:  # a job on a host (the auto captions, a SLURM job) or a launcher with its own ID
        try:
            store = host_store(args.bucket, args.lake_region)
        except Unavailable as e:
            store = _NoClient(e)
    try:
        got = allocate(
            store,
            stage=stage,
            job=job,
            region=args.region,
            launcher=args.launcher,
            command=args.command,
            backend=args.backend,
            wait_min=wait,
            max_skew_s=limit,
            label=args.label,
            params=params,
            code_sha=sha,
            dirty=dirty,
            pipeline=pipeline,
            required=args.require_register,
            run_id=args.run_id,
            pii_out=args.pii_out,
        )
    except (CatalogError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if got.warning:
        print(f"WARNING: {got.warning}", file=sys.stderr)
    print(got.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
