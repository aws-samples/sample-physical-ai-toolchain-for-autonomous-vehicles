"""scripts/erase.py: `pai data erase DRIVE`, started by bin/data_erase.py with the operator's credentials.

Standard library (boto3 only in Store), with injected stores and clients so that tests run offline. Every step is
idempotent: a new plan and a start with its new digest resume after a crash. A start with another digest is refused."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RS = _load("_pai_run_stop", os.path.join(HERE, "run_stop.py"))
RC = RS.RC
L = RC.L
PF = _load("_pai_erase_policy_failures", os.path.join(HERE, "flywheel", "policy_failures.py"))

GUARD_CACHE_S = 60  # drive_catalog.FENCE_TTL_S: a job keeps an active drive record this long
LAMBDA_MAX_S = 900  # the longest timeout of a Lambda that an object event starts
FENCE_WAIT_S = GUARD_CACHE_S + LAMBDA_MAX_S
SLEEP_CHUNK_S = 30
DELETE_BATCH = 1000  # DeleteObjects takes at most 1,000 keys
PASSES = 5  # rounds of stop and look again
CLEAN_SCANS = 2  # scans in a row that find nothing
MAX_SCANS = 10
SCAN_MAX = 100_000  # keys read under state/reuse/ and models/
STATUS_MAX = 50_000
STALE_RUNNING_S = 24 * 3600  # a running record with no compute that has not changed this long is a crashed run
DIGEST_LEN = 16
# Stores that expire alone, in days from the erase (docs/design/s3-layout.md)
EXPIRE_DAYS = {"S3 Metadata journal": 90, "access logs": 90, "weekly inventory": 30}
# Their events name the drive's keys (stacks/log_groups.py JOB_LOG_GROUPS, the restore events) and expire with
# [global] log_retention_days
LOG_GROUPS = ("/pai-auto/batch/ingest", "/pai-auto/batch/gpu", "/pai-auto/batch/search", "/aws/events/pai-auto/restore")
# Where the CLI writes a drive's files on the operator's computer: a manual step. tests/test_erase.py checks that each
# build/ folder of the code is here
LOCAL_COPIES = (
    "build/transfer-compare/",
    "build/alpasim-batch/",
    "build/flywheel-gate/",
    "build/flywheel-verdict/",
    "build/labelling/",
    "build/scenarios/",  # pai scenario compile: a spec of a scene names the drive's NuRec run
    "desktop-workspace/",
    "${TMPDIR:-/tmp}/transfer-fanout-*/",
    "${TMPDIR:-/tmp}/pai-summary-*.json",
    "${TMPDIR:-/tmp}/pai-summary.*/",  # pipeline summary keeps its inputs there when the aggregate fails (no AV data)
    "~/Downloads/*-nvmap.usdz",  # bin/usdz-graft-map.py
)
MANUAL = (
    "desktop workspace, logs, FiftyOne and CVAT stores, desktop AMIs and snapshots",
    "this computer: the folders of the checkout and of $TMPDIR where the CLI wrote the drive's videos, frames and run "
    "records (" + ", ".join(LOCAL_COPIES) + "; or the folder of --out, --dest, --to or OUT_DIR when you gave one), "
    "and any copy of its files that you downloaded",
    "an external labelling tool (scripts/partner/): each dataset where you uploaded a labelling package of the drive, "
    "with its samples, labels and releases, and the release and exchange files that you saved from it",
    "search vectors in every S3 Vectors index (the next search embed deletes them), the retrieval eval sets "
    "(datasets/retrieval-eval/ of the data lake) and the search and eval runs whose hits name its clips",
    "MLflow runs (soft delete)",
    "the artifacts buckets of other GPU regions ([global] gpu_regions)",
    "other datasets/ folders that you copied from the drive by hand (a scene of this drive, a map, an NCore sequence "
    "folder and what data samples and labels export staged from it under ncore/datasets/, an uploaded sample set or "
    "a checkpoint)",
    "the pai ui disk cache: delete ~/.cache/pai/ui, or $XDG_CACHE_HOME/pai/ui when set (every account and region), "
    "or Refresh everything in the menu of each pai ui (Shift-click on Refresh)",
)
SHARED_SHOWN = 10  # the other drives that the plan names for one shared run
STEPS = ("fence", "stop", "uploads", "runs", "data", "verify", "scan", "close")
# From the register record: it is write-once (DenyRegisterOverwrite), but a runtime role can rewrite status records.
MEMBERSHIP = ("drive_ids", "parents", "dataset")
# Run output copies that no layout template keys by drive: data sync-ncore's datasets/ncore/<seq>/<run>/ and the label
# sets. The desktop role writes runs/desktop/labels/ and only the operator datasets/: each folder is judged by its own
# files. Only a set under TRAINING_SETS (dataset labels/<set>) puts the runs that read it into the erase.
NCORE_COPIES = "datasets/ncore/"
LABEL_SETS = ("runs/desktop/labels/", "datasets/labels/")
TRAINING_SETS = LABEL_SETS[1]
LABEL_FILES = ("labels.json", "sequence.json")
# Flywheel exports (bin/flywheel.py export): datasets/<kind>/dataset=<name>/version=v<NNN>/, judged by their own files.
# A Policy candidate that trained on one is no run below the drive: the erase deletes the version and names the
# candidate as a manual step (byo-models D4).
EXPORTS = tuple(f"datasets/{k}/" for k in L.FLYWHEEL_EXPORTS.values())
EXPORT_FILES = ("version.json", "manifest.jsonl")
# Read whole: a cut file would hide a drive past the cut, or name a copy by a wrong sha256. A larger file stops the
# erase
SET_FILE_MAX = PF.MAX_MANIFEST
CANDIDATE, CANDIDATE_FILE = "flywheel-candidate", "candidate.json"
PLUGIN_OBJECTS = ("DRIVER_PLUGIN", "DRIVER_WEIGHTS", "DRIVER_DATA")
PLUGIN_MODELS = "models/alpasim/"  # where the operator uploads them (no role writes there)
# data sync-samples copies, <name>/<sha256 of manifest.json>/: the manifest names the drive and the NCore run, and a
# bench run that read one goes with it. The drive's staged set also gives the copy's key, and the copies go before the
# drive's prefixes: so a copy without its manifest.json (an interrupted sync or erase) is still found.
SAMPLE_SETS = "datasets/alpamayo2edge/samples/"
SAMPLE_DATASET = SAMPLE_SETS[len("datasets/") :]
SET_TOPS = LABEL_SETS + EXPORTS + (SAMPLE_SETS,)  # the folders that label_file() keys and label_sets() reads
# What data samples staged from a sequence folder, outside every drive's prefix (layout.sequence_*_prefix). Each is
# judged by its key, which names its source folder, so an output without its last file is found too.
STAGED_SEQUENCE_SETS = "ncore/datasets/"
STAGED_OUTPUTS = ("/samples/", "/recipe/", "/labelling/")  # layout.sequence_folder refuses these segments in a folder
_EXPORT_KEY = re.compile(r"(dataset=[^/]+/version=v[0-9]{3}/)(?:" + "|".join(map(re.escape, EXPORT_FILES)) + ")")
_SAMPLE_KEY = re.compile(r"([A-Za-z0-9_-]{1,64}/[0-9a-f]{64}/)manifest\.json")
_STAGED_KEY = re.compile(r"run_id=[^/]+/samples/([A-Za-z0-9_-]{1,64})/manifest\.json")
_RUN_ID_IN_TEXT = re.compile("(?<![0-9a-z])" + L.RUN_ID_RE.pattern.strip("^$") + "(?![0-9a-z])")
_NCORE_DATASET = re.compile(r"ncore/[^/@]+@(" + L.RUN_ID_RE.pattern.strip("^$") + ")")


def with_register(rec: dict, reg, key: str) -> dict:
    """rec with the MEMBERSHIP fields of its register record reg. Shared with pipeline_cli/lib/erasure.py.

    ValueError when reg is missing, names another run or stage, or has a bad MEMBERSHIP field: the erase cannot then
    prove which runs hold the drive. Other fields are not checked: a field that the write-once register got later must
    not stop the erase of an older run."""
    ref = f"{rec['stage']}/{rec['run_id']}"
    if not isinstance(reg, dict):
        raise ValueError(f"{key}: no register record for the status record of {ref}")
    if (
        reg.get("stage") != rec["stage"]
        or any(k not in reg for k in MEMBERSHIP)
        or RC.register_errors(reg, key, MEMBERSHIP)
    ):
        raise ValueError(f"{key}: the register record is not valid for {ref}")
    return {**rec, **{k: reg.get(k) for k in MEMBERSHIP}}


def ncore_copy(key: str):
    """(folder, run ID) of a key in a copy of data sync-ncore, datasets/ncore/<seq>/<run>/, else None."""
    parts = key.split("/")
    if key.startswith(NCORE_COPIES) and len(parts) > 4 and parts[2] and L.RUN_ID_RE.fullmatch(parts[3]):
        return "/".join(parts[:4]) + "/", parts[3]
    return None


def label_file(key: str):
    """The set folder of a key that is one of the set's own files, else None."""
    for top in LABEL_SETS:
        rest = key[len(top) :].split("/") if key.startswith(top) else []
        if len(rest) >= 2 and rest[0] and rest[-1] in LABEL_FILES:
            return f"{top}{rest[0]}/"
    for top in EXPORTS:
        m = _EXPORT_KEY.fullmatch(key[len(top) :]) if key.startswith(top) else None
        if m:
            return top + m.group(1)
    m = _SAMPLE_KEY.fullmatch(key[len(SAMPLE_SETS) :]) if key.startswith(SAMPLE_SETS) else None
    return SAMPLE_SETS + m.group(1) if m else None


def staged_sequence_sets(folders, get, has_versions, drive_id: str, cap: int) -> tuple[dict, bool]:
    """({folder: label_names}, cut) of the staged outputs and their copies. Shared with pipeline_cli/lib/erasure.py.

    cut: stopped at cap folders. folders(prefix) lists one level, so no frame is listed. get(key): bytes or None."""
    out, todo, seen = {}, [STAGED_SEQUENCE_SETS], 0
    while todo:
        prefix = todo.pop()
        output = next((s for s in STAGED_OUTPUTS if prefix.endswith(s)), None)
        for sub in folders(prefix):
            seen += 1
            if seen > cap:
                return out, True
            if output:
                source = "datasets/" + prefix[len(STAGED_SEQUENCE_SETS) : 1 - len(output)]
                named = label_names(source.encode(), drive_id)
                out.setdefault(sub, set()).update(named)
                # Only a set has a copy, and a key that names no run or drive needs no read
                body = get(sub + "manifest.json") if named and output == "/samples/" else None
                copy = synced_folder(sub.rstrip("/").rsplit("/", 1)[-1], body) if body is not None else None
                if copy and has_versions(copy):
                    out.setdefault(copy, set()).update(named)
            elif sub.endswith(STAGED_OUTPUTS) or sub.count("/") - STAGED_SEQUENCE_SETS.count("/") <= L.SEQUENCE_DEPTH:
                todo.append(sub)
    return out, False


def staged_set(drive_ncore: str, key: str):
    """The name of the sample set staged under drive_ncore whose manifest.json is key, else None."""
    m = _STAGED_KEY.fullmatch(key[len(drive_ncore) :]) if key.startswith(drive_ncore) else None
    return m.group(1) if m else None


def synced_folder(name: str, manifest: bytes) -> str:
    """The folder of data sync-samples' copy of a staged set: SAMPLE_SETS<name>/<sha256 of its manifest.json>/."""
    return f"{SAMPLE_SETS}{name}/{hashlib.sha256(manifest).hexdigest()}/"


def label_names(body: bytes, drive_id: str) -> set:
    """The run IDs in a set file, and "drive" when it names a drive key or the drive ID as a JSON string."""
    text = body.decode("utf-8", "replace").lower()
    named = f"drive_id={drive_id}/" in text or f'"{drive_id}"' in text
    return set(_RUN_ID_IN_TEXT.findall(text)) | ({"drive"} if named else set())


def erased_sets(sets: dict, run_ids) -> set:
    """The set folders that name the drive or one of the run IDs: the erase deletes them whole."""
    ids = set(run_ids) | {"drive"}
    return {name for name, named in sets.items() if named & ids}


def trained_candidate(doc, folders) -> dict | None:
    """{export, objects} of a candidate.json doc that trained on an export of folders, else None.

    objects: the S3 URIs of its plugin files under models/alpasim/."""
    if not isinstance(doc, dict) or doc.get("artefact") != "driver_plugin":
        return None
    trained = doc.get("trained_on") if isinstance(doc.get("trained_on"), dict) else {}
    ds = trained.get("dataset")
    folder = ds.split("/", 3)[3] if isinstance(ds, str) and ds.startswith("s3://") and ds.count("/") >= 3 else None
    if folder not in folders or not folder.startswith(EXPORTS):
        return None
    plugin = doc.get("plugin") if isinstance(doc.get("plugin"), dict) else {}
    objects = [plugin[k] for k in PLUGIN_OBJECTS if isinstance(plugin.get(k), str)]
    whl = plugin.get("DRIVER_PLUGIN")
    if isinstance(whl, str) and plugin.get("DRIVER_PLUGIN_REQUIREMENTS_SHA256"):
        objects.insert(1, whl.removesuffix(".whl") + ".requirements.txt")
    return {"export": folder, "objects": [o for o in objects if f"/{PLUGIN_MODELS}" in o]}


def candidate_line(c: dict) -> str:
    """One Policy candidate's manual step: the plan's line and the tombstone's leftover."""
    if c.get("export") is None:
        return (
            f"  manual: the Policy candidate {c['run']}: its candidate.json does not read, so whether it trained on an "
            "export that this erase deletes is not known: check it by hand"
        )
    return (
        f"  manual: the Policy candidate {c['run']} trained on {c['export']}, which this erase deletes: its run, its "
        f"registry version and its objects under {PLUGIN_MODELS} ({', '.join(c.get('objects') or []) or 'none named'}) "
        "stay; the owner decides whether the trained model goes with the drive"
    )


def _copied_from(dataset) -> str | None:
    """The run ID of a dataset that is a copy of data sync-ncore (ncore/<seq>@<run>), else None."""
    m = _NCORE_DATASET.fullmatch(dataset) if isinstance(dataset, str) else None
    return m.group(1) if m else None


def drive_runs(records: list, drive_id: str, known=(), sets=None) -> dict:
    """{"<stage>/<run_id>": why}: the runs that list the drive, then those below a found or known run.

    Shared with pipeline_cli/lib/erasure.py, so find, verify and the erase select the same runs."""
    sets, known = sets or {}, set(known)
    found = {f"{r['stage']}/{r['run_id']}": "drive" for r in records if drive_id in (r.get("drive_ids") or [])}
    grew = True
    while grew:
        grew = False
        ids = known | {ref.split("/", 1)[1] for ref in found}
        gone = erased_sets(sets, ids)
        for r in records:
            ref, ds = f"{r['stage']}/{r['run_id']}", r.get("dataset") or ""
            if ref in found:
                continue
            why = next((f"parent {p}" for p in r.get("parents") or [] if p in found or p.split("/")[-1] in known), None)
            if why is None and _copied_from(ds) in ids:
                why = f"dataset {ds}"
            if why is None and ds.startswith("labels/") and f"{TRAINING_SETS}{ds.split('/')[1]}/" in gone:
                why = f"label set {ds.split('/')[1]}"
            if why is None and ds.startswith(SAMPLE_DATASET) and f"datasets/{ds}/" in gone:
                why = f"sample set {ds[len(SAMPLE_DATASET) :]}"
            if why:
                found[ref] = why
                grew = True
    return found


class Failed(RC.CatalogError):
    """A delete or an abort that S3 refused: the step stays open, and the same command retries it."""


class Store(RC.Boto3Store):
    """Boto3Store with the erase's lists and deletes. Operator credentials only: no runtime role deletes versions."""

    def keys(self, prefix: str, limit: int = 1000) -> list:
        out, kw = [], {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            r, _ = self._call("list_objects_v2", **kw)
            out += [o["Key"] for o in r.get("Contents") or ()]
            if len(out) >= limit or not r.get("IsTruncated"):
                return out[:limit]
            kw["ContinuationToken"] = r["NextContinuationToken"]

    def folders(self, prefix: str) -> list:
        out, kw = [], {"Bucket": self.bucket, "Prefix": prefix, "Delimiter": "/"}
        while True:
            r, _ = self._call("list_objects_v2", **kw)
            out += [c["Prefix"] for c in r.get("CommonPrefixes") or ()]
            if not r.get("IsTruncated"):
                return out
            kw["ContinuationToken"] = r["NextContinuationToken"]

    def all_versions(self, prefix: str, exact: bool = False):
        """(key, version ID, 'v' or 'd' for a delete marker, is_latest) under prefix. exact: the key itself only."""
        kw = {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            r, _ = self._call("list_object_versions", **kw)
            rows = [
                (v["Key"], v.get("VersionId") or "null", "v", bool(v.get("IsLatest"))) for v in r.get("Versions") or ()
            ]
            rows += [
                (m["Key"], m.get("VersionId") or "null", "d", bool(m.get("IsLatest")))
                for m in r.get("DeleteMarkers") or ()
            ]
            yield from sorted(row for row in rows if not exact or row[0] == prefix)
            if not r.get("IsTruncated"):
                return
            kw["KeyMarker"] = r.get("NextKeyMarker")
            if r.get("NextVersionIdMarker"):
                kw["VersionIdMarker"] = r["NextVersionIdMarker"]
            else:
                kw.pop("VersionIdMarker", None)

    def delete_versions(self, pairs: list) -> None:
        """DeleteObjects by (key, version ID). A refused key raises Failed."""
        r, _ = self._call(
            "delete_objects",
            Bucket=self.bucket,
            Delete={"Objects": [{"Key": k, "VersionId": v} for k, v in pairs], "Quiet": True},
        )
        bad = r.get("Errors") or []
        if bad:
            raise Failed(
                f"{self.bucket}: {len(bad)} version(s) not deleted ({bad[0].get('Code')}: "
                f"{str(bad[0].get('Message'))[:120]})"
            )

    def uploads(self, prefix: str, exact: bool = False):
        """(key, upload ID) of every open multipart upload under prefix."""
        kw = {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            r, _ = self._call("list_multipart_uploads", **kw)
            for u in r.get("Uploads") or ():
                if not exact or u["Key"] == prefix:
                    yield u["Key"], u["UploadId"]
            if not r.get("IsTruncated"):
                return
            kw["KeyMarker"] = r.get("NextKeyMarker")
            kw["UploadIdMarker"] = r.get("NextUploadIdMarker")

    def abort(self, key: str, upload_id: str) -> None:
        self._call("abort_multipart_upload", missing_ok=True, Bucket=self.bucket, Key=key, UploadId=upload_id)


def _day(t: float, days: int = 0) -> str:
    return RC.iso(int((t + days * 86400) * 1000))[:10]


class Erasure:
    """The erase of one drive. buckets: restricted, datalake and artifacts (of the Region with the clips replica).

    contract: the SSM contract reader that finds a run's execution (run_stop.cancel)."""

    def __init__(
        self, drive_id: str, buckets: dict, clients, *, sleep=time.sleep, clock=time.time, say=print, contract=None
    ):
        self.drive_id, self.buckets, self.clients, self.contract = drive_id, buckets, clients, contract
        self.lake = buckets["datalake"]
        self.sleep, self.clock, self.say = sleep, clock, say
        self.tomb, self.tomb_etag = None, None
        self.src = None  # set by plan(): label_sets() reads the staged sample sets under it

    # --- reads -------------------------------------------------------------------------------------------------
    def _read(self, key: str):
        got = self.lake.get(key)
        return None if got is None else (RC._loads(got[0], key), got[1])

    def drive_record(self):
        return self._read(L.drive_key(self.drive_id))

    def tombstone(self):
        return self._read(L.drive_tombstone_key(self.drive_id))

    def source(self, rec, tomb) -> str:
        """The source of the drive folders: the tombstone's (an erased record keeps none), else the record's."""
        src = (tomb or {}).get("source") or (rec or {}).get("source")
        if not isinstance(src, str) or not L.SOURCE_RE.fullmatch(src):
            raise RC.Refused(f"{self.drive_id}: the drive record names no valid source")
        return src

    def drive_jobs(self, source: str) -> list:
        """(bucket, prefix, exact) of the drive in each bucket (layout.DRIVE_PREFIXES)."""
        return [
            (b, t.format(source=source, drive_id=self.drive_id), not t.endswith("/"))
            for b, templates in L.DRIVE_PREFIXES.items()
            for t in templates
        ]

    @staticmethod
    def _listed(store, prefix: str, cap: int) -> list:
        """The keys under prefix. Refused above cap: a cut listing would hide runs and index keys."""
        keys = store.keys(prefix, cap + 1)
        if len(keys) > cap:
            raise RC.Refused(f"{prefix} holds more than {cap} keys: the erase cannot prove that it saw them all")
        return keys

    def status_records(self) -> list:
        keys = [
            k
            for stage in L.STATUS_STAGES
            for k in self._listed(self.lake, f"catalog/status/stage={stage}/", STATUS_MAX)
            if k.endswith(".json")
        ]

        def read(key):
            # A bad record may hide a run of the drive
            try:
                got = self.lake.get(key)
                rec = None if got is None else RC._loads(got[0], key)
            except RC.CatalogError as e:
                raise RC.Refused(f"{key}: the status record cannot be read ({e}): fix it, then run this again") from e
            if rec is None:
                return None
            if RC.status_errors(rec, key):
                raise RC.Refused(f"{key}: the status record is not valid: fix it, then run this again")
            reg_key = L.register_key(rec["run_id"])
            try:
                got = self.lake.get(reg_key)
                return with_register(rec, None if got is None else RC._loads(got[0], reg_key), reg_key)
            except (RC.CatalogError, ValueError) as e:
                raise RC.Refused(f"{e}: the erase cannot prove which runs hold the drive") from e

        with ThreadPoolExecutor(8) as pool:
            return [r for r in pool.map(read, keys) if r]

    def _set_file(self, key: str) -> bytes | None:
        """The whole body of a file of the artifacts bucket that decides what a set holds, or None when it is not
        there. One larger than SET_FILE_MAX stops the erase."""
        got = self.buckets["artifacts"].get(key, limit=SET_FILE_MAX)
        if got is not None and len(got[0]) > SET_FILE_MAX:
            raise RC.Refused(
                f"{key}: larger than {SET_FILE_MAX} bytes, so the erase cannot prove that it read all of it: check its "
                "folder and remove it by hand, then run this again"
            )
        return None if got is None else got[0]

    def label_sets(self) -> dict:
        """{folder: label_names} of the sets, staged outputs and copies, each from its own files (half-written too).

        A scan bounded by SCAN_MAX. A file above SET_FILE_MAX stops the erase."""
        art, out = self.buckets["artifacts"], {}
        for top in SET_TOPS:
            for key in self._listed(art, top, SCAN_MAX):
                folder = label_file(key)
                body = self._set_file(key) if folder else None
                if body is not None:
                    out.setdefault(folder, set()).update(label_names(body, self.drive_id))
        staged, cut = staged_sequence_sets(
            art.folders,
            self._set_file,
            lambda f: next(iter(art.all_versions(f)), None) is not None,
            self.drive_id,
            SCAN_MAX,
        )
        if cut:
            raise RC.Refused(
                f"{STAGED_SEQUENCE_SETS} holds more than {SCAN_MAX} folders: the erase cannot prove that it saw them all"
            )
        for folder, named in staged.items():
            out.setdefault(folder, set()).update(named)
        top = L.drive_prefix("ncore", self.src, self.drive_id) if self.src else None
        for key in self._listed(art, top, SCAN_MAX) if top else ():
            name = staged_set(top, key)
            body = self._set_file(key) if name else None
            folder = synced_folder(name, body) if body is not None else None
            if folder and next(iter(art.all_versions(folder)), None) is not None:
                out.setdefault(folder, set()).add("drive")
        return out

    def runs(self, records: list, known=(), sets=None) -> dict:
        """{"<stage>/<run_id>": record} of drive_runs. known: the tombstone's run IDs, sets: label_sets()."""
        by_ref = {f"{r['stage']}/{r['run_id']}": r for r in records}
        sets = self.label_sets() if sets is None else sets
        return {ref: by_ref[ref] for ref in drive_runs(records, self.drive_id, known, sets)}

    def copy_jobs(self, run_ids, sets: dict) -> list:
        """(bucket, folder, False) of the runs' NCore copies (by every version) and erased_sets. Bounded by SCAN_MAX."""
        ids, folders = set(run_ids), set()
        if ids:
            for n, (key, *_row) in enumerate(self.buckets["artifacts"].all_versions(NCORE_COPIES), 1):
                if n > SCAN_MAX:
                    raise RC.Refused(
                        f"{NCORE_COPIES} holds more than {SCAN_MAX} versions: the erase cannot prove "
                        "that it saw them all"
                    )
                got = ncore_copy(key)
                if got and got[1] in ids:
                    folders.add(got[0])
        folders |= erased_sets(sets, ids)
        return [("artifacts", f, False) for f in sorted(folders)]

    def policy_candidates(self, records: list, copies, saved=()) -> list:
        """The Policy candidates (manual steps) that trained on an export of copies, and a tombstone's saved ones.

        An earlier attempt may have deleted the export. An unreadable candidate.json is named with export None."""
        out = {c["run"]: c for c in saved if isinstance(c, dict) and isinstance(c.get("run"), str)}
        folders, art = set(copies), self.buckets["artifacts"]
        exported = any(f.startswith(EXPORTS) for f in folders)  # no export of the drive: no candidate.json to read
        for r in (r for r in records if exported and r["stage"] == CANDIDATE):
            key = L.run_prefix(CANDIDATE, r["run_id"], "artifacts") + CANDIDATE_FILE
            try:
                got = art.get(key)
                hit = trained_candidate(None if got is None else RC._loads(got[0], key), folders)
            except RC.CatalogError:
                hit = {"export": None, "objects": []}
            if hit:
                out.setdefault(f"{CANDIDATE}/{r['run_id']}", {"run": f"{CANDIDATE}/{r['run_id']}", **hit})
        return [out[k] for k in sorted(out)]

    def shared(self, records: list, runs: dict) -> dict:
        """{"<stage>/<run_id>": [other drive IDs]} of the found runs that other drives went into, also via a run above.

        The erase deletes such a run whole."""
        by_ref = {f"{r['stage']}/{r['run_id']}": r for r in records}
        by_id = {r["run_id"]: ref for ref, r in by_ref.items()}

        def drives(ref: str, path: frozenset) -> set:
            r = by_ref.get(ref)
            if r is None or ref in path:
                return set()
            got = set(r.get("drive_ids") or [])
            for parent in [*(r.get("parents") or []), by_id.get(_copied_from(r.get("dataset")))]:
                if parent:
                    got |= drives(parent, path | {ref})
            return got

        out = {ref: sorted(drives(ref, frozenset()) - {self.drive_id}) for ref in sorted(runs)}
        return {ref: others for ref, others in out.items() if others}

    def run_jobs(self, stage: str, run_id: str) -> list:
        """The folders and records of one run. Records last: a resume that finds the status record finds the rest."""
        where = L.stage_bucket(stage)
        out = [(where, L.run_prefix(stage, run_id, where), False)] if where else []
        if where == "artifacts":
            out.append(("artifacts", L.checkpoint_prefix(stage, run_id), False))
        return out + [("datalake", L.status_key(stage, run_id), True), ("datalake", L.register_key(run_id), True)]

    def index_keys(self, run_ids) -> list:
        """(bucket, key) of the reuse entries and promoted models of the runs. Bounded by SCAN_MAX."""
        art, ids = self.buckets["artifacts"], sorted(run_ids)
        if not ids:
            return []
        hits = [
            ("artifacts", k) for k in self._listed(art, "models/", SCAN_MAX) if any(f"/run_id={r}/" in k for r in ids)
        ]
        for key in self._listed(art, "state/reuse/", SCAN_MAX):
            got = art.get(key)
            if got is not None and any(r.encode() in got[0] for r in ids):
                hits.append(("artifacts", key))
        return hits

    # --- the plan ----------------------------------------------------------------------------------------------
    def plan(self) -> dict:
        """What the erase would remove, with its digest. Reads only.

        Refused for a drive that has no record or that is erased already."""
        got, tomb = self.drive_record(), self.tombstone()
        rec = got[0] if got else None
        if tomb and tomb[0].get("status") == "done":
            raise RC.Refused(
                f"{self.drive_id}: erased already (tombstone done); the drive ID stays reserved. Its copies "
                "in the artifacts bucket of another GPU region are a manual step: pai data erase-verify "
                f"{self.drive_id} --region <region> lists them"
            )
        if rec is None and tomb is None:
            raise RC.Refused(f"{self.drive_id}: no drive record {L.drive_key(self.drive_id)}")
        if rec is not None and (rec.get("drive_id") != self.drive_id or rec.get("status") not in L.DRIVE_STATUSES):
            raise RC.Refused(f"{L.drive_key(self.drive_id)}: not a drive record of its key")
        source = self.src = self.source(rec, tomb[0] if tomb else None)
        records, sets = self.status_records(), self.label_sets()
        saved = set((tomb[0].get("run_ids") if tomb else None) or [])
        via = drive_runs(records, self.drive_id, saved, sets)
        runs = self.runs(records, saved, sets)
        jobs = self.drive_jobs(source)
        for ref in runs:
            jobs += self.run_jobs(*ref.split("/", 1))
        known = saved | {r.split("/", 1)[1] for r in runs}
        copies = self.copy_jobs(known, sets)
        jobs += copies
        trained = self.policy_candidates(
            records, [prefix for _, prefix, _ in copies], (tomb[0].get("policy_candidates") if tomb else None) or ()
        )
        extra = self.index_keys(known)
        digest, stores, uploads = hashlib.sha256(), {}, 0
        for where, prefix, exact in sorted(set(jobs)):
            for row in self.buckets[where].all_versions(prefix, exact):
                digest.update(repr((where, *row[:3])).encode())
                s = stores.setdefault(where, {"objects": 0, "markers": 0})
                s["markers" if row[2] == "d" else "objects"] += 1
            for up in self.buckets[where].uploads(prefix, exact):
                digest.update(repr((where, "upload", *up)).encode())
                uploads += 1
        for where, key in extra:
            for row in self.buckets[where].all_versions(key, True):
                digest.update(repr((where, *row[:3])).encode())
                stores.setdefault(where, {"objects": 0, "markers": 0})["markers" if row[2] == "d" else "objects"] += 1
        active = {ref: r for ref, r in runs.items() if r["status"] not in L.FINAL_STATUSES}
        for ref, r in sorted(active.items()):
            digest.update(repr((ref, r["status"], r["attempt"])).encode())
        return {
            "drive_id": self.drive_id,
            "source": source,
            "record": (rec or {}).get("status", "none"),
            "artifacts_region": getattr(self.buckets["artifacts"], "region", None) or "this region",
            "resume": bool(tomb),
            "stores": stores,
            "uploads": uploads,
            "runs": sorted(runs),
            "via": via,
            "copies": [prefix for _, prefix, _ in copies],
            "policy_candidates": trained,
            "shared": self.shared(records, runs),
            "index_keys": len(extra),
            "active": {ref: RS.compute_of(r) for ref, r in sorted(active.items())},
            "digest": digest.hexdigest()[:DIGEST_LEN],
        }

    @staticmethod
    def plan_lines(p: dict) -> list:
        out = [
            f"drive {p['drive_id']}  source={p['source']}  record={p['record']}"
            + ("  (resumes the tombstone)" if p["resume"] else ""),
            "would delete every version and delete marker:",
        ]
        out += [
            f"  {w:<10}  {s['objects']} versions, {s['markers']} delete markers" for w, s in sorted(p["stores"].items())
        ]
        out += [
            f"  {len(p['runs'])} runs of the drive and below it (folders, checkpoints, status and register "
            f"records), {p['index_keys']} reuse or model index keys, {p['uploads']} open multipart uploads"
        ]
        # The operator checks each run before --yes
        out += [f"  run {ref}  via {p['via'].get(ref, '-')}" for ref in p["runs"]]
        out += [
            f"  copy {c}  (datasets/ copy of one of these runs, or a label set that names one or the drive)"
            for c in p.get("copies", [])
        ]
        out += [candidate_line(c) for c in p.get("policy_candidates", [])]
        out += [
            f"  {ref} also holds other drives, and the erase deletes it whole: {', '.join(d[:SHARED_SHOWN])}"
            + (f" and {len(d) - SHARED_SHOWN} more" if len(d) > SHARED_SHOWN else "")
            for ref, d in p["shared"].items()
        ]
        out += [
            f"  the artifacts bucket of {p['artifacts_region']} only (--region): run folders and ncore/ or clips/ "
            "copies in the artifacts bucket of another GPU region ([global] gpu_regions) stay"
        ]
        out += [
            f"  stops the active work first: {ref} ({', '.join(f'{k} {v}' for k, v in c) or 'no compute named'})"
            for ref, c in p["active"].items()
        ]
        out += [
            f"  after the fence it waits {FENCE_WAIT_S // 60} minutes (the guard cache and the longest Lambda "
            "timeout), repeats the discovery until it finds no active work, and scans until two scans in a row "
            "find nothing",
            "manual afterwards (pai data find lists them): " + "; ".join(MANUAL),
            f"plan digest: {p['digest']}",
        ]
        return out

    # --- the tombstone -----------------------------------------------------------------------------------------
    def save(self, **fields) -> None:
        """The tombstone with fields added (If-Match on what this run last wrote)."""
        self.tomb.update(fields)
        self.tomb_etag = RC._put(self.lake, L.drive_tombstone_key(self.drive_id), self.tomb, if_match=self.tomb_etag)

    def _fence(self, source: str) -> None:
        key = L.drive_tombstone_key(self.drive_id)
        new = {
            "erasure_id": f"drive-{self.drive_id}",
            "scope": "drive",
            "drive_id": self.drive_id,
            "source": source,
            "status": "in_progress",
            "step": "fence",
            "started_at": RC._stamp(self.clock()),
            "fenced_at": RC._stamp(self.clock()),
            "run_ids": [],
            "counts": {},
        }
        try:
            self.tomb_etag = RC._put(self.lake, key, new, if_none_match=True)
            self.tomb = new
        except (RC.PreconditionFailed, RC.Conflict):
            self.tomb, self.tomb_etag = self.tombstone()
            if self.tomb.get("status") != "in_progress" or self.tomb.get("drive_id") != self.drive_id:
                raise RC.Refused(f"{key}: not an open erasure of this drive") from None
            self.say(f"resuming {key}")
        # If-Match: read the drive record again after another writer
        for _ in range(5):
            got = self.drive_record()
            if got is None:
                raise RC.Refused(f"{L.drive_key(self.drive_id)} is gone while its erasure is open")
            rec, etag = got
            if rec["status"] != "active":
                return
            rec = {**rec, "status": "erasing", "erasure_id": self.tomb["erasure_id"]}
            try:
                RC._put(self.lake, L.drive_key(self.drive_id), rec, if_match=etag)
                return
            except (RC.PreconditionFailed, RC.Conflict):
                continue
        raise RC.LostClaim(f"{L.drive_key(self.drive_id)} keeps changing: run this again")

    # --- the steps ---------------------------------------------------------------------------------------------
    def _wait_fence(self) -> None:
        until = (RC.parse_time(self.tomb["fenced_at"]) or 0) + FENCE_WAIT_S
        while self.clock() < until:
            self.say(f"waiting {int(until - self.clock())} s for the guard cache and the Lambda timeouts")
            self.sleep(min(SLEEP_CHUNK_S, max(1, until - self.clock())))

    def active(self) -> dict:
        runs = self.runs(self.status_records(), (self.tomb or {}).get("run_ids") or [])
        return {ref: r for ref, r in runs.items() if r["status"] not in L.FINAL_STATUSES}

    def stop_work(self) -> int:
        """Stop the active runs on their real backends until the discovery finds none. Returns how many it stopped."""
        stopped = 0
        for _ in range(PASSES):
            found = self.active()
            if not found:
                return stopped
            for ref in sorted(found):
                stage, run_id = ref.split("/", 1)
                rec = found[ref]
                if rec["status"] == "running" and not RS.compute_of(rec):
                    # No compute to stop: a real job may still run, as in run_stop.cancel, unless the record is stale
                    age = self.clock() - (RC.parse_time(rec.get("updated_at")) or self.clock())
                    if age < STALE_RUNNING_S:
                        raise RC.Refused(
                            f"{ref} is running and its record names no compute: stop its work by hand "
                            f"(or run this again once the record has not changed for {STALE_RUNNING_S // 3600} hours)"
                        )
                    self.say(
                        f"WARNING: {ref} is running but its record names no compute and has not changed for "
                        f"{int(age // 3600)} hours: marked cancelled"
                    )
                    RC.transition(self.lake, stage, run_id, "cancelled", attempt=rec["attempt"], reason=RS.REASON)
                    stopped += 1
                    continue
                where = L.stage_bucket(stage)
                RS.cancel(
                    self.lake,
                    self.buckets.get(where) if where else None,
                    stage,
                    run_id,
                    self.clients,
                    contract=self.contract,
                    sleep=self.sleep,
                    say=self.say,
                )
                stopped += 1
        raise RC.Refused(f"active work of {self.drive_id} keeps appearing after {PASSES} passes: find the launcher")

    def abort_uploads(self, jobs: list) -> int:
        n = 0
        for where, prefix, exact in jobs:
            store = self.buckets[where]
            for key, upload_id in list(store.uploads(prefix, exact)):
                store.abort(key, upload_id)
                n += 1
        return n

    def delete_all(self, where: str, prefix: str, exact: bool) -> int:
        """Every version and delete marker under prefix, except those of the drive record (the close keeps its stub)."""
        store, n, batch = self.buckets[where], 0, []
        keep = L.drive_key(self.drive_id)
        for key, version, _kind, _latest in store.all_versions(prefix, exact):
            if where == "datalake" and key == keep:
                continue
            batch.append((key, version))
            if len(batch) == DELETE_BATCH:
                store.delete_versions(batch)
                n, batch = n + len(batch), []
        if batch:
            store.delete_versions(batch)
        return n + len(batch)

    def sweep(self, source: str) -> dict:
        """One pass: uploads, runs and their index keys, then the drive's data. Returns the counts of what it found."""
        sets = self.label_sets()
        runs = self.runs(self.status_records(), self.tomb.get("run_ids") or [], sets)
        ids = set(self.tomb.get("run_ids") or []) | {r.split("/", 1)[1] for r in runs}
        self.save(step="runs", run_ids=sorted(ids))
        # The datasets/ copies first, while the records that name them exist. Every saved ID in every stage, as
        # erasure.find, finds a child without a status record. Registers last: a status record without one stops a plan.
        jobs = list(
            dict.fromkeys(
                j for run_id in sorted(ids) for stage in L.STATUS_STAGES for j in self.run_jobs(stage, run_id)
            )
        )
        registers = {("datalake", L.register_key(run_id), True) for run_id in ids}
        run_jobs = (
            self.copy_jobs(ids, sets) + [j for j in jobs if j not in registers] + [j for j in jobs if j in registers]
        )
        drive_jobs = self.drive_jobs(source)
        counts = {"uploads": self.abort_uploads(drive_jobs + run_jobs), "runs": len(runs), "versions": {}}
        for where, key in self.index_keys(ids):
            self._add(counts, where, self.delete_all(where, key, True))
        for where, prefix, exact in run_jobs:
            self._add(counts, where, self.delete_all(where, prefix, exact))
        self.save(step="data")
        for where, prefix, exact in drive_jobs:
            self._add(counts, where, self.delete_all(where, prefix, exact))
        return counts

    @staticmethod
    def _add(counts: dict, where: str, n: int) -> None:
        if n:
            counts["versions"][where] = counts["versions"].get(where, 0) + n

    @staticmethod
    def _found(c: dict) -> int:
        return c["uploads"] + sum(c["versions"].values())

    def left(self, source: str) -> int:
        """Versions, markers and open uploads that remain under the drive's prefixes (not the drive record)."""
        keep, n = L.drive_key(self.drive_id), 0
        for where, prefix, exact in self.drive_jobs(source):
            store = self.buckets[where]
            n += sum(1 for r in store.all_versions(prefix, exact) if not (where == "datalake" and r[0] == keep))
            n += sum(1 for _ in store.uploads(prefix, exact))
        return n

    def close(self, counts: dict) -> None:
        key = L.drive_key(self.drive_id)
        rec, etag = self.drive_record()
        if rec["status"] != "erased":
            stub = {"drive_id": self.drive_id, "status": "erased", "erasure_id": self.tomb["erasure_id"]}
            RC._put(self.lake, key, stub, if_match=etag)
        old = [(k, v) for k, v, _kind, latest in self.lake.all_versions(key, True) if not latest]
        for i in range(0, len(old), DELETE_BATCH):
            self.lake.delete_versions(old[i : i + DELETE_BATCH])
        now = self.clock()
        leftovers = [{"store": s, "expires": _day(now, d)} for s, d in EXPIRE_DAYS.items()]
        leftovers += [{"store": f"log group {g}", "expires": "log retention"} for g in LOG_GROUPS]
        leftovers += [{"store": s, "expires": "manual"} for s in MANUAL]
        leftovers += [
            {"store": candidate_line(c).strip().removeprefix("manual: "), "expires": "manual"}
            for c in self.tomb.get("policy_candidates") or []
        ]
        self.save(status="done", step="close", finished_at=RC._stamp(now), counts=counts, leftovers=leftovers)

    def erase(self, digest: str) -> dict:
        """The whole erase. Returns the tombstone's counts. Refused when the plan changed."""
        p = self.plan()
        if digest != p["digest"]:
            raise RC.Refused(
                f"the plan digest is {p['digest']}, not {digest}: the drive changed since the plan; read the new plan"
            )
        source = p["source"]
        self._fence(source)
        self.say("fenced: the tombstone is open and the drive record is erasing")
        # After the delete, a resume cannot find the Policy candidates
        self.save(step="stop", policy_candidates=p["policy_candidates"])
        self._wait_fence()
        stopped = self.stop_work()
        self.save(step="uploads")
        first = self.sweep(source)
        self.save(step="verify")
        late, clean = {"uploads": 0, "versions": {}, "runs": 0}, 0
        for scan in range(1, MAX_SCANS + 1):
            self.save(step="scan")
            if self.active():
                stopped += self.stop_work()
            c = self.sweep(source)
            if self._found(c) or self.left(source):
                clean = 0
                late["uploads"] += c["uploads"]
                for w, n in c["versions"].items():
                    self._add(late, w, n)
                self.say(f"scan {scan}: found {self._found(c)} late object(s), deleted")
            else:
                clean += 1
                if clean >= CLEAN_SCANS:
                    break
        else:
            raise RC.Refused(f"{self.drive_id}: objects keep appearing after {MAX_SCANS} scans: find the writer")
        counts = {
            "runs": first["runs"],
            "stopped": stopped,
            "uploads": first["uploads"],
            "versions": first["versions"],
            "late": late,
        }
        self.close(counts)
        self.say(f"{self.tomb['erasure_id']}: done")
        return counts
