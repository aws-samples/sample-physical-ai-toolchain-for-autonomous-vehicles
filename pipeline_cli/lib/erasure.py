"""`pai data find DRIVE`: everything that came from one drive, by the rules of stacks/layout.py "Find", with every
version, delete marker and open upload, in each GPU region's artifacts bucket too. Reads only. The find digest lets the
operator compare two finds. The erase has its own plan digest (docs/design/s3-layout.md)."""

from __future__ import annotations

import hashlib
import json

from pipeline_cli.core import aws, mask, prefixes, repo
from pipeline_cli.core.env import REGION_RE
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib.reader import Reader

RC = repo.run_catalog()
FIND_MAX = 100_000  # versions and delete markers listed under one prefix
RUN_MAX = 50_000  # status records listed in one stage
DIGEST_LEN = 16
INDEX_MAX = 100_000  # keys read under state/reuse/ and models/ by erase-verify
MANUAL_RUNS = 20  # run IDs that the MLflow line names


def _layout():
    return repo.layout()


def _erase():
    """scripts/erase.py's membership rules, so find, verify and the erase select the same runs. The CLI makes no erase
    store."""
    return repo.load("scripts/erase.py")


def _drive_prefixes(where_of: dict, source: str, drive_id: str) -> list[tuple[str, str, bool]]:
    """(bucket alias, prefix or key, exact) of the drive in each bucket; exact: one key, not a folder."""
    out = []
    for bucket, templates in _layout().DRIVE_PREFIXES.items():
        for t in templates:
            p = t.format(source=source, drive_id=drive_id)
            out.append((where_of[bucket], p, not p.endswith("/")))
    return out


def _bucket(reader: Reader, where: str) -> str:
    """The bucket of an alias, or another GPU region's artifacts bucket. NotFound when that region's contract names
    none."""
    if where in prefixes.BUCKETS:
        return reader.bucket_or_404(where)
    b = reader.contract("artifacts", "bucket", where=where)
    if not b:
        raise NotFound(
            f"the artifacts bucket of {where} (SSM /pai-auto/artifacts/bucket) could not be read: "
            "PhysicalAiAutoArtifacts is not deployed there, or AWS was not reached"
        )
    return b


def _gpu_regions(reader: Reader) -> tuple[list[str], list[str]]:
    """The other GPU regions of the SSM contract, and notes for a value that is no region. Each has its own artifacts
    bucket, which can hold run folders and copies of the drive."""
    value = reader.contract("base", "gpu-regions") or ""
    names = [r.strip() for r in value.split(",") if r.strip()]
    bad = [r for r in names if not REGION_RE.fullmatch(r)]
    notes = [f"base/gpu-regions names {mask.one_line(', '.join(bad), 80)!r}, which is no region"] if bad else []
    return [r for r in dict.fromkeys(names) if REGION_RE.fullmatch(r) and r != reader.aws.region], notes


def _versions(reader: Reader, where: str, prefix: str, exact: bool) -> dict:
    """Every version and delete marker (at most FIND_MAX) and open upload under prefix, as counts and a digest of the
    sorted rows."""
    s3 = reader.aws.client("s3", where)
    kw = {"Bucket": _bucket(reader, where), "Prefix": prefix, "MaxKeys": 1000}
    rows, size, truncated = [], 0, False
    cur = old = marks = ups = 0
    while True:
        r = s3.list_object_versions(**kw)
        for v in r.get("Versions", []):
            if exact and v["Key"] != prefix:
                continue
            rows.append((v["Key"], v.get("VersionId") or "", "v"))
            size += v.get("Size", 0) or 0
            if v.get("IsLatest"):
                cur += 1
            else:
                old += 1
        for m in r.get("DeleteMarkers", []):
            if exact and m["Key"] != prefix:
                continue
            rows.append((m["Key"], m.get("VersionId") or "", "d"))
            marks += 1
        if len(rows) >= FIND_MAX:
            truncated = bool(r.get("IsTruncated"))
            break
        if not r.get("IsTruncated"):
            break
        kw["KeyMarker"] = r["NextKeyMarker"]
        if r.get("NextVersionIdMarker"):
            kw["VersionIdMarker"] = r["NextVersionIdMarker"]
        else:
            kw.pop("VersionIdMarker", None)
    # An open upload holds the parts that it received, which no version listing shows
    ukw = {"Bucket": kw["Bucket"], "Prefix": prefix}
    while True:
        r = s3.list_multipart_uploads(**ukw)
        for u in r.get("Uploads") or ():
            if not exact or u["Key"] == prefix:
                rows.append((u["Key"], u.get("UploadId") or "", "u"))
                ups += 1
        if not r.get("IsTruncated"):
            break
        ukw["KeyMarker"], ukw["UploadIdMarker"] = r.get("NextKeyMarker"), r.get("NextUploadIdMarker")
    digest = hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()
    return {
        "bucket": where,
        "prefix": prefix,
        "objects": cur,
        "noncurrent": old,
        "markers": marks,
        "bytes": size,
        "uploads": ups,
        "truncated": truncated,
        "digest": digest,
    }


def _sources(reader: Reader, where_of: dict, rec: dict | None, drive_id: str, given: str | None = None) -> list[str]:
    """The given source (the tombstone's), else the drive record's, else every source with a drive-keyed folder, so
    the leftovers of an erased drive are still found."""
    if given and _layout().SOURCE_RE.fullmatch(given):
        return [given]
    if rec and isinstance(rec.get("source"), str):
        return [rec["source"]]
    found = set()
    for bucket, templates in _layout().DRIVE_PREFIXES.items():
        for t in templates:
            if "{source}" not in t:
                continue
            tier = t.split("/", 1)[0] + "/"
            try:
                ls = reader.list_prefix(where_of[bucket], tier)
            except NotFound:
                continue
            found |= {
                p[len(tier) :].rstrip("/")[len("source=") :]
                for p in ls["prefixes"]
                if p[len(tier) :].startswith("source=")
            }
    return sorted(s for s in found if _layout().SOURCE_RE.fullmatch(s))


def _status_records(reader: Reader) -> tuple[list[dict], bool]:
    """Every valid status record (one LIST per stage, two GETs per record) with its register record's drive_ids,
    parents and dataset, and whether a stage listing stopped at RUN_MAX."""
    keys, cut = [], False
    for stage in _layout().STATUS_STAGES:
        ls = reader.list_prefix("lake", f"catalog/status/stage={stage}/", delimiter=False, limit=RUN_MAX)
        keys += [o["key"] for o in ls["objects"] if o["key"].endswith(".json")]
        cut = cut or ls["truncated"]

    def read(key: str):
        try:
            rec = reader.get_json("lake", key)
        except NotFound:  # deleted since the listing
            return None
        except Exception as e:  # noqa: BLE001  a record that cannot be read may hide a run of the drive: fail closed
            raise BadKey(f"{key}: the status record cannot be read: {mask.one_line(str(e), 120)}") from e
        if not isinstance(rec, dict) or rec.get("_unreadable") or RC.status_errors(rec, key):
            raise BadKey(f"{key}: the status record is not valid: the result would miss runs of the drive")
        reg_key = _layout().register_key(rec["run_id"])
        try:
            reg = reader.get_json("lake", reg_key)
        except Exception as e:  # noqa: BLE001  fail closed, as for the status record
            raise BadKey(f"{reg_key}: the register record cannot be read: {mask.one_line(str(e), 120)}") from e
        try:
            return _erase().with_register(rec, reg, reg_key)
        except ValueError as e:
            raise BadKey(f"{e}: the result cannot prove which runs hold the drive") from e

    return [r for r in reader.pool.map(read, keys) if r], cut


def _runs(records: list[dict], drive_id: str, known=(), sets=None) -> dict[str, str]:
    """{"<stage>/<run_id>": why}: the runs that list the drive, then the runs below them. known: the tombstone's."""
    return _erase().drive_runs(records, drive_id, known, sets)


def _artifacts(reader: Reader, where: str = "gpu"):
    try:
        return reader.aws.client("s3", where), _bucket(reader, where)
    except NotFound:
        return None


def _label_sets(reader: Reader, drive_id: str, where: str = "gpu", sources=()) -> tuple[dict, bool]:
    """{folder: erase.label_names} of the set folders that scripts/erase.py judges, and whether a listing reached
    INDEX_MAX. A sample set copy without its manifest.json is found by the set staged under the drive's ncore/."""
    er, art = _erase(), _artifacts(reader, where)
    out, cut = {}, False
    staged = [_layout().drive_prefix("ncore", s, drive_id) for s in sources]
    for top in [*er.SET_TOPS, *staged] if art else ():
        s3, bucket = art
        kw, seen = {"Bucket": bucket, "Prefix": top}, 0
        while True:
            r = s3.list_objects_v2(**kw)
            for o in r.get("Contents") or ():
                seen += 1
                name = er.staged_set(top, o["Key"]) if top in staged else None
                folder = er.label_file(o["Key"]) if name is None else None
                if folder:
                    body = s3.get_object(Bucket=bucket, Key=o["Key"])["Body"].read()
                    out.setdefault(folder, set()).update(er.label_names(body, drive_id))
                elif name:
                    folder = er.synced_folder(name, s3.get_object(Bucket=bucket, Key=o["Key"])["Body"].read())
                    got = s3.list_object_versions(Bucket=bucket, Prefix=folder, MaxKeys=1)
                    if got.get("Versions") or got.get("DeleteMarkers"):
                        out.setdefault(folder, set()).add("drive")
            if seen >= INDEX_MAX:
                cut = cut or bool(r.get("IsTruncated"))
                break
            if not r.get("IsTruncated"):
                break
            kw["ContinuationToken"] = r["NextContinuationToken"]
    if art:
        s3, bucket = art

        def folders(prefix: str) -> list:
            got, kw = [], {"Bucket": bucket, "Prefix": prefix, "Delimiter": "/"}
            while True:
                r = s3.list_objects_v2(**kw)
                got += [c["Prefix"] for c in r.get("CommonPrefixes") or ()]
                if not r.get("IsTruncated"):
                    return got
                kw["ContinuationToken"] = r["NextContinuationToken"]

        def get(key: str):
            try:
                return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            except Exception as e:  # noqa: BLE001  a missing manifest: the set is judged by its key alone
                if aws.code(e) in ("NoSuchKey", "404", "NotFound"):
                    return None
                raise

        def has_versions(prefix: str) -> bool:
            got = s3.list_object_versions(Bucket=bucket, Prefix=prefix, MaxKeys=1)
            return bool(got.get("Versions") or got.get("DeleteMarkers"))

        staged, more = er.staged_sequence_sets(folders, get, has_versions, drive_id, INDEX_MAX)
        for folder, named in staged.items():
            out.setdefault(folder, set()).update(named)
        cut = cut or more
    return out, cut


def _copies(reader: Reader, run_ids: set, sets: dict, where: str = "gpu") -> tuple[list[str], bool]:
    """The runs' datasets/ copies in an artifacts bucket: their data sync-ncore folders and the set folders whose own
    files name the drive or a run. Also whether the listing stopped at FIND_MAX."""
    er, art = _erase(), _artifacts(reader, where)
    folders, cut = set(), False
    if art and run_ids:
        s3, bucket = art
        kw, seen = {"Bucket": bucket, "Prefix": er.NCORE_COPIES, "MaxKeys": 1000}, 0
        while True:
            r = s3.list_object_versions(**kw)
            for v in [*r.get("Versions", []), *r.get("DeleteMarkers", [])]:
                seen += 1
                got = er.ncore_copy(v["Key"])
                if got and got[1] in run_ids:
                    folders.add(got[0])
            if seen >= FIND_MAX:
                cut = bool(r.get("IsTruncated"))
                break
            if not r.get("IsTruncated"):
                break
            kw["KeyMarker"] = r["NextKeyMarker"]
            if r.get("NextVersionIdMarker"):
                kw["VersionIdMarker"] = r["NextVersionIdMarker"]
            else:
                kw.pop("VersionIdMarker", None)
    folders |= er.erased_sets(sets, run_ids)
    return sorted(folders), cut


def _run_prefixes(where_of: dict, stage: str, run_id: str) -> list[tuple[str, str, bool]]:
    """One run's records, run folder and checkpoints."""
    layout = _layout()
    out = [("lake", layout.status_key(stage, run_id), True), ("lake", layout.register_key(run_id), True)]
    bucket = layout.stage_bucket(stage)
    if bucket:
        out.append((where_of[bucket], layout.run_prefix(stage, run_id, bucket), False))
    if bucket == "artifacts":
        out.append((where_of["artifacts"], layout.checkpoint_prefix(stage, run_id), False))
    return out


def _manual(drive_id: str, run_ids: list[str]) -> list[str]:
    """The stores that no command of the CLI reaches: the operator deletes them by hand (docs/design/s3-layout.md)."""
    shown = ", ".join(run_ids[:MANUAL_RUNS]) + (f", ... ({len(run_ids)} runs)" if len(run_ids) > MANUAL_RUNS else "")
    return [
        "desktop: the workspace and logs under desktop/ of the artifacts bucket, the FiftyOne and CVAT stores and any "
        "AMI or snapshot made from a desktop that held this drive (pai desktop status lists the instance and AMI IDs)",
        f"search index: the vectors of the clips {drive_id}-<window>s-<NNNNNN>/<camera> in every S3 Vectors index "
        f"of PhysicalAiAutoSearch (the live index and the labelled ones): the next {repo.cli_name()} search embed "
        "deletes them from each (its prune). Retrieval: the eval set versions under datasets/retrieval-eval/ of the "
        "data lake whose version.json lists the drive (drive_ids), and the search and eval runs "
        "(runs/stage=search-query/, runs/stage=search-eval/) whose hits name its clips",
        "MLflow: the runs named by the run IDs of the runs above"
        + (f" ({shown})" if run_ids else "")
        + "; a delete is soft, the purge is the organisation's",
        "expire alone: the S3 Metadata journal and the access logs (90 days), the weekly inventory (30 days), the "
        f"job and restore log groups ({', '.join(_erase().LOG_GROUPS)}: the log retention, [global] log_retention_days); "
        "lineage: pai lineage build again after the erase",
        "the artifacts buckets of other GPU regions ([global] gpu_regions; base/gpu-regions): this command and erase-verify "
        "list them, but erase deletes in the artifacts bucket of --region only: delete what is listed there by hand "
        "(every version, and abort the open uploads)",
        "datasets/: the copies of data sync-ncore, the label sets, the sample sets of data sync-samples and the "
        "Flywheel exports of the runs above (or of the drive), and what data samples and labels export staged from "
        "such a copy under ncore/datasets/, are listed above; any other "
        "folder that you copied from this drive by hand (a scene of this drive, a map, an NCore sequence folder and what "
        "data samples and labels export staged from it under ncore/datasets/, an uploaded sample set or a checkpoint) "
        "is yours to delete (every version)",
        "a Policy candidate (runs/stage=flywheel-candidate/) whose driver plugin trained on a policy-failures export "
        "listed above, and its wheel, weights and data under models/alpasim/: the erase keeps them and its plan names "
        "each one; the owner decides whether the trained model goes with the drive",
        # The erase plan says that this lists these steps of scripts/erase.py MANUAL
        *(
            m
            for m in _erase().MANUAL
            if m.startswith(("this computer", "an external labelling tool", "the pai ui disk cache"))
        ),
    ]


def find(reader: Reader, drive_id: str, given: str | None = None, run_ids: list[str] | None = None) -> dict:
    """Everything of the drive. given and run_ids come from an erase tombstone, so the folders of runs whose status
    records are gone are still looked for."""
    layout = _layout()
    if not layout.DRIVE_ID_RE.fullmatch(drive_id or ""):
        raise BadKey(f"{mask.one_line(drive_id, 80)!r}: not a drive ID")
    rec = reader.read_json("lake", layout.drive_key(drive_id))
    rec = rec if isinstance(rec, dict) and not rec.get("_unreadable") else None
    where_of = {"restricted": "restricted", "datalake": "lake", "artifacts": "gpu"}
    others, notes = _gpu_regions(reader)
    jobs = []

    def everywhere(js: list) -> list:
        """The jobs, with the artifacts bucket's again in each other GPU region."""
        return js + [(w, p, e) for w in others for x, p, e in js if x == "gpu"]

    sources = _sources(reader, where_of, rec, drive_id, given)
    for source in sources:
        jobs += everywhere(_drive_prefixes(where_of, source, drive_id))
    # The drive's own records, also when no source folder names them
    jobs += [
        (where_of["datalake"], layout.drive_key(drive_id), True),
        (where_of["restricted"], layout.private_drive_key(drive_id), True),
    ]
    records, cut = _status_records(reader)
    if cut:
        notes.append(f"the status listing stopped at {RUN_MAX} records in a stage: runs may be missing")
    # A training run in any GPU region names its set by name only, so the runs follow the folders of every region
    sets, own, sets_cut = {}, {}, False
    for w in ["gpu", *others]:
        own[w], more = _label_sets(reader, drive_id, w, sources)
        for folder, named in own[w].items():
            sets.setdefault(folder, set()).update(named)
        sets_cut = sets_cut or more
    runs = _runs(records, drive_id, run_ids or (), sets)
    spans = {}
    for ref in sorted(runs):
        stage, run_id = ref.split("/", 1)
        spans[ref] = everywhere(_run_prefixes(where_of, stage, run_id))
        jobs += spans[ref]
    for run_id in run_ids or []:
        for stage in layout.STATUS_STAGES:
            jobs += everywhere(_run_prefixes(where_of, stage, run_id))
    # The datasets/ copies of those runs, which no layout template keys by drive
    ids = set(run_ids or ()) | {ref.split("/", 1)[1] for ref in runs}
    copies_cut = False
    for w in ["gpu", *others]:
        copies, more = _copies(reader, ids, own[w], w)
        jobs += [(w, c, False) for c in copies]
        copies_cut = copies_cut or more
    if sets_cut or copies_cut:
        notes.append("a listing under datasets/ or the label sets stopped at its limit: copies may be missing")
    unique = list(dict.fromkeys(jobs))

    def one(job):
        try:
            return _versions(reader, job[0], job[1], job[2])
        except NotFound as e:  # the artifacts bucket of this Region is not deployed
            return {"bucket": job[0], "prefix": job[1], "error": str(e)}

    got = dict(zip(unique, reader.pool.map(one, unique)))
    notes += sorted({f"{g['bucket']}: {g['error']}" for g in got.values() if "error" in g})
    keep = ("objects", "noncurrent", "markers", "bytes", "uploads")

    def total(items) -> dict:
        t = {k: sum(g.get(k, 0) for g in items) for k in keep}
        return {**t, "truncated": any(g.get("truncated") for g in items)}

    in_runs = {x for v in spans.values() for x in v}
    stores = [{k: v for k, v in got[j].items() if k != "digest"} for j in unique if j not in in_runs]
    by_ref = {f"{r['stage']}/{r['run_id']}": r for r in records}
    run_rows = []
    for ref, why in sorted(runs.items()):
        stage, run_id = ref.split("/", 1)
        run_rows.append(
            {
                "stage": stage,
                "run_id": run_id,
                "via": why,
                "status": by_ref[ref].get("status"),
                **total([got[j] for j in spans[ref]]),
            }
        )
    everything = [got[j] for j in unique]
    digest = hashlib.sha256(
        json.dumps(sorted((g["bucket"], g["prefix"], g.get("digest", g.get("error"))) for g in everything)).encode()
    ).hexdigest()[:DIGEST_LEN]
    if any(g.get("truncated") for g in everything):
        notes.append(
            f"a prefix holds more than {FIND_MAX} versions: the counts and the digest cover the first {FIND_MAX}"
        )
    return {
        "drive_id": drive_id,
        "source": (rec or {}).get("source"),
        "status": (rec or {}).get("status", "no record"),
        "stores": stores,
        "runs": run_rows,
        "totals": total(everything),
        "manual": _manual(drive_id, [r["run_id"] for r in run_rows]),
        "notes": notes,
        "gpu_regions": others,
        "digest": digest,
    }


def _count(row: dict) -> str:
    return (
        f"{row['objects']} objects, {row['noncurrent']} older versions, {row['markers']} delete markers, "
        f"{row['bytes']} bytes"
        + (f", {row['uploads']} open uploads" if row.get("uploads") else "")
        + (" (cut)" if row.get("truncated") else "")
    )


def lines(got: dict) -> list[str]:
    """The text of `pai data find`."""
    out = [
        f"drive {got['drive_id']}  source={got['source'] or '-'}  record={got['status']}",
        "",
        "prefixes (every version, delete marker and open upload):",
    ]
    for s in got["stores"]:
        out.append(
            f"  {s['bucket']:<10}  {s['prefix']}  " + (f"not listed: {s['error']}" if "error" in s else _count(s))
        )
    out += ["", f"runs of the drive and below it ({len(got['runs'])}):"]
    out += [f"  {r['stage']}/{r['run_id']}  {r['status'] or '-'}  via {r['via']}  " + _count(r) for r in got["runs"]]
    out += ["", f"total: {_count(got['totals'])}", "", "manual steps (no command reaches these):"]
    out += [f"  - {m}" for m in got["manual"]]
    out += [f"note: {n}" for n in got["notes"]]
    return [*out, "", f"find digest: {got['digest']}"]


def _present(got: dict) -> int:
    """Objects, older versions and delete markers that `find` counted."""
    t = got["totals"]
    return t["objects"] + t["noncurrent"] + t["markers"]


def _index_left(reader: Reader, run_ids: list[str], where: str = "gpu") -> tuple[list[str], bool]:
    """The reuse entries and model keys that still name one of the runs, and whether a listing reached INDEX_MAX."""
    art = _artifacts(reader, where) if run_ids else None
    if art is None:
        return [], False
    s3, bucket = art
    left, cut = [], False
    for prefix in ("models/", "state/reuse/"):
        kw = {"Bucket": bucket, "Prefix": prefix}
        seen = 0
        while True:
            r = s3.list_objects_v2(**kw)
            for o in r.get("Contents") or ():
                seen += 1
                key = o["Key"]
                if prefix == "models/":
                    hit = any(f"/run_id={x}/" in key for x in run_ids)
                else:
                    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
                    hit = any(x.encode() in body for x in run_ids)
                if hit:
                    left.append(key)
            if seen >= INDEX_MAX:
                cut = cut or bool(r.get("IsTruncated"))
                break
            if not r.get("IsTruncated"):
                break
            kw["ContinuationToken"] = r["NextContinuationToken"]
    return left, cut


def verify(reader: Reader, drive_id: str) -> dict:
    """`pai data erase-verify`: the proof that an erased drive has nothing left in the buckets that it checks, from
    `find` with the tombstone's source and run IDs. It writes nothing: the counts are those that the erase wrote."""
    layout = _layout()
    if not layout.DRIVE_ID_RE.fullmatch(drive_id or ""):
        raise BadKey(f"{mask.one_line(drive_id, 80)!r}: not a drive ID")

    def read(key: str) -> dict | None:
        got = reader.read_json("lake", key)
        return got if isinstance(got, dict) and not got.get("_unreadable") else None

    tomb = read(layout.drive_tombstone_key(drive_id)) or {}
    rec = read(layout.drive_key(drive_id))
    run_ids = [r for r in tomb.get("run_ids") or [] if isinstance(r, str) and layout.RUN_ID_RE.fullmatch(r)]
    got = find(reader, drive_id, tomb.get("source"), run_ids)
    stub = bool(rec) and rec.get("status") == "erased" and set(rec) <= {"drive_id", "status", "erasure_id"}
    if stub:  # the stub stays, one current version: the reserved drive ID
        for s in got["stores"]:
            if s["bucket"] == "lake" and s["prefix"] == layout.drive_key(drive_id) and s.get("objects"):
                s["objects"] -= 1
        got["totals"]["objects"] -= 1
    idx, idx_cut = [], False
    for w in ["gpu", *got["gpu_regions"]]:
        more, cut = _index_left(reader, run_ids, w)
        idx, idx_cut = idx + more, idx_cut or cut
    t = got["totals"]
    checks = [
        {
            "name": "tombstone",
            "ok": tomb.get("status") == "done",
            "detail": f"{tomb.get('erasure_id')}: {tomb['status']}"
            if tomb.get("status")
            else "no tombstone: pai data erase did not erase this drive",
        },
        {
            "name": "drive record",
            "ok": stub,
            "detail": "the erased stub (the drive ID stays reserved)"
            if stub
            else (rec or {}).get("status", "no record"),
        },
        {
            "name": "objects and versions",
            "ok": _present(got) == 0 and not t["truncated"],
            "detail": f"{t['objects']} objects, {t['noncurrent']} older versions, {t['markers']} delete markers",
        },
        {
            "name": "open uploads",
            "ok": t["uploads"] == 0,
            "detail": f"{t['uploads']} open multipart uploads under the prefixes (their parts are data)"
            if t["uploads"]
            else "no open multipart upload under the prefixes",
        },
        {
            "name": "runs",
            "ok": not got["runs"],
            "detail": ", ".join(f"{r['stage']}/{r['run_id']}" for r in got["runs"])
            or "no status record names the drive",
        },
        {
            "name": "index keys",
            "ok": not idx and not idx_cut,
            "detail": (
                f"{len(idx)} reuse or model keys still name an erased run"
                if idx
                else "a listing stopped at the key limit"
                if idx_cut
                else "no reuse entry or model key names an erased run"
            ),
        },
        {"name": "listing", "ok": not got["notes"], "detail": "; ".join(got["notes"]) or "every prefix listed"},
    ]
    left = [s for s in got["stores"] if s.get("objects") or s.get("noncurrent") or s.get("markers") or s.get("uploads")]
    checked = {
        "region": reader.aws.region,
        "src_region": reader.aws.src_region,
        "buckets": {w: reader.bucket(w) for w in ("gpu", "lake", "restricted")},
        "gpu_regions": {r: reader.contract("artifacts", "bucket", where=r) for r in got["gpu_regions"]},
    }
    return {
        "drive_id": drive_id,
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
        "checked": checked,
        "tombstone": {k: tomb.get(k) for k in ("erasure_id", "status", "started_at", "finished_at", "counts")},
        "leftover_stores": tomb.get("leftovers") or [],
        "found": left,
        "digest": got["digest"],
    }


def verify_lines(got: dict) -> list[str]:
    """The text of `pai data erase-verify`."""
    t, c = got["tombstone"], got["tombstone"].get("counts") or {}
    w, b = got["checked"], got["checked"]["buckets"]
    out = [
        f"drive {got['drive_id']}: "
        + ("erased, nothing is left in the checked buckets or the catalogue" if got["ok"] else "NOT PROVEN erased"),
        f"checked: the artifacts bucket {b['gpu'] or '(not deployed)'} of {w['region']}, the data lake "
        f"{b['lake']} and the restricted bucket {b['restricted']} of {w['src_region']}",
    ]
    others = w.get("gpu_regions") or {}
    out += [
        f"checked: the artifacts bucket {bk or '(not deployed)'} of the GPU region {r} (base/gpu-regions)"
        for r, bk in others.items()
    ] or ["the SSM contract (base/gpu-regions) names no other GPU region"]
    out += [""]
    out += [f"  [{'ok' if k['ok'] else 'FAIL'}] {k['name']}: {k['detail']}" for k in got["checks"]]
    out += [f"  left: {f['bucket']} {f['prefix']}: {_count(f)}" for f in got["found"]]
    if c:
        out += [
            "",
            f"the erase ({t.get('started_at')} to {t.get('finished_at')}) deleted {c.get('runs', 0)} runs and "
            f"versions {json.dumps(c.get('versions', {}), sort_keys=True)}, aborted {c.get('uploads', 0)} "
            f"uploads, stopped {c.get('stopped', 0)} active work; late: {json.dumps(c.get('late', {}), sort_keys=True)}",
        ]
    if got["leftover_stores"]:
        out += ["", "stores that stay until they expire or you delete them:"]
        out += [f"  - {s['store']}: {s['expires']}" for s in got["leftover_stores"]]
    return [*out, "", f"find digest: {got['digest']}"]
