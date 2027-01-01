"""The data sources as `data sources` reads them: each source's licence and term, profile, drives and checks, copies,
caption coverage and tag values. Read-only. Every text from S3 comes back masked (docs/design/datasets.md D4, D10).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import re

from pipeline_cli.core import aws as core_aws, mask, repo
from pipeline_cli.lib.reader import Reader
from pipeline_cli.lib.store import version

STAGE = "dataset-import"
RECORD_MAX = 64 * 1024  # RECORD_MAX_BYTES of scripts/drive_catalog.py
RUNS_MAX = 500  # import runs read, newest first
RUN_JSON_MAX = 16 * 1024 * 1024  # an import's run.json lists each file that it read: over get_json's 1 MiB for many
DRIVES_MAX = 2000  # drive records read (the ZOD Sequences are about 1,500 drives)
RIGS_MAX = 8  # catalogue rigs of one source of the operator's drives
CLIP_KEYS = 20000  # keys listed under one source's clips/
# captions.json read per source, and per drive by readiness (the first keys)
CAPTION_READS = 1000
TAG_READS = 200  # tags.json read per source (_tag_sample)
TOP_VALUES = 12  # values kept per tag field
LIST_KEYS = 20000  # keys listed of one catalogue folder
FRAME_READS = 200  # NCore checks.json read per source
MAP_READS = 50  # map_check.json read per source
CHECKS_MAX = 256 * 1024  # bytes read of one checks.json (one Range read)
# The frame block of an NCore checks.json: the adapter's check of its sequence against its map.xodr
_FRAME_FIELDS = ("poses", "of", "max_translation_m", "tolerance_m")
_S3_URI = re.compile(r"s3://(?P<bucket>[a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(?P<key>[^\x00-\x1f\x7f]{1,1024})")
_RUN_IN_URI = re.compile(r"/run_id=([^/]+)/")
_SOURCE_KEY = re.compile(r"catalog/sources/(?P<src>[^/]+)\.json")
_LICENCE_KEY = re.compile(r"catalog/licences/(?P<src>[^/]+)-l(?P<n>[0-9]{3})\.json")
_DRIVE_KEY = re.compile(r"catalog/drives/(?P<id>[^/]+)\.json")
_CLIP_KEY = re.compile(
    r"clips/source=[^/]+/drive_id=(?P<drive>[^/]+)/window=(?P<w>[0-9]+)s/clip=(?P<clip>[0-9]{6})/"
    r"[^/]+?(?P<kind>\.mp4|\.captions\.json|\.tags\.json)"
)
_OUTPUT = re.compile(r"s3://(?P<bucket>[a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/[^ ]*?/drive_id=(?P<drive>[^/]+)/")
_TAG_FIELD = re.compile(r"(?:tag|x)_[a-z0-9_]{1,60}")
_WORD = re.compile(r"[a-z0-9_]{1,40}")  # an enum value (a value with spaces is free text)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_LICENCE_FIELDS = ("licence_record", "licence_id", "url", "attribution", "notice", "citation", "expires_days")
# The characters kept of a licence text: the record's own limit (scripts/drive_catalog.py RULES), else 1024
_LICENCE_TEXT = {"notice": 4096}
CITATIONS_MAX = 8  # citations kept of a licence record that holds a list of them
# Where a source's data comes from (else "unknown"): the HF Hub, a public S3 bucket or HTTPS store, a staged origin,
# or `pai data upload`
ORIGIN_KINDS = ("hf", "s3_public", "https_public", "staged", "upload")
_UPLOAD_KINDS = ("video", "recording")  # the drive record kinds of pai data upload


def _text(v, n: int = 300):
    return mask.one_line(v, n) if isinstance(v, str) else v


def _records(reader: Reader, folder: str, pattern, notes: list) -> list:
    """(match, key, modified, version) of each matching key of catalog/<folder>/."""
    ls = reader.list_prefix("lake", f"catalog/{folder}/", delimiter=False, limit=LIST_KEYS)
    if ls["truncated"]:
        notes.append(f"the first {LIST_KEYS} keys of catalog/{folder}/ are read")
    return [(m, o["key"], o["modified"], version(o)) for o in ls["objects"] if (m := pattern.fullmatch(o["key"]))]


def _json(reader: Reader, key: str, limit: int = RECORD_MAX, version=None):
    """A data-lake JSON object, read once per version from the listing (no version and no limit: get_json)."""
    reader.check_key("lake", key)
    doc = reader.get_json("lake", key) if limit is None and not version else reader.json_at("lake", key, version, limit)
    return doc if isinstance(doc, dict) and not doc.get("_unreadable") else None


def _citation(v, notes: list, src: str):
    """A record's citation text, or a list of up to CITATIONS_MAX."""
    if not isinstance(v, list):
        return _text(v, 1024) if isinstance(v, str) else None
    if len(v) > CITATIONS_MAX:
        notes.append(f"{src}: the first {CITATIONS_MAX} of {len(v)} citations of its licence record are shown")
    got = [_text(x, 1024) for x in v[:CITATIONS_MAX] if isinstance(x, str)]
    return got[0] if len(got) == 1 else got or None


def _licence(reader: Reader, keys: list, notes: list) -> dict | None:
    """The source's current licence record (the highest number) as its pointer."""
    if not keys:
        return None
    m, key, _, ver = max(keys, key=lambda x: int(x[0]["n"]))
    rec = _json(reader, key, version=ver)
    if rec is None:
        return {"licence_record": _text(key.rsplit("/", 1)[1][:-5]), "error": "not a JSON record of at most 64 KiB"}
    # Only masked texts and the term's whole days: any other value is never shown unmasked
    out = {
        k: _citation(rec[k], notes, m["src"]) if k == "citation" else _text(rec[k], _LICENCE_TEXT.get(k, 1024))
        for k in _LICENCE_FIELDS
        if isinstance(rec.get(k), str)
        or (k == "citation" and k in rec)
        or (k == "expires_days" and isinstance(rec.get(k), int) and not isinstance(rec.get(k), bool))
    }
    return {k: v for k, v in out.items() if v is not None}


def _term(licence: dict | None, first: str | None, now: dt.datetime) -> None:
    days = (licence or {}).get("expires_days")
    if isinstance(days, int) and not isinstance(days, bool) and first:
        end = dt.datetime.fromisoformat(first.replace("Z", "+00:00")) + dt.timedelta(days=days)
        licence["term_end"] = end.strftime("%Y-%m-%d")
        licence["ended"] = end <= now


def _runs(reader: Reader) -> tuple[list, bool, int]:
    """(the import runs' run.json, newest first, whether there were more, how many do not read)."""
    # By dt= partition, newest first: one listing of the whole stage keeps the oldest keys when it is cut
    got = reader.run_folders_listed("lake", STAGE)
    keys = [prefix + "run.json" for _, prefix in sorted(got["folders"], reverse=True)]

    def read(key: str):
        reader.check_key("lake", key)
        doc = reader.get_json("lake", key)
        if isinstance(doc, dict) and doc.get("_unreadable"):  # larger than 1 MiB: read whole
            at = reader.head("lake", key) or {}  # its version: a failed run's next attempt writes it again
            doc = reader.json_at("lake", key, at.get("modified"), RUN_JSON_MAX)
        return doc

    docs = [d for d in reader.pool.map(read, keys[:RUNS_MAX]) if d is not None]  # None: no run.json (yet)
    good = [d for d in docs if isinstance(d, dict) and isinstance(d.get("params"), dict)]
    return good, bool(got["cut"]) or len(keys) > RUNS_MAX, len(docs) - len(good)


def _rig_profile(reader: Reader, dc, M, m: dict) -> dict | None:
    """The declared profile of a catalogue rig that a drive names, or None when a record is missing."""
    L = repo.layout()
    try:
        keys = [L.rig_revision_key(m["rig_id"], m["rig_rev"]), L.key_for("mount", mount_id=m["mount_id"])]
        cal = L.key_for("calibration", calibration_id=m["calibration_id"]) if m.get("calibration_id") else None
    except (KeyError, TypeError, ValueError):
        return None
    rev, mount = (_json(reader, k) for k in keys)
    if rev is None or mount is None:
        return None
    try:
        vehicle = (
            _json(reader, L.vehicle_key(mount["vehicle_id"])) if isinstance(mount.get("vehicle_id"), str) else None
        )
        got = M.from_rig(dc.render_rig(rev, _json(reader, cal) if cal else None, mount, vehicle))
    except (KeyError, TypeError, ValueError):
        return None
    if vehicle is None:  # no vehicle record: whether there is an ego box is not known, not "no"
        got["ego_box"] = M.UNKNOWN
    return got


def _origin_kind(origin, uri) -> str | None:
    """The ORIGIN_KINDS word of an origin and its upstream URI, else None."""
    if origin == "staged":
        return "staged"
    if origin == "fetched" and isinstance(uri, str):
        schemes = {"hf://": "hf", "s3://": "s3_public", "https://": "https_public"}
        return next((k for p, k in schemes.items() if uri.startswith(p)), None)
    return None


def _adapter(src: str) -> tuple:
    """(profile, origin kind) of this checkout's adapter of the source, or (None, None)."""
    A = repo.load("containers/dataset_import/dataset_adapters.py")
    if src not in A.ADAPTERS:
        return None, None
    try:
        adapter = A.get(src)
        return A.profile_of(adapter), _origin_kind(adapter.origin, adapter.upstream)
    except A.NoAdapter:
        return None, None


def _tag_schema(notes: list) -> tuple:
    """(tag_schema.py, the schema with the settings' extension), else a note and the base schema."""
    ts = repo.tag_schema()
    try:
        ext = ts.configured(repo.config().effective(), str(repo.ROOT))
    except ValueError as e:
        notes.append(f"the tag extension is not read ({mask.one_line(str(e), 200)}): the base schema counts")
        ext = None
    return ts, ts.load(extension=ext or {})


def _values(ts, schema: dict, k: str):
    """(kind, every value in schema order) of a counted field, None for text."""
    if k in schema["enums"]:
        return "enum", schema["enums"][k]
    if k in schema["multi"]:
        return "multi", schema["multi"][k]
    if k in schema["booleans"]:
        return "bool", ["true", "false"]
    if k in schema["integers"]:
        lo, hi = schema["integers"][k]
        return "integer", [str(i) for i in range(lo, hi + 1)]
    if k in (schema.get("relations") or {}):
        return "relation", ts.kinds(schema, k)
    return None


def _distribution(ts, schema: dict, counts: dict, held: dict) -> list:
    """Each counted schema field in its group, with its value counts."""
    out, seen = [], set()
    for group, names in [*(schema.get("groups") or {}).items(), ("other", ts.fields(schema))]:
        for k in names:
            got = _values(ts, schema, k)
            if got is None or k in seen:
                continue
            seen.add(k)
            c = counts.get(k, {})
            out.append(
                {
                    "group": group,
                    "field": k,
                    "kind": got[0],
                    "clips": held.get(k, 0),
                    "values": {v: c.get(v, 0) for v in got[1]},
                }
            )
    return out


def counted_captions(reader: Reader, keys: list, modified: dict | None = None) -> tuple[dict, bool]:
    """({key: caption text} of the keys whose caption counts (layout caption_text), whether there were over
    CAPTION_READS). A file that does not read, also for AccessDenied (a pai-pii class), counts as no caption. readiness
    uses it too."""
    L, first, modified = repo.layout(), keys[:CAPTION_READS], modified or {}

    def counts(key: str):
        name = key.rsplit("/", 1)[1][: -len(".captions.json")] + ".mp4"
        try:
            doc = _json(reader, key, version=modified.get(key))
        except Exception as e:  # noqa: BLE001  an AWS error of one file: that clip counts as not captioned
            if core_aws.code(e) is None:
                raise
            return None
        return L.caption_text(doc, name)

    texts = zip(first, reader.pool.map(counts, first))
    return {k: text for k, text in texts if text is not None}, len(keys) > len(first)


def _tag_sample(keys: list) -> list:
    """At most TAG_READS keys, the first by sha1: a sample that does not depend on key order, so a new caption changes
    at most one key of it."""
    return sorted(keys, key=lambda k: hashlib.sha1(k.encode(), usedforsecurity=False).digest())[:TAG_READS]


def _clips(reader: Reader, src: str, ts, schema: dict) -> tuple:
    """(caption coverage, tag values) of a source's clips, from one listing of clips/source=<src>/."""
    L = repo.layout()
    ls = reader.list_prefix("lake", f"clips/source={src}/", delimiter=False, limit=CLIP_KEYS)
    windows, caps, tags, mods = set(), {}, {}, {}
    for o in ls["objects"]:
        m = _CLIP_KEY.fullmatch(o["key"])
        if not m:
            continue
        w = (m["drive"], m["w"], m["clip"])
        windows.add(w)
        if m["kind"] == ".captions.json":
            caps[o["key"]] = w
        elif m["kind"] == ".tags.json":
            tags[o["key"]] = w
        mods[o["key"]] = version(o)
    counted, cut = counted_captions(reader, list(caps), mods)
    # A tags.json counts only beside a counted caption of the same camera and window
    tagged = [(w, k) for k, w in tags.items() if k[: -len(".tags.json")] + ".captions.json" in counted]
    coverage = {
        "windows": len(windows),
        "captioned": len({caps[k] for k in counted}),
        "tagged": len({w for w, _ in tagged}),
        "truncated": ls["truncated"] or cut,
    }
    sample = _tag_sample([k for _, k in tagged])
    fields: dict = {}
    held: dict = {}
    versions: dict = {}
    digests: dict = {}
    clips = 0
    known, rel = set(ts.fields(schema)), schema.get("relations") or {}

    def count(k, word):
        c = fields.setdefault(k, {})
        c[word] = c.get(word, 0) + 1

    for key, doc in zip(sample, reader.pool.map(lambda k: _json(reader, k, None, mods.get(k)), sample)):
        entries = (doc or {}).get("clips")
        if not isinstance(entries, dict):
            continue
        v = _text(str(doc.get("schema_version") or "unknown"), 20)
        versions[v] = versions.get(v, 0) + 1
        if isinstance(doc.get("schema_sha256"), str) and _SHA256.fullmatch(doc["schema_sha256"]):
            digests[doc["schema_sha256"]] = digests.get(doc["schema_sha256"], 0) + 1
        # An entry of the caption job needs its own verdict pass
        entry = entries.get(key.rsplit("/", 1)[1][: -len(".tags.json")] + ".mp4")
        tags = entry.get("tags") if L.tags_count(entry, True) else None
        if not isinstance(tags, dict):
            continue
        clips += 1
        for k, val in ts.read(schema, tags).items():  # as the search index counts them
            if _values(ts, schema, k) is None:
                continue
            held[k] = held.get(k, 0) + 1
            for x in val if isinstance(val, list) else [val]:
                count(k, x["kind"] if k in rel else str(x).lower() if isinstance(x, (bool, int)) else x)
        for k, val in tags.items():  # a field of another schema, or of an extension that the settings lack
            if not (isinstance(k, str) and _TAG_FIELD.fullmatch(k)) or k in known:
                continue
            for x in val if isinstance(val, list) else [val]:
                word = str(x).lower() if isinstance(x, (bool, int)) else x
                if isinstance(word, str) and _WORD.fullmatch(word):
                    count(k, word)
    top = {k: dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_VALUES]) for k, c in sorted(fields.items())}
    return coverage, {
        "files": len(sample),
        "of": len(tagged),
        "clips": clips,
        "schema_versions": versions,
        "schema_sha256": digests,
        "fields": top,
        "distribution": _distribution(ts, schema, fields, held) if clips else [],
    }


def _check(c) -> dict | None:
    """A drive's check (modalities.CHECK), or None."""
    if not isinstance(c, dict):
        return None
    return {"verdict": c.get("verdict"), "uri": _text(c.get("uri"), 1100), "sha256": c.get("sha256")}


def _frame(reader: Reader, key: str, unknown: str, sha256=None):
    """The frame block of one NCore checks.json: None without one, unknown when the file does not read (also
    AccessDenied)."""
    reader.check_key("gpu", key)
    try:
        doc = reader.json_at("gpu", key, sha256, CHECKS_MAX)
    except Exception as e:  # noqa: BLE001  an AWS error of one file leaves that drive's frame unknown
        if core_aws.code(e) is None:
            raise
        return unknown
    if not isinstance(doc, dict) or doc.get("_unreadable"):
        return unknown
    f = doc.get("frame")
    if not (isinstance(f, dict) and f):
        return None
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # noqa: E731
    return {k: f[k] if num(f.get(k)) else None for k in _FRAME_FIELDS}


def _map_reason(reader: Reader, key: str, sha256=None) -> str | None:
    """The first failed, else warned, rule of a map_check.json as "<Text> (<rule>)", or None. maps/ is not a read
    prefix (it holds the source's native files): the caller gives only the drive's map_check key."""
    try:
        doc = reader.json_at("gpu", key, sha256, CHECKS_MAX)
    except Exception as e:  # noqa: BLE001  an AWS error of one file leaves that drive's map without its reason
        if core_aws.code(e) is None:
            raise
        return None
    if not isinstance(doc, dict) or doc.get("schema") != "physical-ai/map-check":
        return None
    rules = [x for k in ("fails", "warns") for x in (doc.get(k) if isinstance(doc.get(k), list) else [])]
    first = next((x for x in rules if isinstance(x, dict) and isinstance(x.get("rule"), str)), None)
    if not first:
        return None
    text = str(first.get("text") or "").strip()
    return _text(f"{text[:1].upper()}{text[1:]} ({first['rule']})" if text else first["rule"], 300)


def _drive_rows(reader: Reader, src: str, drives: dict, names: dict, notes: list, unknown: str) -> list:
    """Each counted drive's ncore and map checks and frame block. The frame is None when the map check is another
    import run's: the block proves its own run's map only. It is read only from this Region's artifacts bucket."""
    L = repo.layout()
    out, reads, elsewhere = [], [], 0
    for did in sorted(drives):
        checks = drives[did].get("checks") or {}
        row = {"drive_id": did, "ncore": _check(checks.get("ncore")), "map": _check(checks.get("map")), "frame": None}
        out.append(row)
        if row["ncore"] is None:
            continue
        ran = [_RUN_IN_URI.search(str(c.get("uri"))) for c in (checks["ncore"], checks.get("map") or {})]
        if all(ran) and ran[0][1] != ran[1][1]:  # a later import wrote this map: no check compared the two
            continue
        m = _S3_URI.fullmatch(str(checks["ncore"].get("uri")))
        key = L.parse_key("artifacts", m["key"]) if m and names.get(m["bucket"]) == "gpu" else None
        if key and key["template"] == "ncore_checks" and key.get("drive_id") == did:
            reads.append((row, m["key"], checks["ncore"].get("sha256")))
        else:
            row["frame"] = unknown
            elsewhere += 1
    if elsewhere:
        notes.append(
            f"{src}: the frame of {elsewhere} NCore checks is unknown: their checks.json is not in this "
            "Region's artifacts bucket"
        )
    if len(reads) > FRAME_READS:
        notes.append(f"{src}: the frame of the first {FRAME_READS} of {len(reads)} NCore checks is read")
        for row, *_ in reads[FRAME_READS:]:
            row["frame"] = unknown
    reads = reads[:FRAME_READS]
    for (row, *_), frame in zip(reads, reader.pool.map(lambda t: _frame(reader, t[1], unknown, t[2]), reads)):
        row["frame"] = frame
    unread = sum(1 for row, *_ in reads if row["frame"] == unknown)
    if unread:
        notes.append(
            f"{src}: {unread} NCore checks.json are not readable (missing, over {CHECKS_MAX // 1024} KiB, "
            "not JSON or refused): their frame is unknown"
        )
    maps = []
    for row in out:
        mc = row["map"]
        m = _S3_URI.fullmatch(str(mc.get("uri"))) if mc and mc["verdict"] in ("FAIL", "WARN") else None
        key = L.parse_key("artifacts", m["key"]) if m and names.get(m["bucket"]) == "gpu" else None
        if key and key["template"] == "map_check" and key.get("drive_id") == row["drive_id"]:
            maps.append((row, m["key"], mc.get("sha256")))
    for (row, *_), why in zip(maps, reader.pool.map(lambda t: _map_reason(reader, t[1], t[2]), maps[:MAP_READS])):
        if why:
            row["map"]["reason"] = why
    return out


def sources(reader: Reader, now: dt.datetime | None = None) -> dict:
    """One row per source, the notes of what a limit cut, and the tag schema that the distribution reads with."""
    M, L = repo.modalities(), repo.layout()
    dc = repo.load("scripts/drive_catalog.py")
    now = now or dt.datetime.now(dt.timezone.utc)
    notes = []
    records = {}
    for m, key, _, ver in _records(reader, "sources", _SOURCE_KEY, notes):
        if L.SOURCE_RE.fullmatch(m["src"]) and (rec := _json(reader, key, version=ver)) is not None:
            records[m["src"]] = rec
    licences: dict = {}
    for m, key, mod, ver in _records(reader, "licences", _LICENCE_KEY, notes):
        licences.setdefault(m["src"], []).append((m, key, mod, ver))
    runs, more, unread = _runs(reader)
    if more:
        notes.append(f"the newest {RUNS_MAX} import runs are read")
    if unread:
        notes.append(f"the run.json of {unread} import runs does not read: the checks of their drives may be missing")
    names = reader.bucket_names()
    ts, schema = _tag_schema(notes)
    rows: dict = {}

    def row(src: str) -> dict:
        return rows.setdefault(
            src,
            {
                "source": src,
                "drives": {},
                "imported": {},
                "profile": None,
                "of": None,
                "copies": {},
                "runs": 0,
                "rigs": {},
                "kinds": set(),
                "origin": None,
                "uploads": False,
            },
        )

    for doc in runs:  # the newest first: a drive's newest facts, the newest declared profile and origin win
        p = doc["params"]
        src = p.get("source")
        if not (isinstance(src, str) and L.SOURCE_RE.fullmatch(src)):
            continue
        r = row(src)
        r["runs"] += 1
        if r["origin"] is None:  # params.origin, and a fetched one's upstream in the inputs
            uri = next(
                (i.get("uri") for i in doc.get("inputs") or () if isinstance(i, dict) and i.get("name") == "origin"),
                None,
            )
            r["origin"] = _origin_kind(p.get("origin"), uri)
        prof = p.get("profile") if isinstance(p.get("profile"), dict) else {}
        if r["profile"] is None and isinstance(prof.get("declared"), dict) and not M.declared_errors(prof["declared"]):
            derives = prof.get("derives") if isinstance(prof.get("derives"), dict) else {}
            r["profile"], r["of"] = (
                {
                    "declared": M.declared(prof["declared"]),
                    "derives": {k: v for k, v in derives.items() if k in M.DERIVES and isinstance(v, bool)},
                },
                f"import run {_text(doc.get('run_id'), 40)}",
            )
        drives = prof.get("drives") if isinstance(prof.get("drives"), dict) else {}
        for did, facts in drives.items():
            if not isinstance(facts, dict) or M.measured_errors(facts):
                continue
            if did not in r["imported"]:
                r["imported"][did] = M.measured(facts)
            elif "ncore" in (facts.get("checks") or {}):
                # A re-import without --ncore keeps the earlier sequence and its check. Not the map check: the newest
                # run's maps/ is the drive's map (readiness._import_map)
                r["imported"][did]["checks"].setdefault("ncore", facts["checks"]["ncore"])
        for o in doc.get("outputs") or ():
            uri = o.get("uri") if isinstance(o, dict) else None
            m = _OUTPUT.match(uri) if isinstance(uri, str) else None
            if m:
                r["copies"].setdefault((o.get("name"), names.get(m["bucket"], "other")), set()).add(m["drive"])
    # An erased drive is not counted. Facts: the newest import run's, else the record's, else the duration
    first: dict = {}  # the oldest drive record of each source
    keys = _records(reader, "drives", _DRIVE_KEY, notes)
    if len(keys) > DRIVES_MAX:
        notes.append(f"{DRIVES_MAX} of {len(keys)} drive records are read")
    recs = reader.pool.map(lambda t: _json(reader, t[1], version=t[3]), keys[:DRIVES_MAX])
    for (m, _, mod, _), rec in zip(keys, recs):
        did = m["id"]
        if not (
            rec
            and rec.get("drive_id") == did
            and isinstance(rec.get("source"), str)
            and L.SOURCE_RE.fullmatch(rec["source"])
        ):
            continue
        src = rec["source"]
        first[src] = min(first.get(src) or mod, mod)
        if rec.get("status") != "active":
            continue
        r = row(src)
        r["kinds"].add(rec.get("kind"))
        # An import's record names its scene, an upload's does not (dataset_import.py drive_record)
        r["uploads"] |= rec.get("kind") in _UPLOAD_KINDS and "scene" not in rec
        facts = rec.get("measured")
        if did in r["imported"]:
            facts = r["imported"][did]
        elif not (isinstance(facts, dict) and not M.measured_errors(facts)):
            d = rec.get("duration_s")
            facts = {"duration_s": d} if isinstance(d, (int, float)) and not isinstance(d, bool) and d >= 0 else {}
        r["drives"][did] = M.measured(facts)
        for mount in rec.get("mounts") or ():
            if isinstance(mount, dict) and len(r["rigs"]) < RIGS_MAX:
                ident = tuple(mount.get(k) for k in ("rig_id", "rig_rev", "calibration_id", "mount_id"))
                r["rigs"].setdefault(ident, mount)
    # The drive records past DRIVES_MAX still start a licence term: an imported drive's ID starts with its source
    # (drive_catalog.first_import_at), and the listing gives each key's time
    for m, _, mod, _ in keys[DRIVES_MAX:]:
        for src in set(records) | set(rows):
            if m["id"].startswith(f"{src}-") and mod:
                first[src] = min(first.get(src) or mod, mod)
    out = []
    for src in sorted(set(records) | set(rows)):
        r, rec = row(src), records.get(src) or {}
        got, adapter_origin = _adapter(src)
        if r["profile"] is None and got is not None:
            r["profile"], r["of"] = {"declared": got["declared"], "derives": got["derives"]}, "the adapter"
        origin = r["origin"] or adapter_origin or ("upload" if r["uploads"] else M.UNKNOWN)
        rigs = [(m, p) for m in r["rigs"].values() if (p := _rig_profile(reader, dc, M, m)) is not None]
        if r["profile"] is None and rigs:
            r["profile"] = {
                "declared": rigs[0][1],
                "derives": {"camera_clips": True, "ncore_v4": "recording" in r["kinds"]},
            }
            r["of"] = "rig " + ", ".join(f"{_text(m['rig_id'], 64)}-r{int(m['rig_rev']):02d}" for m, _ in rigs)
        declared = (r["profile"] or {}).get("declared")
        by_rig = bool(rigs) and r["of"].startswith("rig ")
        presence = (
            M.merge_presence(M.presence(p) for _, p in rigs)
            if by_rig
            else M.presence(declared)
            if declared
            else dict.fromkeys(M.MATRIX, M.UNKNOWN)
        )
        # Alpamayo's cameras of every rig, as the matrix row merges them
        alpamayo = (
            [
                c
                for c in M.ALPAMAYO_CAMERAS
                if any(isinstance(got := M.alpamayo_cameras(p), list) and c in got for _, p in rigs)
            ]
            if by_rig
            else M.alpamayo_cameras(declared)
            if declared
            else M.UNKNOWN
        )
        licence = _licence(reader, licences.get(src, []), notes)
        _term(licence, first.get(src), now)
        coverage, tags = _clips(reader, src, ts, schema)
        out.append(
            {
                "source": src,
                "record": bool(rec),
                "pii": _text(rec.get("pii"), 20),
                "allowed_regions": [_text(x, 20) for x in rec.get("allowed_regions") or ()],
                "licence": licence,
                "profile": r["profile"],
                "of": r["of"],
                "origin": origin,
                "presence": presence,
                "alpamayo_cameras": alpamayo,
                "counts": M.total(r["drives"].values()),
                "imports": r["runs"],
                "first_drive": first.get(src),
                "copies": [
                    {"name": _text(n, 20), "bucket": b, "drives": len(u & set(r["drives"]))}
                    for (n, b), u in sorted(r["copies"].items(), key=lambda kv: (str(kv[0][0]), kv[0][1]))
                    if u & set(r["drives"])
                ],
                "drives": _drive_rows(reader, src, r["drives"], names, notes, M.UNKNOWN),
                "captions": coverage,
                "tags": tags,
            }
        )
    # The schema that the distribution reads with: a tags file of another sha256 is due for a re-tag
    return {
        "sources": out,
        "matrix": list(M.MATRIX),
        "notes": notes,
        "tag_schema": {
            "schema_version": schema["schema_version"],
            "schema_sha256": ts.digest(schema),
            "groups": list(schema.get("groups") or {}),
        },
    }


# --- the terminal ----------------------------------------------------------------------------------------------------
_MARK = {True: "yes", False: "no"}


def _num(v) -> str:
    return "unknown" if v == "unknown" else f"{v:g}" if isinstance(v, float) else str(v)


def _sensed(c: dict) -> list:
    """The lines of a source's measured lidar and actors."""
    li, ac = c.get("lidar") or {}, c.get("actors") or {}
    out = []
    if li.get("drives"):
        out.append(
            f"  lidar of {li['drives']} drives: frames {_num(li['frames'])} · scans {_num(li['scans'])} · "
            f"rate {_num(li['rate_hz'])} Hz"
        )
    if ac.get("drives"):
        by_class = ", ".join(f"{k} {n}" for k, n in ac["counts"].items()) if isinstance(ac["counts"], dict) else ""
        out.append(
            f"  actors of {ac['drives']} drives: cuboids in {_num(ac['cuboids'])} · tracks "
            f"{_num(ac['tracks'])}" + (f" ({by_class})" if by_class else "")
        )
    return out


def lines(doc: dict) -> list:
    """The text of `data sources`: a block per source."""
    if not doc["sources"]:
        return ["no source records in the data lake's catalog/ and no drives"]
    out = []
    for s in doc["sources"]:
        lic = s["licence"] or {}
        head = f"{s['source']}  pii {s['pii'] or 'unknown'}" + ("" if s["record"] else "  (no source record)")
        if lic:
            head += f"  licence {lic.get('licence_record')} {lic.get('licence_id', '')} {lic.get('url', '')}".rstrip()
        if lic.get("term_end"):
            head += f"  term {'ended' if lic.get('ended') else 'ends'} {lic['term_end']}"
        c = s["counts"]
        verdicts = ", ".join(f"{k} {' '.join(f'{v} {n}' for v, n in vs.items())}" for k, vs in c["checks"].items())
        cites = lic.get("citation")
        out += [
            head,
            *([f"  attribution: {lic['attribution']}"] if lic.get("attribution") else []),
            *([f"  notice: {lic['notice']}"] if lic.get("notice") else []),
            *(f"  citation: {x}" for x in (cites if isinstance(cites, list) else [cites] if cites else [])),
            f"  profile: {s['of'] or 'none (no adapter, import run or catalogue rig)'} · origin {s['origin']}",
            "  holds: " + " · ".join(f"{k} {_MARK.get(v, '?')}" for k, v in s["presence"].items()),
            f"  drives {c['drives']} · windows {_num(c['windows'])} · duration {_num(c['duration_s'])} s · "
            f"distance {_num(c['distance_m'])} m · NuRec-ready {c['nurec_ready']}"
            + (f" · checks {verdicts}" if verdicts else ""),
            *_sensed(c),
            f"  captions: {s['captions']['captioned']} of {s['captions']['windows']} windows · tagged "
            f"{s['captions']['tagged']}" + (" (the first keys only)" if s["captions"]["truncated"] else ""),
        ]
        out += (
            ["  copies: " + ", ".join(f"{x['name']} in {x['bucket']} ({x['drives']})" for x in s["copies"])]
            if s["copies"]
            else []
        )
        t = s["tags"]
        if t["fields"]:
            out.append(
                f"  tags of {t['clips']} clips ({t['files']} of {t['of']} tags.json read; schema "
                + ", ".join(f"{v} {n}" for v, n in sorted(t["schema_versions"].items()))
                + "):"
            )
            out += [
                f"    {k}: " + ", ".join(f"{v} {n}" for v, n in list(vals.items())[:4])
                for k, vals in t["fields"].items()
            ]
    return out + [f"note: {n}" for n in doc["notes"]]
