"""The Stage 4 clip index, shared by the embed runner, the search runner and the search runtime.

A vector's key is its clip's S3 key (CLIP_KEY). bin/search.sh checks a FILTER with this module under the python3 of
the PATH (macOS has 3.9): the __future__ import keeps the annotations unevaluated, so a newer form stops no plan.
"""

from __future__ import annotations

import importlib.util
import json
import operator
import os
import re

import tag_schema

# The schema JSON files are next to tag_schema.py ($HOME on the instance)
SCHEMA = tag_schema.load()
W_VECTOR, W_KEYWORD = 0.6, 0.4
TEXT_FIELDS = ["caption", "tag_description_one_line"]
# Each is one metadata key of its vector (tag_schema.CLIP_INDEX_KEYS counts them). rig is [<revision>, <rig ID>] so
# that $eq finds either: a prefix match on the revision would also find a rig named <rig ID>-r…
SETUP_FIELDS = ("camera", "camera_set", "source", "vehicle", "rig")
# vector_index.metadata takes these from the clip key itself
KEY_FIELDS = ("clip_s3", "drive_prefix", "camera", "source")
# clip_etag: the version of the clip that its vector shows
META_FIELDS = [
    "caption",
    "caption_model",
    "clip_etag",
    "tag_model",
    "tag_schema_version",
    "camera_set",
    "vehicle",
    "rig",
    *tag_schema.index_fields(SCHEMA),
]
# The Search form's cameras: those of dataset_adapters.py ADAPTERS (a test keeps them equal), in rig order. A filter
# takes any CAMERA_RE name, so an own rig's camera filters too.
NCORE_CAMERAS = (
    "camera_front_wide_120fov",
    "camera_front_tele_30fov",
    "camera_front",
    "ring_front_center",
    "stereo_front_left",
    "stereo_front_right",
    "camera_front_left",
    "camera_front_right",
    "ring_front_left",
    "ring_front_right",
    "camera_left_front",
    "camera_right_front",
    "camera_left",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "ring_side_left",
    "ring_side_right",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "ring_rear_left",
    "ring_rear_right",
    "camera_rear_tele_30fov",
    "camera_back_left",
    "camera_back_right",
    "camera_back",
    "camera_left_back",
    "camera_right_back",
)
# Copies of stacks/layout.py _FIELDS (tests/test_search_tools.py compares them)
CAMERA_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
SOURCE_RE = re.compile(r"[a-z0-9][a-z0-9-]{1,31}")
VEHICLE_RE = re.compile(r"[a-z0-9][a-z0-9-]{1,62}")
RIG_RE = re.compile(r"[a-z0-9][a-z0-9-]{1,31}-r[0-9]{2}")
RIG_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]{1,31}")
# A filter's rig: either form (a revision of a long rig ID is longer than RIG_ID_RE takes)
RIG_FILTER_RE = re.compile(rf"{RIG_ID_RE.pattern}(?:-r[0-9]{{2}})?")
# S3 Vectors takes at most 100 filter constraints per query on an ENHANCED index; example_filter adds up to 2
FILTER_CONSTRAINTS_MAX = 98
# The shared drive record (stacks/layout.py "drive"; pai-pii=none)
DRIVE_RECORD = "catalog/drives/{}.json"


class MetadataDocs(dict):
    """load_metadata's {clip key: fields}. refused: the sidecars that the role may not read. clips: the listed clip
    keys, sorted (a sidecar can be there without its clip)"""

    refused: int = 0
    clips: list = []


# Beside <camera>.mp4: caption.py writes the captions, the tags Lambda the tags
SIDECARS = (".captions.json", ".tags.json")
# The role's tag condition refuses these (stacks/buckets.py lake_read_condition): a caption has its clip's class, so
# -c anonymise=true refuses an unredacted clip's caption
REFUSED = ("AccessDenied", "403")
_HERE = os.path.dirname(os.path.abspath(__file__))
_LAYOUT = []


def _layout():
    """stacks/layout.py by path, beside this file or in the checkout. It loads on first use, so the search runtime image
    needs none. No copy raises ImportError: no caption or tag reaches the index without its rule."""
    if not _LAYOUT:
        for path in (os.path.join(_HERE, "layout.py"), os.path.join(_HERE, "..", "..", "stacks", "layout.py")):
            if os.path.isfile(path):
                spec = importlib.util.spec_from_file_location("_pai_layout_clip_index", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _LAYOUT.append(mod)
                break
        else:
            raise ImportError("layout.py beside clip_index.py (pipeline/search/layout.py of PhysicalAiAutoSearch)")
    return _LAYOUT[0]


def load_metadata(s3, bucket: str, prefix: str = "clips/") -> dict:
    """Read each clip's sidecars and drive record -> {clip key: META_FIELDS}.

    A missing value is None, and the vector write leaves it out, so no earlier value stays in the index. Captions and
    tags go in only by the rule of stacks/layout.py. A sidecar names only its own clip: an entry of another name is
    skipped. A REFUSED read counts as missing, and any other error stops."""
    L = _layout()
    files: dict = {}
    cameras: dict = {}
    etags: dict = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            k = o["Key"]
            if CLIP_KEY.fullmatch(k):
                folder, name = k.rsplit("/", 1)
                cameras.setdefault(folder, set()).add(name[: -len(".mp4")])
                files.setdefault(k[: -len(".mp4")], set())
                etags[k] = (o.get("ETag") or "").strip('"') or None
                continue
            for suffix in SIDECARS:
                if k.endswith(suffix) and CLIP_KEY.fullmatch(k[: -len(suffix)] + ".mp4"):
                    files.setdefault(k[: -len(suffix)], set()).add(suffix)

    refused = []

    def get(key, count=True):
        try:
            d = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        except s3.exceptions.NoSuchKey:
            return {}
        except s3.exceptions.ClientError as e:
            if e.response.get("Error", {}).get("Code") not in REFUSED:
                raise
            if count:
                refused.append(key)
            return {}
        return d if isinstance(d, dict) else {}

    drives: dict = {}

    def drive(key):
        did = CLIP_KEY.fullmatch(key).group(2)
        if did not in drives:
            drives[did] = drive_setup(get(DRIVE_RECORD.format(did), count=False), did)
        return drives[did]

    docs = {}
    for stem, have in sorted(files.items()):
        folder, name = stem.rsplit("/", 1)[0], stem.rsplit("/", 1)[1] + ".mp4"
        caps = get(stem + ".captions.json") if ".captions.json" in have else {}
        tags = get(stem + ".tags.json") if ".tags.json" in have else {}
        d = docs.setdefault(f"{folder}/{name}", {f: None for f in META_FIELDS})
        d["clip_etag"] = etags.get(f"{folder}/{name}")
        d["camera_set"] = sorted(cameras.get(folder, ())) or None
        d.update(drive(f"{folder}/{name}"))
        caption = L.caption_text(caps, name)
        if caption is not None:
            d["caption"] = caption
            d["caption_model"] = caps.get("model") or None
        entry = (tags.get("clips") or {}).get(name) if isinstance(tags.get("clips"), dict) else None
        if L.tags_count(entry, caption is not None) and isinstance(entry.get("tags"), dict):
            d.update(tag_schema.index_values(SCHEMA, tag_schema.read(SCHEMA, entry["tags"])))
            d["tag_model"] = tags.get("model") or None
            d["tag_schema_version"] = tags.get("schema_version") or None
    out = MetadataDocs(docs)
    out.refused = len(refused)
    out.clips = sorted(etags)
    return out


def drive_setup(rec: dict, drive_id: str) -> dict:
    """A drive record's vehicle_id and the [<rig_id>-r<NN>, rig ID] of its first mount, None for another form"""
    ok = isinstance(rec, dict) and rec.get("drive_id") == drive_id
    vehicle = rec.get("vehicle_id") if ok else None
    mounts = rec.get("mounts") if ok and isinstance(rec.get("mounts"), list) else []
    m = mounts[0] if mounts and isinstance(mounts[0], dict) else {}
    rev = m.get("rig_rev")
    rig = f"{m.get('rig_id')}-r{rev:02d}" if isinstance(rev, int) and not isinstance(rev, bool) else None
    return {
        "vehicle": vehicle if isinstance(vehicle, str) and VEHICLE_RE.fullmatch(vehicle) else None,
        "rig": [rig, m["rig_id"]] if rig and RIG_RE.fullmatch(rig) else None,
    }


def key_setup(key: str) -> dict:
    """A clip key's own camera and source. ValueError for another form"""
    if not isinstance(key, str) or not CLIP_KEY.fullmatch(key):
        raise ValueError(f"not a clip key: {key!r}")
    return {"camera": key.rsplit("/", 1)[1][: -len(".mp4")], "source": key.split("/", 2)[1][len("source=") :]}


def _setup_value(k: str, v: str) -> str:
    if k in ("camera", "camera_set"):
        if not CAMERA_RE.fullmatch(v):
            raise ValueError(f"{k}: {v[:70]!r} is not a camera name (lower-case letters, digits, _ and -)")
    elif not {"source": SOURCE_RE, "vehicle": VEHICLE_RE, "rig": RIG_FILTER_RE}[k].fullmatch(v):
        form = {
            "source": "a source ID",
            "vehicle": "a vehicle ID",
            "rig": "a rig ID (any of its revisions) or a rig revision <rig_id>-r<NN>",
        }[k]
        raise ValueError(f"{k}: {v[:70]!r} is not {form}")
    return v


def setup_conditions(spec: str) -> dict:
    """A FILTER's setup parts {field: [[OR values of one part], …]}, the parts ANDed. ValueError for a bad value"""
    out: dict = {}
    for part in (p.strip() for p in (spec or "").split(",")):
        k, sep, v = part.partition("=")
        if k.strip() not in SETUP_FIELDS:
            continue
        if not sep:  # refused, not dropped: dropping it would search without the condition
            raise ValueError(f"bad filter '{part}' (expected field=value)")
        vals = [x.strip() for x in v.split("|") if x.strip()]
        if not vals:
            raise ValueError(f"bad filter '{part}' (no value)")
        out.setdefault(k.strip(), []).append([_setup_value(k.strip(), x) for x in vals])
    return out


def parse_filter(schema: dict, spec: str):
    """FILTER string -> the S3 Vectors QueryVectors filter over the setup fields and the tags, or None.

    Parts are ANDed, so camera_set=a,camera_set=b is a window with both cameras. rig takes a rig ID (any of its
    revisions) or a revision <rig_id>-r<NN> (exactly that one). ValueError for a bad field or value, or more than
    FILTER_CONSTRAINTS_MAX values"""
    tags, clauses = [], []
    for part in (p.strip() for p in (spec or "").split(",")):
        if part.partition("=")[0].strip() not in SETUP_FIELDS:
            tags.append(part)
    for k, parts in setup_conditions(spec).items():
        for vals in parts:
            if k in ("camera_set", "rig"):  # a list: $eq matches any element
                clauses.append(_any([{k: {"$eq": x}} for x in vals]))
            else:
                clauses.append({k: {"$in": vals}})
    try:
        t = tag_schema.parse_filter(schema, ",".join(tags))
    except ValueError as e:
        if "unknown filter field" not in str(e):
            raise
        # The tag parser names only the tag fields
        raise ValueError(f"{e}; setup fields: {list(SETUP_FIELDS)}") from None
    clauses += (t["$and"] if "$and" in t else [t]) if t else []
    out = None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}
    if constraints(out) > FILTER_CONSTRAINTS_MAX:
        raise ValueError(
            f"the filter compares {constraints(out)} values: the index takes at most {FILTER_CONSTRAINTS_MAX} in one "
            "search; name fewer values"
        )
    return out


def _any(filters: list) -> dict:
    """One filter that matches any of filters: itself for one, else $or"""
    return filters[0] if len(filters) == 1 else {"$or": filters}


def constraints(flt) -> int:
    """The S3 Vectors filter constraints: one per compared value (each $in or $nin element)"""
    if flt is None:
        return 0
    if isinstance(flt, list):
        return sum(constraints(x) for x in flt)
    if not isinstance(flt, dict):
        return 1
    n = 0
    for k, v in flt.items():
        if k in ("$and", "$or"):
            n += constraints(v)
        elif k in ("$in", "$nin"):
            n += len(v)
        elif isinstance(v, dict) and not k.startswith("$"):
            n += constraints(v)
        else:
            n += 1
    return n


# The order operators of an S3 Vectors filter (numbers only)
_ORDER = {"$gt": operator.gt, "$gte": operator.ge, "$lt": operator.lt, "$lte": operator.le}


def _kind(x):
    """The S3 Vectors type of a value: a bool is not a number (True == 1 in Python)"""
    return bool if isinstance(x, bool) else float if isinstance(x, (int, float)) else type(x)


def _same(a, b) -> bool:
    return _kind(a) is _kind(b) and a == b


def _holds(op: str, vals: list, arg) -> bool:
    """One operator on a key's values (a list's elements, else [the value]). It holds when one element does, and $ne /
    $nin when none does: S3 Vectors' $eq on an array "returns true if the input value matches any element in the
    array" (docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-metadata-filtering.html). A bad operand raises
    whatever the metadata"""
    if op in ("$eq", "$ne"):
        if _kind(arg) not in (str, float, bool):
            raise ValueError(f"{op} takes a string, a number or a boolean")
        hit = any(_same(x, arg) for x in vals)
        return hit if op == "$eq" else not hit
    if op in ("$in", "$nin"):
        if not isinstance(arg, list) or not arg:
            raise ValueError(f"{op} takes a non-empty list")
        hit = any(_same(x, y) for x in vals for y in arg)
        return hit if op == "$in" else not hit
    if op in _ORDER:
        if _kind(arg) is not float:
            raise ValueError(f"{op} takes a number")
        return any(_kind(x) is float and _ORDER[op](x, arg) for x in vals)
    raise ValueError(f"unknown filter operator {op}")


def matches(flt, md: dict) -> bool:
    """Does a vector's metadata md match flt? vector_index.filter_search needs it: S3 Vectors has no query without a
    query vector. A missing key matches no operator but $exists false (the narrow side: AWS does not say for $ne and
    $nin). An unknown operator, also $startsWith, raises ValueError on any data, so a filter is never dropped"""
    if not isinstance(flt, dict) or not flt:
        raise ValueError(f"not a filter: {str(flt)[:80]}")
    got = []
    for key, cond in flt.items():
        if key in ("$and", "$or"):
            if not isinstance(cond, list) or not cond:
                raise ValueError(f"{key} takes a non-empty list of filters")
            parts = [matches(f, md) for f in cond]
            got.append(all(parts) if key == "$and" else any(parts))
            continue
        if key.startswith("$"):
            raise ValueError(f"unknown filter operator {key}")
        cond = cond if isinstance(cond, dict) else {"$eq": cond}
        if not cond:
            raise ValueError(f"{key}: no operator")
        have, val = key in md, md.get(key)
        vals = val if isinstance(val, list) else [val]
        for op, arg in cond.items():
            if op == "$exists":
                if not isinstance(arg, bool):
                    raise ValueError("$exists takes true or false")
                got.append(have == arg)
            else:
                got.append(_holds(op, vals, arg) and have)
    return all(got)


HIT_FIELDS = ["clip_s3", "caption", "caption_model", "clip_prefix", *SETUP_FIELDS] + tag_schema.index_fields(SCHEMA)
COSMOS_ATTRIBUTION = "Built on NVIDIA Cosmos"


def needs_cosmos_attribution(embed_model_id: str | None, used_vectors: bool, hits: list) -> bool:
    """NVIDIA Open Model License 3.2: do the vectors or a caption come from a Cosmos model? An unknown caption model
    counts as one (the careful side)"""
    if used_vectors and (embed_model_id or "").startswith("nvidia/Cosmos-"):
        return True
    return any(
        h.get("caption") and (not h.get("caption_model") or str(h["caption_model"]).startswith("nvidia/Cosmos-"))
        for h in hits
    )


# A copy of the "clip" template of stacks/layout.py, as the search runtime image has none (tests/test_search_tools.py
# compares them). bin/search.sh and bin/lib/search_generate.py check the same form. Group 1 is the drive's folder,
# group 2 the drive ID. No named groups: the pipeline UI uses the pattern in JavaScript too.
CLIP_KEY = re.compile(
    r"(clips/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=([a-z0-9][a-z0-9-]{2,62})/)"
    r"window=[1-9][0-9]{0,3}s/clip=[0-9]{6}/[a-z0-9][a-z0-9_-]{0,63}\.mp4"
)
EXAMPLE_KEY = CLIP_KEY


def example_drive(key: str) -> str:
    """Example key -> its drive ID. A key of another form raises ValueError"""
    m = EXAMPLE_KEY.fullmatch(key or "") if isinstance(key, str) else None
    if not m:
        raise ValueError(
            "example must be a data lake clip key "
            f"clips/source=<s>/drive_id=<id>/window=4s/clip=<NNNNNN>/<camera>.mp4: {key!r}"
        )
    return m.group(2)


def _norm(hits) -> dict:
    """Normalise to 0-1 by the ratio to the maximum. Unlike min-max, the lowest candidate does not get the 0 of "not
    found", and a close pair (cos 0.30 and 0.29) is not stretched to 0.6 against 0"""
    if not hits:
        return {}
    hi = max(h["score"] for h in hits)
    if hi <= 0:
        return {h["id"]: 0.0 for h in hits}
    return {h["id"]: max(h["score"], 0.0) / hi for h in hits}


def fuse(vector_hits: list, keyword_hits: list, k: int) -> list:
    """The W_VECTOR / W_KEYWORD weighted sum of the scores, each normalised by _norm"""
    vn, kn = _norm(vector_hits), _norm(keyword_hits)
    vs = {h["id"]: h["score"] for h in vector_hits}
    ks = {h["id"]: h["score"] for h in keyword_hits}
    by_id = {h["id"]: h for h in keyword_hits}
    by_id.update({h["id"]: h for h in vector_hits})
    out = [
        dict(
            h,
            score=W_VECTOR * vn.get(i, 0.0) + W_KEYWORD * kn.get(i, 0.0),
            vector_score=vs.get(i),
            keyword_score=ks.get(i),
        )
        for i, h in by_id.items()
    ]
    return sorted(out, key=lambda h: h["score"], reverse=True)[:k]
