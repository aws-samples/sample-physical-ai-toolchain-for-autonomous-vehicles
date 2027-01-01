"""tag_schema.py: the schema of the structured tags from captions (Stage 4 hybrid search).

tag_schema_v2.json plus the deployment's tag_extension.json is the one definition: both writers of <camera>.tags.json
and every reader derive from it. Standard library only (the Lambda, the GPU runners and the search runtime import it).
"""

import hashlib
import importlib.util
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_FILE = os.path.join(HERE, "tag_schema_v2.json")
EXTENSION_FILE = os.path.join(HERE, "tag_extension.json")  # written by the synth, "{}" without an extension
SETTING = "searchTagsExtension"  # [stages.search] tags_extension (stacks/config.py)
# The relations as one JSON text: S3 Vectors metadata holds no objects
TIMELINE = "tag_timeline"
EDGE_CASE = ("tag_edge_case", "tag_edge_case_kind", "tag_edge_case_reason")  # the kind and reason need the flag
TIMES = ("t_start_s", "t_end_s")
TIME_MAX_S = 3600.0
# S3 Vectors metadata keys per vector, and the clip index's own keys (clip_index.py; tests/test_search_tools.py counts)
INDEX_KEYS_MAX, CLIP_INDEX_KEYS = 50, 12
# Limits keep the prompt and the structured output bounded
EXT_BYTES_MAX = 16384
EXT_FIELDS_MAX = 8
EXT_FIELD_VALUES_MAX = 16
EXT_VALUES_MAX = 64  # in total, base and x_ fields
DESCRIPTION_MAX = 120
TEXT_MAX = 150
VALUE_RE = re.compile(r"[a-z][a-z0-9_]{0,39}")
X_FIELD_RE = re.compile(r"x_[a-z][a-z0-9_]{0,37}")
KINDS = {"enum": "enums", "multi": "multi", "bool": "booleans", "text": "text"}
# The fingerprint holds the version, not the prompt text: put a changed text in a new prompt_<version>.txt, so the
# next tags run tags each clip again
PROMPT_VERSION = "v4"
# The prompt's caption delimiters, in any case and spacing
_CAPTION_TAG = re.compile(r"<(\s*/?\s*)(caption)", re.IGNORECASE)
# ground() keeps a road-user kind only when the caption names it. A place or a sign ("bike lane") names no road user.
NAMED = {
    "cyclist": (
        re.compile(
            r"\b(?:cyclists?|bicyclists?|bicycles?|bikes?|bikers?|cycling|biking)\b(?!\s+(?:lanes?|paths?|racks?|parking|"
            r"stands?|routes?|box(?:es)?|signs?|symbols?|markings?|signals?|crossings?|stations?|docks?)\b)",
            re.IGNORECASE,
        ),
        "tag_has_cyclists",
    ),
}
# The kinds of tag_has_vulnerable_road_users (caption.py VULNERABLE, a test compares them)
VULNERABLE = frozenset({"pedestrian", "cyclist", "motorcycle", "road_worker", "scooter_or_other"})
# A denied mention ("no pedestrians or cyclists") names no kind. A clause ends at a new subject or a sub-clause, but a
# list after a denial stays one clause.
_DENIES = re.compile(r"\b(?:no|not|without|neither|nor|none|absence|absent|lacks?|lacking)\b|n't\b", re.IGNORECASE)
_CLAUSE = re.compile(
    r"[.;:!?\n]|\b(?:but|while|whereas|although|though|however|as|when|where|which|who|and\s+(?:a|an|the))\b"
    r"|,\s*(?:and|then|with|a|an|the)\b",
    re.IGNORECASE,
)


def load(path: str = SCHEMA_FILE, extension=None) -> dict:
    """The schema with the given extension, else with tag_extension.json ({} or no file: the base only)."""
    with open(path, encoding="utf-8") as f:
        schema = json.load(f)
    if extension is None and path == SCHEMA_FILE and os.path.isfile(EXTENSION_FILE):
        with open(EXTENSION_FILE, encoding="utf-8") as f:
            extension = json.load(f)
    return extend(schema, extension) if extension else schema


def digest(schema: dict) -> str:
    """SHA-256 of the canonical schema JSON. The tags files record it: a change re-tags."""
    return hashlib.sha256(
        json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _relations(schema: dict) -> dict:
    return schema.get("relations") or {}


def fields(schema: dict) -> list:
    return (
        list(schema["enums"])
        + list(schema["multi"])
        + list(schema["booleans"])
        + list(schema["integers"])
        + list(schema["text"])
        + list(_relations(schema))
    )


def index_fields(schema: dict) -> list:
    """The tag keys of a clip's vector: a relation only as its kinds, plus TIMELINE."""
    rel = _relations(schema)
    out = [k for k in fields(schema) if k not in rel or rel[k].get("index") == "kinds"]
    return out + ([TIMELINE] if rel else [])


def _lists(schema: dict) -> dict:
    """The index's list fields (multi, relation kinds) -> their values."""
    rel = _relations(schema)
    return {**schema["multi"], **{k: kinds(schema, k) for k in rel if rel[k].get("index") == "kinds"}}


def filterable(schema: dict) -> list:
    return list(schema["enums"]) + list(_lists(schema)) + list(schema["booleans"]) + list(schema["integers"])


def kinds(schema: dict, relation: str) -> list:
    """A relation's own kinds, else the values of its kinds_of fields without unknown."""
    r = _relations(schema)[relation]
    if "kinds" in r:
        return list(r["kinds"])
    out = []
    for f in r.get("kinds_of", []):
        vals = schema["enums"].get(f) or schema["multi"].get(f) or (kinds(schema, f) if f in _relations(schema) else [])
        out += [v for v in vals if v != "unknown" and v not in out]
    return out


def actors(schema: dict, relation: str) -> list:
    """The values of a relation's actor field plus unknown ([] without an actor)."""
    f = _relations(schema)[relation].get("actor")
    return [*schema["multi"].get(f, []), "unknown"] if f else []


def json_schema(schema: dict) -> dict:
    """The structured output schema. The API takes no size limits (validate() clips) and at most 16 unions per
    request, so only the relation times are anyOf. Every property is required: an optional one doubles the grammar."""
    props = {}
    for k, vals in schema["enums"].items():
        props[k] = {"type": "string", "enum": vals}
    for k, vals in schema["multi"].items():
        props[k] = {"type": "array", "items": {"type": "string", "enum": vals}}
    for k in schema["booleans"]:
        props[k] = {"type": "boolean"}
    for k in schema["integers"]:
        props[k] = {"type": "integer"}
    for k in schema["text"]:
        props[k] = {"type": "string"}
    for k in _relations(schema):
        item = {"kind": {"type": "string", "enum": kinds(schema, k)}}
        if actors(schema, k):
            item["actor"] = {"type": "string", "enum": actors(schema, k)}
        for t in TIMES:  # seconds from the window start, null when not placed
            item[t] = {"anyOf": [{"type": "number"}, {"type": "null"}]}
        props[k] = {
            "type": "array",
            "items": {"type": "object", "properties": item, "required": list(item), "additionalProperties": False},
        }
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _time(v, window_s):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        return None
    return round(min(float(v), float(window_s) if window_s else TIME_MAX_S), 2)


def _relation(schema: dict, k: str, items, window_s) -> list:
    """A relation's entries: normalised, without repeats, at most max, in time order."""
    allowed, who = set(kinds(schema, k)), set(actors(schema, k))
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or it.get("kind") not in allowed:
            continue
        e = {"kind": it["kind"]}
        if who:
            e["actor"] = it.get("actor") if it.get("actor") in who else "unknown"
        t0, t1 = (_time(it.get(t), window_s) for t in TIMES)
        if t0 is not None and t1 is not None and t1 < t0:
            t0 = t1 = None
        e.update(t_start_s=t0, t_end_s=t1)
        if e not in out:
            out.append(e)
    out = out[: int(_relations(schema)[k].get("max", 4))]
    return sorted(out, key=lambda e: (e["t_start_s"] is None, e["t_start_s"] or 0.0, e["kind"], e.get("actor", "")))


def validate(schema: dict, tags: dict, present_only: bool = False, window_s=None) -> dict:
    """Normalise the model output: drop unknown keys, default missing ones (present_only: leave them out).
    window_s caps the relation times."""
    if not isinstance(tags, dict):
        raise ValueError(f"tags must be an object, got {type(tags).__name__}")

    def has(k):
        return not present_only or k in tags

    out = {}
    for k, vals in schema["enums"].items():
        if has(k):
            v = tags.get(k)
            out[k] = v if v in vals else "unknown"
    for k, vals in schema["multi"].items():
        if has(k):
            v = tags.get(k) or []
            if isinstance(v, str):
                v = [v]
            elif isinstance(v, (bool, int, float)):  # not iterable
                v = []
            out[k] = sorted({x for x in v if isinstance(x, str) and x in vals})
    for k in schema["booleans"]:
        if has(k):
            v = tags.get(k)
            out[k] = v.strip().lower() == "true" if isinstance(v, str) else bool(v)
    for k, (lo, hi) in schema["integers"].items():
        if has(k):
            try:
                v = int(tags.get(k))
            except (TypeError, ValueError):
                v = (lo + hi) // 2
            out[k] = max(lo, min(hi, v))
    for k, n in schema["text"].items():
        if has(k):
            v = tags.get(k)
            out[k] = (v if isinstance(v, str) else "").strip()[:n]
    for k in _relations(schema):
        if has(k):
            out[k] = _relation(schema, k, tags.get(k), window_s)
    flag, kind, reason = EDGE_CASE
    if out.get(flag) is False:
        if kind in out:
            out[kind] = "unknown"
        if reason in out:
            out[reason] = ""
    return out


def read(schema: dict, tags: dict) -> dict:
    """A stored entry of any schema version in this schema's terms: its own fields only, plus the alias values of its
    v1 values where a field is missing or unknown."""
    out = validate(schema, tags, present_only=True)
    for src, by_value in (schema.get("aliases") or {}).items():
        for f, v in (by_value.get(out.get(src)) or {}).items():
            if out.get(f, "unknown") == "unknown" and v in schema["enums"].get(f, ()):
                out[f] = v
    return out


def names(caption: str, words) -> bool:
    """True if words match the caption outside a denying clause."""
    text = caption if isinstance(caption, str) else ""
    for m in words.finditer(text):
        start = max((c.end() for c in _CLAUSE.finditer(text, 0, m.start())), default=0)
        if not _DENIES.search(text, start, m.start()):
            return True
    return False


def ground(tags: dict, caption: str) -> tuple:
    """(tags, dropped kinds): drop each NAMED kind that the caption does not name, with its flag.
    Both writers apply it before they store the tags."""
    out, dropped = dict(tags), []
    for kind, (words, flag) in NAMED.items():
        held = (
            out.get(flag) is True
            or any(kind in (out.get(f) or ()) for f in ("tag_road_users", "tag_critical_objects"))
            or any(e.get("actor") == kind for e in out.get("tag_interactions") or ())
        )
        if not held or names(caption, words):
            continue
        dropped.append(kind)
        for f in ("tag_road_users", "tag_critical_objects"):
            if f in out:
                out[f] = [v for v in out[f] if v != kind]
        if "tag_interactions" in out:
            gone = {e.get("kind") for e in out["tag_interactions"] if e.get("actor") == kind}
            out["tag_interactions"] = [e for e in out["tag_interactions"] if e.get("actor") != kind]
            # events of those kinds go too, unless another interaction keeps the kind
            gone -= {e.get("kind") for e in out["tag_interactions"]}
            if gone and "tag_events" in out:
                out["tag_events"] = [e for e in out["tag_events"] if e.get("kind") not in gone]
        if flag in out:
            out[flag] = False
    if dropped and out.get("tag_has_vulnerable_road_users") is True:
        users = {*(out.get("tag_road_users") or ()), *(out.get("tag_critical_objects") or ())}
        users |= {e.get("actor") for e in out.get("tag_interactions") or ()}
        out["tag_has_vulnerable_road_users"] = bool(users & VULNERABLE) or out.get("tag_has_pedestrians") is True
    return out, dropped


def index_values(schema: dict, tags: dict) -> dict:
    """A clip's tags (read()) -> its vector's tag keys: relations go into TIMELINE, an "index": "kinds" relation
    also as its kinds."""
    rel = _relations(schema)
    out, timeline = {}, {}
    for k, v in tags.items():
        if k not in rel:
            out[k] = v
            continue
        if v:  # leave out unplaced times
            timeline[k] = [{f: x for f, x in e.items() if x is not None} for e in v]
        if rel[k].get("index") == "kinds":
            out[k] = sorted({e["kind"] for e in v})
    if rel:
        out[TIMELINE] = json.dumps(timeline, sort_keys=True, separators=(",", ":")) if timeline else None
    return out


def kind_of(schema: dict, field: str):
    sections = (
        ("enums", "enum"),
        ("multi", "multi"),
        ("booleans", "bool"),
        ("integers", "integer"),
        ("text", "text"),
        ("relations", "relation"),
    )
    return next((kind for sec, kind in sections if field in (schema.get(sec) or ())), None)


def groups_of(schema: dict, tags: dict) -> list:
    """A tags entry (read()) as [(group, [(field, kind, value)])] in schema order. Ungrouped fields go under other,
    x_ fields last under extension."""
    groups = {g: list(fs) for g, fs in (schema.get("groups") or {}).items() if g != "extension"}
    placed = {f for fs in groups.values() for f in fs}
    groups["other"] = [f for f in fields(schema) if f not in placed and not X_FIELD_RE.fullmatch(f)]
    groups["extension"] = [f for f in fields(schema) if X_FIELD_RE.fullmatch(f)]
    out = []
    for g, fs in groups.items():
        rows = [(f, kind_of(schema, f), tags[f]) for f in fs if f in tags]
        if rows:
            out.append((g, rows))
    return out


def _description(where: str, v) -> str:
    """A one-line prompt description. No < > { }: they are the prompt's delimiters and placeholders."""
    if not isinstance(v, str) or not v.strip() or len(v.strip()) > DESCRIPTION_MAX or re.search(r"[\x00-\x1f<>{}]", v):
        raise ValueError(f"{where}: a description of 1-{DESCRIPTION_MAX} characters on one line, without < > {{ }}")
    return v.strip()


def _new_values(where: str, vals, have) -> list:
    if not isinstance(vals, dict) or not vals:
        raise ValueError(f"{where}: give the values as a mapping of value: description")
    out = []
    for name, text in vals.items():
        if not isinstance(name, str) or not VALUE_RE.fullmatch(name) or name == "unknown":
            raise ValueError(
                f"{where}: value {str(name)[:40]!r}: lower-case letters, digits and _, a letter first, at "
                "most 40 (unknown is there already)"
            )
        if name in have:
            raise ValueError(f"{where}: {name} is there already (an extension only adds)")
        out.append((name, _description(f"{where}={name}", text)))
    return out


def extend(base: dict, ext: dict) -> dict:
    """The base schema plus an extension {"values": {field: {value: description}}, "fields": {x_<name>: {kind,
    description, values | max}}}. Additive only: enums keep unknown last. ValueError on the first problem."""
    if not isinstance(ext, dict):
        raise ValueError("the tag extension must be a mapping with values and fields")
    if len(json.dumps(ext, ensure_ascii=False).encode("utf-8")) > EXT_BYTES_MAX:
        raise ValueError(f"the tag extension is larger than {EXT_BYTES_MAX} bytes")
    extra = sorted(str(k) for k in set(ext) - {"values", "fields"})
    if extra:
        raise ValueError(f"the tag extension holds values and fields only, not {extra}")
    out = json.loads(json.dumps(base))
    described = out.setdefault("described", {})
    added = 0
    values = ext.get("values") or {}
    if not isinstance(values, dict):
        raise ValueError("values: a mapping of base field: {value: description}")
    for f, vals in values.items():
        sec = "enums" if f in out["enums"] else "multi" if f in out["multi"] else None
        if sec is None:
            raise ValueError(
                f"values: {str(f)[:60]!r} is not an enum or multi field of the base schema (a new field "
                "goes under fields, with an x_ name)"
            )
        have = out[sec][f]
        for name, text in _new_values(f"values: {f}", vals, have):
            have.insert(len(have) - (have[-1:] == ["unknown"]), name)
            described[f"{f}={name}"] = text
            added += 1
    new = ext.get("fields") or {}
    if not isinstance(new, dict) or len(new) > EXT_FIELDS_MAX:
        raise ValueError(f"fields: a mapping of at most {EXT_FIELDS_MAX} new fields")
    for f, spec in new.items():
        if not isinstance(f, str) or not X_FIELD_RE.fullmatch(f):
            raise ValueError(
                f"fields: {str(f)[:60]!r}: a new field's name is x_ and lower-case letters, digits and _, at most 40"
            )
        if (
            not isinstance(spec, dict)
            or spec.get("kind") not in KINDS
            or set(spec) - {"kind", "description", "values", "max"}
        ):
            raise ValueError(
                f"fields: {f}: kind (enum, multi, bool or text), description, and values (enum, multi) or max (text)"
            )
        kind = spec["kind"]
        described[f] = _description(f"fields: {f}", spec.get("description"))
        if kind in ("enum", "multi"):
            vals = _new_values(f"fields: {f}", spec.get("values"), [])
            if len(vals) > EXT_FIELD_VALUES_MAX:
                raise ValueError(f"fields: {f}: at most {EXT_FIELD_VALUES_MAX} values")
            out[KINDS[kind]][f] = [n for n, _ in vals] + (["unknown"] if kind == "enum" else [])
            for name, text in vals:
                described[f"{f}={name}"] = text
            added += len(vals)
        elif kind == "bool":
            out["booleans"].append(f)
        else:
            n = spec.get("max", TEXT_MAX)
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= TEXT_MAX:
                raise ValueError(f"fields: {f}: max is 1-{TEXT_MAX} characters (short text only)")
            out["text"][f] = n
        out.setdefault("groups", {}).setdefault("extension", []).append(f)
    if added > EXT_VALUES_MAX:
        raise ValueError(f"the tag extension adds {added} values: at most {EXT_VALUES_MAX}")
    keys = len(index_fields(out)) + CLIP_INDEX_KEYS
    if keys > INDEX_KEYS_MAX:
        raise ValueError(f"the tag extension gives {keys} metadata keys per vector: S3 Vectors takes {INDEX_KEYS_MAX}")
    return out


def extension_prompt(schema: dict) -> str:
    lines = []
    for key, text in (schema.get("described") or {}).items():
        f, _, v = key.partition("=")
        if v:
            lines.append(f"- {f} = {v}: {text}")
        else:
            kind = next(k for k, sec in KINDS.items() if f in schema[sec])
            lines.append(f"- {f} ({kind}): {text}")
    return "Fields and values of this deployment (use them as the others):\n" + "\n".join(lines) + "\n" if lines else ""


def prompt(schema: dict) -> str:
    """The prompt with the extension lines, filled before the caption so caption text is never searched for a
    placeholder. {caption_text} stays for with_caption()."""
    with open(os.path.join(HERE, f"prompt_{PROMPT_VERSION}.txt"), encoding="utf-8") as f:
        return f.read().replace("{extension}", extension_prompt(schema))


def with_caption(text: str, caption: str) -> str:
    """prompt() text with the caption. A caption is untrusted model output: it must not open or close the delimiter
    tag."""
    return text.replace("{caption_text}", _CAPTION_TAG.sub(r"<\1 \2", caption))


def fingerprint(caption: str, prompt_version: str, schema_version: str, schema_sha256: str, model: str) -> str:
    """The SHA-256 of a clip's tags entry (schema_sha256: digest()). A change of any input re-tags the clip."""
    h = hashlib.sha256()
    for part in (caption, prompt_version, schema_version, schema_sha256, model):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def tags_file(
    schema: dict,
    schema_sha256: str,
    prompt_version: str,
    model: str,
    source: str,
    source_etag,
    clips: dict,
    errors: dict,
    **extra,
) -> dict:
    """<camera>.tags.json: clips {name: {fingerprint, tags, extracted_at}}, errors {name: error} and the inputs.
    containers/search/clip_index.py reads clips, model and schema_version."""
    return {
        "schema_version": schema["schema_version"],
        "schema_sha256": schema_sha256,
        "prompt_version": prompt_version,
        "model": model,
        **extra,
        "source": source,
        "source_etag": source_etag,
        "clips": dict(sorted(clips.items())),
        "errors": dict(sorted(errors.items())),
    }


def read_extension(path: str) -> dict:
    """An extension file -> its mapping: JSON by a .json name, else YAML through scripts/flywheel/mini_yaml.py (it
    reads flow mappings). ValueError when unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read(EXT_BYTES_MAX + 1)
    except OSError as e:
        raise ValueError(f"tag extension {path}: {e.strerror or e}") from None
    if len(text.encode("utf-8")) > EXT_BYTES_MAX:
        raise ValueError(f"tag extension {path}: larger than {EXT_BYTES_MAX} bytes")
    try:
        if str(path).endswith(".json"):
            doc = json.loads(text)
        else:
            mini = os.path.join(HERE, "..", "..", "scripts", "flywheel", "mini_yaml.py")
            spec = importlib.util.spec_from_file_location("_pai_tags_mini_yaml", mini)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            doc = mod.load(text)
    except ValueError as e:
        raise ValueError(f"tag extension {path}: {e}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"tag extension {path}: not a mapping with values and fields")
    return doc


def configured(settings: dict, root: str):
    """The extension at SETTING (a path relative to the checkout root), checked against the base schema.
    None without one, ValueError when it is bad."""
    value = (settings or {}).get(SETTING)
    if not value:
        return None
    p = os.path.expanduser(str(value))
    ext = read_extension(p if os.path.isabs(p) else os.path.join(str(root), p))
    extend(load(extension={}), ext)
    return ext


def parse_filter(schema: dict, spec: str):
    """FILTER "field=v1|v2,field2=v3" (OR in a field, AND between) -> a QueryVectors filter, or None.

    The schema checks every field and value, so no arbitrary filter goes in. $eq on a list matches any element.
    """
    clauses = []
    lists = _lists(schema)
    for part in (p.strip() for p in (spec or "").split(",")):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"bad filter '{part}' (expected field=value)")
        k, v = (x.strip() for x in part.split("=", 1))
        if not k.startswith(("tag_", "x_")):
            k = f"tag_{k}"
        vals = [x.strip() for x in v.split("|") if x.strip()]
        if not vals:
            raise ValueError(f"bad filter '{part}' (no value)")
        if k in schema["enums"] or k in lists:
            allowed = schema["enums"].get(k) or lists[k]
            bad = [x for x in vals if x not in allowed]
            if bad:
                raise ValueError(f"{k}: unknown value(s) {bad}; allowed: {allowed}")
            if k in lists:
                clauses.append({"$or": [{k: {"$eq": x}} for x in vals]} if len(vals) > 1 else {k: {"$eq": vals[0]}})
            else:
                clauses.append({k: {"$in": vals}})
        elif k in schema["booleans"]:
            if len(vals) != 1 or vals[0].lower() not in ("true", "false"):
                raise ValueError(f"{k}: expected true or false")
            clauses.append({k: {"$eq": vals[0].lower() == "true"}})
        elif k in schema["integers"]:
            # "5", "5-10", "7-" (at least) or "-3" (at most)
            lo, sep, hi = vals[0].partition("-")
            try:
                if not sep:
                    rng = {"$gte": int(lo), "$lte": int(lo)}
                else:
                    rng = {}
                    if lo:
                        rng["$gte"] = int(lo)
                    if hi:
                        rng["$lte"] = int(hi)
            except ValueError:
                raise ValueError(f"{k}: expected N, N-M, N- or -M") from None
            if len(vals) != 1 or not rng:
                raise ValueError(f"{k}: expected N, N-M, N- or -M")
            clauses.append({k: rng})
        else:
            raise ValueError(f"unknown filter field '{k}'; allowed: {filterable(schema)}")
    return None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}
