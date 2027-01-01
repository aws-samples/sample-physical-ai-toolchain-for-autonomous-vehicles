"""`data coverage`: the ODD coverage of the clips in the live search index, from their tags (docs/datasets.md).
The unit is a window (one clip=<NNNNNN> folder, over its cameras). Its hours from window=<n>s are an upper bound. A
value holds when one camera's tags give it, so a field's values can sum to more windows than the field has."""

from __future__ import annotations

import functools
import json
import re

from pipeline_cli.core import aws as core_aws, mask, repo
from pipeline_cli.core.errors import BadKey, NotDeployed
from pipeline_cli.lib import sources as lib_sources
from pipeline_cli.lib.reader import Reader

STAGE = "search"  # the stage of the embed runs
AS_OF_READS = 5  # register records read, to skip a labelled index's run
ODD_BYTES_MAX = 16384
SETUP = ("source", "vehicle", "rig")
TAGS = "the clip tags of the search index, which a tag model writes from each clip's caption"
_AMOUNT = re.compile(r"(?P<n>[0-9]{1,6}(?:\.[0-9]{1,3})?)(?P<unit>h|m)|(?P<w>[0-9]{1,9}) windows?")
_ODD_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_EXAMPLE = "docs/examples/odd-urban-day.yaml"


@functools.cache
def vector_index():
    """The index listing and the clip key's rules, loaded once."""
    return repo.load("containers/search/vector_index.py", ("containers/search", "containers/search_tags"))


def fields_of(ts, schema: dict) -> list[dict]:
    """Each field that coverage counts, in the schema's groups, with the kinds and values of `data sources`."""
    out, seen = [], set()
    for group, names in [*(schema.get("groups") or {}).items(), ("other", ts.fields(schema))]:
        for k in names:
            got = lib_sources._values(ts, schema, k)
            if got is None or k in seen:
                continue
            seen.add(k)
            out.append({"group": group, "field": k, "kind": got[0], "values": [v for v in got[1] if v != "unknown"]})
    return out


def _setup(ci, k: str, vals, where: str) -> list:
    """A setup filter's values, checked with clip_index's forms. BadKey else."""
    rx = {"source": ci.SOURCE_RE, "vehicle": ci.VEHICLE_RE, "rig": ci.RIG_FILTER_RE}[k]
    form = {"source": "a source ID", "vehicle": "a vehicle ID", "rig": "a rig ID or a rig revision <rig_id>-r<NN>"}
    out = []
    for v in vals:
        if not (isinstance(v, str) and rx.fullmatch(v)):
            raise BadKey(f"{where}{k}: {str(v)[:70]!r} is not {form[k]}")
        out.append(v)
    return out


def _held_by(flt: dict, src: str, vehicle, rigs) -> bool:
    """Whether a window's setup matches a filter: AND between the fields, OR inside one."""
    return (
        (not flt.get("source") or src in flt["source"])
        and (not flt.get("vehicle") or vehicle in flt["vehicle"])
        and (not flt.get("rig") or bool(set(flt["rig"]) & set(rigs)))
    )


def _line(text: str, key: str) -> str:
    for n, raw in enumerate(text.splitlines(), 1):
        if raw.strip().startswith(f"{key}:"):
            return f"line {n}: "
    return ""


def read_odd(path: str, ts, schema: dict, ci=None) -> dict:
    """A target ODD file (the shape of _EXAMPLE) -> {name, file, match, require}. An amount is <n>h, <n>m or <n>
    windows, above 0. BadKey with the line for anything else, and for a field or value that coverage does not count."""
    ci = ci or vector_index().clip_index
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read(ODD_BYTES_MAX + 1)
    except (OSError, UnicodeDecodeError) as e:
        raise BadKey(f"{path}: {getattr(e, 'strerror', None) or e}") from None
    if len(text.encode("utf-8")) > ODD_BYTES_MAX:
        raise BadKey(f"{path}: larger than {ODD_BYTES_MAX} bytes")
    loader = repo.load("scripts/flywheel/mini_yaml.py")
    try:
        doc = loader.load(text)
    except Exception as e:  # noqa: BLE001  any failure to parse the file (a deep nest: RecursionError) is a refusal
        # Where only, not the parser's words: PyYAML quotes the bad line, and the file can be any .yaml under the home
        # folder (pai ui's ODD picker). The last line and column are the problem's
        at = re.findall(r"line (\d+)(?:, column (\d+))?", str(e))
        where = f" (line {at[-1][0]}{f', column {at[-1][1]}' if at[-1][1] else ''})" if at else ""
        raise BadKey(f"{path}: not YAML that this reader takes{where}") from None

    def bad(key: str, what: str):
        return BadKey(f"{path}: {_line(text, key)}{what}")

    if not isinstance(doc, dict):
        raise BadKey(f"{path}: not a mapping with odd: and require: (example: {_EXAMPLE})")
    for k in doc:
        if k not in ("odd", "require"):
            raise bad(str(k), f"{str(k)[:40]}: the file holds odd: (name, match) and require: only ({_EXAMPLE})")
    head = doc.get("odd")
    if not isinstance(head, dict) or not isinstance(head.get("name"), str) or not _ODD_NAME.fullmatch(head["name"]):
        raise bad("odd", "odd: a mapping with name: lower-case letters, digits and . _ - (at most 64)")
    for k in head:
        if k not in ("name", "match"):
            raise bad(str(k), f"odd: {str(k)[:40]}: odd takes name and match only")
    match = head.get("match") or {}
    if not isinstance(match, dict):
        raise bad("match", "match: a mapping of source, vehicle or rig to a value or a list of values")
    got_match = {}
    for k, vals in match.items():
        if k not in SETUP:
            raise bad("match", f"match: {str(k)[:40]}: match takes {', '.join(SETUP)}")
        if vals == [] or vals is None:  # an empty list would match every clip
            raise bad("match", f"match: {k}: a value or a list of at least one value")
        try:
            got_match[k] = _setup(ci, k, vals if isinstance(vals, list) else [vals], "match: ")
        except BadKey as e:
            raise bad("match", str(e)) from None
    req = doc.get("require")
    if not isinstance(req, dict) or not req:
        raise bad("require", "require: a mapping of tag field to {value: amount, ...}")
    counted = {f["field"]: f for f in fields_of(ts, schema)}
    out = []
    for field, wants in req.items():
        if field not in counted:
            raise bad(
                str(field),
                f"require: {str(field)[:60]}: not a field of the tag schema that coverage counts; fields: "
                + ", ".join(counted),
            )
        if not isinstance(wants, dict) or not wants:
            raise bad(field, f"require: {field}: a mapping of value to amount, {{value: 2h}}")
        for value, amount in wants.items():
            v = str(value).lower() if isinstance(value, bool) else str(value)
            if v not in counted[field]["values"]:
                raise bad(field, f"{field}: {v[:40]!r} is not a value of it; values: {counted[field]['values']}")
            m = _AMOUNT.fullmatch(amount.strip()) if isinstance(amount, str) else None
            if not m or float(m["n"] or m["w"]) <= 0:
                raise bad(field, f"{field}: {v}: {str(amount)[:40]!r} is not an amount: <n>h, <n>m or <n> windows")
            need = {"field": field, "value": v, "text": amount.strip()}
            if m["w"]:
                need["windows"] = int(m["w"])
            else:
                need["seconds"] = float(m["n"]) * (3600 if m["unit"] == "h" else 60)
            out.append(need)
    return {"name": head["name"], "file": path, "match": got_match, "require": out}


def _given(md: dict, f: dict, timeline: dict) -> list:
    k, kind, v = f["field"], f["kind"], md.get(f["field"])
    if kind == "enum":
        return [v]
    if kind == "multi":
        return v if isinstance(v, list) else []
    if kind == "bool":
        return [str(v).lower()] if isinstance(v, bool) else []
    if kind == "integer":
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and float(v).is_integer()
        return [str(int(v))] if ok else []
    # A relation: its kinds, and the kinds of its timeline entries
    got = list(v) if isinstance(v, list) else []
    return got + [e.get("kind") for e in timeline.get(k) or () if isinstance(e, dict)]


def _timeline(ts, md: dict) -> dict:
    raw = md.get(ts.TIMELINE)
    try:
        doc = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return {}
    return doc if isinstance(doc, dict) else {}


def _bits(fields: list) -> tuple[dict, list]:
    """({(field, value): bit}, [(lo, hi) of each field's bits]): a window holds its values as one int."""
    bit, spans, i = {}, [], 0
    for f in fields:
        lo = i
        for v in f["values"]:
            bit[(f["field"], v)] = i
            i += 1
        spans.append((lo, i))
    return bit, spans


def _held(m: int, lo: int, hi: int, kind: str) -> list:
    """The bits of one field that a window's int holds; a bool's true bit wins over its false bit."""
    sub, out = (m >> lo) & ((1 << (hi - lo)) - 1), []
    if kind == "bool" and sub & 1:
        return [lo]
    while sub:
        low = sub & -sub
        out.append(lo + low.bit_length() - 1)
        sub ^= low
    return out


def _cell(windows: int, seconds: float) -> dict:
    return {"windows": windows, "hours": round(seconds / 3600, 4)}


def _share(n: int, of: int):
    return round(n / of, 4) if of else None


def as_of(reader: Reader, notes: list) -> dict | None:
    """{run_id, ended} of the newest succeeded embed run of the live index, else None. One GET per status record, then
    at most AS_OF_READS register records."""
    try:
        rows = [r for r in reader.catalogue_runs(STAGE) if r.get("status") == "SUCCEEDED"]
    except Exception as e:  # noqa: BLE001  an AWS error: the counts stand, without the run
        if core_aws.code(e) is None:
            raise
        notes.append(f"the embed runs are not read ({core_aws.code(e)})")
        return None
    rows.sort(key=lambda r: str(r.get("finished") or ""), reverse=True)
    for r in rows[:AS_OF_READS]:
        reg = reader.run_register(STAGE, r["run_id"]) or {}
        record = reg.get("record")
        # A labelled index's embed records INDEX_VERSION, the live one's no params (bin/lake_machine.py embed)
        params = record.get("params") if isinstance(record, dict) else None
        if isinstance(record, dict) and not (isinstance(params, dict) and params.get("INDEX_VERSION")):
            return {"run_id": r["run_id"], "ended": r.get("finished")}
    return None


def coverage(
    reader: Reader, sources: tuple = (), vehicles: tuple = (), rigs: tuple = (), odd: str | None = None
) -> dict:
    """The coverage document of the live index, its clips kept by the setup filters. odd: a target ODD file, judged
    on the windows of its match."""
    notes: list = []
    ts, schema = lib_sources._tag_schema(notes)
    vi = vector_index()
    ci = vi.clip_index
    flt = {k: _setup(ci, k, v, "--") for k, v in zip(SETUP, (sources, vehicles, rigs)) if v}
    target = read_odd(odd, ts, schema, ci) if odd else None
    names = reader.contracts("search", ("vector-bucket-name", "vector-index-name"), "lake")
    bucket, index = names["vector-bucket-name"], names["vector-index-name"]
    if not (bucket and index):
        raise NotDeployed("PhysicalAiAutoSearch", reader.aws.src_region, ": the SSM contract names no vector index")
    fields = fields_of(ts, schema)
    bit, spans = _bits(fields)
    tag_keys = {*ts.index_fields(schema), "tag_model", "tag_schema_version"}
    # window folder -> [source, seconds, held values (an int of bits), tagged, vehicle, rig IDs and revisions]
    windows: dict = {}
    models: dict = {}
    versions: dict = {}
    listed = not_clips = 0
    # The metadata only, never the vectors. The embed job writes the tags there, so the counts are as of the last
    # `search embed` or the metadata sync of a later search
    for x in vi.listed(reader.aws.client("s3vectors", "lake"), bucket, index, meta=True):
        listed += 1
        key = x.get("key")
        if not (isinstance(key, str) and ci.CLIP_KEY.fullmatch(key)):
            not_clips += 1
            continue
        md = x.get("metadata") if isinstance(x.get("metadata"), dict) else {}
        parts = key.split("/")  # clips, source=<s>, drive_id=<id>, window=<n>s, clip=<NNNNNN>, <camera>.mp4
        src = parts[1][len("source=") :]
        vehicle = md.get("vehicle") if isinstance(md.get("vehicle"), str) else None
        rig = [r for r in md.get("rig") or () if isinstance(r, str)] if isinstance(md.get("rig"), list) else []
        if not _held_by(flt, src, vehicle, rig):
            continue
        w = windows.setdefault("/".join(parts[:5]), [src, int(parts[3][len("window=") : -1]), 0, False, None, set()])
        w[4] = w[4] or vehicle
        w[5].update(rig)
        if not tag_keys & md.keys():
            continue
        w[3] = True
        for k, into in (("tag_model", models), ("tag_schema_version", versions)):
            if md.get(k) is not None:
                name = mask.one_line(md[k], 120)
                into[name] = into.get(name, 0) + 1
        timeline = _timeline(ts, md)
        for f in fields:
            for v in _given(md, f, timeline):
                b = bit.get((f["field"], v)) if isinstance(v, str) else None
                if b is not None:
                    w[2] |= 1 << b
    if not_clips:
        notes.append(f"{not_clips} vectors of the index have no clip key: not counted")
    srcs = sorted({w[0] for w in windows.values()})
    rows = {s: [0, 0.0, 0, 0.0] for s in srcs}  # windows, their seconds, tagged windows, their seconds
    hits = [{} for _ in bit]  # bit -> {source: [windows, seconds]}
    unknown = [{} for _ in fields]  # field -> {source: [windows, seconds]}

    def add(by: dict, src: str, secs: int) -> None:
        c = by.setdefault(src, [0, 0.0])
        c[0] += 1
        c[1] += secs

    for src, secs, m, tagged, *_ in windows.values():
        r = rows[src]
        r[0] += 1
        r[1] += secs
        if not tagged:
            continue
        r[2] += 1
        r[3] += secs
        for i, f in enumerate(fields):
            got = _held(m, *spans[i], f["kind"])
            for b in got:
                add(hits[b], src, secs)
            if not got:
                add(unknown[i], src, secs)

    def total(by: dict) -> list:
        return [sum(c[0] for c in by.values()), sum(c[1] for c in by.values())]

    def setup_row(r: list) -> dict:
        return {**_cell(r[0], r[1]), "tagged_windows": r[2], "tagged_hours": _cell(r[2], r[3])["hours"]}

    every = [sum(r[i] for r in rows.values()) for i in range(4)]
    out_fields = []
    for i, f in enumerate(fields):
        lo, u = spans[i][0], unknown[i]
        out_fields.append(
            {
                "group": f["group"],
                "field": f["field"],
                "kind": f["kind"],
                "values": [
                    {
                        "value": v,
                        **_cell(*total(hits[lo + j])),
                        "sources": {s: _cell(*hits[lo + j].get(s, [0, 0.0])) for s in srcs},
                    }
                    for j, v in enumerate(f["values"])
                ],
                "unknown": {
                    **_cell(*total(u)),
                    "share": _share(total(u)[0], every[2]),
                    "sources": {
                        s: {**_cell(*u.get(s, [0, 0.0])), "share": _share(u.get(s, [0])[0], rows[s][2])} for s in srcs
                    },
                },
            }
        )
    return {
        "basis": {
            "tags": TAGS,
            "index": index,
            "as_of": as_of(reader, notes),
            "tag_models": dict(sorted(models.items())),
            "tag_schema_versions": dict(sorted(versions.items())),
        },
        "tag_schema": {
            "schema_version": schema["schema_version"],
            "schema_sha256": ts.digest(schema),
            "groups": list(schema.get("groups") or {}),
        },
        "filters": {k: list(flt.get(k, [])) for k in SETUP},
        "vectors": listed,
        "not_clips": not_clips,
        "sources": [{"source": s, **setup_row(rows[s])} for s in srcs],
        "total": setup_row(every),
        "fields": out_fields,
        "odd": _judge(target, windows, fields, bit, spans) if target else None,
        "notes": notes,
    }


def _judge(target: dict, windows: dict, fields: list, bit: dict, spans: list) -> dict:
    """A target ODD's requirements on the tagged windows of its match: met, or the gap in the requirement's unit."""
    kinds = {f["field"]: (f["kind"], spans[i]) for i, f in enumerate(fields)}
    judged = [w for w in windows.values() if _held_by(target["match"], w[0], w[4], w[5])]
    tagged = [w for w in judged if w[3]]
    reqs = []
    for need in target["require"]:
        kind, (lo, hi) = kinds[need["field"]]
        b = bit[(need["field"], need["value"])]
        held = [w for w in tagged if b in _held(w[2], lo, hi, kind)]
        n, secs = len(held), sum(w[1] for w in held)
        if "windows" in need:
            want, have, unit, amount = need["windows"], n, "windows", need["windows"]
        else:
            want, have, unit, amount = need["seconds"], secs, "hours", round(need["seconds"] / 3600, 4)
        met = have >= want
        short = 0 if met else (want - have if unit == "windows" else round((want - have) / 3600, 4))
        reqs.append(
            {
                "field": need["field"],
                "value": need["value"],
                "need": {"text": need["text"], "amount": amount, "unit": unit},
                "holds": _cell(n, secs),
                "met": met,
                "short": short,
            }
        )
    return {
        "name": target["name"],
        "file": target["file"],
        "match": target["match"],
        **_cell(len(judged), sum(w[1] for w in judged)),
        "tagged_windows": len(tagged),
        "tagged_hours": _cell(0, sum(w[1] for w in tagged))["hours"],
        "met": all(r["met"] for r in reqs),
        "requirements": reqs,
    }


# --- the terminal ----------------------------------------------------------------------------------------------------
def _dur(hours) -> str:
    """Hours as text: 2.5h, 12m, 8s, <1s or 0."""
    s = (hours or 0) * 3600
    if s >= 3600:
        return f"{hours:.1f}h"
    if s >= 60:
        return f"{s / 60:.0f}m"
    if s >= 0.5:
        return f"{s:.0f}s"
    return "<1s" if s else "0"  # a gap below half a second is still a gap


def _pct(share) -> str:
    return "-" if share is None else f"{share * 100:.0f}%"


def lines(doc: dict) -> list:
    b = doc["basis"]
    run = b["as_of"]
    when = (
        f"as of the embed run {run['run_id']} (ended {run['ended'] or 'unknown'})"
        if run
        else "as of the last search embed (no succeeded embed run of this index found)"
    )
    out = [f"basis: {b['tags']} ({b['index']}), {when}"]
    if b["tag_models"]:
        out.append("tag models: " + ", ".join(f"{m} ({n} clips)" for m, n in b["tag_models"].items()))
    if any(doc["filters"].values()):
        out.append("filters: " + _setup_text(doc["filters"]))
    srcs = [s["source"] for s in doc["sources"]]
    if srcs:
        out += _tables(doc, srcs)
    else:
        out.append("no clips in the index" + (" that match the filters" if any(doc["filters"].values()) else ""))
    return out + (_odd_lines(doc["odd"]) if doc["odd"] else []) + [f"note: {n}" for n in doc["notes"]]


def _setup_text(flt: dict) -> str:
    return ", ".join(f"{k}={'|'.join(v)}" for k, v in flt.items() if v)


def _tables(doc: dict, srcs: list) -> list:
    """The windows of each source, then each group's fields with the hours of each value and the unknown share."""
    w0 = max(12, *(len(s) + 2 for s in srcs))
    out = ["", f"{'source':<{w0}}{'windows':>10}{'hours':>10}{'tagged':>10}"]
    for s in [*doc["sources"], {"source": "total", **doc["total"]}]:
        out.append(f"{s['source']:<{w0}}{s['windows']:>10}{_dur(s['hours']):>10}{s['tagged_windows']:>10}")
    v0 = max([24] + [len(v["value"]) + 6 for f in doc["fields"] for v in f["values"]])
    ws = [max(8, len(s) + 2) for s in srcs] + [8]

    def row(label: str, cells: list) -> str:
        return f"{label:<{v0}}" + "".join(f"{c:>{w}}" for c, w in zip(cells, ws))

    group = None
    for f in doc["fields"]:
        if f["group"] != group:
            group = f["group"]
            out += ["", row(group, [*srcs, "total"])]
        out.append(f"  {f['field']}")
        for v in f["values"]:
            out.append(row(f"    {v['value']}", [_dur(v["sources"][s]["hours"]) for s in srcs] + [_dur(v["hours"])]))
        u = f["unknown"]
        out.append(row("    unknown (share)", [_pct(u["sources"][s]["share"]) for s in srcs] + [_pct(u["share"])]))
    return out


def _odd_lines(o: dict) -> list:
    on = _setup_text(o["match"]) or "every clip of the coverage"
    out = [
        "",
        f"target ODD {o['name']} ({o['file']}), judged on {on}: {o['tagged_windows']} tagged windows, "
        f"{_dur(o['tagged_hours'])}",
    ]
    rows = [(f"{r['field']}={r['value']}", r) for r in o["requirements"]]
    w0 = max(len(n) for n, _ in rows) + 4
    for name, r in rows:
        if r["need"]["unit"] == "windows":
            holds, gap = f"{r['holds']['windows']} windows", f"short by {r['short']} windows"
        else:
            holds, gap = _dur(r["holds"]["hours"]), f"short by {_dur(r['short'])}"
        out.append(f"  {name:<{w0}}need {r['need']['text']:<14}holds {holds:<14}{'met' if r['met'] else gap}")
    met = sum(r["met"] for r in o["requirements"])
    return [*out, f"  {met} of {len(o['requirements'])} requirements met"]
