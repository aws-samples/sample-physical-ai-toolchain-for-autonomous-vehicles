"""The catalogue records of where a drive comes from, catalog/<type>/<id>.json of the data lake. Reads only: every
value from S3 comes back masked (docs/design/multi-sensor-ingest.md)."""

from __future__ import annotations

from pipeline_cli.core import mask, prefixes, repo
from pipeline_cli.lib.reader import Reader

TYPES = tuple(p.split("/")[1] for p in prefixes.CATALOG_RECORDS)
FIELDS = {
    "sources": ("pii", "drive_id_format", "metadata_policy", "private_places", "allowed_regions"),
    "licences": ("source", "licence_id", "url", "expires_days", "supersedes"),
    "vehicles": ("platform",),
    "rig-revisions": ("sensors",),
    "calibrations": ("rig_id", "rig_rev", "kind", "valid_from", "supersedes"),
    "mounts": ("vehicle_id", "rig_id", "rig_rev", "start", "end"),
    "drives": ("source", "status", "vehicle_id", "campaign", "date", "month"),
}
LIST_MAX = 200  # records read per type (one GetObject each)
RECORD_MAX = 64 * 1024  # RECORD_MAX_BYTES of scripts/drive_catalog.py


def template(t: str) -> str:
    """The key template of stacks/layout.py whose records sit in catalog/<t>/."""
    return next(n for n, x in repo.layout().TEMPLATES.items() if x.key.startswith(f"catalog/{t}/"))


def _value(v) -> str:
    if isinstance(v, (dict, list)):  # a dict gives its keys (a rig revision's sensor IDs)
        v = ",".join(map(str, v))
    return mask.one_line(v, 200)


def records(reader: Reader, types=TYPES) -> dict:
    """One row per record, and the types cut at LIST_MAX. A key that is no record of its folder is left out."""
    layout = repo.layout()
    rows, cut = [], []
    for t in types:
        ls = reader.list_prefix("lake", f"catalog/{t}/", delimiter=False)
        keys = [
            o["key"]
            for o in ls["objects"]
            if (layout.parse_key("datalake", o["key"]) or {}).get("template") == template(t)
        ]
        if ls["truncated"] or len(keys) > LIST_MAX:
            cut.append(t)
        for key in keys[:LIST_MAX]:
            reader.check_key("lake", key)
            doc = reader.read_json("lake", key, RECORD_MAX)
            row = {"type": t, "id": key.rsplit("/", 1)[1][: -len(".json")], "key": key}
            if not isinstance(doc, dict) or doc.get("_unreadable"):
                row["error"] = "gone since the listing" if doc is None else "not a JSON object of at most 64 KiB"
            else:
                row.update({f: _value(doc[f]) for f in FIELDS[t] if f in doc})
            rows.append(row)
    return {"rows": rows, "truncated": cut}
