#!/usr/bin/env python3
"""The reviewed failure set of a Policy for a trainer of your own, and its reader (open_version(), check_steps()).
Standard library, Python 3.10+. A reader of schema 1 ignores unknown fields: an added optional field keeps schema 1, a
change of a field that it reads raises it to 2 (docs/design/byo-models.md D3-D5).
"""

from __future__ import annotations

import hashlib
import json
import re

SCHEMA = "policy-failures/1"
KIND = "policy-failures"
V = 1  # version.json
STEP_FILES = ("steps.jsonl", "ego.jsonl", "logged.jsonl", "calibration.json")
SUMS = "SHA256SUMS"  # a row pins its rollout's steps by this file's sha256: the version copies no frame
DONE = "COMPLETE"
REVOKED = "REVOKED"
ROW_KEYS = (
    "schema",
    "scene",
    "scenario",
    "nurec_run",
    "start_us",
    "scene_source",
    "drive_ids",
    "clip_ids",
    "sources",
    "pii",
    "split",
    "driver",
    "failure",
    "review",
    "steps",
    "harness",
)
FAILURE_KEYS = (
    "launch",
    "rollout",
    "repeat",
    "metrics",
    "groups",
    "classes",
    "context",
    "times",
    "at_s",
    "video_s",
    "video",
)
HARNESS_KEYS = ("pins_sha256", "scripts_sha256", "metric_contract")
SHA256 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9@=._-]{1,160}")  # an AlpaSim clipgt_id or rollout_id (rollout_facts.py ID_RE)
_VIDEO = re.compile(
    r"s3://(?P<bucket>[a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(?P<folder>runs/stage=alpasim/[^ ]+?/)"
    r"videos/(?P<clip>[^/]+)/(?P<rid>[^/]+)/"
)
_FOLDER = re.compile(rf"(?:^|/)datasets/{KIND}/dataset=(?P<name>[^/]+)/version=(?P<version>v[0-9]{{3}})/$")
MAX_ROWS = 20_000
MAX_MANIFEST = 64 << 20
MAX_SUMS = 16 << 20


class Refused(ValueError):
    """A row, a version or a file that breaks the format. The text is one line."""


def failure_steps(failure: dict) -> tuple | None:
    """(bucket, run folder, clipgt_id, rollout_id) of a failure's rollout, from its video key, else None."""
    m = _VIDEO.fullmatch(str(failure.get("video") or ""))
    if not m or not (_ID.fullmatch(m["clip"]) and _ID.fullmatch(m["rid"])) or {m["clip"], m["rid"]} & {".", ".."}:
        return None
    return m["bucket"], m["folder"], m["clip"], m["rid"]


def steps_prefix(folder: str, clip: str, rid: str) -> str:
    return f"{folder}steps/{clip}/{rid}/"


def row(scene: dict, failure: dict, *, facts: dict, review: dict, steps: dict, launch: dict) -> dict:
    """One manifest row of a failure of failures.json. facts: cycle.py _facts. steps: the launch's steps/index.json."""
    return check_row(
        {
            "schema": SCHEMA,
            "scene": scene["key"],
            "scenario": failure.get("scenario"),
            "nurec_run": launch.get("nurec_run"),
            "start_us": launch.get("start_us"),
            "scene_source": launch.get("scene_source"),
            **{k: facts[k] for k in ("drive_ids", "clip_ids", "sources", "pii", "split")},
            "driver": launch["driver"],
            "failure": {k: failure[k] for k in FAILURE_KEYS if k in failure},
            "review": {
                "run": review["run"],
                "kept": True,
                "note": review.get("note"),
                **({"label": review["label"]} if review.get("label") else {}),
            },
            "steps": {
                "prefix": steps["prefix"],
                "files": [*STEP_FILES, "frames/", SUMS],
                "sums_sha256": steps["sums_sha256"],
                "steps": steps["steps"],
                "frames": steps["frames"],
            },
            "harness": {k: launch.get("harness", {}).get(k) for k in HARNESS_KEYS},
        }
    )


def check_row(r) -> dict:
    """The checked row: the same dict, with any key that schema 1 does not know."""
    if not isinstance(r, dict) or r.get("schema") != SCHEMA:
        raise Refused(f"not a row of {SCHEMA}")
    missing = [k for k in ROW_KEYS if k not in r]
    if missing:
        raise Refused(f"a row without {', '.join(missing)}")
    st = r["steps"] if isinstance(r["steps"], dict) else {}
    prefix = str(st.get("prefix") or "")
    m = re.fullmatch(r"runs/stage=alpasim/[^ ]+?/steps/([^/]+)/([^/]+)/", prefix)
    # no . or .. segment: a get() over a local copy joins the key to a path
    if not m or not (_ID.fullmatch(m[1]) and _ID.fullmatch(m[2])) or {".", ".."} & set(prefix.split("/")):
        raise Refused("a row whose steps prefix is not runs/stage=alpasim/…/steps/<clipgt_id>/<rollout_id>/")
    if not SHA256.fullmatch(str(st.get("sums_sha256") or "")):
        raise Refused("a row without the sha256 of its SHA256SUMS")
    if not isinstance(r["failure"], dict) or not isinstance(r["failure"].get("metrics"), dict):
        raise Refused("a row without its failure's metrics")
    if not isinstance(r["drive_ids"], list) or not isinstance(r["review"], dict) or r["review"].get("kept") is not True:
        raise Refused("a row without its drives or the review that kept it")
    return r


def _json(get, key: str, limit: int, what: str):
    b = get(key)
    if b is None:
        raise Refused(f"no {what} at {key}")
    if len(b) > limit:
        raise Refused(f"{what} larger than {limit} bytes")
    try:
        return json.loads(b.decode("utf-8")), b
    except (UnicodeDecodeError, ValueError):
        raise Refused(f"{what} is not JSON") from None


def open_version(get, prefix: str, expect_sha256: str | None = None) -> dict:
    """A version folder, by the rules of every loader. get(key): the bytes or None, from a local copy or the trainer's
    own S3 client. expect_sha256: the manifest sha256 of DATASET_REF (docs/design/s3-layout.md)."""
    prefix = prefix if prefix.endswith("/") else prefix + "/"
    done = get(prefix + DONE)
    if done is None:
        raise Refused(f"no {DONE} in {prefix}: the export did not end")
    if get(prefix + REVOKED) is not None:
        raise Refused(f"{prefix}: revoked ({REVOKED}): no reader opens it")
    version, _ = _json(get, prefix + "version.json", 1 << 20, "version.json")
    if not isinstance(version, dict) or version.get("kind") != KIND or version.get("schema") != SCHEMA:
        raise Refused(f"{prefix}: not a version of {KIND} {SCHEMA}")
    named = _FOLDER.search(prefix)
    if named and (version.get("dataset"), version.get("version")) != (named["name"], named["version"]):
        raise Refused(f"{prefix}: version.json is not that of the dataset {named['name']} {named['version']}")
    manifest = get(prefix + "manifest.jsonl")
    if manifest is None or len(manifest) > MAX_MANIFEST:
        raise Refused(f"{prefix}: no manifest.jsonl, or one larger than {MAX_MANIFEST} bytes")
    sha = hashlib.sha256(manifest).hexdigest()
    if done.decode("ascii", "replace").strip() != sha or version.get("manifest_sha256") != sha:
        raise Refused(f"{prefix}: manifest.jsonl is not the one that {DONE} and version.json name")
    if expect_sha256 is not None and sha != expect_sha256:
        raise Refused(f"{prefix}: manifest.jsonl is not the one of the reference (sha256 {sha[:12]})")
    criteria, cb = _json(get, prefix + "criteria.json", 1 << 20, "criteria.json")
    if version.get("criteria_sha256") != hashlib.sha256(cb).hexdigest():
        raise Refused(f"{prefix}: criteria.json is not the one that version.json names")
    try:  # rows end in "\n" only: a value can hold U+2028 or U+0085, which splitlines() also cuts at
        lines = manifest.decode("utf-8").removesuffix("\n").split("\n")
    except UnicodeDecodeError:
        raise Refused(f"{prefix}: manifest.jsonl is not UTF-8") from None
    if len(lines) > MAX_ROWS:
        raise Refused(f"{prefix}: more than {MAX_ROWS} rows")
    rows = []
    for n, line in enumerate(lines, 1):
        try:
            rows.append(check_row(json.loads(line)))
        except ValueError as e:
            raise Refused(f"{prefix}manifest.jsonl line {n}: {e}") from None
    return {"version": version, "criteria": criteria, "rows": rows}


def check_steps(get, r: dict) -> dict:
    """{file: sha256} that a row's SHA256SUMS pins, once its sha256 matches. Another one: the run folder changed or
    expired."""
    key = r["steps"]["prefix"] + SUMS
    b = get(key)
    if b is None or len(b) > MAX_SUMS:
        raise Refused(f"no {SUMS} at {key} (the run folder expired?)")
    if hashlib.sha256(b).hexdigest() != r["steps"]["sums_sha256"]:
        raise Refused(f"{key} is not the one that the row names")
    try:
        text = b.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused(f"{key}: not UTF-8") from None
    out = {}
    for line in text.splitlines():
        h, sep, name = line.partition("  ")
        if not sep or not SHA256.fullmatch(h) or name.startswith("/") or ".." in name.split("/"):
            raise Refused(f"{key}: a line that is not '<sha256>  <relative path>'")
        out[name] = h
    return out


def lines(rows: list, refused: list, version: str) -> list:
    """The plan's lines. They name the sources: the owner checks an imported dataset's licence before a trainer gets
    it."""
    scenes: dict = {}
    for r in rows:
        scenes[r["scene"]] = scenes.get(r["scene"], 0) + 1
    out = [f"{KIND} {version}: {len(rows)} row(s) of {len(scenes)} kept scene(s); schema {SCHEMA}"]
    out += [f"  {s}: {n} failure(s) with steps" for s, n in sorted(scenes.items())]
    out += [f"  refused {x['scene']}{' ' + x['launch'] if x.get('launch') else ''}: {x['why']}" for x in refused]
    out.append(f"  sources {', '.join(sorted({s for r in rows for s in r['sources']})) or '-'}")
    out.append(f"  pii {', '.join(sorted({r['pii'] for r in rows})) or '-'}")
    return out
