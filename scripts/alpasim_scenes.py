#!/usr/bin/env python3
"""alpasim_scenes.py — Stage 7 and 8: the NVIDIA scenes of an AlpaSim run, pinned by artifact UUID and checked by
sha256 (standard library only; the host's python3 -I on the GPU instance).

scripts/run_alpasim.sh and scripts/run_alpagym.sh fetch it from code/scripts/. The facts of the pinned AlpaSim that it
relies on (data/scenes/scene_suites/README.md and the wizard's scenes/sceneset.py at ALPASIM_REF):

- A row of clip_catalog.csv is one artifact (uuid, clip_id, nre_version_string, path, last_modified,
  artifact_repository, hf_revision). A suite row (clip_id, uuid, event_t0_us) pins that artifact; scenes.clip_ids=[...]
  takes the most recently modified artifact of each clip ID. The facts that this file prints keep the key scene_id
  for the clip_id.
- The wizard keeps one file per artifact, <scene_cache>/all-usdzs/<uuid>.usdz, links the scenes of a run from
  <scene_cache>/<sceneset_path>/<uuid>.usdz and writes the resolved config to <log_dir>/wizard-config.yaml. It never
  downloads a file again that exists, and NVIDIA replaced artifacts of the 26.01 and 26.04 revisions in place on
  Hugging Face: a shared, persistent cache can hold old bytes under the same UUID.

  python3 -I alpasim_scenes.py pair <clip_catalog.csv> <clip_id> <uuid>
    exit 0 = the catalogue has that artifact (prints its nre_version_string and hf_revision) / 1 = it does not
  python3 -I alpasim_scenes.py init <manifest.json>
    before a download into the shared scene cache: if the manifest does not exist, write it with no entries and the
    names of the files that all-usdzs/ next to it holds already (cached before the manifest, so never checked)
  python3 -I alpasim_scenes.py scenes <wizard-config.yaml> [--manifest <file>]
    one tab-separated line per scene of the run: state, uuid, scene_id, input URI, sha256, the manifest's sha256 (or
    -), and the catalogue facts as one JSON line (the run_record input form of scripts/lineage/run_manifest.sh).
    exit 0 = done / 1 = a scene file, the config or the manifest is unreadable / 3 = files removed: download them
    again (the wizard dry run), then run it once more

States: ok (the manifest's sha256), new (no entry, and not cached before the manifest: written now), mismatch
(another sha256 than the manifest's: removed), replaced (a removed mismatch, downloaded again: the entry now holds the
new bytes), unverified (no entry, and cached before the manifest: removed once, as AlpaSim's README advises for a cache
from before the in-place replacement), unchecked (no --manifest: a cache on this instance). A preparation that stops
at its timeout keeps its downloads: the wizard moves only a whole file into place, so the next run takes them as new.
The manifest finds an accident: a partial file or old bytes.

Design: docs/design/safety-evidence.md D1. Usage: docs/nurec-alpasim-extras.md §4.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

# AlpaSim's HUGGINGFACE_REPO (src/wizard/alpasim_wizard/scenes/csv_utils.py at ALPASIM_REF)
HF_REPO = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
MANIFEST_SCHEMA = "physical-ai/alpasim-scene-cache"
MANIFEST_VERSION = 1
CHUNK = 8 << 20


def read_catalogue(paths: list[str]) -> dict[str, dict]:
    """uuid -> its clip_catalog.csv row (every column as text, and scene_id = clip_id), over one or more catalogue
    files."""
    rows: dict[str, dict] = {}
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                uuid = (row.get("uuid") or "").strip()
                if uuid:
                    rows[uuid] = {k: (v or "").strip() for k, v in row.items() if k}
                    rows[uuid].setdefault("scene_id", rows[uuid].get("clip_id", ""))
    return rows


def _value(raw: str) -> str:
    v = raw.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        v = v[1:-1]
    return "" if v in ("null", "~") else v


def scenes_block(path: Path) -> dict:
    """scene_cache, sceneset_path and clip_catalog_csvs of the scenes: block of a wizard-config.yaml (OmegaConf.save: block
    style, one key per line, list items on their own lines). A line parser, because the host's python3 has no YAML."""
    out: dict = {"clip_catalog_csvs": []}
    inside, key = False, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            inside, key = line.rstrip() == "scenes:", None
            continue
        if not inside:
            continue
        body = line.strip()
        if body.startswith("- "):
            if key in ("clip_catalog_csvs", "scenes_csv"):  # scenes_csv: the older AlpaSim of AlpaGym
                out["clip_catalog_csvs"].append(_value(body[2:]))
            continue
        k, _, v = body.partition(":")
        key = k.strip()
        if key in ("scene_cache", "sceneset_path") and v.strip():
            out[key] = _value(v)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def input_uri(row: dict, cache_path: Path) -> str:
    """The URI that run.json records: the artifact's file in the Hugging Face dataset (the same on every cache), else
    the cached file."""
    if row.get("artifact_repository") == "huggingface" and row.get("path"):
        return f"hf://datasets/{HF_REPO}/{row['path']}"
    return str(cache_path)


def load_manifest(path: Path) -> dict | None:
    """The manifest (scenes: uuid -> entry; legacy: the file names cached before it), or None if there is none."""
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != MANIFEST_SCHEMA
        or not isinstance(doc.get("scenes"), dict)
        or not isinstance(doc.get("legacy"), list)
    ):
        raise ValueError(f"{path}: not a {MANIFEST_SCHEMA} manifest")
    return doc


def save_manifest(path: Path, scenes: dict, legacy: set[str]) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(
            {"schema": MANIFEST_SCHEMA, "v": MANIFEST_VERSION, "scenes": scenes, "legacy": sorted(legacy)},
            indent=1,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def init_manifest(path: Path) -> None:
    """Before the first download under the manifest: name the files that the cache holds already. Only they can be
    unverified, so a file that a later preparation leaves without an entry (its timeout) is new, not removed."""
    if load_manifest(path) is not None:
        return
    usdzs = path.parent / "all-usdzs"
    legacy = {p.name for p in usdzs.iterdir() if p.name.endswith(".usdz")} if usdzs.is_dir() else set()
    save_manifest(path, {}, legacy)


def run_scenes(config: Path, manifest: Path | None) -> tuple[list[list[str]], int]:
    """The lines of `scenes` and its exit code (see the module docstring)."""
    blk = scenes_block(config)
    cache, sceneset = blk.get("scene_cache"), blk.get("sceneset_path")
    if not cache or not sceneset or sceneset == ".":
        raise ValueError(f"{config}: no scenes.scene_cache / scenes.sceneset_path of NVIDIA scenes")
    catalogue = read_catalogue(blk["clip_catalog_csvs"])
    uuids = sorted(p.name[: -len(".usdz")] for p in (Path(cache) / sceneset).iterdir() if p.name.endswith(".usdz"))
    doc = load_manifest(manifest) if manifest else None
    if manifest and doc is None:
        raise ValueError(f"{manifest}: no manifest (run init before the download)")
    entries = doc["scenes"] if doc else None
    legacy = set(doc["legacy"]) if doc else set()
    lines, rc, changed = [], 0, False
    for uuid in uuids:
        if not UUID_RE.fullmatch(uuid):
            continue
        row = catalogue.get(uuid, {})
        f = Path(cache) / "all-usdzs" / f"{uuid}.usdz"
        sha = sha256_file(f)
        entry = entries.get(uuid) if entries is not None else None
        entry = entry if isinstance(entry, dict) else None
        prev = entry.get("sha256", "") if entry else ""
        if entries is None:
            state = "unchecked"
        elif prev == sha:
            state = "ok"
            changed = entry.pop("removed", None) is not None or changed
        elif (entry and entry.get("removed")) or (not entry and f.name not in legacy):
            # a removed mismatch downloaded again, or a file cached after the manifest
            state = "replaced" if entry else "new"
            entries[uuid] = {
                "sha256": sha,
                "size": f.stat().st_size,
                "scene_id": row.get("scene_id", ""),
                "nre_version_string": row.get("nre_version_string", ""),
                "hf_revision": row.get("hf_revision", ""),
            }
            changed = True
        else:
            state = "mismatch" if entry else "unverified"
            f.unlink()
            if entry:
                entry["removed"] = True  # the next download replaces the entry, in any preparation
            legacy.discard(f.name)
            changed, rc = True, 3
        facts = {
            "resolved": True,
            "uuid": uuid,
            "scene_id": row.get("scene_id", ""),
            "nre_version_string": row.get("nre_version_string", ""),
            "hf_revision": row.get("hf_revision", ""),
            "cache_path": str(f),
        }
        lines.append(
            [
                state,
                uuid,
                row.get("scene_id", "") or "-",
                input_uri(row, f),
                sha,
                prev or "-",
                json.dumps(facts, sort_keys=True),
            ]
        )
    if manifest and changed:
        save_manifest(manifest, entries, legacy)
    return lines, rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pair", help="exit 1 when the clip catalogue has no artifact <uuid> of <clip_id>")
    p.add_argument("catalogue")
    p.add_argument("scene_id", metavar="clip_id")
    p.add_argument("uuid")
    i = sub.add_parser("init", help="before a download into the shared scene cache: its manifest, if there is none")
    i.add_argument("manifest", type=Path, help="the shared scene cache's manifest.json")
    s = sub.add_parser("scenes", help="the scenes of a wizard run with their sha256")
    s.add_argument("config", type=Path, help="the run's wizard-config.yaml")
    s.add_argument("--manifest", type=Path, help="the shared scene cache's manifest.json (after init)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pair":
            row = read_catalogue([a.catalogue]).get(a.uuid)
            if not UUID_RE.fullmatch(a.uuid) or not row or row.get("scene_id") != a.scene_id:
                print(
                    f"{a.catalogue} has no artifact {a.uuid} of {a.scene_id}: take the uuid of the scene's row in "
                    "the pinned AlpaSim's data/scenes/clip_catalog.csv",
                    file=sys.stderr,
                )
                return 1
            print(row.get("nre_version_string") or "-", row.get("hf_revision") or "-")
            return 0
        if a.cmd == "init":
            init_manifest(a.manifest)
            return 0
        lines, rc = run_scenes(a.config, a.manifest)
    except (OSError, ValueError, csv.Error) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    for line in lines:
        print("\t".join(line))
    return rc


if __name__ == "__main__":
    sys.exit(main())
