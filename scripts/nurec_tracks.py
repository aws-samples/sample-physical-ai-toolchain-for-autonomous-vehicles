#!/usr/bin/env python3
"""nurec_tracks.py: the other road users of a NuRec scene, from the cuboid tracks of its NCore (V4) sequence.

NuRec models a moving track only when one of its layers lists the track's class by the exact, case-sensitive string
(nurec_classes.json). `pai launch nurec --autolabel-run <run-id>` (AUTOLABEL_RUN) puts the tracks of an auto-label run
of the same sequence into the working copy of the sequence that NuRec trains on (docs/nurec-alpasim-extras.md §17):

  check  --run-json <the auto-label run's run.json> --dataset <DATASET_S3> [--sha256 <the sequence's sha256>]
         exit 0 when the auto-label run read this NCore sequence; else exit 1 with the reason on stdout
  count  --sequence <dir>/<seq>.json
         the cuboid tracks of the sequence's default group by NuRec class (an imported sequence, a PhysicalAI-AV clip)
  classes --sequence <dir>/<seq>.json
         the sequence's own tracks get their class as NuRec's string in place (the runner's working copy): NCore's
         converters write car and truck, which no layer lists. Each observation keeps its source
  merge  --sequence <dir>/<seq>.json --observations <cuboids.json> --run-id <the auto-label run ID>
         the default cuboid group of the working copy gets the auto-label observations: class IDs as NuRec's strings,
         source AUTOLABEL, source_version the run ID. Only for a sequence without cuboid observations of its own
  labels --sequence <dir>/<seq>.json --observations <cuboids.json of a label set> --out <new dir> [--scale <s>]
         a copy of the sequence in --out whose default cuboid group gets the label set's observations of the drive
         (docs/design/external-labelling.md D8): class IDs as NuRec's strings, source and source_version kept, boxes
         times --scale (needed when the sequence states a scale), observations outside its time range left out

count and merge print one line of key=value words: observations=, tracks=, by_class=<class>:<n>,…, unmatched= and
unmatched_classes=; count and classes add sources=, the label sources (NCore's LabelSource), and renamed=, the
observations whose class has another string in NuRec; labels prints the folder and the scale, then that line with outside= and scale=. Counts only: run_nurec.sh
records tracks_by_class, tracks_unmatched and tracks_label_sources in run.json.

Standard library only (the host's python3, 3.10 or newer), except classes, merge and labels: they write the store with the
NCore SDK (the pinned nvidia-ncore, NCORE_VERSION; on the GPU host the venv of scripts/ncore_clip.sh ncore_venv, on
the desktop the one of pai-install ncore). The CLI loads this file by path for the plan of launch nurec
(pipeline_cli/lib/recording.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

CLASSES_FILE = Path(__file__).with_name("nurec_classes.json")
# Another GPU job writes these inputs. The same limit as scripts/autolabel/reviewed_labels.py
MAX_OBSERVATIONS = 200_000
MAX_BYTES = 256 << 20
# NuRec opens the cuboid group "default". Each zarr key is one tar member of the .zarr.itar store. The consolidated
# metadata holds a copy of every .zattrs, so merge writes it again.
COMPONENT, INSTANCE = "cuboids", "default"
OBS_KEY = f"{COMPONENT}/{INSTANCE}/cuboids/.zattrs"
META_KEY = ".zmetadata.cbor.xz"
SOURCE = "AUTOLABEL"
# Another class name counts as other, so that the count line stays words of [A-Za-z0-9_.:,=-] for
# own_scene_track_counts of scripts/own_scene.sh
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,40}")
_RUN_ID = re.compile(r"[0-9a-hjkmnp-tv-z]{26}")  # a lower-case ULID (RUN_ID_RE of stacks/layout.py)
_SOURCE = re.compile(r"[A-Z_]{1,40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_STORE = re.compile(r"[A-Za-z0-9._-]{1,200}\.zarr\.itar")
# The run.json inputs that name an NCore sequence: an auto-label run's (DATASET_S3) and a NuRec run's
SEQUENCE_INPUTS = ("ncore", "dataset")
# The largest scale of the boxes: a small robot's drive made car-sized is about 12 times its metres
SCALE_MAX = 100.0


def load_classes(path: Path = CLASSES_FILE) -> dict:
    """nurec_classes.json: {"layers": {layer: [class, …]}, "map": {class ID: class of a layer}, "known": the classes
    of every layer}. ValueError for a map entry to a class that no layer lists."""
    doc = json.loads(Path(path).read_text())
    layers = {str(k): [str(c) for c in v] for k, v in doc["layers"].items()}
    known = {c for v in layers.values() for c in v}
    bad = sorted(str(v) for v in doc["map"].values() if v not in known)
    if bad:
        raise ValueError(f"{path}: map to classes that no layer lists: {bad}")
    return {"layers": layers, "map": {str(k): str(v) for k, v in doc["map"].items()}, "known": known}


def nurec_class(class_id: str, classes: dict) -> str | None:
    """NuRec's class string for a class ID: the ID itself when a layer lists it (exact, case-sensitive), else its map
    entry; None when no layer takes it."""
    return class_id if class_id in classes["known"] else classes["map"].get(class_id)


def _name(c: str) -> str:
    return c if _NAME.fullmatch(c) else "other"


def counts(tracks: dict[str, str], observations: int, classes: dict) -> dict:
    """tracks: track ID -> class ID. The tracks by NuRec class and the unmatched ones (by their own class)."""
    by: dict[str, int] = {}
    unmatched: dict[str, int] = {}
    for cid in tracks.values():
        n = nurec_class(cid, classes)
        d, key = (unmatched, _name(cid)) if n is None else (by, _name(n))
        d[key] = d.get(key, 0) + 1
    return {
        "observations": observations,
        "tracks": len(tracks),
        "by_class": by,
        "unmatched": sum(unmatched.values()),
        "unmatched_classes": unmatched,
    }


def tracks_of(observations: list[dict]) -> dict[str, str]:
    """Track ID -> the class ID of its first observation."""
    out: dict[str, str] = {}
    for o in observations:
        out.setdefault(str(o["track_id"]), str(o["class_id"]))
    return out


def sources_of(observations: list[dict]) -> list[str]:
    """The label sources of the observations, sorted (NCore's LabelSource names)."""
    return sorted({s for o in observations if isinstance(s := o.get("source"), str) and _SOURCE.fullmatch(s)})


def _pairs(d: dict[str, int]) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(d.items()))


def counts_line(c: dict) -> str:
    """The key=value line of count and merge (no spaces in a value)."""
    return (
        f"observations={c['observations']} tracks={c['tracks']} by_class={_pairs(c['by_class'])} "
        f"unmatched={c['unmatched']} unmatched_classes={_pairs(c['unmatched_classes'])}"
    )


def plan_text(run_id: str, c: dict) -> str:
    """The tracks line of the launch nurec plan: autolabel/<run-id>: N observations, T tracks; classes …; unmatched U."""
    classes = ", ".join(f"{k} {v}" for k, v in sorted(c["by_class"].items(), key=lambda kv: (-kv[1], kv[0])))
    text = (
        f"autolabel/{run_id}: {c['observations']} observations, {c['tracks']} tracks; "
        f"classes {classes or 'none'}; unmatched {c['unmatched']}"
    )
    if c["unmatched"]:
        text += f" ({', '.join(f'{k} {v}' for k, v in sorted(c['unmatched_classes'].items()))})"
    return text


def observations_of(doc) -> list[dict]:
    """The observations of {"cuboid_track_observations": [...]} (cuboids.json of an auto-label run, the attributes of
    a cuboid group). ValueError for another form: each needs a track_id, a class_id and integer times."""
    obs = doc.get("cuboid_track_observations") if isinstance(doc, dict) else None
    if not isinstance(obs, list) or len(obs) > MAX_OBSERVATIONS:
        raise ValueError(f"expected cuboid_track_observations, a list of at most {MAX_OBSERVATIONS}")
    for i, o in enumerate(obs):
        ok = (
            isinstance(o, dict)
            and isinstance(o.get("track_id"), str)
            and 0 < len(o["track_id"]) <= 128
            and isinstance(o.get("class_id"), str)
            and 0 < len(o["class_id"]) <= 128
            and all(
                isinstance(o.get(k), int) and not isinstance(o.get(k), bool) and o[k] >= 0
                for k in ("timestamp_us", "reference_frame_timestamp_us")
            )
        )
        if not ok:
            raise ValueError(
                f"observation {i}: needs track_id, class_id, timestamp_us and reference_frame_timestamp_us"
            )
    return obs


def track_rows(doc) -> tuple[dict[str, str], int]:
    """(track ID -> class ID, the observation count) of an auto-label run's tracks.json ({"tracks": [{track_id,
    class_id, n_observations, …}]}). ValueError for another form."""
    rows = doc.get("tracks") if isinstance(doc, dict) else None
    if not isinstance(rows, list) or len(rows) > MAX_OBSERVATIONS:
        raise ValueError("expected tracks, a list")
    tracks, n = {}, 0
    for r in rows:
        k = r.get("n_observations") if isinstance(r, dict) else None
        if not (
            isinstance(k, int)
            and not isinstance(k, bool)
            and isinstance(r.get("track_id"), str)
            and isinstance(r.get("class_id"), str)
        ):
            raise ValueError("each track needs track_id, class_id and n_observations")
        tracks.setdefault(r["track_id"], r["class_id"])
        n += k
    return tracks, n


def _norm(uri) -> str:
    return uri.rstrip("/") + "/" if isinstance(uri, str) and uri else ""


def same_sequence(run_doc, dataset_s3: str, sha256: str | None = None) -> str | None:
    """None when the auto-label run of run_doc (its run.json) read the NCore sequence of dataset_s3; else the reason.
    The same sequence: an input named ncore or dataset with the sha256 of the sequence when both record one
    (sequence.sha256 of pai data ncore), else the same URI."""
    if not isinstance(run_doc, dict) or run_doc.get("stage") != "autolabel":
        return "its run.json is not that of an autolabel run"
    if run_doc.get("status") != "SUCCEEDED":
        return f"the auto-label run did not succeed (status {str(run_doc.get('status'))[:20]})"
    if not _norm(dataset_s3):
        return "it needs --dataset-s3, the NCore sequence that the auto-label run read"
    inputs = (
        [e for e in run_doc.get("inputs") or [] if isinstance(e, dict)]
        if isinstance(run_doc.get("inputs"), list)
        else []
    )
    seqs = [e for e in inputs if e.get("name") in SEQUENCE_INPUTS and isinstance(e.get("uri"), str)]
    if not seqs:
        named = sorted({str(e.get("name"))[:20] for e in inputs})
        return f"the auto-label run read no NCore sequence (its inputs: {', '.join(named) or 'none'})"
    for e in seqs:
        got = e.get("sha256")
        if sha256 and isinstance(got, str) and _HEX64.fullmatch(got):
            if got == sha256:
                return None
        elif _norm(e["uri"]) == _norm(dataset_s3):
            return None
    return f"the auto-label run read {seqs[0]['uri'][:300]}, not {dataset_s3[:300]} (another sequence)"


def cuboid_store(meta) -> str:
    """The file name of the component store that holds the cuboid group "default", from the sequence's meta JSON
    (component_stores[].components.cuboids). ValueError without one, or for a name that is not a .zarr.itar file."""
    stores = meta.get("component_stores") if isinstance(meta, dict) else None
    for s in stores if isinstance(stores, list) else []:
        comps = s.get("components") if isinstance(s, dict) else None
        if isinstance(comps, dict) and isinstance(comps.get(COMPONENT), dict) and INSTANCE in comps[COMPONENT]:
            path = s.get("path")
            if not (isinstance(path, str) and _STORE.fullmatch(path)):
                raise ValueError(f"the cuboid store {str(path)[:100]!r} is not a .zarr.itar file next to the meta JSON")
            return path
    raise ValueError(f"no component store with the cuboid group {INSTANCE!r} (component_stores[].components.cuboids)")


def store_members(store: Path, keys: tuple[str, ...]) -> dict[str, bytes]:
    """The bytes of these zarr keys of a .zarr.itar store, with the standard tarfile reader (the store's index follows
    the tar's end blocks, which tarfile stops at)."""
    out: dict[str, bytes] = {}
    with tarfile.open(store, "r:") as t:
        for m in t:
            if m.name in keys and m.isfile():
                if m.size > MAX_BYTES:
                    raise ValueError(f"{m.name}: larger than {MAX_BYTES} bytes")
                out[m.name] = t.extractfile(m).read()
                if len(out) == len(keys):
                    break
    return out


def sequence_observations(sequence: Path) -> tuple[Path, list[dict]]:
    """(the cuboid store, the observations of its group "default") of the sequence of a meta JSON."""
    meta = json.loads(Path(sequence).read_text())
    store = Path(sequence).parent / cuboid_store(meta)
    got = store_members(store, (OBS_KEY,))
    if OBS_KEY not in got:
        raise ValueError(f"{store.name}: no {OBS_KEY} (the NCore writer stores observations, an empty list too)")
    return store, observations_of(json.loads(got[OBS_KEY]))


def relabel(observations: list[dict], classes: dict, run_id: str) -> list[dict]:
    """The observations for NuRec: the class ID as a layer's class string where nurec_classes.json gives one (else as it
    is), source AUTOLABEL and source_version the run ID (NCore's provenance fields)."""
    return [
        {
            **o,
            "class_id": nurec_class(o["class_id"], classes) or o["class_id"],
            "source": SOURCE,
            "source_version": run_id,
        }
        for o in observations
    ]


def renamed(observations: list[dict], classes: dict) -> int:
    """The observations whose class ID has another string in NuRec's layers (car -> automobile)."""
    return sum(1 for o in observations if nurec_class(o["class_id"], classes) not in (None, o["class_id"]))


def rename_classes(sequence: Path, classes: dict) -> list[dict]:
    """The sequence's own observations with NuRec's class strings, written into its cuboid group "default" in place. Each
    keeps its source and source_version. Returns them."""
    _, own = sequence_observations(Path(sequence))
    new = [{**o, "class_id": nurec_class(o["class_id"], classes) or o["class_id"]} for o in own]
    if renamed(own, classes):
        write_group(Path(sequence), new)
    return new


def own_line(observations: list[dict], classes: dict) -> str:
    """The line of count and classes: counts_line with the label sources and the observations to rename."""
    c = counts(tracks_of(observations), len(observations), classes)
    return f"{counts_line(c)} sources={','.join(sources_of(observations))} renamed={renamed(observations, classes)}"


def outside(observations: list[dict], start: int, stop: int) -> int:
    """The observations with a time outside the sequence's interval [start, stop) (the NCore writer refuses them)."""
    return sum(
        1
        for o in observations
        if not all(start <= o[k] < stop for k in ("timestamp_us", "reference_frame_timestamp_us"))
    )


def copy_keys(keys) -> list[str]:
    """The keys that the working copy of the cuboid store takes unchanged: all but the observations of the group
    "default" (written again) and the consolidated metadata (made again)."""
    return [k for k in keys if k not in (OBS_KEY, META_KEY)]


def zarr_json(doc) -> bytes:
    """A zarr v2 metadata document, as zarr writes it."""
    return json.dumps(doc, indent=4, sort_keys=True, ensure_ascii=True, separators=(",", ": ")).encode()


def meta_with(meta: dict, store: str, md5: str) -> dict:
    """The meta JSON with the md5 of the rewritten store (NCore's ComponentStoreMeta.md5: the md5 of the file)."""
    return {
        **meta,
        "component_stores": [{**s, "md5": md5} if s.get("path") == store else s for s in meta["component_stores"]],
    }


def _md5(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)  # NCore's store checksum, not a security hash
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def interval_of(meta: dict) -> tuple[int, int]:
    """The sequence's time range [start, stop) of its meta JSON (the NCore writer refuses an observation outside)."""
    interval = meta.get("sequence_timestamp_interval_us") or {}
    start, stop = interval.get("start"), interval.get("stop")
    if not (isinstance(start, int) and isinstance(stop, int)):
        raise ValueError("the meta JSON has no sequence_timestamp_interval_us")
    return start, stop


def merge(sequence: Path, observations: list[dict], run_id: str, classes: dict) -> dict:
    """Write the auto-label observations into the cuboid group "default" of the sequence in place (the runner's working
    copy). Returns counts()."""
    sequence = Path(sequence)
    store, own = sequence_observations(sequence)
    if own:
        raise ValueError(
            f"{store.name} has {len(own)} cuboid observations of its own: --autolabel-run is for a "
            "sequence without them"
        )
    start, stop = interval_of(json.loads(sequence.read_text()))
    if n := outside(observations, start, stop):
        raise ValueError(f"{n} observations are outside the sequence's time range [{start}, {stop}): another sequence?")
    new = relabel(observations, classes, run_id)
    write_group(sequence, new)
    return counts(tracks_of(new), len(new), classes)


def stated_scale(meta) -> tuple[float, str] | None:
    """(the scale, its key) that a sequence's meta JSON states in generic_meta_data.<source>.scale: its lengths are
    that many times the recorded ones (a robot's own converter writes it). None when it states none.
    scripts/omnidreams_renderer/scene.py reads the same key of a scene's data_info.json with its own copy: it needs
    numpy and runs from its own folder, and this file stays standard library only for the CLI's plan."""
    gm = meta.get("generic_meta_data") if isinstance(meta, dict) else None
    for k, v in gm.items() if isinstance(gm, dict) else ():
        s = v.get("scale") if isinstance(v, dict) else None
        if isinstance(s, (int, float)) and not isinstance(s, bool):
            return float(s), f"generic_meta_data.{k}.scale"
    return None


def scaled(observations: list[dict], scale: float) -> list[dict]:
    """The observations for a sequence whose lengths are scale times those of the labelled one. A rig-frame point p at
    a time is scale·p there, whatever point the world was scaled about, so the centroid and the dimensions scale and
    the rotation stays."""
    return [
        {
            **o,
            "bbox3": {
                **o["bbox3"],
                "centroid": [round(float(v) * scale, 4) for v in o["bbox3"]["centroid"]],
                "dim": [round(float(v) * scale, 4) for v in o["bbox3"]["dim"]],
            },
        }
        for o in observations
    ]


def labels(sequence: Path, observations: list[dict], out: Path, classes: dict, scale: float | None = None) -> dict:
    """A label set's observations of one sequence (<set>/<sequence_id>/cuboids.json of pai labels import) into a copy
    of an NCore sequence in out/, a new or empty folder: the meta JSON and its stores are copied, then the copy's cuboid
    group "default" gets the observations with the class IDs as NuRec's strings and their own source and
    source_version (GT_ANNOTATION and the tool's release), boxes scaled by scale: the sequence's scale over that of the
    labelled sequence. Without scale, a sequence that states a scale other than 1 is refused (labels of the recorded
    drive need it, labels of the scaled sequence itself need 1), and one that states none takes 1. An observation
    outside the sequence's time range is left out and counted (a scene can be a window of the labelled drive); none
    inside is refused. The copy is made in a sibling folder and renamed to out/ only after the SDK read it back.
    Returns counts() with outside, scale and scale_from."""
    sequence, out = Path(sequence), Path(out)
    meta = json.loads(sequence.read_text())
    store, own = sequence_observations(sequence)
    if own:
        raise ValueError(f"{store.name} has {len(own)} cuboid observations of its own: NuRec uses those")
    start, stop = interval_of(meta)
    stated = stated_scale(meta)
    if scale is None and stated and stated[0] != 1:
        raise ValueError(
            f"the sequence states the scale {stated[0]:g} ({stated[1]}): give --scale {stated[0]:g} for labels of the "
            "recorded drive, --scale 1 for labels of this sequence"
        )
    got = (scale, "--scale") if scale is not None else (1.0, stated[1] if stated else "no scale stated")
    if not (math.isfinite(got[0]) and 0 < got[0] <= SCALE_MAX):
        raise ValueError(f"the scale {got[0]} ({got[1]}) is not above 0 and at most {SCALE_MAX:g}")
    inside = [o for o in observations if not outside([o], start, stop)]
    if not inside:
        raise ValueError(
            f"none of the {len(observations)} observations is in the sequence's time range [{start}, {stop}): the "
            "labels of another drive, window or time base"
        )
    if out.resolve() == sequence.parent.resolve() or (out.exists() and any(out.iterdir())):
        raise ValueError(f"--out {out}: a new or empty folder, not the sequence's own")
    names = [s.get("path") for s in meta["component_stores"]]
    bad = [str(n)[:100] for n in names if not (isinstance(n, str) and _STORE.fullmatch(n))]
    if bad:
        raise ValueError(f"the stores {bad} are not .zarr.itar files next to the meta JSON")
    _sdk()  # before the copy of the stores (GBs): a Python without the SDK stops here
    new = scaled([{**o, "class_id": nurec_class(o["class_id"], classes) or o["class_id"]} for o in inside], got[0])
    # A failed write leaves no folder that looks like a sequence: its upload would be a scene without its labels
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        for name in [sequence.name, *names]:
            shutil.copyfile(sequence.parent / name, tmp / name)
        write_group(tmp / sequence.name, new)
        if out.exists():
            out.rmdir()  # empty (checked above)
        os.replace(tmp, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # nothing left there after the rename
    c = counts(tracks_of(new), len(new), classes)
    return {**c, "outside": len(observations) - len(inside), "scale": got[0], "scale_from": got[1]}


def _sdk():
    """The parts of the NCore SDK that write_group calls (ncore_clip.sh ncore_venv, pai-install ncore)."""
    from ncore.data import CuboidTrackObservation
    from ncore.data.v4 import CuboidsComponent, SequenceComponentGroupsReader
    from ncore.impl.data import stores  # NCore's own store layer (IndexedTarStore, the consolidated metadata)

    return CuboidTrackObservation, CuboidsComponent, SequenceComponentGroupsReader, stores


def write_group(sequence: Path, new: list[dict]) -> None:
    """Write observations into the cuboid group "default" of the sequence in place, with the NCore SDK: the store is
    copied key by key, its observations replaced, its metadata consolidated again, and the meta JSON gets the store's
    md5. The SDK then reads the group back."""
    CuboidTrackObservation, CuboidsComponent, SequenceComponentGroupsReader, stores = _sdk()
    sequence = Path(sequence)
    meta = json.loads(sequence.read_text())
    store = sequence.parent / cuboid_store(meta)
    # from_dict refuses an observation that NuRec could not load
    new = [CuboidTrackObservation.from_dict(o).to_dict() for o in new]
    tmp = store.with_name(store.name + ".tmp")
    src = stores.IndexedTarStore(store, mode="r")
    dst = stores.IndexedTarStore(tmp, mode="w")
    try:
        for k in copy_keys(list(src)):
            dst[k] = src[k]
        dst[OBS_KEY] = zarr_json({"cuboid_track_observations": new})
        stores.consolidate_compressed_metadata(dst)
    finally:
        dst.close()
        src.close()
    os.replace(tmp, store)
    sequence.write_text(json.dumps(meta_with(meta, store.name, _md5(store)), indent=2))
    got = SequenceComponentGroupsReader([sequence]).open_component_readers(CuboidsComponent.Reader)[INSTANCE]
    if (k := sum(1 for _ in got.get_observations())) != len(new):
        raise ValueError(f"the group {INSTANCE!r} reads back {k} observations, not {len(new)}")


def _read(path: str):
    p = Path(path)
    if not p.is_file() or p.stat().st_size > MAX_BYTES:
        raise ValueError(f"{p.name}: missing or larger than {MAX_BYTES} bytes")
    return json.loads(p.read_bytes())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--run-json", required=True)
    c.add_argument("--dataset", required=True)
    c.add_argument("--sha256")
    n = sub.add_parser("count")
    n.add_argument("--sequence", required=True)
    k = sub.add_parser("classes")
    k.add_argument("--sequence", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--sequence", required=True)
    m.add_argument("--observations", required=True)
    m.add_argument("--run-id", required=True)
    lb = sub.add_parser("labels")
    lb.add_argument("--sequence", required=True)
    lb.add_argument("--observations", required=True)
    lb.add_argument("--out", required=True)
    lb.add_argument(
        "--scale",
        type=float,
        help="the boxes' factor: the sequence's scale over the labelled one's (needed when the sequence states one)",
    )
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            why = same_sequence(_read(a.run_json), a.dataset, a.sha256)
            if why:
                print(why)
                return 1
            return 0
        classes = load_classes()
        if a.cmd == "count":
            _, obs = sequence_observations(Path(a.sequence))
            print(own_line(obs, classes))
            return 0
        if a.cmd == "classes":
            print(own_line(rename_classes(Path(a.sequence), classes), classes))
            return 0
        if a.cmd == "labels":
            got = labels(Path(a.sequence), observations_of(_read(a.observations)), Path(a.out), classes, a.scale)
            print(f"wrote {a.out}: the boxes x{got['scale']:g} ({got['scale_from']})")
            print(f"{counts_line(got)} outside={got['outside']} scale={got['scale']:g}")
            return 0
        if not _RUN_ID.fullmatch(a.run_id):
            raise ValueError("--run-id must be a run ID (a lower-case ULID)")
        obs = observations_of(_read(a.observations))
        print(counts_line(merge(Path(a.sequence), obs, a.run_id, classes)))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, tarfile.TarError, AssertionError) as e:
        print(f"{type(e).__name__}: {str(e)[:300]}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
