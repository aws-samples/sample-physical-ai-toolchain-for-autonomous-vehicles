#!/usr/bin/env python3
"""reviewed_labels.py — format and checks of a label set (auto-labels corrected in CVAT). Standard library only.

The desktop writes a set (pai-fiftyone labels-export -> s3://<artifacts-bucket>/runs/desktop/labels/<set>/).
launch autolabel-train --labels-s3 s3://<artifacts-bucket>/datasets/labels/<set>/ reads it. The operator copies the set
from runs/desktop/labels/, because the training role reads only datasets/. See docs/design/desktop-search-and-labels.md
D12. Run it with python3 -I.

  <set>/labels.json                  {"schema", "label_set", "desktop", "sequences": [<sequence>…], "data_terms"}
  <set>/<sequence_id>/cuboids.json   {"cuboid_track_observations": [...]} (the form of cuboid_tracks.to_observation,
                                     source GT_ANNOTATION; only observations at the frames_reviewed timestamps)
  <sequence>: {"sequence_id", "split": train|eval, "source": {"type": "pai", "clip_id", "hf_commit"} |
              {"type": "s3", "uri": "s3://<artifacts-bucket>/datasets/…/"}, "autolabel_run", "lidar_id",
              "reference_frame_id", "frames_reviewed": [<timestamp_us>…], "cuboids": "<sequence_id>/cuboids.json",
              "sha256", "review": {…}}
  Only reviewed frames are ground truth: training uses only the frames in frames_reviewed, so that a frame that
  nobody reviewed does not teach "no object". A frame in frames_reviewed without boxes is a reviewed frame
  with no object.

  python3 -I reviewed_labels.py build --dir <dir> --set <set> --bucket <artifacts-bucket> [--desktop <instance-id>]
      <dir>/<sequence_id>/sequence.json (fo_dataset.py labels-export) -> <dir>/labels.json, then the checks of check
  python3 -I reviewed_labels.py check --dir <dir> --bucket <artifacts-bucket> [--lidar-id <id>]
      checks labels.json and each cuboids.json (sha256, observations) and prints one line per sequence to fetch
      (tab-separated): <split> <sequence_id> pai <clip_id> <hf_commit>  |  <split> <sequence_id> s3 <uri>
Exit codes: 0 = accepted, 1 = rejected (the reasons go to stderr).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCHEMA = "pai-auto/reviewed-labels/v1"
SPLITS = ("train", "eval")
SOURCE = "GT_ANNOTATION"  # NCore LabelSource (ground truth from a person)
MAX_SEQUENCES = 250  # MAX_TRAIN_CLIPS + MAX_EVAL_CLIPS of params.py
MAX_FRAMES = 10_000  # reviewed frames in one sequence
MAX_OBSERVATIONS = 200_000
MAX_FILE_BYTES = 64 * 2**20
DATA_TERMS_PAI = (
    "Derived from NVIDIA PhysicalAI-AV under the gated NVIDIA AV Dataset License: confidential. "
    "Keep in this account's private artifacts bucket and the desktop; do not publish."
)
DATA_TERMS_OWN = "Derived from your own NCore sequences: follow their terms."
_SET = re.compile(r"[A-Za-z0-9._-]{1,128}")
_SEQ = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")  # also a directory name (prepare skips _* and .*)
_IDENT = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_TRACK = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_HEX40, _HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
# The training role can read datasets/. check also checks the bucket.
_S3_SEQ = re.compile(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/datasets/((?:[A-Za-z0-9._-]+/)+)")


def _finite(v, n: int) -> bool:
    return (
        isinstance(v, list)
        and len(v) == n
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)
    )


def _source_errors(name: str, src, bucket: Optional[str]) -> List[str]:
    if not isinstance(src, dict):
        return [f"{name}: source must be an object"]
    if src.get("type") == "pai":
        err = (
            []
            if _UUID.fullmatch(str(src.get("clip_id", "")))
            else [f"{name}: source.clip_id is not a PhysicalAI-AV clip UUID"]
        )
        if not _HEX40.fullmatch(str(src.get("hf_commit", ""))):
            err.append(f"{name}: source.hf_commit is not a 40-hex commit")
        return err
    if src.get("type") == "s3":
        uri = str(src.get("uri", ""))
        m = _S3_SEQ.fullmatch(uri)
        parts = m.group(2).split("/")[:-1] if m else []
        if not m or (bucket and m.group(1) != bucket) or {".", ".."} & set(parts) or parts[0] == "labels":
            return [
                f"{name}: source.uri must be a prefix under s3://{bucket or '<artifacts-bucket>'}/datasets/ (not "
                f"datasets/labels/), got {uri!r}"
            ]
        return []
    return [f"{name}: source.type must be pai or s3"]


def set_errors(doc, bucket: Optional[str] = None, lidar_id: Optional[str] = None) -> List[str]:
    """Check labels.json (observation_errors checks cuboids.json)."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"not a {SCHEMA} labels.json"]
    err: List[str] = []
    name = doc.get("label_set")
    if not (isinstance(name, str) and _SET.fullmatch(name) and set(name) != {"."}):
        err.append("label_set must be [A-Za-z0-9._-] (not only dots)")
    seqs = doc.get("sequences")
    if not isinstance(seqs, list) or not 1 <= len(seqs) <= MAX_SEQUENCES:
        return err + [f"sequences: 1 to {MAX_SEQUENCES} entries"]
    ids, by_split = set(), {s: set() for s in SPLITS}
    for i, seq in enumerate(seqs):
        if not isinstance(seq, dict):
            err.append(f"sequences[{i}] must be an object")
            continue
        sid = seq.get("sequence_id")
        n = f"sequence {sid!r}"
        if not (isinstance(sid, str) and _SEQ.fullmatch(sid)):
            err.append(f"sequences[{i}]: sequence_id must be [A-Za-z0-9_-] and start with a letter or digit")
            continue
        if sid in ids:
            err.append(f"{n} appears twice")
        ids.add(sid)
        if seq.get("split") not in SPLITS:
            err.append(f"{n}: split must be train or eval")
        err += _source_errors(n, seq.get("source"), bucket)
        src = seq.get("source") if isinstance(seq.get("source"), dict) else {}
        origin = src.get("clip_id") or src.get("uri")
        if seq.get("split") in SPLITS and origin:
            by_split[seq["split"]].add(origin)
        for k in ("lidar_id", "reference_frame_id"):
            if not _IDENT.fullmatch(str(seq.get(k) or "")):
                err.append(f"{n}: {k} must be [A-Za-z0-9_.-]")
        if lidar_id and seq.get("lidar_id") != lidar_id:
            err.append(f"{n}: reviewed on lidar {seq.get('lidar_id')!r}, this run reads LIDAR_ID={lidar_id}")
        frames = seq.get("frames_reviewed")
        if (
            not isinstance(frames, list)
            or not 1 <= len(frames) <= MAX_FRAMES
            or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in frames)
            or len(set(frames)) != len(frames)
        ):
            err.append(f"{n}: frames_reviewed must be 1 to {MAX_FRAMES} distinct integer timestamps (us)")
        if seq.get("cuboids") != f"{sid}/cuboids.json":
            err.append(f"{n}: cuboids must be {sid}/cuboids.json")
        if not _HEX64.fullmatch(str(seq.get("sha256") or "")):
            err.append(f"{n}: sha256 must be 64 hex characters")
    for split in SPLITS:
        if not any(isinstance(s, dict) and s.get("split") == split for s in seqs):
            err.append(f"no {split} sequence (training needs both splits)")
    both = sorted(by_split["train"] & by_split["eval"])
    if both:
        err.append(f"the same clip or sequence is in train and eval: {', '.join(both[:5])}")
    return err


def observation_errors(doc, seq: dict) -> List[str]:
    """Check the observations of <sequence_id>/cuboids.json.

    Each observation must be at a reviewed frame, in the sequence's reference frame, with a finite box and a positive
    size. A track can have one box per frame only.
    """
    n = f"sequence {seq.get('sequence_id')!r}"
    obs = doc.get("cuboid_track_observations") if isinstance(doc, dict) else None
    if not isinstance(obs, list) or len(obs) > MAX_OBSERVATIONS:
        return [f"{n}: cuboids.json needs cuboid_track_observations (at most {MAX_OBSERVATIONS})"]
    frames, err, seen = set(seq.get("frames_reviewed") or []), [], set()
    for i, o in enumerate(obs):
        if len(err) >= 20:
            break
        if not isinstance(o, dict):
            err.append(f"{n}: observation {i} must be an object")
            continue
        b = o.get("bbox3") if isinstance(o.get("bbox3"), dict) else {}
        ts, tid = o.get("timestamp_us"), o.get("track_id")
        if not (isinstance(tid, str) and _TRACK.fullmatch(tid)) or not _IDENT.fullmatch(str(o.get("class_id") or "")):
            err.append(f"{n}: observation {i}: track_id / class_id")
        elif ts not in frames or o.get("reference_frame_timestamp_us") != ts:
            err.append(f"{n}: observation {i} ({tid}) is not at a reviewed frame")
        elif (tid, ts) in seen:
            err.append(f"{n}: two boxes of track {tid} at {ts} (delete one or give it another track_id)")
        elif o.get("reference_frame_id") != seq.get("reference_frame_id") or o.get("source") != SOURCE:
            err.append(
                f"{n}: observation {i} ({tid}): reference_frame_id must be {seq.get('reference_frame_id')}, "
                f"source {SOURCE}"
            )
        elif not (
            _finite(b.get("centroid"), 3)
            and _finite(b.get("dim"), 3)
            and _finite(b.get("rot"), 3)
            and all(x > 0 for x in b["dim"])
        ):
            err.append(f"{n}: observation {i} ({tid}): bbox3 needs finite centroid, rot and dim > 0")
        seen.add((tid, ts))
    return err


def _read_json(path: Path):
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path}: missing or larger than {MAX_FILE_BYTES} bytes")
    return json.loads(path.read_bytes())


def load(
    root: Path, bucket: Optional[str] = None, lidar_id: Optional[str] = None
) -> Tuple[dict, Dict[str, dict], List[str]]:
    """<root>/labels.json and each cuboids.json (with its sha256) -> (labels.json, {sequence_id: {"split", "frames",
    "observations", "source"}}, list of errors)."""
    try:
        doc = _read_json(Path(root) / "labels.json")
    except ValueError as e:
        return {}, {}, [str(e)]
    err = set_errors(doc, bucket, lidar_id)
    if err:
        return doc, {}, err
    out: Dict[str, dict] = {}
    for seq in doc["sequences"]:
        path = Path(root) / seq["cuboids"]
        try:
            raw = path.read_bytes() if path.is_file() and path.stat().st_size <= MAX_FILE_BYTES else None
            if raw is None:
                raise ValueError(f"{path}: missing or larger than {MAX_FILE_BYTES} bytes")
            if hashlib.sha256(raw).hexdigest() != seq["sha256"]:
                raise ValueError(f"{seq['cuboids']}: sha256 differs from labels.json")
            cub = json.loads(raw)
        except ValueError as e:
            err.append(str(e))
            continue
        e = observation_errors(cub, seq)
        err += e
        out[seq["sequence_id"]] = {
            "split": seq["split"],
            "frames": set(seq["frames_reviewed"]),
            "source": seq["source"],
            "observations": cub["cuboid_track_observations"],
        }
    return doc, out, err


def build(root: Path, set_name: str, desktop: str = "") -> dict:
    """<root>/<sequence_id>/sequence.json -> labels.json.

    If one sequence comes from PhysicalAI-AV, data_terms are the PhysicalAI-AV terms.
    """
    seqs = [json.loads(p.read_text()) for p in sorted(Path(root).glob("*/sequence.json"))]
    pai = any((s.get("source") or {}).get("type") == "pai" for s in seqs)
    doc = {
        "schema": SCHEMA,
        "label_set": set_name,
        "desktop": desktop or None,
        "sequences": seqs,
        "data_terms": DATA_TERMS_PAI if pai else DATA_TERMS_OWN,
    }
    (Path(root) / "labels.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="reviewed_labels.py", description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--dir", type=Path, required=True)
    b.add_argument("--set", required=True)
    b.add_argument("--desktop", default="")
    c = sub.add_parser("check")
    c.add_argument("--lidar-id")
    for p in (b, c):
        p.add_argument("--bucket", required=True)
    c.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.dir, a.set, a.desktop)
    doc, _seqs, err = load(a.dir, a.bucket, getattr(a, "lidar_id", None))
    if err:
        for e in err:
            print(f"reviewed_labels: {e}", file=sys.stderr)
        return 1
    if a.cmd == "check":
        for s in doc["sequences"]:
            src = s["source"]
            rest = [src["clip_id"], src["hf_commit"]] if src["type"] == "pai" else [src["uri"]]
            print("\t".join([s["split"], s["sequence_id"], src["type"], *rest]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
