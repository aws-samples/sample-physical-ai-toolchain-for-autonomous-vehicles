#!/usr/bin/env python3
"""fo_dataset.py: make FiftyOne datasets from autolabel runs, search results and overlay videos (pai-fiftyone calls it).

  python fo_dataset.py autolabel --frames <dir>/frames.json --name <dataset> [--info info.json] [--overwrite]
      frames.json (scripts/annotation/extract_frames.py) -> a grouped dataset: slice lidar (points as .fo3d with 3D
      boxes) + one slice per camera (images with projected 2D boxes). Label fields autolabel (cuboids.json) /
      autolabel_raw (detections.jsonl) / ground_truth (the clip's ground truth, if any)
  python fo_dataset.py search --result result.json --clips-dir <dir> --name <dataset> [--overwrite]
      the result.json of search query (runs/stage=search-query/dt=<dt>/run_id=<run-id>/) -> the videos of the hit
      clips (with score, caption, tags)
  python fo_dataset.py videos --dir <copy of runs/stage=annotation/dt=<dt>/run_id=<run-id>> --name <dataset>
      [--overwrite]
      the <camera>.mp4 of an annotation run -> a video dataset
  python fo_dataset.py cds --response response.json --clips-dir <dir> --query <text> --name <dataset> [--overwrite]
      the response of the desktop's CDS search (pai-cds search RECONSTRUCT=1) -> the host copies of the videos (rank,
      score, clip_key, the Cosmos-Embed1-224p embedding ce1_224p)
  python fo_dataset.py variants --dir <dir> --bucket <artifacts-bucket> --execution <name> [--run-ids <id>…]
          (--keys | --name <dataset>)
      <dir>/<run folder>/summary.json of the child jobs of one pai-auto-transfer execution (the run folders of the run IDs of
      its input) -> a dataset of the output videos
      (preset, verdict, guardrail, source clip). --keys: the keys of outputs that are not on /mnt/runs (pai-fiftyone
      downloads them)
  python fo_dataset.py mark --name <dataset> --execution <name> <clip key>…
      write the name of the Transfer execution that "Generate variants" started to generation_execution of the samples
      of those clips (clip_key)
  python fo_dataset.py review --name <dataset> --anno-key <key>
      copy the lidar slice's autolabel to reviewed and send it as a 3D task to the desktop's CVAT (127.0.0.1:8080 only;
      FiftyOne's CVAT backend; the credentials are FIFTYONE_CVAT_USERNAME / _PASSWORD from pai-fiftyone review)
  python fo_dataset.py review-load --name <dataset> --anno-key <key>
      only when every CVAT job is completed, load the corrected labels into reviewed and mark those samples reviewed
  python fo_dataset.py evaluate --name <dataset> --gt auto|ground_truth|reviewed --iou <x> --out-dir <dir>
      compare autolabel with the ground truth (the clip's ground_truth, or reviewed from CVAT) with
      evaluate_detections (3D cuboid IoU). Writes the numbers to <dir>/<dataset>-eval_<gt>.json (on the desktop only)
  python fo_dataset.py labels-export --name <dataset> --split train|eval --set <set> --cvat-version <v> --out-dir <dir>
      the frames marked reviewed (checked in CVAT) -> <dir>/<sequence_id>/cuboids.json and sequence.json (the format
      of scripts/autolabel/reviewed_labels.py; reviewed_labels.py build makes labels.json)
  python fo_dataset.py brain --name <dataset> --threshold <x>
      uniqueness, near duplicates (tag near_duplicate) and a 2D t-SNE map on the CDS Cosmos-Embed1-224p embedding
      (ce1_224p). FiftyOne Brain; refuses a dataset without ce1_224p (without it, Brain downloads a zoo model)

Conversions: a search index document -> fo.Sample (with the tag fields), a search result -> a view, and the
projected boxes -> fo.Detection. The CVAT round trip uses FiftyOne's CVAT backend
(docs/design/desktop-search-and-labels.md D11). Only the *_dataset() functions import fiftyone, so the pure
conversions can be tested (tests/test_annotation.py).
Caution: a dataset made from PhysicalAI-AV clips falls under the NVIDIA AV Dataset License. MongoDB is on the
desktop's local EBS (~/.fiftyone). Keep it there: do not export or share it.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import math
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

SOURCES = ("autolabel", "autolabel_raw", "ground_truth")
LIDAR_SLICE = "lidar"
CONFIDENTIAL = (
    "Derived from the NVIDIA PhysicalAI-AV dataset when the clip is a PhysicalAI-AV clip: confidential "
    "under the NVIDIA Autonomous Vehicle Dataset License. Keep it on this desktop; do not export or share it."
)
_NAME_OK = re.compile(r"[^A-Za-z0-9._-]+")
TAG_PREFIX = "tag_"
# A clip key of the layout: clips/source=<s>/drive_id=<id>/window=4s/clip=<NNNNNN>/<camera>.mp4 (HIT_KEY in
# bin/lib/search_generate.py)
CLIP_KEY = re.compile(
    r"clips/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=[a-z0-9][a-z0-9-]{2,62}/window=[1-9][0-9]{0,3}s/clip=[0-9]{6}/[a-z0-9][a-z0-9_-]{0,63}\.mp4"
)
CDS_BUCKET_URI = "s3://cosmos-test-bucket/"  # the LocalStack bucket of pai-cds sync (CDS_S3_BUCKET of pai-cds)
# The outputs of a Transfer job in its run folder (outputs|rejected/<preset>/….mp4; run_transfer.sh and the quality gate)
TRANSFER_OUTPUT = re.compile(r"(outputs|rejected)/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+\.mp4")
# The response keys that can hold the hit list. Check 4 of "Checks after deployment" in
# docs/design/desktop-search-and-labels.md records the real key.
CDS_HIT_LISTS = ("retrievals", "results", "hits")
REVIEWED = "reviewed"  # the field of the labels corrected in CVAT, and the tag of the samples loaded back
# pai-cvat (the publish of compose_pins.json). FiftyOne's default is app.cvat.ai, so the target is fixed here.
CVAT_URL = "http://localhost:8080"
# CVAT classes = NCore class_id (the keys of NCORE_TO_NUSCENES in scripts/autolabel/ncore_gt_converter.py; the tests
# compare them)
NCORE_CLASSES = (
    "automobile",
    "car",
    "heavy_truck",
    "truck",
    "bus",
    "trailer",
    "other_vehicle",
    "person",
    "pedestrian",
    "rider",
    "motorcycle",
    "bicycle",
    "animal",
    "protruding_object",
)
# The ground truths of evaluate. Both use NCore classes (autolabel_raw has the model's classes, so it is not compared).
GT_FIELDS = ("ground_truth", REVIEWED)
CE1_FIELD = "ce1_224p"  # the embedding of cds_samples
EVAL_SCHEMA = "pai-auto/fiftyone-eval/v1"


def dataset_name(kind: str, ref: str) -> str:
    """pai-<kind>-<ref> (a character that a FiftyOne name cannot have becomes '-')."""
    return f"pai-{kind}-" + _NAME_OK.sub("-", str(ref)).strip("-")[:100]


def track_index(track_id) -> Optional[int]:
    if track_id is None:
        return None
    m = re.search(r"(\d+)$", str(track_id))
    return int(m.group(1)) if m else None


def _attrs(b: dict) -> dict:
    """For 2D and 3D: track_id, model_class, confidence (score), index (the track number)."""
    out = {"track_id": None if b.get("track_id") is None else str(b["track_id"])}
    if b.get("model_class"):
        out["model_class"] = b["model_class"]
    if b.get("score") is not None:
        out["confidence"] = float(b["score"])
    idx = track_index(b.get("track_id"))
    if idx is not None:
        out["index"] = idx
    return out


def detection_3d(b: dict) -> dict:
    """A box {label, box: [x, y, z, l, w, h, yaw], score, track_id} -> the fo.Detection arguments (3D)."""
    x, y, z, l, w, h, yaw = (float(v) for v in b["box"][:7])
    return {
        "label": str(b.get("label")),
        "location": [x, y, z],
        "dimensions": [l, w, h],
        "rotation": [0.0, 0.0, yaw],
        **_attrs(b),
    }


def detection_2d(b: dict, resolution) -> dict:
    """A projected box {label, bbox: [x1, y1, x2, y2] pixels, score, track_id} -> the fo.Detection arguments
    ([x, y, w, h], 0 to 1)."""
    W, H = float(resolution[0]), float(resolution[1])
    x1, y1, x2, y2 = (float(v) for v in b["bbox"])
    x1, x2 = min(max(x1, 0.0), W), min(max(x2, 0.0), W)
    y1, y2 = min(max(y1, 0.0), H), min(max(y2, 0.0), H)
    return {"label": str(b.get("label")), "bounding_box": [x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H], **_attrs(b)}


def autolabel_samples(doc: dict, root: Path) -> List[dict]:
    """frames.json -> sample specs {group, slice, filepath, pcd?, fields, labels: {field: [Detection arguments]}}."""
    if doc.get("schema") != "physical-ai/annotation-frames/v1":
        raise ValueError("not an annotation frames.json (scripts/annotation/extract_frames.py)")
    root = Path(root)
    res = {c: v["resolution"] for c, v in (doc.get("cameras") or {}).items()}
    out = []
    for n, f in enumerate(doc["frames"]):
        common = {
            "timestamp_us": int(f["timestamp_us"]),
            "frame_index": f.get("frame_index"),
            "sequence_id": doc.get("sequence_id"),
        }
        if f.get("lidar"):
            pcd = root / f["lidar"]
            # pcd_filepath: the points sent to CVAT (the media_field of FiftyOne's CVAT backend)
            out.append(
                {
                    "group": n,
                    "slice": LIDAR_SLICE,
                    "filepath": str(pcd.with_suffix(".fo3d")),
                    "pcd": str(pcd),
                    "fields": {**common, "pcd_filepath": str(pcd)},
                    "labels": {s: [detection_3d(b) for b in (f.get("boxes") or {}).get(s, [])] for s in SOURCES},
                }
            )
        for cam, rec in (f.get("cameras") or {}).items():
            labels: Dict[str, list] = {s: [] for s in SOURCES}
            for b in rec.get("boxes") or []:
                if b.get("source") in labels:
                    labels[b["source"]].append(detection_2d(b, res[cam]))
            out.append(
                {
                    "group": n,
                    "slice": cam,
                    "filepath": str(root / rec["image"]),
                    "fields": {
                        **common,
                        "camera_timestamp_us": rec.get("timestamp_us"),
                        "camera_frame": rec.get("frame"),
                    },
                    "labels": labels,
                }
            )
    return out


def parse_s3(uri: str) -> tuple:
    m = re.fullmatch(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(.+)", str(uri or ""))
    if not m or ".." in m.group(2).split("/"):
        raise ValueError(f"not an s3://bucket/key URI: {uri!r}")
    return m.group(1), m.group(2)


def search_samples(result: dict, local_path: Callable[[str], Optional[str]]) -> List[dict]:
    """The result.json of search query -> video sample specs (rank, score, caption and tags of each hit; a hit
    without a score, as of a filter alone, gets no score field). local_path(clip_s3) gives the local file (None = skip
    the hit)."""
    out = []
    for rank, h in enumerate(result.get("hits") or [], 1):
        uri = h.get("clip_s3")
        if not uri:
            continue
        path = local_path(uri)
        if not path:
            continue
        s = h.get("score")
        fields = {
            "clip_s3": uri,
            "clip_key": clip_key(parse_s3(uri)[1]),
            "rank": rank,
            # A filter-alone search (mode filter) ranks nothing: its hits have no score, so keep None, not 0.0.
            "score": float(s) if isinstance(s, (int, float)) and not isinstance(s, bool) else None,
            "vector_score": h.get("vector_score"),
            "keyword_score": h.get("keyword_score"),
            "caption": h.get("caption") or None,
            "clip_prefix": h.get("clip_prefix"),
            "query": result.get("query"),
            "mode": result.get("mode"),
        }
        fields.update({k: v for k, v in h.items() if k.startswith(TAG_PREFIX) and v is not None})
        out.append({"filepath": path, "fields": fields})
    return out


def clip_key(key) -> Optional[str]:
    """The key as it is if it is an .mp4 key under clips/ (without '..'), else None."""
    return key if isinstance(key, str) and CLIP_KEY.fullmatch(key) and ".." not in key else None


def cds_samples(response, local_path: Callable[[str], Optional[str]]) -> List[dict]:
    """The response of the desktop's CDS search -> video sample specs (CDS rank, score, clip_key, embedding ce1_224p).
    The metadata.filename of each hit is the clip key (pai-cds sync ingests from the root of the LocalStack bucket).
    A hit that is not an .mp4 under clips/, or that has no host copy at local_path(key), is skipped."""
    hits = response
    if isinstance(response, dict):
        hits = next((response[k] for k in CDS_HIT_LISTS if isinstance(response.get(k), list)), None)
    if not isinstance(hits, list):
        found = sorted(response)[:10] if isinstance(response, dict) else type(response).__name__
        raise ValueError(f"no hit list in the CDS response ({found})")
    out = []
    for rank, h in enumerate(hits, 1):
        meta = h.get("metadata") if isinstance(h, dict) else None
        name = str((meta if isinstance(meta, dict) else {}).get("filename") or "")
        key = clip_key(name[len(CDS_BUCKET_URI) :] if name.startswith(CDS_BUCKET_URI) else name)
        path = local_path(key) if key else None
        if not path:
            continue
        score, emb = h.get("score"), h.get("embedding")
        vec = (
            [float(x) for x in emb]
            if isinstance(emb, list) and emb and all(isinstance(x, (int, float)) for x in emb)
            else None
        )
        out.append(
            {
                "filepath": path,
                "fields": {
                    "rank": rank,
                    "clip_key": key,
                    "ce1_224p": vec,
                    "score": float(score) if isinstance(score, (int, float)) else None,
                },
            }
        )
    return out


@functools.lru_cache(maxsize=None)
def layout():
    """stacks/layout.py by path: next to this file (desktop refresh puts it in /usr/local/lib/pai), else the checkout's
    stacks/. It names a run folder."""
    here = Path(__file__).resolve().parent
    for path in (here / "layout.py", here.parents[2] / "stacks" / "layout.py"):
        if path.is_file():
            spec = importlib.util.spec_from_file_location("_pai_fo_layout", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"layout.py is not next to {here} (pai desktop refresh)")


def variant_samples(docs: Dict[str, dict], bucket: str, execution: str, run_ids: Sequence[str] = ()) -> List[dict]:
    """The summary.json files of the child jobs of one pai-auto-transfer execution ({run folder: document}) -> output
    video specs {key, fields}. A child is the Transfer run folder of a run ID of the execution's input, run_ids (in that
    order). An output
    must be s3://<bucket>/<that folder>(outputs|rejected)/…mp4. A Transfer job wrote summary.json, so a value that
    points elsewhere never becomes a path."""
    jobs = []
    for folder in docs:
        got = layout().parse_run_folder("artifacts", folder)
        if not got or got["stage"] != "transfer" or got["path"]:
            continue
        if got["run_id"] in run_ids:
            jobs.append((list(run_ids).index(got["run_id"]), folder, got["run_id"]))
    out = []
    for _, folder, job in sorted(jobs):
        for smp in (docs[folder] or {}).get("samples") or []:
            if not isinstance(smp, dict):
                continue
            try:
                b, key = parse_s3(smp.get("output"))
            except ValueError:
                continue
            m = TRANSFER_OUTPUT.fullmatch(key[len(folder) :]) if key.startswith(folder) else None
            if b != bucket or not m or ".." in key:
                continue
            out.append(
                {
                    "key": key,
                    "fields": {
                        "execution": execution,
                        "job": job,
                        "preset": smp.get("preset"),
                        "verdict": smp.get("verdict"),
                        "guardrail": smp.get("guardrail"),
                        "ok": bool(smp.get("ok")),
                        "rejected": m.group(1) == "rejected",
                        "error": smp.get("error"),
                        "source_clip": smp.get("clip"),
                        "source_clip_id": smp.get("clip_id"),
                    },
                }
            )
    return out


def cvat_annotate_kwargs(url: str = CVAT_URL) -> dict:
    """The annotate() arguments of review. The only target is this desktop's CVAT (localhost)."""
    u = urllib.parse.urlsplit(url)
    if (
        u.scheme != "http"
        or u.hostname not in ("localhost", "127.0.0.1")
        or u.username
        or u.password
        or u.path not in ("", "/")
    ):
        raise ValueError(f"the CVAT URL must be this desktop's CVAT on localhost, not {url!r}")
    return {
        "backend": "cvat",
        "url": url,
        "label_field": REVIEWED,
        "media_field": "pcd_filepath",
        "classes": list(NCORE_CLASSES),
        "attributes": {"track_id": {"type": "text", "values": []}},  # FiftyOne requires values, also for text
        "launch_editor": False,
    }


def reviewed_observations(samples: Iterable[dict], reference_frame_id: str, source_version: str) -> List[dict]:
    """Reviewed frames [{"timestamp_us", "detections": [{label, location, dimensions, rotation, track_id}]}] ->
    cuboids.json observations (the form of cuboid_tracks.to_observation; the inverse of detection_3d). A box that a
    person added (no track_id) gets rv-<n>. The source is GT_ANNOTATION (NCore's LabelSource)."""
    out, added = [], 0
    for smp in samples:
        ts = int(smp["timestamp_us"])
        for d in smp.get("detections") or []:
            tid = str(d.get("track_id") or "").strip()
            if not tid:
                added += 1
                tid = f"rv-{added:06d}"
            x, y, z = (float(v) for v in d["location"])
            l, w, h = (float(v) for v in d["dimensions"])
            rx, ry, rz = (float(v) for v in (d.get("rotation") or (0.0, 0.0, 0.0)))
            out.append(
                {
                    "track_id": tid,
                    "class_id": str(d["label"]),
                    "timestamp_us": ts,
                    "reference_frame_id": reference_frame_id,
                    "reference_frame_timestamp_us": ts,
                    "bbox3": {
                        "centroid": [round(x, 4), round(y, 4), round(z, 4)],
                        "dim": [round(l, 4), round(w, 4), round(h, 4)],
                        "rot": [round(rx, 6), round(ry, 6), round((rz + math.pi) % (2 * math.pi) - math.pi, 6)],
                    },
                    "source": "GT_ANNOTATION",
                    "source_version": source_version,
                }
            )
    return out


def sequence_source(info: dict) -> dict:
    """The dataset's info (the info.json of pai-fiftyone load) -> the label set's source. Refuses if the origin is not
    known."""
    if info.get("clip_id") and info.get("hf_commit"):
        return {"type": "pai", "clip_id": info["clip_id"], "hf_commit": info["hf_commit"]}
    if info.get("sequence_s3"):
        return {"type": "s3", "uri": info["sequence_s3"]}
    raise ValueError(
        "the dataset does not record where its sequence came from: load it from an autolabel run, a "
        "clip UUID or s3://<artifacts-bucket>/datasets/…/ (not a local .json)"
    )


def cvat_open_jobs(status: dict) -> List[str]:
    """The status of a CVAT annotation run (FiftyOne's results.get_status(): {field: {task: {"jobs": {job: CVAT's job
    record}}}}) -> the jobs that are not completed. A job's `state` is what a reviewer sets (new, in progress,
    completed); its `status` is CVAT's older field, which follows the stage (annotation) and not the state. ValueError
    if no job can be read (then nobody can tell which frames a person checked)."""
    jobs = []
    for tasks in (status or {}).values():
        for task_id, task in (tasks or {}).items():
            for job_id, job in ((task or {}).get("jobs") or {}).items():
                state = str((job or {}).get("state") or (job or {}).get("status") or "")
                jobs.append((f"task {task_id} job {job_id}", state))
    if not jobs:
        raise ValueError("no CVAT job in the annotation run's status: cannot tell which frames were reviewed")
    return [f"{name}: {state or 'unknown'}" for name, state in jobs if state.lower() != "completed"]


def video_samples(run_dir: Path) -> List[dict]:
    """The outputs of an annotation run (<camera>.mp4, render.json) -> video sample specs."""
    run_dir = Path(run_dir)
    meta = {}
    if (run_dir / "render.json").exists():
        meta = {v["camera"]: v for v in json.loads((run_dir / "render.json").read_text()).get("videos", [])}
    return [
        {"filepath": str(p), "fields": {"camera": p.stem, "boxes": (meta.get(p.stem) or {}).get("boxes")}}
        for p in sorted(run_dir.glob("*.mp4"))
    ]


# --- tag filter (it filters the loaded samples) ---------------------------------------------------------------------
def tag_conditions(selections: Dict[str, object]) -> List[tuple]:
    """{field: value} -> [(field, op, value)]. op: in (enum or single value; the value is a list) / contains (an array
    of values) / eq (bool) / range (integer, (lo, hi)). Empty, "(any)" and "any" give no condition. Only fields that
    start with tag_ count."""
    out = []
    for k, v in selections.items():
        if not k.startswith(TAG_PREFIX) or v in (None, "", "(any)", "any", [], ()):
            continue
        if isinstance(v, bool):
            out.append((k, "eq", v))
        elif isinstance(v, str) and v.lower() in ("yes", "no", "true", "false"):
            out.append((k, "eq", v.lower() in ("yes", "true")))
        elif isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, int) for x in v):
            out.append((k, "range", (int(v[0]), int(v[1]))))
        elif isinstance(v, (list, tuple)):
            out.append((k, "in", [str(x) for x in v]))
        else:
            out.append((k, "in", [str(v)]))
    return out


def filter_conditions(spec: str) -> List[tuple]:
    """The --filter form of search query ("tag_weather=rain|snow,tag_has_pedestrians=true,tag_scene_complexity=3-8")
    -> conditions."""
    sel: Dict[str, object] = {}
    for part in (p.strip() for p in (spec or "").split(",")):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"bad filter '{part}' (expected field=value)")
        k, v = (x.strip() for x in part.split("=", 1))
        k = k if k.startswith(TAG_PREFIX) else TAG_PREFIX + k
        if re.fullmatch(r"\d*-\d*", v) and v != "-":
            lo, _, hi = v.partition("-")
            sel[k] = (int(lo or 0), int(hi or 10**6))
        elif re.fullmatch(r"\d+", v):
            sel[k] = (int(v), int(v))
        else:
            sel[k] = [x for x in v.split("|") if x] if "|" in v or v.lower() not in ("true", "false") else v
    return tag_conditions(sel)


def view_expression(conditions: Iterable[tuple], array_fields: Iterable[str] = ()):
    """Conditions -> a FiftyOne ViewExpression (imports fiftyone). array_fields are the multi-value tags (compared with
    contains)."""
    from fiftyone import ViewField as F

    arrays = set(array_fields)
    expr = None
    for k, op, v in conditions:
        if op == "eq":
            e = F(k) == v
        elif op == "range":
            e = (F(k) >= v[0]) & (F(k) <= v[1])
        elif k in arrays:
            e = F(k).contains(list(v))
        else:
            e = F(k).is_in(list(v))
        expr = e if expr is None else expr & e
    return expr


# --- FiftyOne ---------------------------------------------------------------------------------------------
def _detections(fo, dets: List[dict]):
    return fo.Detections(detections=[fo.Detection(**d) for d in dets])


def autolabel_dataset(
    frames_json: Path, name: str, info: Optional[dict] = None, overwrite: bool = False, force: bool = False
):
    import fiftyone as fo

    if overwrite and not force and fo.dataset_exists(name) and fo.load_dataset(name).list_annotation_runs():
        raise SystemExit(
            f"{name} has a CVAT review: export it first (pai-fiftyone labels-export), then load with "
            "FORCE=1, or load under another NAME"
        )
    doc = json.loads(Path(frames_json).read_text())
    specs = autolabel_samples(doc, Path(frames_json).parent)
    if not specs:
        raise SystemExit(f"{frames_json}: no frames")
    ds = fo.Dataset(name, persistent=True, overwrite=overwrite)
    slices = [s["slice"] for s in specs]
    ds.add_group_field("group", default=LIDAR_SLICE if LIDAR_SLICE in slices else slices[0])
    groups: Dict[int, object] = {}
    samples = []
    for s in specs:
        g = groups.setdefault(s["group"], fo.Group())
        if s["slice"] == LIDAR_SLICE:
            scene = fo.Scene(camera=fo.PerspectiveCamera(up="Z"))
            scene.add(fo.PointCloud("lidar", s["pcd"]))
            scene.write(s["filepath"])
        sample = fo.Sample(filepath=s["filepath"], group=g.element(s["slice"]), **s["fields"])
        for field, dets in s["labels"].items():
            sample[field] = _detections(fo, dets)
        samples.append(sample)
    ds.add_samples(samples)
    ds.info = {
        **(info or {}),
        "sequence_id": doc.get("sequence_id"),
        "reference_frame_id": doc.get("reference_frame_id"),
        "lidar_id": doc.get("lidar_id"),
        "label_fields": {
            "autolabel": "the autolabel run's cuboids.json (tracks, NCore classes)",
            "autolabel_raw": "the autolabel run's detections.jsonl (raw detections, model classes, scores)",
            "ground_truth": "the clip's own CuboidsComponent, when present",
        },
        "confidential": CONFIDENTIAL,
    }
    ds.save()
    return ds


def _simple_dataset(name: str, specs: List[dict], info: dict, overwrite: bool):
    import fiftyone as fo

    ds = fo.Dataset(name, persistent=True, overwrite=overwrite)
    ds.add_samples(
        [fo.Sample(filepath=s["filepath"], **{k: v for k, v in s["fields"].items() if v is not None}) for s in specs]
    )
    ds.info = {**info, "confidential": CONFIDENTIAL}
    ds.save()
    try:
        ds.compute_metadata()
    except Exception as e:  # the App can show a video without its metadata (ffprobe)
        print(f"[fo_dataset] compute_metadata skipped: {e}", file=sys.stderr)
    return ds


def mark_dataset(name: str, execution: str, keys: List[str]) -> int:
    import fiftyone as fo
    from fiftyone import ViewField as F

    view = fo.load_dataset(name).match(F("clip_key").is_in(list(keys)))
    view.set_values("generation_execution", [execution] * len(view))
    return len(view)


def review_dataset(name: str, anno_key: str, annotate_kwargs: dict) -> int:
    """The lidar slice's autolabel -> reviewed (a copy with new IDs) -> a CVAT task. Only once per dataset."""
    import fiftyone as fo

    ds = fo.load_dataset(name)
    if REVIEWED in ds.get_field_schema() or ds.list_annotation_runs():
        raise SystemExit(
            f"{name} already went to CVAT ({', '.join(ds.list_annotation_runs()) or REVIEWED}): load the "
            "run again under another NAME for a second review"
        )
    view = ds.select_group_slices(LIDAR_SLICE).exists("pcd_filepath")
    if not len(view):
        raise SystemExit(f"{name}: no lidar frame with a point cloud (load it without NO_LIDAR=1)")
    view.set_values(
        REVIEWED,
        [
            fo.Detections(detections=[d.copy() for d in (dets.detections if dets else [])])
            for dets in view.values("autolabel")
        ],
    )
    try:
        view.annotate(anno_key, **annotate_kwargs)
    except Exception:  # nothing went to CVAT: without the copy, the next review can start
        if anno_key not in ds.list_annotation_runs():
            ds.delete_sample_field(REVIEWED)
        raise
    ds.info = {**ds.info, "cvat_review": {"anno_key": anno_key, "frames_sent": len(view)}}
    ds.save()
    return len(view)


def review_load_dataset(name: str, anno_key: str) -> int:
    """If every CVAT job is completed, load the corrected labels into reviewed and tag the sent samples reviewed."""
    import fiftyone as fo

    ds = fo.load_dataset(name)
    results = ds.load_annotation_results(anno_key)
    try:
        open_jobs = cvat_open_jobs(results.get_status())
    except ValueError as e:
        raise SystemExit(f"{name}: {e}")
    if open_jobs:
        raise SystemExit(
            "not every CVAT job is completed (set a job to completed in CVAT once its frames are reviewed): "
            + "; ".join(open_jobs[:10])
        )
    ds.load_annotations(anno_key, cleanup=False)
    view = ds.load_annotation_view(anno_key)
    view.tag_samples(REVIEWED)
    ds.info = {**ds.info, "cvat_review": {**(ds.info.get("cvat_review") or {}), "frames_reviewed": len(view)}}
    ds.save()
    return len(view)


def evaluate_dataset(name: str, gt: str, iou: float, out_dir: Path) -> dict:
    """Compare autolabel with the ground truth and write our own numbers (mAP, TP / FP / FN, per class) to
    out_dir/<dataset>-eval_<gt>.json."""
    import fiftyone as fo

    ds = fo.load_dataset(name)
    lidar = ds.select_group_slices(LIDAR_SLICE)
    if gt == "auto":
        gt = REVIEWED if len(lidar.match_tags(REVIEWED)) else "ground_truth"
    view = lidar.match_tags(REVIEWED) if gt == REVIEWED else lidar.exists(gt)
    if not len(view) or not view.count(f"{gt}.detections"):
        raise SystemExit(
            f"{name}: no {gt} boxes to compare with (ground_truth: the clip's own cuboids; reviewed: "
            "pai-fiftyone review-load first)"
        )
    key = f"eval_{gt}"
    if key in ds.list_evaluations():
        ds.delete_evaluation(key)
    res = view.evaluate_detections("autolabel", gt_field=gt, eval_key=key, iou=iou, compute_mAP=True)
    res.print_report()
    try:
        m_ap = float(res.mAP())
    except Exception as e:  # no mAP for 3D cuboids (check 12 of the design's "Checks after deployment")
        print(f"[fo_dataset] mAP not computed: {e}", file=sys.stderr)
        m_ap = None
    summary = {
        "schema": EVAL_SCHEMA,
        "dataset": name,
        "pred_field": "autolabel",
        "gt_field": gt,
        "iou": iou,
        "frames": len(view),
        "mAP": m_ap,
        **{k: int(view.sum(f"{key}_{k}")) for k in ("tp", "fp", "fn")},
        "classes": res.report(),
        "iou_method": "FiftyOne 3D cuboid IoU (oriented); an autolabel-train run's metrics.json is axis-aligned",
        "data_terms": CONFIDENTIAL,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    summary["out"] = str(out_dir / f"{name}-{key}.json")
    Path(summary["out"]).write_text(json.dumps(summary, indent=1, sort_keys=True, default=str))
    return summary


def labels_export_dataset(name: str, split: str, set_name: str, cvat_version: str, out_dir: Path) -> dict:
    """The frames tagged reviewed -> <out_dir>/<sequence_id>/cuboids.json and sequence.json."""
    import hashlib
    import fiftyone as fo

    ds = fo.load_dataset(name)
    info = dict(ds.info)
    view = ds.select_group_slices(LIDAR_SLICE).match_tags(REVIEWED)
    if not len(view):
        raise SystemExit(f"{name}: no reviewed frames (pai-fiftyone review-load first)")
    try:
        source = sequence_source(info)
    except ValueError as e:
        raise SystemExit(f"{name}: {e}")
    seq = str(info.get("sequence_id") or "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", seq):
        raise SystemExit(f"{name}: sequence_id {seq!r} cannot name a label-set folder")
    d = Path(out_dir) / seq
    if d.exists():
        raise SystemExit(f"{name}: sequence {seq} is already in this label set (one dataset per sequence)")
    samples = []
    for ts, dets in zip(view.values("timestamp_us"), view.values(REVIEWED)):
        samples.append(
            {
                "timestamp_us": ts,
                "detections": [
                    {
                        "label": x.label,
                        "location": x.location,
                        "dimensions": x.dimensions,
                        "rotation": x.rotation,
                        "track_id": x["track_id"] if x.has_field("track_id") else None,
                    }
                    for x in (dets.detections if dets else [])
                ],
            }
        )
    obs = reviewed_observations(
        samples, str(info.get("reference_frame_id") or "rig"), f"cvat-{cvat_version}+{set_name}"
    )
    d.mkdir(parents=True)
    raw = json.dumps({"cuboid_track_observations": obs}, sort_keys=True).encode()
    (d / "cuboids.json").write_bytes(raw)
    review = {
        "tool": "cvat",
        "cvat_version": cvat_version,
        "fiftyone_version": fo.__version__,
        "dataset": name,
        **{k: v for k, v in (info.get("cvat_review") or {}).items() if k in ("anno_key", "frames_sent")},
    }
    entry = {
        "sequence_id": seq,
        "split": split,
        "source": source,
        "autolabel_run": info.get("autolabel_run"),
        "lidar_id": info.get("lidar_id"),
        "reference_frame_id": info.get("reference_frame_id") or "rig",
        "frames_reviewed": sorted(int(t) for t in view.values("timestamp_us")),
        "cuboids": f"{seq}/cuboids.json",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "review": review,
    }
    (d / "sequence.json").write_text(json.dumps(entry, indent=1, sort_keys=True))
    return entry


def brain_dataset(name: str, threshold: float) -> dict:
    """Uniqueness, near duplicates and t-SNE on the ce1_224p embedding (scikit-learn is a FiftyOne dependency; no
    umap-learn is added)."""
    import fiftyone as fo
    import fiftyone.brain as fob

    ds = fo.load_dataset(name)
    if CE1_FIELD not in ds.get_field_schema():
        raise SystemExit(
            f"{name} has no {CE1_FIELD} embeddings (Brain would download a zoo model): use a "
            "'Search clips (desktop CDS)' result"
        )
    view = ds.exists(CE1_FIELD)
    n = len(view)
    if n < 3:
        raise SystemExit(f"{name}: {n} sample(s) with {CE1_FIELD}; Brain needs at least 3")
    fob.compute_uniqueness(view, embeddings=CE1_FIELD)
    index = fob.compute_near_duplicates(view, threshold=threshold, embeddings=CE1_FIELD)
    dups = list(index.duplicate_ids or [])
    view.untag_samples("near_duplicate")
    if dups:
        ds.select(dups).tag_samples("near_duplicate")
    if "ce1_tsne" in ds.list_brain_runs():
        ds.delete_brain_run("ce1_tsne")
    fob.compute_visualization(
        view, embeddings=CE1_FIELD, method="tsne", brain_key="ce1_tsne", perplexity=max(1.0, min(30.0, (n - 1) / 3))
    )
    return {"samples": n, "near_duplicates": len(dups), "threshold": threshold}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("autolabel")
    a1.add_argument("--frames", type=Path, required=True)
    a1.add_argument("--info", type=Path)
    a1.add_argument("--force", action="store_true", help="overwrite a dataset that has a CVAT review")
    a2 = sub.add_parser("search")
    a2.add_argument("--result", type=Path, required=True)
    a2.add_argument("--clips-dir", type=Path, required=True)
    a3 = sub.add_parser("videos")
    a3.add_argument("--dir", type=Path, required=True)
    a4 = sub.add_parser("cds")
    a4.add_argument("--response", type=Path, required=True)
    a4.add_argument("--clips-dir", type=Path, required=True)
    a4.add_argument("--query", required=True)
    for p in (a1, a2, a3, a4):
        p.add_argument("--name", required=True)
        p.add_argument("--overwrite", action="store_true")
    a6 = sub.add_parser("variants")
    a6.add_argument("--dir", type=Path, required=True)
    a6.add_argument("--bucket", required=True)
    a6.add_argument("--execution", required=True)
    a6.add_argument("--run-ids", nargs="*", default=[])
    a6.add_argument("--runs-root", type=Path, default=Path("/mnt/runs"))
    a6.add_argument("--keys", action="store_true")
    a6.add_argument("--name")
    a6.add_argument("--overwrite", action="store_true")
    a5 = sub.add_parser("mark")
    a5.add_argument("--name", required=True)
    a5.add_argument("--execution", required=True)
    a5.add_argument("keys", nargs="+")
    for cmd in ("review", "review-load"):
        r = sub.add_parser(cmd)
        r.add_argument("--name", required=True)
        r.add_argument("--anno-key", required=True)
    a7 = sub.add_parser("evaluate")
    a7.add_argument("--name", required=True)
    a7.add_argument("--gt", choices=("auto", *GT_FIELDS), default="auto")
    a7.add_argument("--iou", type=float, default=0.5)
    a7.add_argument("--out-dir", type=Path, required=True)
    a9 = sub.add_parser("labels-export")
    a9.add_argument("--name", required=True)
    a9.add_argument("--split", choices=("train", "eval"), required=True)
    a9.add_argument("--set", required=True)
    a9.add_argument("--cvat-version", required=True)
    a9.add_argument("--out-dir", type=Path, required=True)
    a8 = sub.add_parser("brain")
    a8.add_argument("--name", required=True)
    a8.add_argument("--threshold", type=float, default=0.2)
    a = ap.parse_args()
    if a.cmd == "review":
        n = review_dataset(a.name, a.anno_key, cvat_annotate_kwargs())
        print(f"[fo_dataset] {a.name}: {n} lidar frame(s) sent to CVAT as {a.anno_key}")
        return 0
    if a.cmd == "review-load":
        print(
            f"[fo_dataset] {a.name}: {review_load_dataset(a.name, a.anno_key)} reviewed frame(s) loaded into "
            f"'{REVIEWED}' from {a.anno_key}"
        )
        return 0
    if a.cmd == "evaluate":
        if not 0.0 < a.iou < 1.0:
            raise SystemExit("--iou must be in (0, 1)")
        r = evaluate_dataset(a.name, a.gt, a.iou, a.out_dir)
        print(
            f"[fo_dataset] {a.name}: autolabel vs {r['gt_field']} at IoU {a.iou}: mAP {r['mAP']}, TP {r['tp']}, "
            f"FP {r['fp']}, FN {r['fn']} over {r['frames']} frame(s) -> {r['out']}"
        )
        return 0
    if a.cmd == "labels-export":
        e = labels_export_dataset(a.name, a.split, a.set, a.cvat_version, a.out_dir)
        print(
            f"[fo_dataset] {a.name}: sequence {e['sequence_id']} ({a.split}), {len(e['frames_reviewed'])} reviewed "
            "frame(s)"
        )
        return 0
    if a.cmd == "brain":
        if not 0.0 < a.threshold < 2.0:
            raise SystemExit("--threshold must be in (0, 2)")
        r = brain_dataset(a.name, a.threshold)
        print(
            f"[fo_dataset] {a.name}: uniqueness, {r['near_duplicates']} near duplicate(s) at {a.threshold}, "
            f"t-SNE map ce1_tsne over {r['samples']} sample(s)"
        )
        return 0
    if a.cmd == "mark":
        print(
            f"[fo_dataset] {a.name}: generation_execution={a.execution} on {mark_dataset(a.name, a.execution, a.keys)} "
            "sample(s)"
        )
        return 0
    if a.cmd == "autolabel":
        info = json.loads(a.info.read_text()) if a.info else {}
        ds = autolabel_dataset(a.frames, a.name, info, a.overwrite, a.force)
    elif a.cmd == "search":
        result = json.loads(a.result.read_text())

        def local(uri: str) -> Optional[str]:
            p = a.clips_dir / parse_s3(uri)[1]
            return str(p) if p.exists() else None

        ds = _simple_dataset(
            a.name,
            search_samples(result, local),
            {k: result.get(k) for k in ("query", "mode", "k", "filter", "index", "attribution")},
            a.overwrite,
        )
    elif a.cmd == "cds":

        def host_copy(key: str) -> Optional[str]:
            p = a.clips_dir / key
            return str(p) if p.is_file() else None

        specs = cds_samples(json.loads(a.response.read_text()), host_copy)
        if not specs:
            raise SystemExit(
                f"no hit with a host copy under {a.clips_dir} (pai-cds sync PREFIX=clips/source=<s>/drive_id=<id>/ first)"
            )
        ds = _simple_dataset(
            a.name,
            specs,
            {
                "query": a.query,
                "source": "desktop CDS (Cosmos-Embed1-224p)",
                "scores": "CDS scores (Cosmos-Embed1-224p), not comparable with `search query`",
            },
            a.overwrite,
        )
    elif a.cmd == "variants":
        docs = {}
        for p in sorted((a.dir / "runs").glob("**/summary.json")):
            try:
                docs[p.parent.relative_to(a.dir).as_posix() + "/"] = json.loads(p.read_text())
            except ValueError as e:
                print(f"[fo_dataset] {p}: {e}", file=sys.stderr)
        specs = variant_samples(docs, a.bucket, a.execution, a.run_ids)

        def mounted(key: str) -> Path:
            return a.runs_root / key[len("runs/") :]

        if a.keys:  # the outputs that are not on S3 Files (pai-fiftyone downloads them to <dir>/<key>)
            for spec in specs:
                if not mounted(spec["key"]).is_file():
                    print(spec["key"])
            return 0
        if not a.name:
            raise SystemExit("variants needs --keys or --name")
        found = [
            (spec, next((p for p in (mounted(spec["key"]), a.dir / spec["key"]) if p.is_file()), None))
            for spec in specs
        ]
        found = [{"filepath": str(p), "fields": spec["fields"]} for spec, p in found if p]
        if not found:
            raise SystemExit(f"no output videos of {a.execution} (pai-sfn show {a.execution})")
        ds = _simple_dataset(a.name, found, {"execution": a.execution, "bucket": a.bucket}, a.overwrite)
    else:
        ds = _simple_dataset(a.name, video_samples(a.dir), {"source": str(a.dir)}, a.overwrite)
    print(f"[fo_dataset] {ds.name}: {len(ds)} samples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
