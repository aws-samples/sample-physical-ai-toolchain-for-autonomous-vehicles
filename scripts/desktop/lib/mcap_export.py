#!/usr/bin/env python3
"""mcap_export.py: the frames.json of scripts/annotation/extract_frames.py -> MCAP (Foxglove protobuf); for pai-mcap.

  python -I mcap_export.py --frames <dir>/frames.json --out <file>.mcap [--info <dir>/info.json]

Topics (log_time = publish_time = timestamp_us × 1000 ns):
  /pai/lidar                foxglove.PointCloud        points (float32 x y z intensity, frame_id = reference_frame_id)
  /pai/<source>/cuboids     foxglove.SceneUpdate       3D boxes (those of autolabel, autolabel_raw, ground_truth that
                                                       have boxes). Each frame deletes the previous boxes and adds them
                                                       again (cubes and text, entity = track)
  /pai/camera/<id>/image    foxglove.CompressedImage   the camera frame nearest to the lidar frame (jpeg / png as is)
  /pai/camera/<id>/boxes    foxglove.ImageAnnotations  the projected 2D boxes (line loops and text, the image's time)
Foxglove's camera models cannot describe the NCore f-theta camera, so the 2D boxes are the projection of
extract_frames.py as it is.
Metadata pai-auto: format, sequence, clip, HF commit, autolabel run, data terms. No bucket name, local
path or position (GNSS, map).
mcap_plan uses only the standard library (tests/test_annotation.py). Only write_mcap imports mcap,
foxglove-schemas-protobuf and protobuf (the pai-install mcap venv). The export writes <out>.part, then replaces the
output; on a failure it removes the part file (no partial .mcap stays).
Caution: an MCAP made from PhysicalAI-AV clips falls under the NVIDIA AV Dataset License (confidential). Keep it in
the artifacts bucket and on the desktop.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

FRAMES_SCHEMA = "physical-ai/annotation-frames/v1"
EXPORT_SCHEMA = "pai-auto/mcap-export/v1"
METADATA_NAME = "pai-auto"
SOURCES = ("autolabel", "autolabel_raw", "ground_truth")
# 0 to 1. Ground truth is magenta, as overlay.GROUND_TRUTH_COLOR.
COLORS = {"autolabel": (0.0, 0.8, 1.0), "autolabel_raw": (1.0, 0.75, 0.0), "ground_truth": (1.0, 0.0, 1.0)}
OTHER_COLOR = (1.0, 1.0, 1.0)
CUBE_ALPHA = 0.35
# The same text as fo_dataset.CONFIDENTIAL
CONFIDENTIAL = (
    "Derived from the NVIDIA PhysicalAI-AV dataset when the clip is a PhysicalAI-AV clip: confidential "
    "under the NVIDIA Autonomous Vehicle Dataset License. Keep it on this desktop; do not export or share it."
)
CAMERA_ID = re.compile(r"[A-Za-z0-9_]{1,64}")  # part of a topic name
IMAGE_FORMATS = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png"}
FLOAT32 = 7  # foxglove.PackedElementField.NumericType
LINE_LOOP = 2  # foxglove.PointsAnnotation.Type
DELETE_ALL = 1  # foxglove.SceneEntityDeletion.Type
# The header that overlay.pcd_bytes writes
PCD_HEADER = {"FIELDS": "x y z intensity", "SIZE": "4 4 4 4", "TYPE": "F F F F", "COUNT": "1 1 1 1"}
POINT_STRIDE = 16

Message = Tuple[str, str, int, dict]  # (topic, schema, log_time in ns, protobuf fields)


def stamp(t_us: int) -> dict:
    return {"seconds": t_us // 1_000_000, "nanos": (t_us % 1_000_000) * 1000}


def _color(rgb, a: float = 1.0) -> dict:
    return {"r": rgb[0], "g": rgb[1], "b": rgb[2], "a": a}


def _file(root: Path, rel) -> Path:
    """A relative path in frames.json -> the file in the frames directory (refuses absolute paths and '..')."""
    p = Path(str(rel))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path outside the frames directory: {rel}")
    return root / p


def pcd_payload(path: Path) -> bytes:
    """The PCD of overlay.pcd_bytes -> the point bytes (float32 x y z intensity in a row = the data of PointCloud)."""
    head, sep, body = path.read_bytes().partition(b"DATA binary\n")
    if not sep:
        raise ValueError(f"{path}: not a binary PCD")
    fields = dict(line.partition(" ")[::2] for line in head.decode("ascii").splitlines() if line and line[0] != "#")
    if any(fields.get(k) != v for k, v in PCD_HEADER.items()):
        raise ValueError(f"{path}: expected FIELDS x y z intensity, float32 each")
    if not fields.get("POINTS", "").isdigit() or len(body) != int(fields["POINTS"]) * POINT_STRIDE:
        raise ValueError(f"{path}: POINTS does not match the data")
    return body


def _caption(b: dict) -> str:
    s = ("GT " if b.get("source") == "ground_truth" else "") + str(b.get("label", ""))
    return s + (f" {float(b['score']):.2f}" if b.get("score") is not None else "")


def point_cloud(t_us: int, ref: str, data: bytes) -> dict:
    return {
        "timestamp": stamp(t_us),
        "frame_id": ref,
        "pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}},
        "point_stride": POINT_STRIDE,
        "fields": [{"name": n, "offset": 4 * i, "type": FLOAT32} for i, n in enumerate(("x", "y", "z", "intensity"))],
        "data": data,
    }


def scene_update(t_us: int, ref: str, source: str, boxes: List[dict]) -> dict:
    """The 3D boxes of one frame. First delete all boxes of the previous frame (no box of an ended track stays)."""
    rgb, entities, seen = COLORS.get(source, OTHER_COLOR), [], set()
    for i, b in enumerate(boxes):
        x, y, z, l, w, h, yaw = (float(v) for v in b["box"][:7])
        eid = str(b["track_id"]) if b.get("track_id") is not None else f"box-{i}"
        eid = eid if eid not in seen else f"{eid}-{i}"
        seen.add(eid)
        quat = {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}
        meta = {
            "source": source,
            "label": b.get("label"),
            "track_id": b.get("track_id"),
            "score": b.get("score"),
            "model_class": b.get("model_class"),
        }
        entities.append(
            {
                "timestamp": stamp(t_us),
                "frame_id": ref,
                "id": eid,
                "metadata": [{"key": k, "value": str(v)} for k, v in meta.items() if v is not None],
                "cubes": [
                    {
                        "pose": {"position": {"x": x, "y": y, "z": z}, "orientation": quat},
                        "size": {"x": l, "y": w, "z": h},
                        "color": _color(rgb, CUBE_ALPHA),
                    }
                ],
                "texts": [
                    {
                        "pose": {"position": {"x": x, "y": y, "z": z + h / 2 + 0.3}, "orientation": quat},
                        "billboard": True,
                        "font_size": 12.0,
                        "scale_invariant": True,
                        "color": _color(rgb),
                        "text": _caption({**b, "source": source}),
                    }
                ],
            }
        )
    return {"deletions": [{"timestamp": stamp(t_us), "type": DELETE_ALL, "id": ""}], "entities": entities}


def image_annotations(t_us: int, boxes: List[dict]) -> dict:
    points, texts = [], []
    for b in boxes:
        x1, y1, x2, y2 = (float(v) for v in b["bbox"])
        rgb = COLORS.get(str(b.get("source")), OTHER_COLOR)
        points.append(
            {
                "timestamp": stamp(t_us),
                "type": LINE_LOOP,
                "thickness": 2.0,
                "outline_color": _color(rgb),
                "points": [{"x": x1, "y": y1}, {"x": x2, "y": y1}, {"x": x2, "y": y2}, {"x": x1, "y": y2}],
            }
        )
        texts.append(
            {
                "timestamp": stamp(t_us),
                "position": {"x": x1, "y": y1},
                "text": _caption(b),
                "font_size": 14.0,
                "text_color": _color((0.0, 0.0, 0.0)),
                "background_color": _color(rgb),
            }
        )
    return {"points": points, "texts": texts}


def mcap_plan(doc: dict, root: Path) -> Iterator[Message]:
    """frames.json -> MCAP messages. Reads one frame at a time, in time order within the frame (memory: one frame)."""
    if doc.get("schema") != FRAMES_SCHEMA:
        raise ValueError("not an annotation frames.json (scripts/annotation/extract_frames.py)")
    root = Path(root)
    ref = str(doc.get("reference_frame_id") or "rig")
    frames = doc.get("frames") or []
    sources = [s for s in SOURCES if any((f.get("boxes") or {}).get(s) for f in frames)]
    for f in frames:
        t = int(f["timestamp_us"])
        out: List[Message] = []
        if f.get("lidar"):
            out.append(
                ("/pai/lidar", "foxglove.PointCloud", t, point_cloud(t, ref, pcd_payload(_file(root, f["lidar"]))))
            )
        for s in sources:
            out.append(
                (
                    f"/pai/{s}/cuboids",
                    "foxglove.SceneUpdate",
                    t,
                    scene_update(t, ref, s, (f.get("boxes") or {}).get(s) or []),
                )
            )
        for cam, rec in sorted((f.get("cameras") or {}).items()):
            if not CAMERA_ID.fullmatch(cam):
                raise ValueError(f"bad camera ID: {cam!r}")
            img = _file(root, rec["image"])
            fmt = IMAGE_FORMATS.get(img.suffix.lower())
            if fmt is None:
                raise ValueError(f"{img}: not a JPEG or PNG")
            tc = int(rec["timestamp_us"])
            out.append(
                (
                    f"/pai/camera/{cam}/image",
                    "foxglove.CompressedImage",
                    tc,
                    {"timestamp": stamp(tc), "frame_id": cam, "data": img.read_bytes(), "format": fmt},
                )
            )
            out.append(
                (
                    f"/pai/camera/{cam}/boxes",
                    "foxglove.ImageAnnotations",
                    tc,
                    image_annotations(tc, rec.get("boxes") or []),
                )
            )
        for topic, schema, t_us, fields in sorted(out, key=lambda m: m[2]):
            yield topic, schema, t_us * 1000, fields


def mcap_metadata(doc: dict, info: dict) -> Dict[str, str]:
    """Where the export came from. bucket, meta and sequence_s3 of info.json are not written (a bucket name and local
    paths)."""
    vals = {
        "schema": EXPORT_SCHEMA,
        "frames_schema": doc.get("schema"),
        "sequence_id": doc.get("sequence_id"),
        "reference_frame_id": doc.get("reference_frame_id"),
        "lidar_id": doc.get("lidar_id"),
        "frames": len(doc.get("frames") or []),
        "clip_id": info.get("clip_id"),
        "hf_commit": info.get("hf_commit"),
        "autolabel_run": info.get("autolabel_run"),
        "data_terms": CONFIDENTIAL,
    }
    return {k: str(v) for k, v in vals.items() if v not in (None, "")}


def descriptor_set(cls) -> bytes:
    """The FileDescriptorSet of the message's .proto and its imports (imports first): the MCAP protobuf schema."""
    from google.protobuf import descriptor_pb2

    fds, seen = descriptor_pb2.FileDescriptorSet(), set()

    def add(f):
        if f.name not in seen:
            seen.add(f.name)
            for d in f.dependencies:
                add(d)
            f.CopyToProto(fds.file.add())

    add(cls.DESCRIPTOR.file)
    return fds.SerializeToString()


def write_mcap(doc: dict, root: Path, info: dict, out: Path) -> int:
    """Write mcap_plan as an MCAP with zstd chunks. Returns the number of messages written."""
    import importlib
    from mcap.writer import CompressionType, Writer

    part = out.with_name(out.name + ".part")
    classes, schemas, channels, n = {}, {}, {}, 0
    try:
        with part.open("wb") as fh:
            w = Writer(fh, compression=CompressionType.ZSTD)
            w.start(profile="", library="pai-mcap")
            for topic, schema, t_ns, fields in mcap_plan(doc, root):
                if schema not in classes:
                    short = schema.split(".", 1)[1]
                    cls = getattr(importlib.import_module(f"foxglove_schemas_protobuf.{short}_pb2"), short)
                    classes[schema] = cls
                    schemas[schema] = w.register_schema(
                        name=cls.DESCRIPTOR.full_name, encoding="protobuf", data=descriptor_set(cls)
                    )
                if topic not in channels:
                    channels[topic] = w.register_channel(
                        topic=topic, message_encoding="protobuf", schema_id=schemas[schema]
                    )
                w.add_message(
                    channel_id=channels[topic],
                    log_time=t_ns,
                    publish_time=t_ns,
                    data=classes[schema](**fields).SerializeToString(),
                )
                n += 1
            w.add_metadata(name=METADATA_NAME, data=mcap_metadata(doc, info))
            w.finish()
        os.replace(part, out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True, help="frames.json of extract_frames.py")
    ap.add_argument("--info", type=Path, help="info.json of lib/frames.sh (where the frames came from)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.suffix != ".mcap":
        ap.error("--out must end in .mcap")
    doc = json.loads(a.frames.read_text())
    info = json.loads(a.info.read_text()) if a.info else {}
    t0 = time.monotonic()
    n = write_mcap(doc, a.frames.parent, info, a.out)
    print(
        f"wrote {a.out}: {len(doc.get('frames') or [])} frames, {len(doc.get('cameras') or {})} cameras, {n} messages, "
        f"{a.out.stat().st_size / 2**20:.1f} MiB in {time.monotonic() - t0:.0f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
