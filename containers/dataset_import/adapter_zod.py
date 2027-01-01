#!/usr/bin/env python3
"""adapter_zod.py: the import adapter of the Zenseact Open Dataset (ZOD) Sequences (source zod, form frames, origin
staged) (docs/design/datasets.md D2).

Its camera is the front_blur stream: the images that Zenseact blurred, the only anonymisation of Sequences. The plan
reads only the folder names, so the operator's credentials never read the payload. Every path of the job comes from
the infos record, never from a listing. The format reference is the ZOD devkit 0.8.0, commit 601a3ef. The import runs
no devkit code.
Standard library at import: bin/data_stage.py and bin/data_import.py load it with python3 -I.
"""

from __future__ import annotations

import calendar
import datetime
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import dataset_adapters as A

TRAINVAL = {"full": "trainval-sequences-full.json", "mini": "trainval-sequences-mini.json"}
CAMERA = "camera_front_wide_120fov"
STREAM = "front_blur"  # the infos key of the front camera's blurred images
SIZE = (3848, 2168)  # the devkit's default frame size, when a frame of the infos gives none
INFOS_MAX = 512 << 20  # the infos JSON of every sequence is about 100 MB
TIME_SLACK_NS = 1_000_000  # the infos time and the file name time of a frame: both to the microsecond
READERS = 16  # frames read at the same time
SCENE_ID = re.compile(r"[0-9]{6}")
_TIME = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})[T ]([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,9}))?"
    r"(Z|[+-][0-9]{2}:?[0-9]{2})?"
)
LAYOUT = """\
  trainval-sequences-full.json   the infos JSON at the top (trainval-sequences-mini.json for --version mini)
  sequences/<ID>/camera_front_blur/<ID>_<car>_<UTC time>.jpg
                                 the blurred front camera of each sequence (ID: 6 digits)
  Stage what `zod download --subset sequences` extracted (the folder that holds the infos JSON); the other files of a
  sequence (lidar_velodyne/, oxts.hdf5, calibration.json, ...) can be there. The job checks each frame against the
  infos JSON."""


def utc_ns(text) -> int:
    """Nanoseconds after the epoch of an ISO 8601 time (no zone: UTC, as every ZOD time is). ValueError otherwise."""
    m = _TIME.fullmatch(text.strip()) if isinstance(text, str) else None
    if not m:
        raise ValueError("not an ISO 8601 time")
    y, mo, d, h, mi, s = (int(g) for g in m.groups()[:6])
    datetime.datetime(y, mo, d, h, mi, s)  # ValueError for a date or time that does not exist
    zone, offset = m[8] or "Z", 0
    if zone != "Z":
        hh, mm = int(zone[1:3]), int(zone[-2:])
        offset = (1 if zone[0] == "+" else -1) * (hh * 3600 + mm * 60)
    return (calendar.timegm((y, mo, d, h, mi, s, 0, 0, 0)) - offset) * 1_000_000_000 + int((m[7] or "").ljust(9, "0"))


def file_time_ns(path: str) -> int:
    """The UTC time of a ZOD file name, <sequence>_<car>_<time>.<ext> (the devkit's parse_datetime_from_filename)."""
    return utc_ns(PurePosixPath(path).name.rsplit(".", 1)[0].rsplit("_", 1)[-1])


def rel(path) -> str:
    """A path of the infos JSON: relative to the dataset root and inside it. ValueError otherwise."""
    if not isinstance(path, str) or not path or "\\" in path or "\0" in path:
        raise ValueError("not a relative path")
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("an absolute path or '..'")
    return p.as_posix()


def records(doc) -> list:
    """[(split, record)] of the train and val records of the infos JSON (the records of no split are left out)."""
    if not isinstance(doc, dict) or not all(isinstance(doc.get(k), list) for k in ("train", "val")):
        raise ValueError("the infos JSON has no train and val lists")
    out = [(split, r) for split in ("train", "val") for r in doc[split]]
    ids = [r.get("id") if isinstance(r, dict) else None for _, r in out]
    if not all(isinstance(i, str) and SCENE_ID.fullmatch(i) for i in ids) or len(set(ids)) < len(ids):
        raise ValueError("the infos JSON: each record has its own 6-digit sequence ID")
    return out


def _frames(record) -> list:
    got = record.get("camera_frames")
    frames = got.get(STREAM) if isinstance(got, dict) else None
    return frames if isinstance(frames, list) else []


# Only what the format reference documents. Each scan says whether its motion is compensated, so deskewed stays unknown.
PROFILE = {
    "cameras": [{"id": CAMERA, "lens": "fisheye", "width": SIZE[0], "height": SIZE[1], "extrinsic": True}],
    "camera_coverage": "front",
    "lidar": {"count": 3, "beams": [128, 16, 16], "point_times": True},
    "imu": {"present": True},
    "gnss": {"present": True},
    "ego_pose": {"source": "gnss_ins", "frame": "local"},
    "anonymisation": "blurred_by_provider",
}


class Zod(A.Adapter):
    source, form, origin, layout = "zod", "frames", "staged", LAYOUT
    cameras = (CAMERA,)
    shard_scenes = 10
    modification = "re-encoded from the JPEG frames to MP4 (H.264)"
    profile = PROFILE

    def scenes(self, listing) -> tuple:
        top, folders = listing.list("", delimiter=True)
        problems = (
            []
            if set(TRAINVAL.values()) & set(top)
            else [
                f"no {TRAINVAL['full']} or {TRAINVAL['mini']} at the top (if it is in a sub-folder, stage that folder)"
            ]
        )
        if "sequences/" not in folders:
            return [], problems + ["no folder sequences/"]
        _, seqs = listing.list("sequences/", delimiter=True)
        ids = sorted(f[len("sequences/") : -1] for f in seqs)
        problems += [f"sequences/{i[:40]}/: not a 6-digit sequence ID" for i in ids if not SCENE_ID.fullmatch(i)]
        found = [A.Scene(i) for i in ids if SCENE_ID.fullmatch(i)]
        return found, problems + ([] if found else ["no sequences/<ID>/ folder"])

    def fetch(self, origin, scenes: list, work: Path) -> list:
        import dataset_origin as O

        version, doc = None, None
        for v in ("full", "mini"):
            try:
                with origin.open(TRAINVAL[v]) as f:
                    data = f.read(INFOS_MAX + 1)
            except O.Missing:
                continue
            if len(data) > INFOS_MAX:
                raise ValueError(f"{TRAINVAL[v]}: more than {INFOS_MAX} bytes")
            version, doc = v, json.loads(data)
            break
        if doc is None:
            raise O.Missing(f"the staged origin has no {TRAINVAL['full']} or {TRAINVAL['mini']}")
        want = {s.id: s for s in scenes}
        picked = [(split, r) for split, r in records(doc) if r["id"] in want]
        files = work / "files"
        paths = set()
        for _, r in picked:
            for fr in _frames(r):
                try:
                    paths.add(rel(fr.get("filepath")))
                except (AttributeError, ValueError):
                    pass  # streams() refuses the scene

        def get(path: str) -> None:
            try:
                origin.download(path, files / path)
            except O.Missing:
                pass  # streams() refuses the scene that names it

        with ThreadPoolExecutor(READERS) as pool:
            list(pool.map(get, sorted(paths)))
        out = []
        for split, r in picked:
            d = work / "scenes" / r["id"]
            d.mkdir(parents=True)
            (d / "scene.json").write_text(json.dumps({"root": str(files), "frames": _frames(r)}))
            try:
                t0 = utc_ns(r.get("start_time"))
            except ValueError:
                t0 = None  # streams() refuses the scene
            out.append(
                A.Fetched(
                    want[r["id"]],
                    str(d),
                    t0,
                    {  # no exact time, no position and no car name
                        "dataset": "ZOD Sequences",
                        "version": version,
                        "split": split,
                        "stream": STREAM,
                        "anonymisation": "faces and licence plates blurred by Zenseact (Brighter AI)",
                    },
                )
            )
        return out

    def streams(self, fetched, cameras: list) -> dict:
        if CAMERA not in cameras:
            return {}
        from PIL import Image

        if fetched.time_base_ns is None:
            raise ValueError("the infos record has no start_time")
        scene = json.loads((Path(fetched.dir) / "scene.json").read_text())
        if not scene["frames"]:
            raise ValueError(f"the infos record has no camera_frames {STREAM}")
        out = []
        for n, fr in enumerate(scene["frames"]):
            try:
                if not isinstance(fr, dict):
                    raise ValueError("not a frame record")
                path = rel(fr.get("filepath"))
                t = file_time_ns(path)
                if abs(utc_ns(fr.get("time")) - t) > TIME_SLACK_NS:
                    raise ValueError("its infos time is not the time of its file name")
                local = Path(scene["root"]) / path
                if not local.is_file():
                    raise ValueError("not in the staged origin")
                try:
                    with Image.open(local, formats=["JPEG"]) as im:
                        got = im.size
                except Exception:  # noqa: BLE001  PIL raises OSError and others for a file that is no JPEG
                    raise ValueError("not a JPEG") from None
                size = (fr.get("width", SIZE[0]), fr.get("height", SIZE[1]))
                if got != size:
                    raise ValueError(f"{got[0]} x {got[1]}, not the infos size")
            except ValueError as e:  # by index: the file name holds the exact time and the car's code name
                raise ValueError(f"frame {n} of {STREAM}: {str(e)[:80]}") from None
            out.append(A.Frame(t - fetched.time_base_ns, str(local)))
        out.sort()
        if any(a.t_ns == b.t_ns for a, b in zip(out, out[1:])):
            raise ValueError(f"two frames of {STREAM} at one time")
        return {CAMERA: A.Camera(frames=tuple(out))}


ADAPTER = Zod()
