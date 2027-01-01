#!/usr/bin/env python3
"""dataset_nutables.py: a reader of the JSON tables of the nuScenes format, for each adapter whose provider documents
its data in that schema (docs/design/datasets.md D2).

Each file is data only: at most TABLE_MAX bytes, a list of objects, each field that the reader uses of its FIELDS
type. Standard library only. It runs no code of the dataset and follows no link: each file is opened by its fixed name.
"""

from __future__ import annotations

import bisect
import json
import math
import re
from pathlib import Path, PurePosixPath

TABLES = ("scene", "sample", "sample_data", "ego_pose", "calibrated_sensor", "sensor")
LABEL_TABLES = ("sample_annotation", "instance", "category")
LOG_TABLE, MAP_TABLE = "log", "map"  # read when the table folder has them
TABLE_MAX = 1 << 30  # bytes of one table file (the sample_data of the mini split is about 15 MB)
FOLDERS = ("samples", "sweeps")
_CHANNEL = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_NAME = re.compile(r"[^/\\\x00-\x1f]{1,255}")

# The fields that the reader uses of each table (a record may hold more)
_INT, _STR, _BOOL, _LIST = (int,), (str,), (bool,), (list,)
_TIME = (int, float)  # µs: an int, or a float of a whole number (MAN TruckScenes ego poses)
FIELDS = {
    "scene": {"token": _STR, "name": _STR, "log_token": _STR},
    "sample": {"token": _STR, "timestamp": _INT, "scene_token": _STR},
    "sample_data": {
        "token": _STR,
        "sample_token": _STR,
        "ego_pose_token": _STR,
        "calibrated_sensor_token": _STR,
        "timestamp": _INT,
        "is_key_frame": _BOOL,
        "filename": _STR,
        "width": _INT,
        "height": _INT,
    },
    "ego_pose": {"token": _STR, "timestamp": _TIME, "rotation": _LIST, "translation": _LIST},
    "calibrated_sensor": {"token": _STR, "sensor_token": _STR, "rotation": _LIST, "translation": _LIST},
    "sensor": {"token": _STR, "channel": _STR, "modality": _STR},
    "log": {"token": _STR, "location": _STR},
    "sample_annotation": {"token": _STR, "sample_token": _STR, "instance_token": _STR},
    "instance": {"token": _STR, "category_token": _STR},
    "category": {"token": _STR, "name": _STR},
    "map": {"token": _STR, "filename": _STR, "log_tokens": _LIST},
}


def _numbers(v, n: int) -> bool:
    return (
        isinstance(v, list)
        and len(v) == n
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) < 1e12 for x in v)
    )


def read_table(folder: Path, name: str, limit: int = TABLE_MAX) -> list:
    """The records of <folder>/<name>.json. ValueError for a file that is missing, over limit, not a list of objects,
    or with a field not of its FIELDS type."""
    path = Path(folder) / f"{name}.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{name}.json: not in the table folder")
    if path.stat().st_size > limit:
        raise ValueError(f"{name}.json: more than {limit} bytes")
    try:
        doc = json.loads(path.read_bytes())
    except ValueError:
        raise ValueError(f"{name}.json: not JSON") from None
    if not isinstance(doc, list):
        raise ValueError(f"{name}.json: not a list of records")
    fields = FIELDS.get(name, {"token": _STR})
    for n, rec in enumerate(doc):
        if not isinstance(rec, dict):
            raise ValueError(f"{name}.json record {n}: not an object")
        for k, types in fields.items():
            v = rec.get(k)
            if (
                not isinstance(v, types)
                or (types in (_INT, _TIME) and isinstance(v, bool))
                or (types is _TIME and isinstance(v, float) and not (math.isfinite(v) and v.is_integer()))
            ):
                raise ValueError(f"{name}.json record {n}: no {k} of its documented type")
    return doc


class Tables:
    """The tables of one table folder. labels: also the label tables. Log and map are read when the folder has them."""

    def __init__(self, folder: Path, labels: bool = True, limit: int = TABLE_MAX):
        self.folder = Path(folder)
        names = TABLES + (LABEL_TABLES if labels else ())
        names += tuple(t for t in (LOG_TABLE, MAP_TABLE) if (self.folder / f"{t}.json").is_file())
        self.t = {n: read_table(self.folder, n, limit) for n in names}
        self.by = {n: {r["token"]: r for r in recs} for n, recs in self.t.items()}
        self._scenes = {r["name"]: r for r in self.t["scene"]}
        self._channel = {}
        for c in self.t["calibrated_sensor"]:
            s = self.by["sensor"].get(c["sensor_token"])
            if s is None:
                raise ValueError("calibrated_sensor.json: a record names no sensor of sensor.json")
            self._channel[c["token"]] = s["channel"]
        self._frames: dict = {}
        self._poses = None
        for sd in self.t["sample_data"]:
            sample = self.by["sample"].get(sd["sample_token"])
            channel = self._channel.get(sd["calibrated_sensor_token"])
            if sample is None or channel is None:
                raise ValueError("sample_data.json: a record names no sample or no calibrated sensor")
            self._frames.setdefault((sample["scene_token"], channel), []).append(sd)

    def scene(self, name: str) -> dict:
        """The scene record of a scene name. ValueError when the tables have no such scene."""
        got = self._scenes.get(name)
        if got is None:
            raise ValueError(f"{str(name)[:40]!r}: not a scene of {self.folder.name}")
        return got

    def channel(self, sample_data: dict) -> str:
        return self._channel[sample_data["calibrated_sensor_token"]]

    def frames(self, name: str, channel: str) -> list:
        """The sample_data of a channel in the scene, in time order. ValueError for times that do not increase."""
        got = sorted(self._frames.get((self.scene(name)["token"], channel), ()), key=lambda r: r["timestamp"])
        if any(b["timestamp"] <= a["timestamp"] for a, b in zip(got, got[1:])):
            raise ValueError(f"{name} {channel}: two frames at one time")
        return got

    def path(self, sample_data: dict) -> str:
        """The file name of a sample_data, <folder>/<its channel>/<name>. ValueError for another one."""
        name, channel = sample_data["filename"], self.channel(sample_data)
        parts = PurePosixPath(name).parts
        if not (
            len(parts) == 3
            and parts[0] in FOLDERS
            and parts[1] == channel
            and _CHANNEL.fullmatch(channel)
            and _NAME.fullmatch(parts[2])
            and parts[2] not in (".", "..")
            and "\\" not in name
        ):
            raise ValueError(f"sample_data {sample_data['token'][:40]}: its file name is not <folder>/{channel}/<name>")
        return name

    def calibration(self, frames: list) -> dict:
        """The one calibrated sensor of a channel's frames: rotation w, x, y, z and translation in metres in the ego
        frame. ValueError for none, two, or values that are not numbers."""
        tokens = {sd["calibrated_sensor_token"] for sd in frames}
        if len(tokens) != 1:
            raise ValueError(f"{len(tokens)} calibrations of one channel in a scene, not 1")
        cal = self.by["calibrated_sensor"][tokens.pop()]
        if not (_numbers(cal["rotation"], 4) and _numbers(cal["translation"], 3)):
            raise ValueError("calibrated_sensor.json: a rotation or translation that is not numbers")
        return cal

    def pose(self, sample_data: dict) -> dict:
        """The ego pose of a sample_data. ValueError when the table has none, or its values are not numbers."""
        got = self.by["ego_pose"].get(sample_data["ego_pose_token"])
        if got is None or not (_numbers(got["rotation"], 4) and _numbers(got["translation"], 3)):
            raise ValueError(f"sample_data {sample_data['token'][:40]}: no ego pose of numbers")
        return got

    def log(self, name: str) -> dict:
        got = self.by.get(LOG_TABLE, {}).get(self.scene(name)["log_token"])
        if got is None:
            raise ValueError(f"{name}: its log is not in log.json")
        return got

    def poses_between(self, t0: int, t1: int) -> list:
        """[(UTC µs, rotation w x y z, translation)] of the ego poses from t0 to t1, in time order. ValueError for two
        poses at one time or values that are not numbers."""
        if self._poses is None:
            # sorted by the time alone: two records of one time would compare their dicts (TypeError)
            poses = sorted(((int(p["timestamp"]), p) for p in self.t["ego_pose"]), key=lambda x: x[0])
            if any(b[0] == a[0] for a, b in zip(poses, poses[1:])):
                raise ValueError("ego_pose.json: two poses at one time")
            self._poses = poses
        times = [t for t, _ in self._poses]
        out = []
        for t, p in self._poses[bisect.bisect_left(times, t0) : bisect.bisect_right(times, t1)]:
            if not (_numbers(p["rotation"], 4) and _numbers(p["translation"], 3)):
                raise ValueError(f"ego_pose {p['token'][:40]}: a rotation or translation that is not numbers")
            out.append((t, p["rotation"], p["translation"]))
        return out

    def map_file(self, name: str):
        """The file name of the map table's map of the scene's log (maps/<name>), or None without one."""
        log = self.scene(name)["log_token"]
        for m in self.t.get(MAP_TABLE, ()):
            if log in m["log_tokens"]:
                p = PurePosixPath(m["filename"])
                if not (len(p.parts) == 2 and p.parts[0] == "maps" and _NAME.fullmatch(p.parts[1])):
                    raise ValueError("map.json: a file name that is not maps/<name>")
                return m["filename"]
        return None

    def tracks(self, name: str) -> dict:
        """{instance token: (category name, [the times of its annotated samples, in order])} of the scene."""
        scene, out = self.scene(name)["token"], {}
        for a in self.t["sample_annotation"]:
            sample = self.by["sample"].get(a["sample_token"])
            if sample is None or sample["scene_token"] != scene:
                continue
            inst = self.by["instance"].get(a["instance_token"])
            cat = self.by["category"].get(inst["category_token"]) if inst else None
            if cat is None:
                raise ValueError("sample_annotation.json: a record names no instance or category")
            out.setdefault(a["instance_token"], (cat["name"], []))[1].append(sample["timestamp"])
        return {k: (c, sorted(ts)) for k, (c, ts) in out.items()}

    def time_base_us(self, name: str, channels) -> int:
        """The first frame time of the scene among the channels (UTC µs). ValueError when none has a frame."""
        firsts = [f[0]["timestamp"] for c in channels if (f := self.frames(name, c))]
        if not firsts:
            raise ValueError(f"{name}: no frame of {', '.join(channels)}")
        return min(firsts)
