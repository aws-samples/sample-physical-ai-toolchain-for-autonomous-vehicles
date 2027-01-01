#!/usr/bin/env python3
"""The facts of each AlpaSim rollout that results-summary.json does not keep: event times in the scored window, motion
and kinematics. Standard library, loaded by path, Python 3.10+. AlpaSim's containers write the parquet and rollout.asl,
so both are untrusted. R-CONF: main() prints counts of rollouts only.
"""

from __future__ import annotations

import bisect
import importlib.util
import json
import math
import re
import statistics
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MC = _load("_pai_rf_metric_contract", HERE / "metric_contract.py")
# ego_motion.py is next to this file on the GPU host, one folder up in the checkout and the library's Report job
EM = _load(
    "_pai_rf_ego_motion",
    next(
        (p for p in (HERE / "ego_motion.py", HERE.parent / "ego_motion.py") if p.is_file()),
        HERE.parent / "ego_motion.py",
    ),
)
# a flag at each step: its max over the scored window is the rollout's
EVENTS = tuple(n for n, e in MC.load()["metrics"].items() if e["kind"] == "event" and "*" not in n)
FILE = "rollout-facts.json"
FACTS_V = MOTION_V = KINEMATICS_V = 1
EVENTS_V = 2  # with n_frames and spans
# per metric, and span metrics per rollout: a rollout with more keeps the first
SPANS_MAX = 64
# A copy of alpasim_library.py MIN_GT_DISTANCE_M (AlpaSim's min_gt_distance_for_full_score_m): this file runs on the GPU
# host without it, and a test compares the copies
MAX_DIST_TO_GT_M = MC.MAX_DIST_TO_GT_M
MIN_GT_DISTANCE_M = 5.0
# metres: less in the scored window is no motion (the repository's own limit)
NO_MOTION_M = 1.0
# The IDs name videos/<scene>/<rollout>/ folders: run_alpasim.sh upload_videos takes these characters only
ID_RE = re.compile(r"[A-Za-z0-9@=._-]{1,160}")
COLUMNS = ("name", "timestamps_us", "values", "clipgt_id", "rollout_id")
# AlpaSim's scene_key (<clip>@t0=<start>), kept as clipgt_id
SCENE_COLUMN = "scene_key"
MAX_ROWS = 5_000_000
MAX_ROLLOUTS = 10_000
MAX_US = 10**16


def is_id(v) -> bool:
    """A clipgt_id or rollout_id that can name a folder of videos/."""
    return isinstance(v, str) and bool(ID_RE.fullmatch(v)) and v not in (".", "..")


def _us(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_US


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# --- the host side ---------------------------------------------------------------------------------------------
def series(rows) -> dict:
    """{(clipgt_id, rollout_id): {name: {t_us: value or None}}} of long-form rows. A value that is not finite is None:
    the step is there, the value is not. Raise ValueError on another form or past the limits."""
    out: dict = {}
    for n, r in enumerate(rows, 1):
        if n > MAX_ROWS:
            raise ValueError(f"more than {MAX_ROWS} rows")
        name, t, v, clip, rollout = (r.get(k) for k in COLUMNS)
        if not (
            isinstance(name, str) and MC.METRIC_RE.fullmatch(name) and _us(t) and is_id(clip) and is_id(rollout)
        ) or not (v is None or isinstance(v, (int, float)) and not isinstance(v, bool)):
            raise ValueError(
                f"unexpected row name={str(name)[:96]!r} timestamps_us={str(t)[:24]!r} "
                f"clipgt_id={str(clip)[:64]!r} rollout_id={str(rollout)[:64]!r}"
            )
        one = out.setdefault((clip, rollout), {})
        if len(out) > MAX_ROLLOUTS:
            raise ValueError(f"more than {MAX_ROLLOUTS} rollouts")
        steps = one.setdefault(name, {})
        if t in steps:
            raise ValueError(f"{name} twice at {t} in rollout {rollout}")
        steps[t] = float(v) if _finite(v) else None
    return out


def _spans_of(frames: list, on, window: set) -> list:
    """[[from, to, counted], …] of each run of frames where on(t) holds, split at the edges of the scored window. A
    span outside it is not counted: AlpaSim does not score it."""
    out: list = []
    for i, t in enumerate(frames):
        if not on(t):
            continue
        counted = t in window
        if out and out[-1][1] == i - 1 and out[-1][2] == counted:
            out[-1][1] = i
        elif len(out) < SPANS_MAX:
            out.append([i, i, counted])
        else:
            break
    return out


def rollout(values: dict) -> dict:
    """The events and motion blocks of one rollout. The window follows AlpaSim's aggregation at ALPASIM_REF, so that a
    time is that of an event that AlpaSim counts: the steps before the first eval_relevant > 0 (the warm-up) go, then
    the steps after the first collision_any or offroad > 0, then after the first dist_to_gt_trajectory >=
    MAX_DIST_TO_GT_M (each cut step stays). So a rear contact first ends the window, and a later front contact
    (collision_at_fault) has no time (aggregation/processing.py DEFAULT_MODIFIERS)."""
    if "eval_relevant" not in values:
        raise ValueError("a rollout without eval_relevant rows (another AlpaSim form)")
    # the video's frames: one per ego trajectory step, which the eval_relevant row has (eval/scenario_evaluator.py)
    steps = sorted({t for s in values.values() for t in s})
    frames = sorted(values["eval_relevant"])

    def at(name: str, t: int):
        return values.get(name, {}).get(t)

    def above(name: str, t: int, limit: float = 0.0) -> bool:
        v = at(name, t)
        return v is not None and v > limit

    def flag(name: str, t: int) -> bool:  # collision_at_fault is AlpaSim's combined event of the step
        if name == "collision_at_fault":
            return above("collision_front", t) or above("collision_lateral", t)
        return above(name, t)

    relevant = next((t for t in steps if above("eval_relevant", t)), None)
    kept = [t for t in steps if relevant is None or t >= relevant]
    for stop in (
        lambda t: above("collision_any", t) or above("offroad", t),
        lambda t: at("dist_to_gt_trajectory", t) is not None and at("dist_to_gt_trajectory", t) >= MAX_DIST_TO_GT_M,
    ):
        cut = next((t for t in kept if stop(t)), None)
        kept = [t for t in kept if cut is None or t <= cut]
    hits = {m: next((t for t in kept if flag(m, t)), None) for m in EVENTS}
    window = set(kept)
    spans = {m: got for m in EVENTS for got in (_spans_of(frames, lambda t, m=m: flag(m, t), window),) if got}
    gaps = [b - a for a, b in zip(frames, frames[1:])]
    handover, last = kept[0], kept[-1]
    events = {
        "v": EVENTS_V,
        "first_us": frames[0],
        "handover_us": handover,
        "last_us": last,
        "step_us": round(statistics.median(gaps)) if gaps else None,
        "metrics": {m: {"t_us": t, "index": bisect.bisect_left(frames, t)} for m, t in hits.items() if t is not None},
        "n_frames": len(frames),
        "spans": spans,
    }
    ends = [at(m, t) for m in ("dist_traveled_m", "dist_to_gt_location") for t in (handover, last)]
    if None in ends:
        motion = {"v": MOTION_V, "driven_m": None, "logged_min_m": None, "no_motion": None}
    else:
        d0, d1, g0, g1 = ends
        driven = d1 - d0
        logged = max(0.0, g1 - g0 - abs(driven))  # a lower bound: the parquet has no logged position
        motion = {
            "v": MOTION_V,
            "driven_m": round(driven, 3),
            "logged_min_m": round(logged, 3),
            "no_motion": driven < NO_MOTION_M and logged >= MIN_GT_DISTANCE_M,
        }
    return {"events": events, "motion": motion}


# --- rollout.asl: the logged path, the ego's poses and the controller's states ----------------------------------
# AlpaSim's log: each LogEntry after its 4-byte big-endian size. A small wire-format decoder reads only these entries
# and fields, at the field numbers of the protos at the pin (a test compares them with a local clone).
ASL = "rollout.asl"
# LogEntry's oneof (logging.proto)
ASL_ENTRIES = {"rollout_metadata": 1, "actor_poses": 2, "controller_return": 15}
ASL_FIELDS = {
    "RolloutMetadata": {"transform_ego_coords_rig_to_aabb": 6, "ego_rig_recorded_ground_truth_trajectory": 7},
    "ActorPoses": {"timestamp_us": 1, "actor_poses": 2},
    "ActorPose": {"actor_id": 1, "actor_pose": 2},
    "Trajectory": {"poses": 1},
    "PoseAtTime": {"pose": 1, "timestamp_us": 2},
    "Pose": {"vec": 1, "quat": 2},
    "Vec3": {"x": 1, "y": 2, "z": 3},
    "Quat": {"w": 1, "x": 2, "y": 3, "z": 4},
    "RunControllerAndVehicleModelResponse": {"states": 6},
    "PropagatedState": {"timestamp_us": 1, "dynamic_state": 4},
    "DynamicState": {"linear_acceleration": 3},
}
_F = ASL_FIELDS
MAX_ASL_BYTES = 16 * 1024**3  # a rollout's log with its camera images (skipped unread)
MAX_ENTRY_BYTES = 64 * 1024**2  # one entry that is read
MAX_ASL_POSES = 1_000_000  # poses and states of one rollout


def _varint(b: bytes, i: int) -> tuple[int, int]:
    n = shift = 0
    while True:
        if i >= len(b) or shift > 63:
            raise ValueError("a truncated protobuf varint")
        c = b[i]
        n, i, shift = n | (c & 0x7F) << shift, i + 1, shift + 7
        if c < 0x80:
            return n, i


def fields(b: bytes) -> list[tuple[int, object]]:
    """(field number, value) of one protobuf message, in order: an int (varint, fixed64), a float (fixed32) or bytes.
    ValueError on a malformed message."""
    out, i = [], 0
    while i < len(b):
        key, i = _varint(b, i)
        num, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire in (1, 5):
            w = 8 if wire == 1 else 4
            if i + w > len(b):
                raise ValueError("a truncated protobuf field")
            v = int.from_bytes(b[i : i + w], "little") if wire == 1 else struct.unpack_from("<f", b, i)[0]
            i += w
        elif wire == 2:
            n, i = _varint(b, i)
            if i + n > len(b):
                raise ValueError("a truncated protobuf field")
            v, i = b[i : i + n], i + n
        else:
            raise ValueError(f"protobuf wire type {wire}")
        out.append((num, v))
    return out


def _one(fs: list, num: int, kind: type, default=None):
    """The last value of field num (protobuf: the last one wins). ValueError for another type than kind."""
    v = default
    for n, x in fs:
        if n == num:
            if not isinstance(x, kind):
                raise ValueError(f"protobuf field {num} of another type")
            v = x
    return v


def _many(fs: list, num: int) -> list[bytes]:
    return [x for n, x in fs if n == num and isinstance(x, bytes)]


def _pose(b: bytes) -> tuple:
    """(x, y, z, qw, qx, qy, qz) of a common.Pose (proto3 leaves out a 0)."""
    fs = fields(b)
    v, q = (fields(_one(fs, _F["Pose"][k], bytes, b"")) for k in ("vec", "quat"))
    return (*(_one(v, _F["Vec3"][k], float, 0.0) for k in "xyz"), *(_one(q, _F["Quat"][k], float, 0.0) for k in "wxyz"))


def _stamped(fs: list, name: str) -> int:
    t = _one(fs, _F[name]["timestamp_us"], int, 0)
    if t > MAX_US:
        raise ValueError("a timestamp out of range")
    return t


def read_asl(path: Path) -> dict:
    """The parts of one rollout.asl that the kinematics need. The EGO poses are in the box frame, the logged path and
    the accelerations in the rig frame. A truncated last entry ends the read, as AlpaSim's own reader does. ValueError
    past the limits."""
    size = path.stat().st_size
    if size > MAX_ASL_BYTES:
        raise ValueError(f"{ASL} larger than {MAX_ASL_BYTES} bytes")
    out: dict = {"rig_to_box": None, "logged": [], "ego": [], "accel": []}
    wanted = set(ASL_ENTRIES.values())
    with open(path, "rb") as f:
        while True:
            head = f.read(4)
            n = int.from_bytes(head, "big") if len(head) == 4 else -1
            start = f.tell()
            if n < 0 or start + n > size:
                break
            peek = f.read(min(n, 10))
            if not peek or _varint(peek, 0)[0] >> 3 not in wanted:
                f.seek(start + n)
                continue
            if n > MAX_ENTRY_BYTES:
                raise ValueError(f"an entry of {ASL} larger than {MAX_ENTRY_BYTES} bytes")
            for num, body in fields(peek + f.read(n - len(peek))):
                if isinstance(body, bytes):
                    _entry(num, fields(body), out)
            if sum(len(out[k]) for k in ("logged", "ego", "accel")) > MAX_ASL_POSES:
                raise ValueError(f"more than {MAX_ASL_POSES} poses in {ASL}")
    return out


def _entry(num: int, fs: list, out: dict) -> None:
    """One read entry of a LogEntry into read_asl's parts."""
    if num == ASL_ENTRIES["rollout_metadata"]:
        md = _F["RolloutMetadata"]
        out["rig_to_box"] = _pose(_one(fs, md["transform_ego_coords_rig_to_aabb"], bytes, b""))
        traj = fields(_one(fs, md["ego_rig_recorded_ground_truth_trajectory"], bytes, b""))
        out["logged"] = []
        for b in _many(traj, _F["Trajectory"]["poses"]):
            pt = fields(b)
            out["logged"].append((_stamped(pt, "PoseAtTime"), _pose(_one(pt, _F["PoseAtTime"]["pose"], bytes, b""))))
    elif num == ASL_ENTRIES["actor_poses"]:
        t = _stamped(fs, "ActorPoses")
        for b in _many(fs, _F["ActorPoses"]["actor_poses"]):
            ap = fields(b)
            if _one(ap, _F["ActorPose"]["actor_id"], bytes, b"") == b"EGO":
                out["ego"].append((t, _pose(_one(ap, _F["ActorPose"]["actor_pose"], bytes, b""))))
    elif num == ASL_ENTRIES["controller_return"]:
        for b in _many(fs, _F["RunControllerAndVehicleModelResponse"]["states"]):
            st = fields(b)
            dyn = fields(_one(st, _F["PropagatedState"]["dynamic_state"], bytes, b""))
            acc = fields(_one(dyn, _F["DynamicState"]["linear_acceleration"], bytes, b""))
            out["accel"].append(
                (
                    _stamped(st, "PropagatedState"),
                    _one(acc, _F["Vec3"]["x"], float, 0.0),
                    _one(acc, _F["Vec3"]["y"], float, 0.0),
                )
            )


def _unit(q: tuple) -> tuple:
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q) if n > 0 and math.isfinite(n) else (1.0, 0.0, 0.0, 0.0)


def _rotate(q: tuple, v: tuple) -> tuple:
    """The vector v rotated by the unit quaternion q (w, x, y, z)."""
    w, x, y, z = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx)


def _mul(a: tuple, b: tuple) -> tuple:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def to_box(pose: tuple, rig_to_box: tuple) -> tuple:
    """A rig pose moved to the box: pose @ rig_to_box (AlpaSim's Trajectory.transform with is_relative=True)."""
    q, qt = _unit(pose[3:]), _unit(rig_to_box[3:])
    off = _rotate(q, rig_to_box[:3])
    return (*(p + o for p, o in zip(pose[:3], off)), *_mul(q, qt))


def _planar(t: int, pose: tuple) -> tuple:
    """(t_us, x, y, yaw) of a pose."""
    w, x, y, z = _unit(pose[3:])
    return (t, pose[0], pose[1], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def kinematics(asl: dict, handover_us, last_us) -> dict | None:
    """The kinematics block of one rollout over the scored window, one estimator for both sides (ego_motion.pair).
    Both come from poses, because the log has poses only. The controller's accelerations are a cross-check only."""
    if not (_us(handover_us) and _us(last_us)) or asl.get("rig_to_box") is None:
        return None
    ego = [_planar(t, p) for t, p in asl["ego"]]
    logged = [_planar(t, to_box(p, asl["rig_to_box"])) for t, p in asl["logged"]]
    got = EM.pair(ego, logged, handover_us, last_us)
    if got is None:
        return None
    ctl = EM.from_acceleration(asl["accel"], *got["window_us"]) if asl["accel"] else None
    return {"v": KINEMATICS_V, **got, "controller": ctl}


def asl_path(root: Path, clip: str, rid: str) -> Path | None:
    """<root>/<scene_key>/<rollout_id>/rollout.asl (runtime/event_loop.py) when it is a file there, not a link and
    not through one."""
    p = root / clip / rid / ASL
    if any(q.is_symlink() for q in (root, root / clip, root / clip / rid, p)) or not p.is_file():
        return None
    return p


def facts(rows, rollouts: Path | None = None) -> dict:
    """rollout-facts.json of long-form rows, sorted by the IDs. kinematics is None without the rollouts dir, a readable
    rollout.asl or a scored window."""
    got = series(rows)
    out = []
    for clip, rid in sorted(got):
        one = rollout(got[(clip, rid)])
        ev, k = one["events"], None
        p = asl_path(rollouts, clip, rid) if rollouts is not None else None
        if p is not None:
            try:
                k = kinematics(read_asl(p), ev["handover_us"], ev["last_us"])
            except (OSError, ValueError):
                k = None
        out.append({"clipgt_id": clip, "rollout_id": rid, **one, "kinematics": k})
    return {"v": FACTS_V, "kind": "rollout-facts", "rollouts": out}


def read_rows(parquet: Path):
    """The COLUMNS of AlpaSim's long-form metrics as mappings (clipgt_id from SCENE_COLUMN). Polars first, as
    metric_contract.aggregations says."""
    src = [SCENE_COLUMN if c == "clipgt_id" else c for c in COLUMNS]
    try:
        import polars as pl
    except ImportError:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(parquet))
        if pf.metadata.num_rows > MAX_ROWS:
            raise ValueError(f"{parquet}: more than {MAX_ROWS} rows")
        t = pq.read_table(str(parquet), columns=src)
        cols = [t.column(c).to_pylist() for c in src]
    else:
        df = pl.read_parquet(str(parquet), columns=src, n_rows=MAX_ROWS + 1)
        if df.height > MAX_ROWS:
            raise ValueError(f"{parquet}: more than {MAX_ROWS} rows")
        cols = [df[c].to_list() for c in src]
    return (dict(zip(COLUMNS, r)) for r in zip(*cols))


# --- the readers' side -----------------------------------------------------------------------------------------
def _int_or_none(v) -> bool:
    return v is None or _us(v)


def _version(block, v: int) -> bool:
    return isinstance(block, dict) and type(block.get("v")) is int and block["v"] == v


def _spans(raw, n_frames: int) -> dict | None:
    """The checked spans of events v2 (frame indices in order, apart, below n_frames), else None."""
    if not isinstance(raw, dict) or len(raw) > SPANS_MAX:
        return None
    out = {}
    for m, spans in raw.items():
        if not (isinstance(m, str) and MC.METRIC_RE.fullmatch(m) and isinstance(spans, list)):
            return None
        if not 0 < len(spans) <= SPANS_MAX:
            return None
        prev = -1
        for x in spans:
            ok = isinstance(x, list) and len(x) == 3 and type(x[0]) is int and type(x[1]) is int
            if not (ok and type(x[2]) is bool and prev < x[0] <= x[1] < n_frames):
                return None
            prev = x[1]
        out[m] = [list(x) for x in spans]
    return out


def entry(e) -> dict | None:
    """One entry of rollout-facts.json in its checked form, else None. It also reads its own output again: the batch
    keeps it in runs.json, and mining checks it there."""
    if not isinstance(e, dict) or not (is_id(e.get("clipgt_id")) and is_id(e.get("rollout_id"))):
        return None
    ev, mo = e.get("events"), e.get("motion")
    keys = ("first_us", "handover_us", "last_us", "step_us")
    n = ev.get("n_frames") if _version(ev, EVENTS_V) else None
    spans = _spans(ev.get("spans"), n) if type(n) is int and 0 < n <= MAX_ROWS else None
    if not (
        spans is not None
        and all(_int_or_none(ev.get(k)) for k in keys)
        and isinstance(ev.get("metrics"), dict)
        and all(
            isinstance(m, str)
            and MC.METRIC_RE.fullmatch(m)
            and isinstance(x, dict)
            and _us(x.get("t_us"))
            and _us(x.get("index"))
            # index n: the event's step comes after the video's last frame (a metric row past the ego's)
            and x["index"] <= n
            for m, x in ev["metrics"].items()
        )
    ):
        ev = None
    else:
        ev = {
            "v": EVENTS_V,
            **{k: ev.get(k) for k in keys},
            "metrics": {m: {"t_us": x["t_us"], "index": x["index"]} for m, x in ev["metrics"].items()},
            "n_frames": n,
            "spans": spans,
        }
    if not (
        _version(mo, MOTION_V)
        and all(mo.get(k) is None or _finite(mo.get(k)) for k in ("driven_m", "logged_min_m"))
        and mo.get("no_motion") in (True, False, None)
    ):
        mo = None
    else:
        mo = {"v": MOTION_V, **{k: mo.get(k) for k in ("driven_m", "logged_min_m", "no_motion")}}
    return {"clipgt_id": e["clipgt_id"], "rollout_id": e["rollout_id"], "events": ev, "motion": mo}


def check(doc) -> dict:
    """{(clipgt_id, rollout_id): entry} of a rollout-facts.json document. {} for another form or a later version."""
    ro = doc.get("rollouts") if _version(doc, FACTS_V) else None
    out: dict = {}
    for e in ro[:MAX_ROLLOUTS] if isinstance(ro, list) else []:
        got = entry(e)
        if got is not None:
            out.setdefault((got["clipgt_id"], got["rollout_id"]), got)
    return out


def kinematics_entry(k) -> dict | None:
    """A kinematics block in its checked form (ego_motion.checked for each side), else None."""
    if not (
        _version(k, KINEMATICS_V)
        and k.get("estimator") == "poses"
        and k.get("rms") == "unweighted"
        and _finite(k.get("step_ms"))
        and type(k.get("parts")) is int
        and isinstance(k.get("window_us"), list)
        and len(k["window_us"]) == 2
        and all(_us(t) for t in k["window_us"])
    ):
        return None
    sides = {w: EM.checked(k.get(w)) for w in ("driver", "log")}
    ctl = k.get("controller")
    ctl = None if ctl is None else EM.checked(ctl, EM.ACCEL_MEASURES)
    if None in sides.values() or (k.get("controller") is not None and ctl is None):
        return None
    return {
        "v": KINEMATICS_V,
        "estimator": "poses",
        "rms": "unweighted",
        "step_ms": float(k["step_ms"]),
        "window_us": list(k["window_us"]),
        "parts": k["parts"],
        **sides,
        "controller": ctl,
    }


def own_measures(doc) -> dict:
    """{(clipgt_id, rollout_id): checked kinematics} of a rollout-facts.json document. The batch keeps these apart from
    the metric contract: no gate reads them."""
    ro = doc.get("rollouts") if _version(doc, FACTS_V) else None
    out: dict = {}
    for e in ro[:MAX_ROLLOUTS] if isinstance(ro, list) else []:
        if isinstance(e, dict) and is_id(e.get("clipgt_id")) and is_id(e.get("rollout_id")):
            k = kinematics_entry(e.get("kinematics"))
            if k is not None:
                out.setdefault((e["clipgt_id"], e["rollout_id"]), k)
    return out


def checked(doc) -> dict:
    """rollout-facts.json of the file of a plugin run's measure sandbox, read by the host's own python: each entry
    checked and sorted as facts() writes them. A refused entry and a second entry of one rollout are left out."""
    ro = doc.get("rollouts") if _version(doc, FACTS_V) and doc.get("kind") == "rollout-facts" else None
    if not isinstance(ro, list) or len(ro) > MAX_ROLLOUTS:
        raise ValueError(f"not a rollout-facts document of version {FACTS_V} with at most {MAX_ROLLOUTS} rollouts")
    out: dict = {}
    for e in ro:
        got = entry(e)
        if got is None or (got["clipgt_id"], got["rollout_id"]) in out:
            continue
        ev, mo = got["events"], got["motion"]
        out[(got["clipgt_id"], got["rollout_id"])] = {
            "clipgt_id": got["clipgt_id"],
            "rollout_id": got["rollout_id"],
            "events": ev,
            "motion": mo,
            "kinematics": kinematics_entry(e.get("kinematics")),
        }
    return {"v": FACTS_V, "kind": "rollout-facts", "rollouts": [out[k] for k in sorted(out)]}


def cue(e, metric: str) -> dict | None:
    """{at_s, video_s} of an event metric in a checked entry: the seconds after the handover and in the video. None
    without a time."""
    ev = e.get("events") if isinstance(e, dict) else None
    x = (ev.get("metrics") or {}).get(metric) if isinstance(ev, dict) else None
    if x is None or ev.get("handover_us") is None:
        return None
    step = ev.get("step_us")
    return {
        "at_s": round((x["t_us"] - ev["handover_us"]) / 1e6, 3),
        "video_s": round(x["index"] * step / 1e6, 3) if step else None,
    }


def end_cue(e) -> dict | None:
    """{at_s, video_s} of the last scored step: on a rollout that left the logged path, where AlpaSim stopped scoring.
    video_s counts whole steps from first_us."""
    ev = e.get("events") if isinstance(e, dict) else None
    if not isinstance(ev, dict) or ev.get("handover_us") is None or ev.get("last_us") is None:
        return None
    step, first = ev.get("step_us"), ev.get("first_us")
    return {
        "at_s": round((ev["last_us"] - ev["handover_us"]) / 1e6, 3),
        "video_s": round(round((ev["last_us"] - first) / step) * step / 1e6, 3) if step and first is not None else None,
    }


def video_len(e) -> float | None:
    """The video's length in seconds: n_frames, one per median step. None without a step."""
    ev = e.get("events") if isinstance(e, dict) else None
    n, step = (ev.get("n_frames"), ev.get("step_us")) if isinstance(ev, dict) else (None, None)
    return round(n * step / 1e6, 3) if type(n) is int and n > 0 and type(step) is int and step > 0 else None


def after_cut(e) -> dict:
    """{metric: {at_s, video_s}} of each event that held only after AlpaSim stopped scoring: AlpaSim's value is 0
    while the video shows it."""
    ev = e.get("events") if isinstance(e, dict) else None
    spans = ev.get("spans") if isinstance(ev, dict) else None
    if not isinstance(spans, dict) or not ev.get("step_us") or None in (ev.get("first_us"), ev.get("last_us")):
        return {}
    step, first, hand = ev["step_us"], ev["first_us"], ev.get("handover_us")
    end = round((ev["last_us"] - first) / step)  # the frame of the last scored step
    out = {}
    for m, got in spans.items():
        if any(x[2] for x in got):
            continue
        x = next((x for x in got if x[0] > end), None)
        if x is not None:
            out[m] = {
                "at_s": round((first + x[0] * step - hand) / 1e6, 3) if hand is not None else None,
                "video_s": round(x[0] * step / 1e6, 3),
            }
    return out


# bytes of the file that check reads (the measure sandbox's /mnt/out is smaller)
MAX_FILE_BYTES = 256 * 1024**2


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    check_file = len(args) == 3 and args[0] == "check"
    if len(args) not in (2, 3):
        print(
            "usage: rollout_facts.py <metrics_unprocessed.parquet> <rollout-facts.json> [<rollouts dir>]\n"
            "       rollout_facts.py check <rollout-facts.json of the measure sandbox> <rollout-facts.json>",
            file=sys.stderr,
        )
        return 2
    try:
        if check_file:
            with open(args[1], "rb") as f:
                data = f.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise ValueError(f"more than {MAX_FILE_BYTES} bytes")
            src = json.loads(data.decode("utf-8"))
            doc = checked(src if isinstance(src, dict) else {})
        else:
            doc = facts(read_rows(Path(args[0])), Path(args[2]) if len(args) == 3 else None)
    except Exception as e:  # also a reader's own error (a missing column): one line for the runner's log
        why = " ".join(str(e).split())[:300]
        print(f"ERROR: {type(e).__name__}: {why}", file=sys.stderr)
        return 1
    out = Path(args[2] if check_file else args[1])
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    kin = sum(1 for r in doc["rollouts"] if r["kinematics"])
    with_kin = check_file or len(args) == 3
    print(f"{FILE}: {len(doc['rollouts'])} rollout(s)" + (f", {kin} with kinematics" if with_kin else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
