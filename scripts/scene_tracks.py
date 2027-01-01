#!/usr/bin/env python3
"""scene_tracks.py — the cuboid tracks of a NuRec scene (USDZ) and what one of its cameras sees of them; the input and
scene of a finished `launch nurec` run, for a harvest that reuses that scene (NUREC_RUN). Stdlib only: the CLI
(pipeline_cli/lib/scene_tracks.py, `pai runs tracks`), bin/run-gpu.sh and run_nurec.sh load it.

  tracks <usdz> [--camera <id> [--at <s>]] [--json]
        without --camera: every track (class, time span, motion, box)
        --camera: each track that the camera sees, at its largest view over the scene (sampled every SAMPLE_S)
        --camera --at: the tracks that the camera sees at <s> seconds after its first frame (the time of a
        nurec-render video of the scene's own rig)
  source <run.json>
        KEY=VALUE lines of a finished nurec run: the input that it reconstructed (CLIP_ID and HF_DATASET_REV, or
        DATASET_S3 and AUTOLABEL_RUN) and its scene (USDZ_S3, USDZ_SHA256). Exit 2 when the run cannot be reused

The view of a track is its box: the 8 corners and the centre, the 9 points that Asset Harvester's NCore parser
projects. `fit` says what its view checks would make of that frame: whole (every point in the image and a crop of at
least AH_MIN_AREA of it), small (in the image, a smaller crop) or cut (a point outside the image or behind the camera).
The harvest picks its own frames from every camera of HARVEST_CAMERAS; a whole view in one camera is a good sign, not
a promise.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile

TRACKS_MEMBER = "sequence_tracks.json"
RIG_MEMBER = "rig_trajectories.json"
# The largest member read into memory (pipeline_cli/lib/desktop.py RIG_JSON_MAX)
MEMBER_MAX = 64 << 20
# Asset Harvester's crop_min_area_ratio at AH_REF: it drops a box crop smaller than this part of the image, and it needs
# all 9 projected points of the box
AH_MIN_AREA = 0.002
# seconds between the samples of the largest-view search
SAMPLE_S = 0.5
# Less motion from the first to the last pose = static (scene_edit_usdz.py STATIC_DISPLACEMENT_M)
STATIC_DISPLACEMENT_M = 1.0
TRACK_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
S3_URI = re.compile(r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/[A-Za-z0-9._/=-]+")
AUTOLABEL_TRACKS = re.compile(r"s3://[^/]+/runs/stage=autolabel/dt=[0-9-]+/run_id=([0-9a-z]{26})/cuboids\.json")


class SceneError(ValueError):
    """A scene or run record that this module cannot read."""


# --- Geometry (lists, no numpy) ---------------------------------------------------------------------------------
def _matrix(m) -> tuple[list[list[float]], list[float]]:
    """A 4x4 rigid transform -> (rotation rows, translation)."""
    try:
        rot = [[float(m[i][j]) for j in range(3)] for i in range(3)]
        return rot, [float(m[i][3]) for i in range(3)]
    except (TypeError, IndexError, ValueError) as e:
        raise SceneError(f"not a 4x4 transform: {str(m)[:60]}") from e


def _inverse_apply(rot, t, p) -> list[float]:
    """The point p of the outer frame in the inner frame of the transform (rot, t): rot^T (p - t)."""
    d = [p[0] - t[0], p[1] - t[1], p[2] - t[2]]
    return [rot[0][i] * d[0] + rot[1][i] * d[1] + rot[2][i] * d[2] for i in range(3)]


def _quat_rotate(q, v) -> list[float]:
    """v rotated by the unit quaternion q = (qx, qy, qz, qw)."""
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]


def _lerp_index(ts: list[int], t: int) -> tuple[int, float] | None:
    """(i, f): t lies between ts[i] and ts[i + 1] at fraction f; None outside [ts[0], ts[-1]]."""
    if not ts or t < ts[0] or t > ts[-1]:
        return None
    lo, hi = 0, len(ts) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ts[mid] <= t:
            lo = mid
        else:
            hi = mid
    if hi == lo or ts[hi] == ts[lo]:
        return lo, 0.0
    return lo, (t - ts[lo]) / (ts[hi] - ts[lo])


def _pose_at(ts: list[int], poses: list, t: int) -> tuple[list[float], list[float]] | None:
    """A track's (centre, quaternion) at t: linear position, normalised linear quaternion (the shorter way)."""
    at = _lerp_index(ts, t)
    if at is None:
        return None
    i, f = at
    a = poses[i]
    b = poses[min(i + 1, len(poses) - 1)]
    qa, qb = a[3:7], b[3:7]
    if sum(x * y for x, y in zip(qa, qb)) < 0:
        qb = [-x for x in qb]
    return [a[k] + (b[k] - a[k]) * f for k in range(3)], [qa[k] + (qb[k] - qa[k]) * f for k in range(4)]


def _rig_at(rig: dict, t: int) -> tuple[list[list[float]], list[float]] | None:
    """The rig's (rotation, translation) in the world at t: linear translation, the rotation of the nearer sample."""
    at = _lerp_index(rig["ts"], t)
    if at is None:
        return None
    i, f = at
    j = min(i + 1, len(rig["ts"]) - 1)
    (ra, ta), (rb, tb) = rig["poses"][i], rig["poses"][j]
    return (ra if f < 0.5 else rb), [ta[k] + (tb[k] - ta[k]) * f for k in range(3)]


def _poly(coeffs: list[float], x: float) -> float:
    return sum(c * x**k for k, c in enumerate(coeffs))


def _inverse_table(bw: list[float], max_rho: float, n: int = 4096) -> tuple[list[float], list[float]]:
    """(theta, rho) samples of a backward FTheta polynomial along its rising part, once per camera."""
    th, rho = [], []
    for i in range(n + 1):
        r = max_rho * i / n
        t = _poly(bw, r)
        if th and t <= th[-1]:
            break
        th.append(t)
        rho.append(r)
    return th, rho


def _fw_limit(fw: list[float], diag: float, n: int = 2048) -> float:
    """A forward FTheta polynomial without max_angle: the angle where it stops rising or passes the image's
    diagonal (past it, a point behind the lens could land in the image)."""
    if not fw:
        return math.pi
    last = _poly(fw, 0.0)
    for i in range(1, n + 1):
        t = math.pi * i / n
        r = _poly(fw, t)
        if r <= last or r > diag:
            return t
        last = r
    return math.pi


def _ftheta_rho(p: dict, theta: float) -> float | None:
    """FTheta: the pixel distance of a ray at angle theta (the forward polynomial, else the backward one inverted on
    its rising part); None past that part."""
    if p["fw"]:
        return _poly(p["fw"], theta)
    th, rho = p["inv"]
    at = _lerp_index(th, theta)
    if at is None:
        return None
    i, f = at
    return rho[i] + (rho[min(i + 1, len(rho) - 1)] - rho[i]) * f


def camera_model(cal: dict) -> dict:
    """NuRec's camera_calibrations entry -> {kind, w, h, params, rot, t} (T_sensor_rig: OpenCV axes, x right, y down,
    z forward; scripts/omnidreams_renderer/scene.py reads the same entry). SceneError for a model that this module does
    not project."""
    try:
        cm = cal["camera_model"]
        kind, p = str(cm["type"]), cm["parameters"]
        w, h = (int(v) for v in p["resolution"])
        cx, cy = (float(v) for v in p["principal_point"])
        rot, t = _matrix(cal["T_sensor_rig"])
    except (KeyError, TypeError, ValueError) as e:
        raise SceneError(f"camera calibration: {e}") from e
    out: dict = {"kind": kind, "w": w, "h": h, "cx": cx, "cy": cy, "rot": rot, "t": t}
    if kind in ("opencv-pinhole", "ideal-pinhole", "opencv-fisheye"):
        fx, fy = (float(v) for v in p["focal_length"])
        out.update(fx=fx, fy=fy)
        ideal = kind == "ideal-pinhole"
        k = [float(v) for v in (None if ideal else p.get("radial_coeffs")) or []]
        out["k"] = (k + [0.0] * 6)[:6] if kind != "opencv-fisheye" else (k + [0.0] * 4)[:4]
        out["tan"] = ([float(v) for v in (None if ideal else p.get("tangential_coeffs")) or []] + [0.0, 0.0])[:2]
        out["prism"] = ([float(v) for v in (None if ideal else p.get("thin_prism_coeffs")) or []] + [0.0] * 4)[:4]
    elif kind == "ftheta":
        cde = p.get("linear_cde")
        if isinstance(cde, dict):
            cde = [cde.get("linear_c", 1.0), cde.get("linear_d", 0.0), cde.get("linear_e", 0.0)]
        c, d, e = (1.0, 0.0, 0.0) if cde is None else (float(v) for v in cde)
        fw = [float(v) for v in p.get("angle_to_pixeldist_poly") or []]
        bw = [float(v) for v in p.get("pixeldist_to_angle_poly") or []]
        if not (fw or bw):
            raise SceneError("an FTheta camera without a polynomial")
        max_angle = p.get("max_angle")
        out.update(
            c=c,
            d=d,
            e=e,
            fw=fw,
            inv=None if fw else _inverse_table(bw, 2.0 * math.hypot(w, h)),
            max_angle=float(max_angle) if isinstance(max_angle, (int, float)) else _fw_limit(fw, math.hypot(w, h)),
        )
    else:
        raise SceneError(f"camera model {kind!r}: this view reads ftheta and the OpenCV pinhole and fisheye models")
    return out


def project(cam: dict, p_cam: list[float]) -> tuple[float, float] | None:
    """A point in the camera frame -> its pixel (u, v), or None when the model cannot place it (behind the camera,
    past the lens's angle)."""
    x, y, z = p_cam
    theta = math.atan2(math.hypot(x, y), z)
    phi = math.atan2(y, x)
    if cam["kind"] == "ftheta":
        if theta > cam["max_angle"]:
            return None
        rho = _ftheta_rho(cam, theta)
        if rho is None:
            return None
        dx, dy = rho * math.cos(phi), rho * math.sin(phi)
        return cam["cx"] + cam["c"] * dx + cam["d"] * dy, cam["cy"] + cam["e"] * dx + dy
    if z <= 0:
        return None
    if cam["kind"] == "opencv-fisheye":
        k = cam["k"]
        thd = theta * (1 + k[0] * theta**2 + k[1] * theta**4 + k[2] * theta**6 + k[3] * theta**8)
        return cam["fx"] * thd * math.cos(phi) + cam["cx"], cam["fy"] * thd * math.sin(phi) + cam["cy"]
    xn, yn = x / z, y / z
    r2 = xn * xn + yn * yn
    k, (p1, p2), s = cam["k"], cam["tan"], cam["prism"]
    radial = (1 + k[0] * r2 + k[1] * r2**2 + k[2] * r2**3) / (1 + k[3] * r2 + k[4] * r2**2 + k[5] * r2**3)
    xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn) + s[0] * r2 + s[1] * r2**2
    yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn + s[2] * r2 + s[3] * r2**2
    return cam["fx"] * xd + cam["cx"], cam["fy"] * yd + cam["cy"]


# --- Scene ------------------------------------------------------------------------------------------------------
def read_usdz(f) -> tuple[dict, dict]:
    """(sequence_tracks.json, rig_trajectories.json) of a USDZ: a path or a seekable file (the CLI's range reader of
    an S3 object: zipfile reads the index and these two members only). SceneError without a rig trajectory member or
    with a member over MEMBER_MAX."""
    try:
        with zipfile.ZipFile(f) as z:
            names = z.namelist()
            tn = next((n for n in names if n.endswith(TRACKS_MEMBER)), None)
            if RIG_MEMBER not in names:
                raise SceneError(f"no {RIG_MEMBER} in the scene: not a NuRec USDZ")
            for n in (tn, RIG_MEMBER):
                if n and z.getinfo(n).file_size > MEMBER_MAX:
                    raise SceneError(f"{n} is larger than {MEMBER_MAX >> 20} MiB")
            return (json.loads(z.read(tn)) if tn else {}), json.loads(z.read(RIG_MEMBER))
    except (OSError, zipfile.BadZipFile, ValueError) as e:
        if isinstance(e, SceneError):
            raise
        raise SceneError(f"the scene cannot be read: {e}") from e


def scene(tracks_doc: dict, rig_doc: dict) -> dict:
    """The parts of a NuRec scene that the views need: {tracks, rig, cameras}. tracks: one per track ID with label,
    flags, times, poses and box; rig: the first rig trajectory's times and poses; cameras: logical name -> {uid,
    model (or the error of its model), frames (end-of-exposure times)}."""
    out_tracks: list[dict] = []
    for seq in (tracks_doc or {}).values():
        if not isinstance(seq, dict):
            continue
        td = seq.get("tracks_data") or {}
        dims = (seq.get("cuboidtracks_data") or {}).get("cuboids_dims") or []
        ids = td.get("tracks_id") or []
        for i, tid in enumerate(ids):
            ts = [int(v) for v in (td.get("tracks_timestamps_us") or [[]] * len(ids))[i]]
            poses = [[float(v) for v in p[:7]] for p in (td.get("tracks_poses") or [[]] * len(ids))[i]]
            if not ts or len(ts) != len(poses) or any(len(p) != 7 for p in poses):
                continue
            box = [float(v) for v in dims[i]] if i < len(dims) and len(dims[i]) == 3 else [0.0, 0.0, 0.0]
            out_tracks.append(
                {
                    "id": str(tid),
                    "label": str((td.get("tracks_label_class") or [""] * len(ids))[i]),
                    "flags": str((td.get("tracks_flags") or [""] * len(ids))[i]),
                    "ts": ts,
                    "poses": poses,
                    "box": box,
                    "displacement_m": round(math.dist(poses[0][:3], poses[-1][:3]), 2),
                }
            )
    trajs = (rig_doc or {}).get("rig_trajectories") or []
    if not trajs:
        raise SceneError(f"no rig trajectory in {RIG_MEMBER}")
    traj = trajs[0]
    rig = {
        "ts": [int(t) for t in traj.get("T_rig_world_timestamps_us") or []],
        "poses": [_matrix(m) for m in traj.get("T_rig_worlds") or []],
    }
    if not rig["ts"] or len(rig["ts"]) != len(rig["poses"]):
        raise SceneError(f"{RIG_MEMBER}: no rig poses")
    cameras: dict[str, dict] = {}
    frames_of = traj.get("cameras_frame_timestamps_us") or {}
    for uid, cal in ((rig_doc or {}).get("camera_calibrations") or {}).items():
        name = str(cal.get("logical_sensor_name") or uid.split("@", 1)[0]) if isinstance(cal, dict) else ""
        if not name:
            continue
        entry: dict = {"uid": uid}
        try:
            entry["model"] = camera_model(cal)
        except SceneError as e:
            entry["error"] = str(e)
        entry["frames"] = sorted(int(f[-1]) for f in frames_of.get(uid) or [] if isinstance(f, list) and f)
        cameras.setdefault(name, entry)
    return {"tracks": out_tracks, "rig": rig, "cameras": cameras}


def _t0(sc: dict, camera: str | None) -> int:
    """Time 0 of a view: the camera's first frame, else the first rig pose."""
    frames = sc["cameras"].get(camera, {}).get("frames") if camera else None
    return frames[0] if frames else sc["rig"]["ts"][0]


def _ints(v) -> list[int]:
    if isinstance(v, bool):
        return []
    if isinstance(v, int):
        return [v]
    if isinstance(v, list):
        return [x for i in v for x in _ints(i)]
    if isinstance(v, dict):
        return [x for i in v.values() for x in _ints(i)]
    return []


def render_start(sc: dict, camera: str, record) -> int | None:
    """The time of the first frame of a nurec-render video of the camera: the first of the renderer's timestamps in
    the run's timestamps.json (scripts/nurec_render/render_tools.py collect) that lie in the scene's time span. None
    when it records none (the shape differs between NuRec versions): the camera's first frame is time 0 then."""
    entry = record.get(camera) if isinstance(record, dict) else None
    lo, hi = sc["rig"]["ts"][0], sc["rig"]["ts"][-1]
    ts = [t for t in _ints(entry.get("renderer_timestamps") if isinstance(entry, dict) else None) if lo <= t <= hi]
    return min(ts) if ts else None


def inventory(sc: dict) -> list[dict]:
    """Every track: class, span in seconds after the first rig pose, motion, box, flags."""
    t0 = sc["rig"]["ts"][0]
    return [
        {
            "id": tr["id"],
            "label": tr["label"],
            "from_s": round((tr["ts"][0] - t0) / 1e6, 1),
            "to_s": round((tr["ts"][-1] - t0) / 1e6, 1),
            "moving": tr["displacement_m"] >= STATIC_DISPLACEMENT_M,
            "displacement_m": tr["displacement_m"],
            "box_m": [round(v, 2) for v in tr["box"]],
            "flags": tr["flags"],
        }
        for tr in sc["tracks"]
    ]


def _view(cam: dict, rig_pose, tr: dict, t: int) -> dict | None:
    """What the camera sees of the track at t: None when the track has no pose then or no point of its box lands in the
    image."""
    pose = _pose_at(tr["ts"], tr["poses"], t)
    if pose is None:
        return None
    centre, quat = pose
    hl, hw, hh = (v / 2 for v in tr["box"])
    local = [[0.0, 0.0, 0.0]] + [[sx * hl, sy * hw, sz * hh] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    rr, rt = rig_pose
    uv, inside = [], 0
    for q in local:
        r = _quat_rotate(quat, q)
        p_rig = _inverse_apply(rr, rt, [centre[0] + r[0], centre[1] + r[1], centre[2] + r[2]])
        px = project(cam, _inverse_apply(cam["rot"], cam["t"], p_rig))
        if px is None:
            continue
        uv.append(px)
        inside += 0 <= px[0] < cam["w"] and 0 <= px[1] < cam["h"]
    if not inside:
        return None
    us, vs = [p[0] for p in uv], [p[1] for p in uv]
    u0, u1 = max(0.0, min(us)), min(float(cam["w"]), max(us))
    v0, v1 = max(0.0, min(vs)), min(float(cam["h"]), max(vs))
    area = max(0.0, u1 - u0) * max(0.0, v1 - v0) / (cam["w"] * cam["h"])
    c_rig = _inverse_apply(rr, rt, centre)
    c_cam = _inverse_apply(cam["rot"], cam["t"], c_rig)
    fit = "cut" if inside < len(local) else ("whole" if area >= AH_MIN_AREA else "small")
    return {
        "distance_m": round(math.sqrt(sum(v * v for v in c_cam)), 1),
        "bearing_deg": round(math.degrees(math.atan2(c_rig[1], c_rig[0])), 1),  # rig FLU: + is left
        "image_pct": round(100 * area, 2),
        "box_px": [round(u0), round(v0), round(u1), round(v1)],
        "fit": fit,
    }


def _camera(sc: dict, camera: str) -> dict:
    entry = sc["cameras"].get(camera)
    if entry is None:
        raise SceneError(f"no camera {camera} in the scene (it has {', '.join(sorted(sc['cameras'])) or 'none'})")
    if "model" not in entry:
        raise SceneError(f"{camera}: {entry['error']}")
    return entry["model"]


def in_view(sc: dict, camera: str, at_s: float, t0: int | None = None) -> dict:
    """The tracks that the camera sees at at_s seconds after t0 (default: its first frame), largest first."""
    cam = _camera(sc, camera)
    t0 = _t0(sc, camera) if t0 is None else t0
    t = t0 + round(at_s * 1e6)
    rig_pose = _rig_at(sc["rig"], t)
    if rig_pose is None:
        span = (sc["rig"]["ts"][-1] - t0) / 1e6
        raise SceneError(f"--at {at_s:g} s is outside the scene (0 to {span:.1f} s after time 0 of {camera})")
    rows = []
    for tr in sc["tracks"]:
        v = _view(cam, rig_pose, tr, t)
        if v:
            rows.append(
                {"id": tr["id"], "label": tr["label"], "moving": tr["displacement_m"] >= STATIC_DISPLACEMENT_M, **v}
            )
    rows.sort(key=lambda r: (-r["image_pct"], r["distance_m"]))
    return {"camera": camera, "at_s": at_s, "time_us": t, "rows": rows}


def best_views(sc: dict, camera: str, step_s: float = SAMPLE_S, t0: int | None = None) -> dict:
    """Each track that the camera sees at some time from t0 (default: its first frame) on, at its largest view
    (sampled every step_s), largest first; at_s counts from t0."""
    cam = _camera(sc, camera)
    t0 = _t0(sc, camera) if t0 is None else t0
    end = sc["rig"]["ts"][-1]
    best: dict[str, dict] = {}
    step = max(1, round(step_s * 1e6))
    for t in range(max(t0, sc["rig"]["ts"][0]), end + 1, step):
        rig_pose = _rig_at(sc["rig"], t)
        if rig_pose is None:
            continue
        for tr in sc["tracks"]:
            if not tr["ts"][0] <= t <= tr["ts"][-1]:
                continue
            v = _view(cam, rig_pose, tr, t)
            if v and v["image_pct"] > best.get(tr["id"], {}).get("image_pct", -1):
                best[tr["id"]] = {
                    "id": tr["id"],
                    "label": tr["label"],
                    "moving": tr["displacement_m"] >= STATIC_DISPLACEMENT_M,
                    "at_s": round((t - t0) / 1e6, 1),
                    **v,
                }
    rows = sorted(best.values(), key=lambda r: (-r["image_pct"], r["distance_m"]))
    return {"camera": camera, "step_s": step_s, "rows": rows}


# --- A finished nurec run (NUREC_RUN) ---------------------------------------------------------------------------
def source(run: dict) -> dict[str, str]:
    """A finished `launch nurec` run.json -> its input and scene as runner variables. SceneError when the run did not
    succeed, records no scene with its sha256, or no input that a harvest can read again."""
    if not isinstance(run, dict) or run.get("stage") != "nurec":
        raise SceneError("not the run.json of a nurec run")
    if run.get("status") != "SUCCEEDED":
        raise SceneError(f"the run has status {run.get('status')!r}: only a SUCCEEDED nurec run has a scene to reuse")
    out: dict[str, str] = {}
    for e in run.get("inputs") or []:
        name, uri, rev = str(e.get("name") or ""), str(e.get("uri") or ""), str(e.get("revision") or "")
        if name.startswith("clip:") and UUID.fullmatch(name[5:]):
            out["CLIP_ID"] = name[5:]
            if COMMIT.fullmatch(rev):
                out["HF_DATASET_REV"] = rev
        elif name == "dataset" and S3_URI.fullmatch(uri):
            out["DATASET_S3"] = uri
        elif name == "tracks" and (m := AUTOLABEL_TRACKS.fullmatch(uri)):
            out["AUTOLABEL_RUN"] = m.group(1)
    if ("CLIP_ID" in out) == ("DATASET_S3" in out):
        raise SceneError("the run records neither one PhysicalAI-AV clip nor one NCore sequence as its input")
    scene_out = next((e for e in run.get("outputs") or [] if e.get("name") == "usdz"), None)
    if (
        not scene_out
        or not S3_URI.fullmatch(str(scene_out.get("uri") or ""))
        or not SHA256.fullmatch(str(scene_out.get("sha256") or ""))
    ):
        raise SceneError("the run records no scene (output usdz) with its sha256")
    out["USDZ_S3"], out["USDZ_SHA256"] = scene_out["uri"], scene_out["sha256"]
    return out


def track_ids(value: str, limit: int = 50) -> list[str]:
    """HARVEST_TRACKS: comma-separated track IDs, at most limit, no repeats. SceneError otherwise."""
    ids = [v for v in value.split(",")] if value else []
    if not ids or len(ids) > limit or len(set(ids)) != len(ids) or not all(TRACK_ID.fullmatch(v) for v in ids):
        raise SceneError(
            f"HARVEST_TRACKS: 1 to {limit} different track IDs ([A-Za-z0-9_.:-], 128 at most), comma-separated"
        )
    return ids


# --- CLI --------------------------------------------------------------------------------------------------------
def text(doc: dict) -> list[str]:
    """The lines of an inventory, in_view or best_views result (the CLI prints the same)."""
    out = []
    for r in doc.get("rows") or []:
        moving = "moving" if r["moving"] else "static"
        if "fit" not in r:  # the inventory
            moves = f"moves {r['displacement_m']:.1f} m" if r["moving"] else moving
            out.append(f"{r['id']:>12}  {r['label'][:18]:<18} {r['from_s']:>5.1f} to {r['to_s']:<5.1f} s  {moves}")
            continue
        b = r["bearing_deg"]
        side = "ahead" if abs(b) < 1 else f"{abs(b):.0f}° {'left' if b > 0 else 'right'}"
        at = f"at {r['at_s']:>5.1f} s  " if "step_s" in doc else ""
        out.append(
            f"{r['id']:>12}  {r['label'][:18]:<18} {at}{r['distance_m']:>6.1f} m  {side:>10}  "
            f"{r['image_pct']:>6.2f}% of the frame  {r['fit']:<5}  {moving}"
        )
    return out or ["no track" + (" in view" if "camera" in doc else "")]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="scene_tracks.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tracks")
    t.add_argument("usdz")
    t.add_argument("--camera")
    t.add_argument("--at", type=float)
    t.add_argument("--json", action="store_true")
    s = sub.add_parser("source")
    s.add_argument("run_json")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "source":
            with open(a.run_json, encoding="utf-8") as f:
                for k, v in source(json.load(f)).items():
                    print(f"{k}={v}")
            return 0
        if a.at is not None and not a.camera:
            raise SceneError("--at needs --camera")
        sc = scene(*read_usdz(a.usdz))
        if not a.camera:
            doc: dict = {"rows": inventory(sc)}
        elif a.at is None:
            doc = best_views(sc, a.camera)
        else:
            doc = in_view(sc, a.camera, a.at)
    except (OSError, ValueError) as e:
        print(f"scene_tracks.py: {e}", file=sys.stderr)
        return 2
    print(json.dumps(doc, indent=1) if a.json else "\n".join(text(doc)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
