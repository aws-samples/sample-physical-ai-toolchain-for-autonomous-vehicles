#!/usr/bin/env python3
"""dataset_ncore.py: the NCore (V4) sequence of an imported scene and its checks after conversion
(docs/design/datasets.md D2, D10; docs/design/multi-sensor-ingest.md D8, D9).

write() runs the code of the recording's NCore job, so that an import gets the same layout and the same checks.
checks/checks.json comes last and holds no absolute time. A refused input writes only checks.json, with verdict FAIL.
The job's /tmp holds the modules side by side (stacks/ingest_stack.py DATASET_IMPORT_FILES). numpy at import; ncore,
av, PIL, cv2 and torch in the functions (pins/pip/ingest-ncore, ncore-torch).
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (
    HERE,
    os.path.normpath(os.path.join(HERE, "..", "recording")),
    os.path.normpath(os.path.join(HERE, "..", "..", "scripts")),
    os.path.normpath(os.path.join(HERE, "..", "..", "scripts", "transfer_ncore")),
):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.append(_d)

import numpy as np  # noqa: E402

import ncore_convert as NC  # noqa: E402  (standard library at import, as recording_rig and recording_s3)

CAMERA_SOURCES = ("origin", "anonymised")
# A blurred video's frame time against its frame's time: the encode's image demuxer rounds each time to 1/25 s, and
# moves a frame whose step it would take to the next step
MATCH_NS = 60_000_000


def Tz(h: float) -> np.ndarray:
    """The 4 x 4 shift by h metres along z."""
    T = np.eye(4)
    T[2, 3] = h
    return T


def ground_z(points):
    """The ground height in the frame of the points (N, 3), z up (recording_checks.rig_origin), or None without
    points in the ring around the car."""
    from recording_checks import rig_origin

    return rig_origin(points)[0]["ground_z_m"]


def checks_doc(drive: str, source: str, run, camera_source: str, licence: dict, duration_s: int) -> dict:
    """checks.json before the conversion (ncore_convert's fields). The window starts at the scene's time base and
    lasts duration_s."""
    return {
        "schema": NC.CHECKS_SCHEMA,
        "schema_version": 1,
        "verdict": "FAIL",
        "reasons": [],
        "warnings": [],
        "drive": drive,
        "source": source,
        "recording_run": None,
        "run": run,
        "sequence_id": NC.sequence_id(drive, 0, duration_s),
        "window": {"start_s": 0, "duration_s": duration_s},
        "camera_source": camera_source,
        "sensors": {},
        "sequence_meta": None,
        "files": [],
        "projection": {},
        "bev_video": None,
        "pose_quality": None,
        "pose_path": None,
        "licence": licence,
    }


def refuse(out, doc: dict, reasons: list, base_us) -> dict:
    """Only checks.json, FAIL with the reasons (nothing of the sequence is written)."""
    doc["reasons"] = list(reasons)
    return _finish(Path(out), doc, base_us)


def write(
    out, doc: dict, t_us, T_rig_world, static: dict, cameras: dict, lidars: dict, meta: dict, base_us, lidar_models=None
) -> dict:
    """The sequence into out/sequence/ and its checks into out/checks/. t_us, T_rig_world: the rig trajectory,
    re-based to its first pose. static, cameras and lidars: as write_sequence takes them. base_us: the time base, µs."""
    from ncore_write import write_sequence
    from recording_checks import camera_frame, pose_path, pose_quality

    out = Path(out)
    for cid in list(cameras):
        skip = [f.reason for f in camera_frame(cid, {"intrinsics": cameras[cid][0], "T_sensor_rig": static[cid]})[1]]
        if skip:
            doc["warnings"] += skip
            del cameras[cid]
    odd = odd_resolutions(cameras)
    if odd:
        return refuse(out, doc, odd, base_us)
    if not cameras and not lidars:
        return refuse(out, doc, ["no_sensors"], base_us)
    t_us = np.asarray(t_us, np.uint64)
    doc["window"].update(start_us=int(t_us[0]), end_us=int(t_us[-1]))
    jitter, doc["pose_quality"] = pose_quality(t_us, T_rig_world)
    doc["warnings"] += jitter
    path, doc["pose_path"] = pose_path(t_us, T_rig_world)
    doc["warnings"] += path
    try:
        written = write_sequence(
            out / "sequence",
            doc["sequence_id"],
            t_us,
            T_rig_world,
            static,
            cameras,
            lidars,
            {},
            meta,
            lidar_models=lidar_models,
        )
        doc["sensors"], doc["sequence_meta"] = written["counts"], written["meta"]
        reasons = [f"no_frames:{sid}" for sid, n in written["counts"].items() if not n["written"]]
        if not reasons:
            checked = NC.read_back(
                out,
                doc["sequence_id"],
                {sid: n["written"] for sid, n in written["counts"].items()},
                list(cameras),
                list(lidars),
                t_us,
                T_rig_world,
            )
            reasons = checked["reasons"]
            doc["warnings"] += checked["warnings"]
            doc["projection"], doc["bev_video"] = checked["projection"], checked.get("bev_video")
    except Exception as e:  # noqa: BLE001  a FAIL of this scene (the files stay for a look), not of the shard
        reasons = [f"error:{type(e).__name__}" + (f":{str(e)[:120]}" if isinstance(e, ValueError) else "")]
    doc["reasons"] = reasons
    return _finish(out, doc, base_us)


def check_videos(meta, out, front: str | None = None) -> tuple[list, dict | None]:
    """The check videos (ncore_convert.bev_video) of a sequence that another writer made, such as NVIDIA's converters.
    They only help the check: a sequence that does not open warns bev_video:<error>, never a FAIL."""
    try:
        from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

        loader = SequenceLoaderV4(SequenceComponentGroupsReader([Path(meta)]))
        cams, lids = list(loader.camera_ids), list(loader.lidar_ids)
        start_us = int(loader.sequence_timestamp_interval_us.start)
    except Exception as e:  # noqa: BLE001
        return [f"bev_video:{type(e).__name__}"], None
    return NC.bev_video(loader, Path(out) / "checks", cams, lids, start_us, front)


def odd_resolutions(cameras: dict) -> list:
    """camera_odd_resolution:<camera>:<w>x<h> for each camera of odd width or height. NuRec's default recipe
    subsamples each camera's pixels by 2, so the import refuses such a camera before a NuRec run."""
    out = []
    for cid, (intr, _) in cameras.items():
        w, h = (int(v) for v in intr["resolution"])
        if w % 2 or h % 2:
            out.append(f"camera_odd_resolution:{cid}:{w}x{h}")
    return out


def _finish(out: Path, doc: dict, base_us) -> dict:
    doc["verdict"] = "FAIL" if doc["reasons"] else "PASS"
    doc["files"] = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    (out / "checks").mkdir(parents=True, exist_ok=True)
    (out / "checks" / "checks.json").write_bytes(NC.readable_checks(doc, base_us))
    return {"verdict": doc["verdict"], "reasons": doc["reasons"]}


# --- the camera frames ------------------------------------------------------------------------------------------------
def _jpeg(img, crop, quality: int) -> bytes:
    if crop is not None:
        img = img.crop(crop)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def camera_frames(frames, time_base_ns: int, camera: str, video=None, crop=None, quality: int = NC.JPEG_QUALITY):
    """The frames of one camera for write_sequence: (JPEG, "jpeg", t_us, t_us) in UTC µs, a global shutter. video: the
    blurred video of camera source anonymised, checked against the frames before any frame is given."""
    if video is None:
        return _file_frames(frames, time_base_ns, crop, quality)
    return _video_frames(
        video, video_index(video, [f.t_ns for f in frames], camera), frames, time_base_ns, crop, quality
    )


def _file_frames(frames, time_base_ns: int, crop, quality: int):
    from PIL import Image

    for f in frames:
        with Image.open(f.path, formats=["PNG", "JPEG"]) as im:
            data = _jpeg(im, crop, quality)
        t = (time_base_ns + f.t_ns) // 1000
        yield data, "jpeg", t, t


def video_index(video, times_ns: list, camera: str) -> dict:
    """{pts: frame index} of a blurred video, from its packet times (no decode). The video keeps the frame order and
    count of the raw/ video (encode_stream can add one closing frame), so video frame k is frame k; the encode rounds
    the times, so they are only checked within MATCH_NS. ValueError anonymised_frames:<camera> otherwise."""
    import av

    keep = [i for i, t in enumerate(times_ns) if t >= 0]
    with av.open(str(video), format="mp4") as c:  # the one MP4 demuxer, not a probe
        vs = c.streams.video[0]
        pts = sorted(p.pts for p in c.demux(vs) if p.pts is not None)
        tb = vs.time_base
    ts = [times_ns[i] for i in keep]
    at = [ts[0] + round(p * tb * 10**9) for p in pts] if ts else []
    if (
        not ts
        or len(at) not in (len(ts), len(ts) + 1)
        or len(set(pts)) != len(pts)
        or any(abs(a - t) > MATCH_NS for a, t in zip(at, ts))
        or (len(at) > len(ts) and at[-1] <= ts[-1])
    ):
        raise ValueError(f"anonymised_frames:{camera}")
    return dict(zip(pts, keep))


def _video_frames(video, index: dict, frames, time_base_ns: int, crop, quality: int):
    import av

    with av.open(str(video), format="mp4") as c:
        for frame in c.decode(c.streams.video[0]):
            i = index.get(frame.pts)
            if i is None:
                continue
            t = (time_base_ns + frames[i].t_ns) // 1000
            yield _jpeg(frame.to_image(), crop, quality), "jpeg", t, t


# --- the drive's measured facts ---------------------------------------------------------------------------------------
def measured(t_us, T_rig_world, base_us: int, lidar_us=()) -> dict:
    """The facts of the rig trajectory and the lidar scans (lidar_us) for the drive's profile (stacks/modalities.py
    MEASURED), with times against the scene's time base."""
    t = np.asarray(t_us, np.int64)
    dt = np.diff(t)
    rate = round(1e6 / float(np.median(dt)), 3)
    start, end = (int(t[0]) - base_us) / 1e6, (int(t[-1]) - base_us) / 1e6
    steps = np.linalg.norm(np.diff(np.asarray(T_rig_world, float)[:, :3, 3], axis=0), axis=1)
    out = {
        "distance_m": round(float(steps.sum()), 1),
        "ego_pose": {
            "rate_hz": rate,
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "largest_gap_s": round(float(dt.max()) / 1e6, 3),
        },
        "trajectory": {"rate_hz": rate, "horizon_s": round(end - start, 3)},
    }
    scans = sorted(int(x) for x in lidar_us)
    if scans:
        gaps = np.diff(scans)
        out["lidar"] = {
            "scans": len(scans),
            **({"rate_hz": round(1e6 / float(np.median(gaps)), 3)} if len(gaps) else {}),
        }
    return out


# --- the model of a spinning lidar, measured on its scans -------------------------------------------------------------
def elevations_deg(xyz) -> np.ndarray:
    """The elevation in degrees of each point (N, 3) in its lidar's own frame (z up the spin axis)."""
    p = np.asarray(xyz, np.float64).reshape(-1, 3)
    return np.degrees(np.arcsin(np.clip(p[:, 2] / np.linalg.norm(p, axis=1), -1.0, 1.0)))


def _nearest_row(el, rows_desc) -> tuple:
    """(index of the nearest row in the descending rows_desc, distance) of each elevation."""
    asc, el = np.asarray(rows_desc, np.float64)[::-1], np.asarray(el, np.float64)
    if len(asc) == 1:
        i = np.zeros(len(el), np.int64)
    else:
        j = np.clip(np.searchsorted(asc, el), 1, len(asc) - 1)
        i = np.where(np.abs(el - asc[j - 1]) <= np.abs(el - asc[j]), j - 1, j)
    return len(asc) - 1 - i, np.abs(el - asc[i])


def spin_of(xyz, t_us) -> tuple:
    """(spin direction, cw or ccw seen from above; start azimuth in rad) of one scan with a time for each point. An
    azimuth step of 0.2 rad or more crosses a part of the turn without returns, so it does not count."""
    p = np.asarray(xyz, np.float64).reshape(-1, 3)[np.argsort(np.asarray(t_us), kind="stable")]
    az = np.arctan2(p[:, 1], p[:, 0])
    d = (np.diff(az) + np.pi) % (2 * np.pi) - np.pi
    first = az[: max(1, len(az) // 100)]
    start = float(np.arctan2(np.sin(first).mean(), np.cos(first).mean()))
    return ("cw" if d[np.abs(d) < 0.2].sum() < 0 else "ccw"), start


def spinning_model(
    points: list,
    scan_us,
    what: str,
    columns: int,
    start_rad: float,
    direction: str,
    el_range_deg=(-45.0, 45.0),
    bin_deg: float = 0.05,
    gap_deg: float = 0.2,
    fit_deg: float = 0.2,
    min_fit: float = 0.8,
    rows=(8, 128),
) -> dict:
    """The structured spinning model of one lidar (NCore's RowOffsetStructuredSpinningLidarModelParameters), measured
    on points (N, 3) in its own frame. A spinning lidar fires each laser at one fixed elevation, so the rows are the
    peaks of the points' elevations. ValueError when the rows do not hold min_fit of the points (another frame, or not
    one spinning lidar)."""
    import math

    if len(scan_us) < 2:
        raise ValueError(f"{what}: fewer than 2 scans for the lidar model")
    if not points or not sum(len(p) for p in points):
        raise ValueError(f"{what}: no points for the lidar model")
    el = elevations_deg(np.vstack(points))
    edges = np.arange(el_range_deg[0], el_range_deg[1] + bin_deg, bin_deg)
    h = np.convolve(np.histogram(el, edges)[0], [1, 2, 1], "same")
    floor = h.max() * 0.01
    peaks = [i for i in range(1, len(h) - 1) if h[i] >= floor and h[i] >= h[i - 1] and h[i] > h[i + 1]]
    merged: list = []
    for i in peaks:  # one row per laser: peaks closer than gap_deg are one row
        if merged and (i - merged[-1]) * bin_deg < gap_deg:
            if h[i] > h[merged[-1]]:
                merged[-1] = i
            continue
        merged.append(i)
    centres = []
    for i in merged:
        c = (edges[i] + edges[i + 1]) / 2
        near = el[np.abs(el - c) <= gap_deg / 2]
        centres.append(float(near.mean()) if len(near) else float(c))
    out = np.array(sorted(set(centres), reverse=True))
    if not rows[0] <= len(out) <= rows[1]:
        raise ValueError(f"{what}: {len(out)} rows of elevation, not {rows[0]} to {rows[1]}")
    fit = float(np.mean(_nearest_row(el, out)[1] <= fit_deg))
    if fit < min_fit:
        raise ValueError(
            f"{what}: only {fit:.0%} of the points lie within {fit_deg} deg of {len(out)} rows: not one spinning lidar "
            "in its own frame"
        )
    rate = 1e6 / float(np.median(np.diff(np.sort(np.asarray(scan_us, np.float64)))))
    step = (-1.0 if direction == "cw" else 1.0) * 2 * math.pi / columns
    cols = [math.atan2(math.sin(start_rad + k * step), math.cos(start_rad + k * step)) for k in range(columns)]
    return {
        "spinning_frequency_hz": round(rate, 3),
        "spinning_direction": direction,
        "row_elevations_rad": [math.radians(r) for r in out],
        "column_azimuths_rad": cols,
        "row_azimuth_offsets_rad": [0.0] * len(out),
        "fit": round(fit, 3),
    }


def model_elements(xyz, model: dict) -> np.ndarray:
    """(row, column) uint16 (N, 2) of a spinning_model for each point (N, 3): the nearest row, and the azimuth's
    column, counted in the spin direction from the first one."""
    p = np.asarray(xyz, np.float64).reshape(-1, 3)
    row, _ = _nearest_row(elevations_deg(p), np.degrees(np.asarray(model["row_elevations_rad"], np.float64)))
    az = np.arctan2(p[:, 1], p[:, 0])
    start, n = float(model["column_azimuths_rad"][0]), len(model["column_azimuths_rad"])
    rel = np.mod(start - az if model["spinning_direction"] == "cw" else az - start, 2 * np.pi)
    col = np.clip(np.floor(rel / (2 * np.pi / n)).astype(np.int64), 0, n - 1)
    return np.stack([row, col], axis=1).astype(np.uint16)
