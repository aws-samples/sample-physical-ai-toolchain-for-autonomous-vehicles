#!/usr/bin/env python3
"""topdown_views.py: two top-down views of one auto-label run on its NCore sequence, for a quick look at the labels.

run_autolabel.sh calls it in the venv after autolabel_infer.py, on NCore input only (point files have no ego pose).
Input: the run's output folder (detections.jsonl, tracks.json) and the sequence's meta JSON.
Output (in the run folder):
  topdown.png   the tracks over the lidar points in world: the ego path in black, a line per track of 1 s or more
                coloured by class (3 s or more: thick, with the number of its ID)
  topdown.gif   the frames in the reference frame of the detections (x forward), ±50 m: points coloured by height,
                boxes by class, the last 2 s of each track, and grey and dotted the detections that are in no track
                (dropped by --min-track-len, or of a class that CLASS_MAP drops)
A failure here does not fail the run: the labels are already written.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

COLOURS = {
    "car": "tab:blue",
    "truck": "tab:orange",
    "construction_vehicle": "tab:brown",
    "bus": "tab:purple",
    "trailer": "tab:olive",
    "motorcycle": "tab:red",
    "bicycle": "tab:pink",
    "pedestrian": "tab:green",
}
GIF_MAX_FRAMES = 150  # keeps the GIF at a few MB: every n-th frame of a long run
WORLD_CLOUDS = 8  # lidar frames under the world map
RANGE_M = 50.0  # the GIF's half width
TRAIL_US = 2_000_000
LONG_US = 3_000_000  # a track of 3 s or more: thick, with its ID
SHORT_US = 1_000_000  # shorter tracks are left out of the world map


def corners(box) -> np.ndarray:
    """The 4 corners (x, y) of a box [x, y, z, l, w, h, yaw]."""
    x, y, _, length, width, _, yaw = box[:7]
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.array(
        [[length / 2, width / 2], [length / 2, -width / 2], [-length / 2, -width / 2], [-length / 2, width / 2]]
    )
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def track_paths(frames: list, kept: set, to_world) -> dict:
    """{track_id: [(timestamp_us, world x, world y, class, world z)]} of the kept tracks; to_world(frame) is its 4x4
    pose."""
    paths: dict = {}
    for f in frames:
        T = to_world(f)
        for d in f["detections"]:
            if d["track_id"] in kept:
                p = T[:3, :3] @ np.asarray(d["box"][:3], float) + T[:3, 3]
                paths.setdefault(d["track_id"], []).append((f["timestamp_us"], p[0], p[1], d["model_class"], p[2]))
    return paths


def short_id(tid: str) -> str:
    """The number of a track ID without its zeros (al-001123: 1123), so that no two tracks of a run share a label."""
    return tid.rsplit("-", 1)[-1].lstrip("0") or "0"


def draw_world(out: Path, title: str, frames: list, paths: dict, cloud, to_world) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 12))
    for f in frames[:: max(1, math.ceil(len(frames) / WORLD_CLOUDS))]:
        xyz = cloud(f, 6)
        xyz = xyz[(xyz[:, 2] > 0.3) & (xyz[:, 2] < 3) & (np.hypot(xyz[:, 0], xyz[:, 1]) < 60)]
        T = to_world(f)
        w = xyz @ T[:3, :3].T + T[:3, 3]
        ax.scatter(w[:, 0], w[:, 1], s=0.05, c="0.75", rasterized=True)
    ego = np.array([to_world(f)[:2, 3] for f in frames])
    ax.plot(ego[:, 0], ego[:, 1], "k-", lw=3, label="ego")
    ax.plot(*ego[0], "k^", ms=12)
    shown = set()
    for tid, p in paths.items():
        dur = p[-1][0] - p[0][0]
        if dur < SHORT_US:
            continue
        cls, long = p[0][3], dur >= LONG_US
        a = np.array([(x, y) for _, x, y, _, _ in p])
        col = COLOURS.get(cls, "k")
        ax.plot(a[:, 0], a[:, 1], "-", color=col, lw=2.5 if long else 1, alpha=0.9 if long else 0.5,
                label=None if cls in shown else cls)  # fmt: skip
        ax.plot(a[-1, 0], a[-1, 1], "o", color=col, ms=4 if long else 2)
        shown.add(cls)
        if long:
            ax.annotate(short_id(tid), a[-1], fontsize=7)
    n_long = sum(p[-1][0] - p[0][0] >= LONG_US for p in paths.values())
    ax.set_title(f"{title}: {len(paths)} tracks, {n_long} of 3 s or more (thick); thin: 1-3 s; "
                 "grey: lidar points 0.3-3 m high")  # fmt: skip
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def draw_gif(out: Path, title: str, frames: list, tracks: dict, paths: dict, cloud, to_world) -> int:
    """Write the GIF; return its frame count."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Polygon

    step = max(1, math.ceil(len(frames) / GIF_MAX_FRAMES))
    sel = frames[::step]
    fig, ax = plt.subplots(figsize=(8, 8))

    def draw(k):
        ax.clear()
        f = sel[k]
        ts = f["timestamp_us"]
        xyz = cloud(f, 3)
        keep = (np.abs(xyz[:, 0]) < RANGE_M) & (np.abs(xyz[:, 1]) < RANGE_M) & (xyz[:, 2] > 0.2) & (xyz[:, 2] < 4)
        ax.scatter(xyz[keep, 0], xyz[keep, 1], s=0.1, c=xyz[keep, 2], cmap="viridis", vmin=0, vmax=3, rasterized=True)
        inv = np.linalg.inv(to_world(f))
        n_kept = 0
        for d in f["detections"]:
            tid = d["track_id"]
            if tid not in tracks:  # in no track, so not in cuboids.json
                ax.add_patch(Polygon(corners(d["box"]), closed=True, fill=False, ec="0.6", lw=0.6, ls=":"))
                continue
            n_kept += 1
            col = COLOURS.get(d["model_class"], "k")
            ax.add_patch(Polygon(corners(d["box"]), closed=True, fill=False, ec=col, lw=1.5))
            # each centre's own world z: on a slope, z = 0 would move the trail off the boxes
            trail = [(x, y, z) for t, x, y, _, z in paths.get(tid, []) if ts - TRAIL_US <= t <= ts]
            if len(trail) > 1:
                r = (inv @ np.c_[np.array(trail), np.ones(len(trail))].T).T
                ax.plot(r[:, 0], r[:, 1], "-", color=col, lw=1)
            t = tracks[tid]
            if t.get("last_timestamp_us", 0) - t.get("first_timestamp_us", 0) >= LONG_US:
                ax.text(d["box"][0], d["box"][1] + 1.5, short_id(tid), fontsize=6, color=col)
        ax.add_patch(Polygon(corners([0, 0, 0, 4.6, 1.9, 0, 0]), closed=True, fc="k"))  # the ego
        ax.set_xlim(-RANGE_M, RANGE_M)
        ax.set_ylim(-RANGE_M, RANGE_M)
        ax.set_aspect("equal")
        ax.set_title(f"{title}  frame {k * step}/{len(frames)}  {n_kept} kept boxes, grey dotted: in no track  "
                     f"({f.get('reference_frame_id', 'rig')} frame, x forward)", fontsize=9)  # fmt: skip

    FuncAnimation(fig, draw, frames=len(sel)).save(out, writer=PillowWriter(fps=5), dpi=80)
    plt.close(fig)
    return len(sel)


class Sequence:
    """The lidar points and poses of an NCore (V4) sequence, for the frames of detections.jsonl."""

    def __init__(self, meta: Path, lidar_id: str):
        from ncore.data.v4 import IntrinsicsComponent, PosesComponent, SequenceComponentGroupsReader, SequenceLoaderV4

        stores = [p for p in SequenceComponentGroupsReader.expand_component_group_paths([meta]) if p.exists()]
        reader = SequenceComponentGroupsReader(stores)

        def pick(component, what: str) -> str:  # as autolabel_infer.py _pick
            groups = reader.open_component_readers(component.Reader)
            if "default" in groups:
                return "default"
            if len(groups) == 1:
                return next(iter(groups))
            raise RuntimeError(f"{what}: 'default' not found, available: {sorted(groups)}")

        loader = SequenceLoaderV4(
            reader,
            poses_component_group_name=pick(PosesComponent, "poses group"),
            intrinsics_component_group_name=pick(IntrinsicsComponent, "intrinsics group"),
            masks_component_group_name=None,
            cuboids_component_group_name=None,
        )
        if lidar_id not in loader.lidar_ids and len(loader.lidar_ids) == 1:
            lidar_id = loader.lidar_ids[0]  # as autolabel_infer.py: the only lidar
        self.lidar_id, self.sequence_id = lidar_id, reader.sequence_id
        self.sensor = loader.get_lidar_sensor(lidar_id)
        self.pg = loader.pose_graph
        self.index = {int(ts): i for i, ts in enumerate(np.asarray(self.sensor.frames_timestamps_us)[:, 1])}

    def pose(self, src: str, dst: str, ts: int) -> np.ndarray:
        return self.pg.evaluate_poses(src, dst, np.array(ts, dtype=np.uint64))

    def to_world(self, f: dict) -> np.ndarray:
        return self.pose(f.get("reference_frame_id", "rig"), "world", f["timestamp_us"])

    def cloud(self, f: dict, step: int) -> np.ndarray:
        """Every step-th point of the frame, in the reference frame of its detections."""
        pc = self.sensor.get_frame_point_cloud(self.index[f["timestamp_us"]], motion_compensation=True,
                                               with_start_points=False)  # fmt: skip
        xyz = np.asarray(pc.xyz_m_end, np.float64)[::step]
        ref = f.get("reference_frame_id", "rig")
        if ref == self.lidar_id:
            return xyz
        T = self.pose(self.lidar_id, ref, f["timestamp_us"])
        return xyz @ T[:3, :3].T + T[:3, 3]


def render(run_dir: Path, title: str, cloud, to_world, index: dict) -> list[Path]:
    """Both views of run_dir; the frames are those of detections.jsonl that the sequence has. Each view is drawn in a
    temporary folder and then moved into run_dir, so that a view stopped half-way (timeout) leaves no broken file."""
    import matplotlib

    matplotlib.use("Agg")  # files only: no window, also when a test calls render
    frames = [json.loads(line) for line in (run_dir / "detections.jsonl").read_text().splitlines() if line.strip()]
    frames = [f for f in frames if f["timestamp_us"] in index]
    if not frames:
        raise RuntimeError("no frame of detections.jsonl is in the sequence")
    tracks = {t["track_id"]: t for t in json.loads((run_dir / "tracks.json").read_text())["tracks"]}
    paths = track_paths(frames, set(tracks), to_world)
    png, gif = run_dir / "topdown.png", run_dir / "topdown.gif"
    with tempfile.TemporaryDirectory() as tmp:
        draw_world(Path(tmp) / png.name, title, frames, paths, cloud, to_world)
        shutil.move(Path(tmp) / png.name, png)
        draw_gif(Path(tmp) / gif.name, title, frames, tracks, paths, cloud, to_world)
        shutil.move(Path(tmp) / gif.name, gif)
    return [png, gif]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ncore-meta", type=Path, required=True)
    ap.add_argument("--lidar-id", required=True)
    ap.add_argument("--run-dir", type=Path, required=True, help="autolabel_infer.py's --out")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    seq = Sequence(a.ncore_meta, a.lidar_id)
    for p in render(a.run_dir, a.title or seq.sequence_id, seq.cloud, seq.to_world, seq.index):
        print(f"wrote {p.name} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
