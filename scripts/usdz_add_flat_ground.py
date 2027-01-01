#!/usr/bin/env python3
"""Give a NuRec USDZ without mesh_ground.ply a flat ground plane: AlpaSim's physics needs one, and NuRec makes none
from camera-only data. Stdlib only.

`auto` never replaces a mesh that the scene has. The plane is a flat-site approximation (no slopes or kerbs), and the
USDZ is rewritten in place. Prints one JSON line: {"ground": "added|present|none", "height", "extent"}.
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
import zipfile
from pathlib import Path

MEMBER = "mesh_ground.ply"
DEFAULT_MARGIN_M = 100.0
MAX_CELLS = 100  # per axis: keeps the mesh small


class SceneError(Exception):
    pass


def rig_poses(path: str) -> tuple[list[list[float]], dict]:
    """-> (the rig positions [x, y, z], the rig trajectory). AlpaSim reads exactly one trajectory."""
    try:
        with zipfile.ZipFile(path) as z:
            doc = json.loads(z.read("rig_trajectories.json"))
    except (OSError, zipfile.BadZipFile, KeyError, ValueError) as e:
        raise SceneError(f"{path}: not a USDZ with a readable rig_trajectories.json ({e})")
    trajs = doc.get("rig_trajectories") or []
    if len(trajs) != 1:
        raise SceneError(f"{path}: {len(trajs)} rig trajectories (AlpaSim reads exactly one)")
    try:
        pos = [[float(m[0][3]), float(m[1][3]), float(m[2][3])] for m in trajs[0].get("T_rig_worlds") or []]
    except (TypeError, ValueError, IndexError) as e:
        raise SceneError(f"{path}: T_rig_worlds are not 4x4 poses ({e})")
    if not pos:
        raise SceneError(f"{path}: the rig trajectory has no poses")
    return pos, trajs[0]


def ground_height(pos: list[list[float]], traj: dict) -> float:
    """The median rig z, lowered by the underside of rig_bbox (rig frame) when the scene has one."""
    below = 0.0
    box = traj.get("rig_bbox")
    if isinstance(box, dict):
        try:
            below = float(box["centroid"][2]) - float(box["dim"][2]) / 2
        except (KeyError, IndexError, TypeError, ValueError):
            below = 0.0
    return statistics.median(p[2] for p in pos) + below


def plane_ply(x0: float, y0: float, x1: float, y1: float, z: float) -> bytes:
    """A flat grid as binary little-endian PLY, normals up (counter-clockwise seen from +z)."""
    nx = ny = MAX_CELLS
    xs = [x0 + (x1 - x0) * i / nx for i in range(nx + 1)]
    ys = [y0 + (y1 - y0) * j / ny for j in range(ny + 1)]
    verts = b"".join(struct.pack("<3f", x, y, z) for y in ys for x in xs)
    row = nx + 1
    faces = []
    for j in range(ny):
        for i in range(nx):
            a = j * row + i
            faces.append(struct.pack("<B3i", 3, a, a + 1, a + row + 1))
            faces.append(struct.pack("<B3i", 3, a, a + row + 1, a + row))
    head = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {(nx + 1) * (ny + 1)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    return head.encode() + verts + b"".join(faces)


def add_flat_ground(path: str, mode: str = "auto", margin: float = DEFAULT_MARGIN_M) -> dict:
    if mode == "none":
        return {"ground": "none", "height": None, "extent": None}
    with zipfile.ZipFile(path) as z:
        present = MEMBER in z.namelist()
    if present:
        return {"ground": "present", "height": None, "extent": None}
    pos, traj = rig_poses(path)
    z = ground_height(pos, traj)
    xs, ys = [p[0] for p in pos], [p[1] for p in pos]
    ext = [min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from scene_edit_usdz import rewrite_usdz

    rewrite_usdz(path, {MEMBER: plane_ply(*ext, z)})
    return {"ground": "added", "height": round(z, 3), "extent": [round(v, 1) for v in ext]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Add a flat mesh_ground.ply to a USDZ that has none.")
    ap.add_argument("usdz")
    ap.add_argument("--mode", choices=("auto", "none"), default="auto")
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN_M, help="metres around the rig poses (default 100)")
    a = ap.parse_args(argv)
    try:
        print(json.dumps(add_flat_ground(a.usdz, a.mode, a.margin)))
    except SceneError as e:
        print(f"usdz_add_flat_ground: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
