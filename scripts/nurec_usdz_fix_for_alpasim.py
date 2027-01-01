#!/usr/bin/env python3
"""Prepare a NuRec last.usdz after training for AlpaSim (no retraining).

AlpaSim reads each frame timestamp as a span whose end is after its start, so a [t, t] span becomes
[t, t + exposure_us]. Its physics needs mesh_ground.ply: a mesh of the road points of fused_004.ply is added.
"""

import argparse, io, json, zipfile
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter


def fix_timestamps(obj, exposure_us):
    """obj: rig_trajectories.json, datasource_summary.json, or the "rig_trajectories" list of either."""
    seqs = obj.get("rig_trajectories", []) if isinstance(obj, dict) else (obj or [])
    n = 0
    for seq in seqs:
        if not isinstance(seq, dict):
            continue
        for lst in seq.get("cameras_frame_timestamps_us", {}).values():
            for p in lst:
                if p[1] <= p[0]:
                    p[1] = p[0] + exposure_us
                    n += 1
    return n


def read_ply_points(path):
    f = open(path, "rb")
    hdr = b""
    while not hdr.endswith(b"end_header\n"):
        hdr += f.readline()
    n = int([l for l in hdr.decode().split("\n") if l.startswith("element vertex")][0].split()[-1])
    rec = np.frombuffer(
        f.read(),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("s", "u1")],
        count=n,
    )
    road = rec[rec["s"] == 0]
    return np.c_[road["x"], road["y"], road["z"]].astype(np.float64)


def ground_mesh(P, traj, cell=0.5, margin=80.0):
    x0, x1 = traj[:, 0].min() - margin, traj[:, 0].max() + margin
    y0, y1 = traj[:, 1].min() - margin, traj[:, 1].max() + margin
    nx = int(np.ceil((x1 - x0) / cell)) + 1
    ny = int(np.ceil((y1 - y0) / cell)) + 1
    ix = np.clip(((P[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((P[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    zsum = np.zeros((ny, nx))
    cnt = np.zeros((ny, nx))
    np.add.at(zsum, (iy, ix), P[:, 2])
    np.add.at(cnt, (iy, ix), 1)
    H = np.full((ny, nx), np.nan)
    H[cnt > 0] = zsum[cnt > 0] / cnt[cnt > 0]
    idx = distance_transform_edt(np.isnan(H), return_distances=False, return_indices=True)
    Hf = median_filter(H[tuple(idx)], size=5)
    gx = x0 + np.arange(nx) * cell
    gy = y0 + np.arange(ny) * cell
    X, Y = np.meshgrid(gx, gy)
    V = np.c_[X.ravel(), Y.ravel(), Hf.ravel()].astype(np.float32)
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    F = np.concatenate([np.c_[i, i + 1, i + nx + 1], np.c_[i, i + nx + 1, i + nx]]).astype(np.int32)
    buf = io.BytesIO()
    buf.write(
        (
            "ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
            "element face %d\nproperty list uchar int vertex_indices\nend_header\n" % (len(V), len(F))
        ).encode()
    )
    buf.write(V.tobytes())
    fr = np.zeros(len(F), dtype=[("n", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")])
    fr["n"] = 3
    fr["a"] = F[:, 0]
    fr["b"] = F[:, 1]
    fr["c"] = F[:, 2]
    buf.write(fr.tobytes())
    ti = np.clip(((traj[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    tj = np.clip(((traj[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    print(
        "ego z - ground z along traj: mean %.2f min %.2f max %.2f"
        % tuple(f(traj[:, 2] - Hf[tj, ti]) for f in (np.mean, np.min, np.max))
    )
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("fused_ply")
    ap.add_argument("dst")
    ap.add_argument("--exposure-us", type=int, default=1000)
    a = ap.parse_args()
    z = zipfile.ZipFile(a.src)
    rt = json.loads(z.read("rig_trajectories.json"))
    ds = json.loads(z.read("datasource_summary.json"))
    print("fixed", fix_timestamps(rt, a.exposure_us), "+", fix_timestamps(ds, a.exposure_us), "timestamp pairs")
    traj = np.array([np.array(T)[:3, 3] for T in rt["rig_trajectories"][0]["T_rig_worlds"]])
    mesh = ground_mesh(read_ply_points(a.fused_ply), traj)
    repl = {
        "rig_trajectories.json": json.dumps(rt).encode(),
        "datasource_summary.json": json.dumps(ds).encode(),
        "mesh_ground.ply": mesh,
    }
    with zipfile.ZipFile(a.dst, "w", compression=zipfile.ZIP_STORED) as out:  # checkpoint.ckpt stays uncompressed
        for info in z.infolist():
            ni = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            ni.external_attr = info.external_attr
            out.writestr(ni, repl.pop(info.filename, None) or z.read(info.filename))
        for name, data in repl.items():
            out.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), data)
    print("wrote", a.dst, zipfile.ZipFile(a.dst).namelist())


if __name__ == "__main__":
    main()
